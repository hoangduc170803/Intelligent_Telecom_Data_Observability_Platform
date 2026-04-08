"""
PySpark Job: Anomaly Detection
================================
Reads processed Parquet (hourly CDR per Square ID) from MinIO.
Runs Isolation Forest on the driver (avoids Python version mismatch
between driver Python 3.12 and executor Python 3.8).

Strategy:
  1. Spark reads Parquet from MinIO (pure JVM, no Python workers)
  2. toPandas() collects all rows to driver
  3. IsolationForest runs on driver
  4. Write labeled data back to MinIO via boto3+pyarrow (no Spark workers)
     — this completely bypasses the Python 3.12 vs 3.8 mismatch on executors

Flags:
  is_anomaly = True   → sudden spike or drop in any traffic column
  anomaly_score       → raw Isolation Forest score (lower = more anomalous)

Output: Parquet written to s3://telecom-labeled/<date>/part-0.parquet
"""

import argparse
import io
import os

import boto3
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from botocore.client import Config
from pyspark.sql import SparkSession

TRAFFIC_FEATURES = ["sms_in", "sms_out", "call_in", "call_out", "internet"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CDR Anomaly Detection Job")
    parser.add_argument("--date", required=True, help="Logical date YYYY-MM-DD")
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.02,
        help="Expected fraction of anomalies (default: 2%%)",
    )
    return parser.parse_args()


def build_spark() -> SparkSession:
    minio_endpoint = os.getenv("MINIO_ENDPOINT", "http://minio:9000")
    minio_user = os.getenv("MINIO_ROOT_USER", "minioadmin")
    minio_password = os.getenv("MINIO_ROOT_PASSWORD", "minioadmin123")

    return (
        SparkSession.builder.appName("telecom_anomaly_detection")
        .config("spark.hadoop.fs.s3a.endpoint", minio_endpoint)
        .config("spark.hadoop.fs.s3a.access.key", minio_user)
        .config("spark.hadoop.fs.s3a.secret.key", minio_password)
        .config("spark.hadoop.fs.s3a.path.style.access", "true")
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
        .getOrCreate()
    )


def detect_anomalies(pdf: pd.DataFrame, contamination: float) -> pd.DataFrame:
    """Run Isolation Forest on the full daily DataFrame (driver-side)."""
    from sklearn.ensemble import IsolationForest

    if pdf.empty or len(pdf) < 5:
        pdf["is_anomaly"] = False
        pdf["anomaly_score"] = 0.0
        return pdf

    features = pdf[TRAFFIC_FEATURES].fillna(0).values

    clf = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(features)

    predictions = clf.predict(features)   # +1 normal, -1 anomaly
    scores = clf.score_samples(features)  # negative of anomaly score

    pdf["is_anomaly"] = (predictions == -1)
    pdf["anomaly_score"] = scores.tolist()
    return pdf


def write_to_minio(labeled_pdf: pd.DataFrame, date: str) -> None:
    """Write labeled pandas DataFrame to MinIO as Parquet via boto3+pyarrow.


    Bypasses Spark workers entirely — no Python version mismatch possible.
    """
    minio_endpoint = os.getenv("MINIO_ENDPOINT", "http://minio:9000")
    minio_user = os.getenv("MINIO_ROOT_USER", "minioadmin")
    minio_password = os.getenv("MINIO_ROOT_PASSWORD", "minioadmin123")

    table = pa.Table.from_pandas(labeled_pdf, preserve_index=False)

    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    buffer.seek(0)

    s3 = boto3.client(
        "s3",
        endpoint_url=minio_endpoint,
        aws_access_key_id=minio_user,
        aws_secret_access_key=minio_password,
        config=Config(signature_version="s3v4"),
    )
    s3_key = f"{date}/part-0.parquet"
    s3.upload_fileobj(buffer, "telecom-labeled", s3_key)
    print(f"Written labeled data to s3://telecom-labeled/{s3_key}")


def main():
    args = parse_args()
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    print(f"Running anomaly detection for date: {args.date}")

    input_path = f"s3a://telecom-processed/{args.date}/"
    df = spark.read.parquet(input_path)

    # Collect to driver — ~240K rows/day fits comfortably in memory
    pdf = df.toPandas()
    print(f"Collected {len(pdf):,} rows to driver for anomaly detection")

    labeled_pdf = detect_anomalies(pdf, args.contamination)

    # Add event_date column for ClickHouse partitioning
    labeled_pdf["event_date"] = pd.to_datetime(labeled_pdf["event_hour"]).dt.date

    # Write via boto3+pyarrow — no Spark workers involved
    write_to_minio(labeled_pdf, args.date)

    anomaly_count = int(labeled_pdf["is_anomaly"].sum())
    print(f"Done. Anomalies flagged: {anomaly_count}")
    spark.stop()


if __name__ == "__main__":
    main()
