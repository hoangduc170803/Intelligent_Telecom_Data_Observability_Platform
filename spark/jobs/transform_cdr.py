"""
PySpark Job: CDR Transformation  (Spark 4.0 / MinIO S3A)
==========================================================
Reads raw CDR .txt file from MinIO for a given date,
cleans the data and aggregates to hourly granularity per Square ID.

Output: Parquet written to s3a://telecom-processed/<date>/

CDR schema (tab-separated):
  square_id | time_interval | country_code | sms_in | sms_out | call_in | call_out | internet
"""

import argparse
import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    LongType,
    StructField,
    StructType,
)

CDR_SCHEMA = StructType(
    [
        StructField("square_id", IntegerType(), nullable=False),
        StructField("time_interval", LongType(), nullable=False),
        StructField("country_code", IntegerType(), nullable=True),
        StructField("sms_in", DoubleType(), nullable=True),
        StructField("sms_out", DoubleType(), nullable=True),
        StructField("call_in", DoubleType(), nullable=True),
        StructField("call_out", DoubleType(), nullable=True),
        StructField("internet", DoubleType(), nullable=True),
    ]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CDR Transformation Job")
    parser.add_argument("--date", required=True, help="Logical date YYYY-MM-DD")
    return parser.parse_args()


def build_spark() -> SparkSession:
    minio_endpoint = os.getenv("MINIO_ENDPOINT", "http://minio:9000")
    minio_user = os.getenv("MINIO_ROOT_USER", "minioadmin")
    minio_password = os.getenv("MINIO_ROOT_PASSWORD", "minioadmin123")

    return (
        SparkSession.builder.appName("telecom_cdr_transform")
        .config("spark.hadoop.fs.s3a.endpoint", minio_endpoint)
        .config("spark.hadoop.fs.s3a.access.key", minio_user)
        .config("spark.hadoop.fs.s3a.secret.key", minio_password)
        .config("spark.hadoop.fs.s3a.path.style.access", "true")
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
        .getOrCreate()
    )


def read_raw(spark: SparkSession, date: str):
    path = f"s3a://telecom-raw/{date}/"
    return (
        spark.read.option("sep", "\t")
        .option("header", "false")
        .schema(CDR_SCHEMA)
        .csv(path)
    )


def clean(df):
    df = df.withColumn(
        "event_ts",
        F.to_timestamp(F.from_unixtime(F.col("time_interval") / 1000)),
    )
    traffic_cols = ["sms_in", "sms_out", "call_in", "call_out", "internet"]
    df = df.fillna(0, subset=traffic_cols)
    df = df.filter(F.col("square_id").isNotNull())
    return df


def aggregate_hourly(df):
    df = df.withColumn("event_hour", F.date_trunc("hour", F.col("event_ts")))
    return df.groupBy("square_id", "event_hour").agg(
        F.sum("sms_in").alias("sms_in"),
        F.sum("sms_out").alias("sms_out"),
        F.sum("call_in").alias("call_in"),
        F.sum("call_out").alias("call_out"),
        F.sum("internet").alias("internet"),
        F.count("*").alias("interval_count"),
    )


def write_processed(df, date: str) -> None:
    path = f"s3a://telecom-processed/{date}/"
    df.repartition(4).write.mode("overwrite").parquet(path)
    print(f"Written processed data to {path}")


def main():
    args = parse_args()
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    print(f"Processing CDR for date: {args.date}")

    raw_df = read_raw(spark, args.date)
    clean_df = clean(raw_df)
    hourly_df = aggregate_hourly(clean_df)
    write_processed(hourly_df, args.date)

    print(f"Done. Total square-hours written: {hourly_df.count()}")
    spark.stop()


if __name__ == "__main__":
    main()
