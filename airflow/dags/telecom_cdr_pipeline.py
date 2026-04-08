"""
Telecom CDR Daily Pipeline DAG
================================
Schedule  : @daily
Logical date ({{ ds }}): maps to one CDR file, e.g. sms-call-internet-mi-2013-11-01.txt

Flow:
  ingest_to_minio
      ↓
  spark_transform          (clean + hourly aggregation per Square ID)
      ↓
  anomaly_detection        (Isolation Forest → is_anomaly flag)
      ↓
  load_to_clickhouse       (write cleaned + labeled rows)
      ↓
  generate_embeddings      (metadata text → Qdrant vector store)
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.providers.apache.spark.operators.spark_submit import SparkSubmitOperator
from airflow.utils.trigger_rule import TriggerRule

# ─────────────────────────────────────────────
# Default arguments
# ─────────────────────────────────────────────
default_args = {
    "owner": "telecom_team",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
}

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
MINIO_RAW_BUCKET = "telecom-raw"
SPARK_JOBS_PATH = "/opt/spark/jobs"
ANOMALY_THRESHOLD = 50   # max anomalies per day before alert fires

# ─────────────────────────────────────────────
# DAG definition
# ─────────────────────────────────────────────
with DAG(
    dag_id="telecom_cdr_daily_pipeline",
    description="Daily CDR ingestion, transformation, anomaly detection and RAG indexing",
    schedule="@daily",
    start_date=datetime(2013, 11, 1),   # first day of dataset
    end_date=datetime(2014, 1, 1),      # last day of dataset
    catchup=True,                        # enable backfill
    max_active_runs=3,
    default_args=default_args,
    tags=["telecom", "cdr", "pipeline"],
) as dag:

    # ── Task 1: Ingest raw .txt file into MinIO ─────────────────────────────
    def _ingest_to_minio(ds: str) -> None:
        import os
        import boto3
        from botocore.client import Config

        filename = f"sms-call-internet-mi-{ds}.txt"
        local_path = f"/opt/airflow/data/raw/{filename}"
        s3_key = f"{ds}/{filename}"

        if not os.path.exists(local_path):
            raise FileNotFoundError(f"Raw file not found: {local_path}")

        s3 = boto3.client(
            "s3",
            endpoint_url=os.getenv("MINIO_ENDPOINT", "http://minio:9000"),
            aws_access_key_id=os.getenv("MINIO_ROOT_USER", "minioadmin"),
            aws_secret_access_key=os.getenv("MINIO_ROOT_PASSWORD", "minioadmin123"),
            config=Config(signature_version="s3v4"),
        )
        s3.upload_file(local_path, "telecom-raw", s3_key)
        print(f"Uploaded {filename} → s3://telecom-raw/{s3_key}")

    ingest_to_minio = PythonOperator(
        task_id="ingest_to_minio",
        python_callable=_ingest_to_minio,
        op_kwargs={"ds": "{{ ds }}"},
    )

    # ── Task 2: PySpark — clean + aggregate ────────────────────────────────
    _S3A_JARS = (
        "/opt/spark/jars/hadoop-aws-3.3.4.jar,"
        "/opt/spark/jars/aws-java-sdk-bundle-1.12.262.jar"
    )

    spark_transform = SparkSubmitOperator(
        task_id="spark_transform",
        application=f"{SPARK_JOBS_PATH}/transform_cdr.py",
        conn_id="spark_default",
        application_args=["--date", "{{ ds }}"],
        jars=_S3A_JARS,
        conf={
            "spark.master": "spark://spark-master:7077",
            "spark.executor.memory": "2g",
            "spark.executor.cores": "2",
            "spark.sql.shuffle.partitions": "8",
        },
        verbose=False,
    )

    # ── Task 3: PySpark — anomaly detection ────────────────────────────────
    anomaly_detection = SparkSubmitOperator(
        task_id="anomaly_detection",
        application=f"{SPARK_JOBS_PATH}/anomaly_detection.py",
        conn_id="spark_default",
        application_args=["--date", "{{ ds }}"],
        jars=_S3A_JARS,
        conf={
            "spark.master": "spark://spark-master:7077",
            "spark.executor.memory": "2g",
        },
        verbose=False,
    )

    # ── Task 4: Check anomaly count; branch to alert if over threshold ──────
    def _check_anomaly_count(ds: str, **context) -> str:
        """
        Query ClickHouse for anomaly count on this day.
        Returns task_id to branch to.
        """
        from clickhouse_driver import Client
        import os

        client = Client(
            host=os.getenv("CLICKHOUSE_HOST", "clickhouse"),
            port=int(os.getenv("CLICKHOUSE_PORT", 9000)),
            user=os.getenv("CLICKHOUSE_USER", "default"),
            password=os.getenv("CLICKHOUSE_PASSWORD", ""),
            database=os.getenv("CLICKHOUSE_DB", "telecom"),
        )
        result = client.execute(
            "SELECT count() FROM cdr_hourly WHERE event_date = %(date)s AND is_anomaly = 1",
            {"date": ds},
        )
        anomaly_count = result[0][0] if result else 0
        context["ti"].xcom_push(key="anomaly_count", value=anomaly_count)

        if anomaly_count > ANOMALY_THRESHOLD:
            return "send_alert"
        return "load_to_clickhouse"

    check_anomaly_count = BranchPythonOperator(
        task_id="check_anomaly_count",
        python_callable=_check_anomaly_count,
        op_kwargs={"ds": "{{ ds }}"},
    )

    # ── Task 4a: Send alert (Slack) ────────────────────────────────────────
    def _send_alert(ds: str, **context) -> None:
        import os
        import requests

        anomaly_count = context["ti"].xcom_pull(
            task_ids="check_anomaly_count", key="anomaly_count"
        )
        webhook_url = os.getenv("SLACK_WEBHOOK_URL")
        if not webhook_url:
            raise ValueError("SLACK_WEBHOOK_URL not set in environment")

        message = {
            "blocks": [
                {
                    "type": "header",
                    "text": {"type": "plain_text", "text": "🚨 Telecom Anomaly Alert"},
                },
                {
                    "type": "section",
                    "fields": [
                        {"type": "mrkdwn", "text": f"*Date:*\n{ds}"},
                        {"type": "mrkdwn", "text": f"*Anomalies detected:*\n{anomaly_count}"},
                        {"type": "mrkdwn", "text": f"*Threshold:*\n{ANOMALY_THRESHOLD}"},
                        {"type": "mrkdwn", "text": f"*Status:*\n🔴 Above threshold"},
                    ],
                },
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": "*Investigate:*\n```SELECT square_id, count() as anomaly_hours FROM telecom.cdr_hourly WHERE event_date = '{}' AND is_anomaly = true GROUP BY square_id ORDER BY anomaly_hours DESC LIMIT 10```".format(ds),
                    },
                },
            ]
        }

        response = requests.post(webhook_url, json=message, timeout=10)
        response.raise_for_status()
        print(f"Slack alert sent for {ds}: {anomaly_count} anomalies")

    send_alert = PythonOperator(
        task_id="send_alert",
        python_callable=_send_alert,
        op_kwargs={"ds": "{{ ds }}"},
    )

    # ── Task 5: Load to ClickHouse ─────────────────────────────────────────
    def _load_to_clickhouse(ds: str) -> None:
        """
        Read labeled Parquet from s3://telecom-labeled/<date>/ via boto3+pyarrow,
        then bulk-insert into telecom.cdr_hourly via clickhouse-driver.
        Idempotency: ReplacingMergeTree(ingested_at) deduplicates on re-runs
        using ORDER BY (event_date, square_id, event_hour).
        """
        import io
        import os

        import boto3
        import pandas as pd
        import pyarrow.parquet as pq
        from botocore.client import Config
        from clickhouse_driver import Client

        minio_endpoint = os.getenv("MINIO_ENDPOINT", "http://minio:9000")
        minio_user = os.getenv("MINIO_ROOT_USER", "minioadmin")
        minio_password = os.getenv("MINIO_ROOT_PASSWORD", "minioadmin123")

        s3 = boto3.client(
            "s3",
            endpoint_url=minio_endpoint,
            aws_access_key_id=minio_user,
            aws_secret_access_key=minio_password,
            config=Config(signature_version="s3v4"),
        )

        # List and download all parquet files for this date
        bucket = "telecom-labeled"
        prefix = f"{ds}/"
        response = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
        objects = [o for o in response.get("Contents", []) if o["Key"].endswith(".parquet")]

        if not objects:
            raise FileNotFoundError(f"No labeled parquet files found in s3://{bucket}/{prefix}")

        frames = []
        for obj in objects:
            buf = io.BytesIO()
            s3.download_fileobj(bucket, obj["Key"], buf)
            buf.seek(0)
            frames.append(pq.read_table(buf).to_pandas())

        pdf = pd.concat(frames, ignore_index=True)
        print(f"Loaded {len(pdf):,} rows from s3://telecom-labeled/{prefix}")

        # Type coercions to match ClickHouse schema
        pdf["event_date"] = pd.to_datetime(pdf["event_date"]).dt.date
        pdf["event_hour"] = pd.to_datetime(pdf["event_hour"]).dt.to_pydatetime()
        pdf["square_id"] = pdf["square_id"].astype(int)
        pdf["interval_count"] = pdf["interval_count"].astype(int)
        pdf["is_anomaly"] = pdf["is_anomaly"].astype(bool)
        pdf["anomaly_score"] = pdf["anomaly_score"].astype(float)

        COLUMNS = [
            "event_date", "event_hour", "square_id",
            "sms_in", "sms_out", "call_in", "call_out", "internet",
            "interval_count", "is_anomaly", "anomaly_score",
        ]
        rows = list(pdf[COLUMNS].itertuples(index=False, name=None))

        client = Client(
            host=os.getenv("CLICKHOUSE_HOST", "clickhouse"),
            port=int(os.getenv("CLICKHOUSE_PORT", 9000)),
            user=os.getenv("CLICKHOUSE_USER", "default"),
            password=os.getenv("CLICKHOUSE_PASSWORD", ""),
            database=os.getenv("CLICKHOUSE_DB", "telecom"),
        )

        # Bulk insert in 50k-row batches
        BATCH_SIZE = 50_000
        insert_sql = f"INSERT INTO cdr_hourly ({', '.join(COLUMNS)}) VALUES"
        for i in range(0, len(rows), BATCH_SIZE):
            client.execute(insert_sql, rows[i : i + BATCH_SIZE])

        print(f"Inserted {len(rows):,} rows into telecom.cdr_hourly for {ds}")

    load_to_clickhouse = PythonOperator(
        task_id="load_to_clickhouse",
        python_callable=_load_to_clickhouse,
        op_kwargs={"ds": "{{ ds }}"},
        trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS,
    )

    # ── Task 6: Generate embeddings → Qdrant ───────────────────────────────
    def _generate_embeddings(ds: str) -> None:
        """
        Summarize daily anomaly events into natural language,
        embed with nomic-embed-text and upsert into Qdrant.
        """
        # TODO: implement in rag/ingest.py — called here for orchestration
        print(f"Generating and indexing embeddings for {ds}")

    generate_embeddings = PythonOperator(
        task_id="generate_embeddings",
        python_callable=_generate_embeddings,
        op_kwargs={"ds": "{{ ds }}"},
    )

    # ─────────────────────────────────────────────
    # DAG wiring
    # ─────────────────────────────────────────────
    (
        ingest_to_minio
        >> spark_transform
        >> anomaly_detection
        >> check_anomaly_count
        >> [send_alert, load_to_clickhouse]
    )
    send_alert >> load_to_clickhouse
    load_to_clickhouse >> generate_embeddings
