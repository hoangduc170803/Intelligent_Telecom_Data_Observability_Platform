"""
Verify that pipeline outputs exist in MinIO for a given date.

Checks:
  - s3://telecom-raw/<date>/          (raw input)
  - s3://telecom-processed/<date>/    (after spark_transform)
  - s3://telecom-labeled/<date>/      (after anomaly_detection)

Usage:
    python scripts/verify_pipeline.py --date 2013-11-01
"""

import argparse
import os
import sys

import boto3
from botocore.client import Config


BUCKETS = {
    "telecom-raw": "Raw CDR file (ingest_to_minio)",
    "telecom-processed": "Hourly aggregates (spark_transform)",
    "telecom-labeled": "Anomaly-labeled output (anomaly_detection)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify MinIO pipeline outputs")
    parser.add_argument("--date", required=True, help="Date YYYY-MM-DD")
    parser.add_argument(
        "--endpoint",
        default=os.getenv("MINIO_ENDPOINT", "http://localhost:9000"),
    )
    parser.add_argument(
        "--access-key",
        default=os.getenv("MINIO_ROOT_USER", "minioadmin"),
    )
    parser.add_argument(
        "--secret-key",
        default=os.getenv("MINIO_ROOT_PASSWORD", "minioadmin123"),
    )
    return parser.parse_args()


def list_prefix(s3, bucket: str, prefix: str) -> list[dict]:
    paginator = s3.get_paginator("list_objects_v2")
    objects = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        objects.extend(page.get("Contents", []))
    return objects


def main():
    args = parse_args()
    date = args.date

    s3 = boto3.client(
        "s3",
        endpoint_url=args.endpoint,
        aws_access_key_id=args.access_key,
        aws_secret_access_key=args.secret_key,
        config=Config(signature_version="s3v4"),
    )

    all_ok = True
    print(f"\nPipeline output verification for date: {date}\n{'='*55}")

    for bucket, description in BUCKETS.items():
        prefix = f"{date}/"
        try:
            objects = list_prefix(s3, bucket, prefix)
        except Exception as e:
            print(f"  [ERROR] {bucket}/{prefix}: {e}")
            all_ok = False
            continue

        if not objects:
            status = "MISSING"
            all_ok = False
        else:
            total_bytes = sum(o["Size"] for o in objects)
            status = f"OK  ({len(objects)} file(s), {total_bytes:,} bytes)"

        icon = "✓" if "OK" in status else "✗"
        print(f"  {icon} {bucket}/{prefix}")
        print(f"    {description}")
        print(f"    Status: {status}")

        if "OK" in status:
            for obj in objects[:5]:  # show up to 5 files
                print(f"      - {obj['Key']}  ({obj['Size']:,} B)")
            if len(objects) > 5:
                print(f"      ... and {len(objects) - 5} more")
        print()

    if all_ok:
        print("All pipeline stages completed successfully.")
    else:
        print("Some stages are missing. Check Airflow task logs.")
        sys.exit(1)


if __name__ == "__main__":
    main()
