"""
Upload a CDR file to MinIO telecom-raw bucket.

Usage:
    python scripts/upload_to_minio.py --date 2013-11-01
    python scripts/upload_to_minio.py --date 2013-11-01 --endpoint http://localhost:9000
"""

import argparse
import os
from pathlib import Path

import boto3
from botocore.client import Config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload CDR file to MinIO")
    parser.add_argument("--date", required=True, help="Date YYYY-MM-DD")
    parser.add_argument(
        "--endpoint",
        default=os.getenv("MINIO_ENDPOINT", "http://localhost:9000"),
        help="MinIO endpoint (default: http://localhost:9000)",
    )
    parser.add_argument(
        "--access-key",
        default=os.getenv("MINIO_ROOT_USER", "minioadmin"),
    )
    parser.add_argument(
        "--secret-key",
        default=os.getenv("MINIO_ROOT_PASSWORD", "minioadmin123"),
    )
    parser.add_argument(
        "--raw-dir",
        default="data/raw",
        help="Local directory containing raw CDR files (default: data/raw)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    date = args.date
    filename = f"sms-call-internet-mi-{date}.txt"
    local_path = Path(args.raw_dir) / filename

    if not local_path.exists():
        raise FileNotFoundError(f"File not found: {local_path}")

    s3 = boto3.client(
        "s3",
        endpoint_url=args.endpoint,
        aws_access_key_id=args.access_key,
        aws_secret_access_key=args.secret_key,
        config=Config(signature_version="s3v4"),
    )

    s3_key = f"{date}/{filename}"
    print(f"Uploading {local_path} → s3://telecom-raw/{s3_key} ...")
    s3.upload_file(str(local_path), "telecom-raw", s3_key)
    print(f"Done. File available at s3://telecom-raw/{s3_key}")

    # Verify
    head = s3.head_object(Bucket="telecom-raw", Key=s3_key)
    print(f"Confirmed size: {head['ContentLength']:,} bytes")


if __name__ == "__main__":
    main()
