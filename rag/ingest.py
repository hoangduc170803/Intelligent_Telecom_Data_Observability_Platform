"""
RAG Ingest Pipeline
====================
1. Query ClickHouse cdr_daily_summary để lấy ngày có anomaly
2. Tạo câu mô tả tự nhiên cho mỗi (event_date, square_id) bất thường
3. Embed bằng nomic-embed-text (Ollama)
4. Upsert vào Qdrant collection "telecom_cdr_metadata"

Usage:
    python rag/ingest.py --date 2013-11-01
    python rag/ingest.py --all
"""

import argparse
import hashlib
import os

import requests
from clickhouse_driver import Client
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "telecom_cdr_metadata")

CLICKHOUSE_HOST = os.getenv("CLICKHOUSE_HOST", "localhost")
CLICKHOUSE_PORT = int(os.getenv("CLICKHOUSE_PORT", 9002))
CLICKHOUSE_USER = os.getenv("CLICKHOUSE_USER", "default")
CLICKHOUSE_PASSWORD = os.getenv("CLICKHOUSE_PASSWORD", "clickhouse123")
CLICKHOUSE_DB = os.getenv("CLICKHOUSE_DB", "telecom")

VECTOR_DIM = 768  # nomic-embed-text output dimension


def get_clickhouse_client() -> Client:
    return Client(
        host=CLICKHOUSE_HOST,
        port=CLICKHOUSE_PORT,
        user=CLICKHOUSE_USER,
        password=CLICKHOUSE_PASSWORD,
        database=CLICKHOUSE_DB,
    )


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def ensure_collection(qdrant: QdrantClient) -> None:
    collections = [c.name for c in qdrant.get_collections().collections]
    if QDRANT_COLLECTION not in collections:
        qdrant.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )
        print(f"Created Qdrant collection: {QDRANT_COLLECTION}")
    else:
        print(f"Collection {QDRANT_COLLECTION} already exists")


def fetch_anomaly_summaries(client: Client, date: str = None) -> list[dict]:
    """Query cdr_daily_summary for days/squares with anomalies."""
    where = "WHERE anomaly_hours >= 3"  # >=3h/day = genuinely anomalous (with contamination=0.02)
    if date:
        where += f" AND event_date = '{date}'"

    rows = client.execute(f"""
        SELECT
            event_date,
            square_id,
            round(total_sms_in, 2)    AS total_sms_in,
            round(total_sms_out, 2)   AS total_sms_out,
            round(total_call_in, 2)   AS total_call_in,
            round(total_call_out, 2)  AS total_call_out,
            round(total_internet, 2)  AS total_internet,
            anomaly_hours,
            round(max_anomaly_score, 4) AS max_anomaly_score
        FROM cdr_daily_summary
        {where}
        ORDER BY event_date, anomaly_hours DESC
    """)

    return [
        {
            "event_date": str(r[0]),
            "square_id": r[1],
            "total_sms_in": r[2],
            "total_sms_out": r[3],
            "total_call_in": r[4],
            "total_call_out": r[5],
            "total_internet": r[6],
            "anomaly_hours": r[7],
            "max_anomaly_score": r[8],
        }
        for r in rows
    ]


def build_summary_text(row: dict) -> str:
    """Tạo câu mô tả tự nhiên để embed."""
    severity = "nghiêm trọng" if row["anomaly_hours"] >= 12 else "trung bình" if row["anomaly_hours"] >= 6 else "nhẹ"
    return (
        f"Ngày {row['event_date']}, ô bản đồ {row['square_id']} ghi nhận {row['anomaly_hours']} giờ bất thường "
        f"(mức độ {severity}). "
        f"Lưu lượng internet: {row['total_internet']:.1f}, "
        f"SMS vào: {row['total_sms_in']:.1f}, SMS ra: {row['total_sms_out']:.1f}, "
        f"Cuộc gọi vào: {row['total_call_in']:.1f}, Cuộc gọi ra: {row['total_call_out']:.1f}. "
        f"Điểm bất thường: {row['max_anomaly_score']:.4f}."
    )


def embed_text(text: str) -> list[float]:
    """Gọi Ollama nomic-embed-text để lấy embedding vector."""
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={"model": OLLAMA_EMBED_MODEL, "prompt": text},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["embedding"]


def make_point_id(event_date: str, square_id: int) -> int:
    """Tạo stable integer ID từ date + square_id."""
    key = f"{event_date}_{square_id}"
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16)


def ingest(date: str = None) -> None:
    ch = get_clickhouse_client()
    qdrant = get_qdrant_client()

    ensure_collection(qdrant)

    label = date if date else "all dates"
    print(f"Fetching anomaly summaries for {label}...")
    rows = fetch_anomaly_summaries(ch, date)
    print(f"Found {len(rows):,} anomalous square-days to ingest")

    points = []
    for i, row in enumerate(rows):
        text = build_summary_text(row)
        vector = embed_text(text)
        point_id = make_point_id(row["event_date"], row["square_id"])

        points.append(PointStruct(
            id=point_id,
            vector=vector,
            payload={
                "event_date": row["event_date"],
                "square_id": row["square_id"],
                "anomaly_hours": row["anomaly_hours"],
                "max_anomaly_score": row["max_anomaly_score"],
                "total_internet": row["total_internet"],
                "summary_text": text,
            },
        ))

        if (i + 1) % 50 == 0:
            print(f"  Embedded {i + 1}/{len(rows)}...")

    # Upsert theo batch 100
    BATCH_SIZE = 100
    for i in range(0, len(points), BATCH_SIZE):
        qdrant.upsert(
            collection_name=QDRANT_COLLECTION,
            points=points[i : i + BATCH_SIZE],
        )

    print(f"Upserted {len(points):,} vectors into Qdrant collection '{QDRANT_COLLECTION}'")


def main():
    parser = argparse.ArgumentParser(description="RAG Ingest: ClickHouse → Qdrant")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--date", help="Ingest specific date YYYY-MM-DD")
    group.add_argument("--all", action="store_true", help="Ingest all dates")
    args = parser.parse_args()

    ingest(date=args.date if not args.all else None)


if __name__ == "__main__":
    main()
