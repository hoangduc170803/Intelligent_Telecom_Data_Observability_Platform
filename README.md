# Intelligent Telecom Data Observability Platform

An end-to-end data pipeline for processing Telecom Italia CDR (Call Detail Records) with automated anomaly detection, real-time Slack alerting, and a RAG-powered chatbot for natural language querying.

---

## Demo

### RAG Chatbot
![RAG Chatbot](image.png)

### Airflow Pipeline
![Airflow DAG](image-3.png)

### ClickHouse Analytics
![ClickHouse](image-2.png)

### Qdrant Vector Store
![Qdrant](image-1.png)

---

## Architecture

```
CDR Files (MinIO Raw)
    └──► ingest_to_minio
              └──► spark_transform        (PySpark — hourly aggregation per grid square)
                        └──► anomaly_detection    (Isolation Forest — flags anomalous hours)
                                  └──► check_anomaly_count  (BranchPythonOperator)
                                            ├──► send_alert          (Slack Webhook)
                                            └──► load_to_clickhouse  (ReplacingMergeTree)
                                                          └──► generate_embeddings
                                                                        └──► RAG Chatbot (Streamlit + Ollama)
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | Apache Airflow 2.9.2 |
| Processing | Apache Spark 3.5.1 + PySpark |
| Data Lake | MinIO (S3-compatible) |
| Data Warehouse | ClickHouse 24.3 (ReplacingMergeTree) |
| Anomaly Detection | Scikit-learn Isolation Forest |
| Vector Database | Qdrant 1.9.3 |
| LLM | Gemma 3 4B (via Ollama) |
| Embeddings | nomic-embed-text (via Ollama) |
| Alerting | Slack Incoming Webhooks |
| Chat UI | Streamlit |
| Containerization | Docker Compose |

---

## Dataset

**Telecom Italia Big Data Challenge** — anonymized CDR records from Milan, Italy (2013-11-01 → 2014-01-01).

- **63 daily files**, ~20GB total
- Each record: per-hour, per-grid-square aggregated activity
- Fields: `sms_in`, `sms_out`, `call_in`, `call_out`, `internet`
- Source: [Harvard Dataverse](https://dataverse.harvard.edu)

---

## Project Structure

```
.
├── airflow/
│   └── dags/
│       └── telecom_cdr_pipeline.py   # Main DAG — 7 tasks
├── spark/
│   └── jobs/
│       ├── transform_cdr.py          # PySpark: clean + hourly aggregation
│       └── anomaly_detection.py      # Isolation Forest on Spark driver
├── rag/
│   ├── ingest.py                     # ClickHouse → embeddings → Qdrant
│   └── app.py                        # Streamlit RAG chatbot
├── clickhouse/
│   └── init/
│       └── 01_create_tables.sql      # Schema + Materialized Views
├── scripts/
│   ├── upload_to_minio.py
│   └── verify_pipeline.py
├── Dockerfile.airflow
├── docker-compose.yml
└── .env.example
```

---

## Getting Started

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop)
- Python 3.11+
- [Ollama](https://ollama.com/download) (for RAG chatbot)

### 1. Clone & configure

```bash
git clone <repo-url>
cd Intelligent_Telecom_Data_Observability_Platform
cp .env.example .env
# Edit .env with your credentials and Slack webhook URL
```

### 2. Start the stack

```bash
docker compose up -d
```

### 3. Pull Ollama models (on host machine)

```bash
ollama pull nomic-embed-text
ollama pull gemma3:4b
```

### 4. Run backfill

```bash
docker exec <airflow-scheduler> airflow dags backfill \
  telecom_cdr_daily_pipeline \
  --start-date 2013-11-01 \
  --end-date 2013-12-31
```

### 5. Ingest embeddings into Qdrant

```bash
python rag/ingest.py --all --workers 4
```

### 6. Launch RAG chatbot

```bash
python -m streamlit run rag/app.py
```

---

## Services

| Service | URL | Credentials |
|---|---|---|
| Airflow | http://localhost:8080 | admin / admin123 |
| MinIO Console | http://localhost:9001 | minioadmin / minioadmin123 |
| ClickHouse UI | http://localhost:8123/play | default / clickhouse123 |
| Spark Master UI | http://localhost:8081 | — |
| Qdrant Dashboard | http://localhost:6333/dashboard | — |
| Streamlit Chatbot | http://localhost:8501 | — |

---

## Pipeline Tasks

| Task | Description |
|---|---|
| `ingest_to_minio` | Upload raw CDR file from local storage to MinIO `telecom-raw/` |
| `spark_transform` | Aggregate hourly traffic per grid square (PySpark) |
| `anomaly_detection` | Flag anomalous hours using Isolation Forest (contamination=0.02) |
| `check_anomaly_count` | Branch: route to alert if anomalies exceed threshold |
| `send_alert` | Post Slack notification with anomaly summary and SQL snippet |
| `load_to_clickhouse` | Bulk insert labeled data into ClickHouse via clickhouse-driver |
| `generate_embeddings` | Embed daily summaries and upsert vectors to Qdrant |

---

## Sample RAG Questions

```
"Ô bản đồ nào gặp sự cố nhiều nhất tháng 11?"
"Ngày nào có lưu lượng internet bất thường nhất?"
"Có bao nhiêu trạm bị nghi ngờ sập trong tuần đầu tháng 12?"
"So sánh lưu lượng SMS vào cuối tuần vs ngày thường"
"Khu vực nào có anomaly score thấp nhất?"
```
