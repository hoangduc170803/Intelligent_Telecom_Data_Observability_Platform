# Intelligent Telecom Data Observability Platform

An end-to-end data pipeline for processing Telecom Italia CDR (Call Detail Records) data with automated anomaly detection, Slack alerting, and a RAG-powered chatbot for natural language querying.

## Overview

| | |
|---|---|
| **Dataset** | Telecom Italia CDR — Milan, 2013-11-01 → 2014-01-01 (~20GB, 63 daily files) |
| **Pipeline** | Apache Airflow + PySpark + Isolation Forest |
| **Storage** | MinIO (Data Lake) + ClickHouse (Data Warehouse) |
| **AI** | Isolation Forest anomaly detection + RAG chatbot (Ollama + Qdrant) |

## Architecture

```
CDR Files (MinIO)
    └── ingest_to_minio
            └── spark_transform (PySpark)
                    └── anomaly_detection (Isolation Forest)
                            └── load_to_clickhouse (ReplacingMergeTree)
                                    ├── send_alert (Slack Webhook)
                                    └── generate_embeddings (Qdrant)
                                                └── RAG Chatbot (Streamlit + Ollama)
```

## Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | Apache Airflow 2.9.2 |
| Processing | PySpark 3.5.1 |
| Data Lake | MinIO (S3-compatible) |
| Data Warehouse | ClickHouse (ReplacingMergeTree) |
| Anomaly Detection | Scikit-learn Isolation Forest |
| Vector DB | Qdrant |
| LLM | Gemma 3 4B (Ollama) |
| Embeddings | nomic-embed-text (Ollama) |
| Alerting | Slack Incoming Webhooks |
| Containerization | Docker Compose |

## Project Structure

```
.
├── airflow/
│   └── dags/
│       └── telecom_cdr_pipeline.py   # Main DAG (7 tasks)
├── spark/
│   └── jobs/
│       ├── transform_cdr.py          # PySpark hourly aggregation
│       └── anomaly_detection.py      # Isolation Forest on driver
├── rag/
│   ├── ingest.py                     # ClickHouse → Qdrant embeddings
│   └── app.py                        # Streamlit chat UI
├── clickhouse/
│   └── init/
│       └── 01_create_tables.sql      # Schema + Materialized Views
├── scripts/
│   ├── upload_to_minio.py            # Upload CDR files to MinIO
│   └── verify_pipeline.py            # Verify pipeline outputs
├── Dockerfile.airflow
├── docker-compose.yml
└── .env.example
```

## Getting Started

### Prerequisites

- Docker Desktop
- Python 3.11+
- [Ollama](https://ollama.com) (for RAG chatbot)

### 1. Clone & configure

```bash
git clone <repo-url>
cd Intelligent_Telecom_Data_Observability_Platform
cp .env.example .env
# Edit .env with your credentials
```

### 2. Start the stack

```bash
docker compose up -d
```

### 3. Pull Ollama models

```bash
ollama pull nomic-embed-text
ollama pull gemma3:4b
```

### 4. Access services

| Service | URL |
|---|---|
| Airflow | http://localhost:8080 |
| MinIO Console | http://localhost:9001 |
| ClickHouse UI | http://localhost:8123/play |
| Spark UI | http://localhost:8081 |
| Qdrant Dashboard | http://localhost:6333/dashboard |

### 5. Run the pipeline

Upload a CDR file and trigger the DAG manually via Airflow UI, or run a backfill:

```bash
docker exec <airflow-scheduler-container> airflow dags backfill \
  telecom_cdr_daily_pipeline \
  --start-date 2013-11-01 \
  --end-date 2013-12-31
```

### 6. Ingest embeddings for RAG

```bash
python rag/ingest.py --all
```

## DAG Tasks

| Task | Description |
|---|---|
| `ingest_to_minio` | Upload raw CDR file to `telecom-raw/` bucket |
| `spark_transform` | Aggregate hourly traffic per grid square (PySpark) |
| `anomaly_detection` | Flag anomalous hours using Isolation Forest |
| `check_anomaly_count` | Branch: alert if anomalies > threshold |
| `send_alert` | Send Slack notification with anomaly summary |
| `load_to_clickhouse` | Bulk insert labeled data into ClickHouse |
| `generate_embeddings` | Embed daily summaries and upsert to Qdrant |

## Dataset

Telecom Italia Big Data Challenge dataset — anonymized CDR records from Milan, Italy.  
Source: [Harvard Dataverse](https://dataverse.harvard.edu)

Each record contains per-hour, per-grid-square aggregated activity:
- `sms_in` / `sms_out` — SMS volume
- `call_in` / `call_out` — Call volume  
- `internet` — Internet activity

## Environment Variables

See `.env.example` for all required variables including:
- MinIO credentials
- ClickHouse credentials
- Slack webhook URL
- Ollama base URL
- Qdrant connection
