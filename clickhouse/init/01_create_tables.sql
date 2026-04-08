-- ClickHouse schema for Telecom CDR Data Warehouse
-- Engine: ReplacingMergeTree (handles re-runs/backfill gracefully)

CREATE DATABASE IF NOT EXISTS telecom;

CREATE TABLE IF NOT EXISTS telecom.cdr_hourly
(
    event_date      Date,
    event_hour      DateTime,
    square_id       Int32,
    sms_in          Float64,
    sms_out         Float64,
    call_in         Float64,
    call_out        Float64,
    internet        Float64,
    interval_count  Int32,
    is_anomaly      Bool        DEFAULT false,
    anomaly_score   Float64     DEFAULT 0.0,
    ingested_at     DateTime    DEFAULT now()
)
ENGINE = ReplacingMergeTree(ingested_at)
PARTITION BY toYYYYMM(event_date)
ORDER BY (event_date, square_id, event_hour)
SETTINGS index_granularity = 8192;

-- Materialized view: daily summary per square (used by RAG metadata generation)
CREATE TABLE IF NOT EXISTS telecom.cdr_daily_summary
(
    event_date          Date,
    square_id           Int32,
    total_sms_in        Float64,
    total_sms_out       Float64,
    total_call_in       Float64,
    total_call_out      Float64,
    total_internet      Float64,
    anomaly_hours       Int32,
    max_anomaly_score   Float64
)
ENGINE = SummingMergeTree()
PARTITION BY toYYYYMM(event_date)
ORDER BY (event_date, square_id);

CREATE MATERIALIZED VIEW IF NOT EXISTS telecom.cdr_daily_summary_mv
TO telecom.cdr_daily_summary
AS
SELECT
    event_date,
    square_id,
    sum(sms_in)                         AS total_sms_in,
    sum(sms_out)                        AS total_sms_out,
    sum(call_in)                        AS total_call_in,
    sum(call_out)                       AS total_call_out,
    sum(internet)                       AS total_internet,
    countIf(is_anomaly = true)          AS anomaly_hours,
    min(anomaly_score)                  AS max_anomaly_score   -- lower score = more anomalous
FROM telecom.cdr_hourly
GROUP BY event_date, square_id;
