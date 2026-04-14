"""
RAG Chatbot — Telecom CDR Observability
=========================================
Flow:
  User question
      → embed via nomic-embed-text (Ollama)
      → vector search in Qdrant
      → build context from top-5 results
      → send to Gemma 3 4B (Ollama)
      → display answer + suggested SQL

Run:
    streamlit run rag/app.py
"""

import os

import requests
import streamlit as st
from qdrant_client import QdrantClient

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "gemma3:4b")

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "telecom_cdr_metadata")

CLICKHOUSE_PLAY_URL = "http://localhost:8123/play"


# ── Helpers ───────────────────────────────────────────────────────────────────

@st.cache_resource
def get_qdrant() -> QdrantClient:
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, check_compatibility=False)


def embed_query(text: str) -> list[float]:
    resp = requests.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={"model": OLLAMA_EMBED_MODEL, "prompt": text},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


def search_qdrant(vector: list[float], top_k: int = 5) -> list[dict]:
    resp = requests.post(
        f"http://{QDRANT_HOST}:{QDRANT_PORT}/collections/{QDRANT_COLLECTION}/points/search",
        json={"vector": vector, "limit": top_k, "with_payload": True},
        timeout=30,
    )
    resp.raise_for_status()
    return [r["payload"] for r in resp.json()["result"]]


def ask_llm(question: str, context_docs: list[dict]) -> str:
    context = "\n\n".join(
        f"- {doc['summary_text']}" for doc in context_docs
    )
    prompt = f"""Bạn là chuyên gia phân tích mạng viễn thông. Dựa vào dữ liệu CDR (Call Detail Records) của Milan, Italy năm 2013, hãy trả lời câu hỏi sau bằng tiếng Việt.

Dữ liệu liên quan:
{context}

Câu hỏi: {question}

Trả lời ngắn gọn, súc tích. Nếu có thể, đề xuất SQL query để kiểm tra thêm trên ClickHouse (database: telecom, table: cdr_hourly hoặc cdr_daily_summary)."""

    resp = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={"model": OLLAMA_LLM_MODEL, "prompt": prompt, "stream": False},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["response"]


# ── UI ────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Telecom CDR Chatbot",
    page_icon="📡",
    layout="wide",
)

st.title("📡 Telecom CDR Observability Chatbot")
st.caption("Hỏi về anomaly trong mạng viễn thông Milan 2013 — powered by Gemma 3 + Qdrant")

# Sidebar
with st.sidebar:
    st.header("Cài đặt")
    top_k = st.slider("Số kết quả tìm kiếm (top-k)", 1, 10, 5)
    st.divider()
    st.header("Câu hỏi mẫu")
    sample_questions = [
        "Ô bản đồ nào gặp sự cố nhiều nhất tháng 11?",
        "Ngày nào có lưu lượng internet bất thường nhất?",
        "Có bao nhiêu trạm bị nghi ngờ sập trong tuần đầu tháng 12?",
        "So sánh lưu lượng SMS vào cuối tuần vs ngày thường",
        "Khu vực nào có anomaly_score thấp nhất?",
    ]
    for q in sample_questions:
        if st.button(q, use_container_width=True):
            st.session_state["question"] = q

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input
question = st.chat_input("Nhập câu hỏi về dữ liệu CDR...")

# Handle sample question click
if "question" in st.session_state and st.session_state["question"]:
    question = st.session_state.pop("question")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Đang tìm kiếm và phân tích..."):
            try:
                # Step 1: Embed question
                vector = embed_query(question)

                # Step 2: Search Qdrant
                docs = search_qdrant(vector, top_k=top_k)

                # Step 3: LLM answer
                answer = ask_llm(question, docs)

                # Display answer
                st.markdown(answer)

                # Display context sources
                with st.expander(f"Nguồn dữ liệu ({len(docs)} kết quả)"):
                    for i, doc in enumerate(docs, 1):
                        st.markdown(
                            f"**{i}. Ngày {doc['event_date']} — Square {doc['square_id']}**  \n"
                            f"{doc['summary_text']}"
                        )

                # ClickHouse link
                st.markdown(
                    f"[Mở ClickHouse SQL Playground]({CLICKHOUSE_PLAY_URL})",
                    unsafe_allow_html=True,
                )

                st.session_state.messages.append({"role": "assistant", "content": answer})

            except requests.exceptions.ConnectionError:
                err = "Không thể kết nối Ollama. Đảm bảo Ollama đang chạy trên localhost:11434"
                st.error(err)
            except Exception as e:
                st.error(f"Lỗi: {e}")
