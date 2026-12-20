"""Optional Streamlit BI Dashboard companion strictly decoupled from FastAPI via HTTP.

Run:
    streamlit run frontend/streamlit_app.py
"""

from __future__ import annotations

import os
import pandas as pd
import requests
import streamlit as st

API_BASE = os.getenv("VERITASIQ_API_URL", "http://127.0.0.1:8000/api/v1")

st.set_page_config(
    page_title="VeritasIQ — Hybrid RAG + Text-to-SQL",
    page_icon="📊",
    layout="wide",
)

st.title("VeritasIQ — Hybrid RAG + Text-to-SQL Intelligence Engine")
st.caption("Decoupled Streamlit BI Companion talking to FastAPI (`" + API_BASE + "`)")

# Sidebar: Live Health + PDF Uploader
with st.sidebar:
    st.subheader("System Status")
    try:
        health = requests.get(f"{API_BASE}/health", timeout=4).json()
        st.success(f"Backend Online · LLM: `{health['llm_provider']}`")
        st.write(f"**DB**: `{health['db_backend']}` ({'Connected' if health['db_connected'] else 'Disconnected'})")
        st.write(f"**Vector Store**: `{health['vector_backend']}`")
        st.write(f"**Active PDFs**: {health['active_documents']} / {health['indexed_documents']}")
    except Exception as exc:
        st.error(f"Cannot reach FastAPI at {API_BASE}. Start backend with `uvicorn src.api.main:app --reload`.")
        st.stop()

    st.divider()
    st.subheader("Upload PDF Report")
    uploaded = st.file_uploader("Select a PDF file", type=["pdf"])
    category = st.selectbox("Category", ["Annual Financial Report (10-K)", "Industry Benchmark Report", "Business Policy / SOP"])
    if st.button("Upload & Index PDF", disabled=uploaded is None, use_container_width=True):
        with st.spinner("Extracting pages & indexing in ChromaDB + BM25..."):
            resp = requests.post(
                f"{API_BASE}/documents/upload",
                files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                data={"category": category},
                timeout=120,
            )
            if resp.ok:
                rec = resp.json()
                st.success(f"Indexed {rec['name']} ({rec['pages']} pages, {rec['chunks']} chunks)")
            else:
                st.error(resp.json().get("detail", "Upload failed"))

tab_chat, tab_schema, tab_eval = st.tabs(["Intelligence Chat", "SQL Schema", "Evaluation Lab"])

with tab_chat:
    col_q, col_opt = st.columns([4, 1])
    with col_q:
        question = st.text_area("Ask a business question (SQL, PDFs, or Both)", height=90)
    with col_opt:
        route_override = st.selectbox("Route", ["AUTO", "SQL", "RAG", "HYBRID"])
        use_reranker = st.checkbox("Cross-Encoder Rerank", value=True)

    if st.button("Ask Engine", type="primary", disabled=len(question.strip()) < 5):
        with st.spinner("Routing, retrieving evidence, and synthesizing..."):
            r = requests.post(
                f"{API_BASE}/query",
                json={"question": question, "route_override": route_override, "use_reranker": use_reranker},
                timeout=60,
            )
            data = r.json()

        if data.get("error"):
            st.error(f"**{data['error']}**\n\n**Fix:** {data.get('suggested_fix', '')}")
        else:
            st.info(f"**Route:** `{data['route']}` · **Latency:** `{data['latency_ms']} ms` · {data['routing_reason']}")
            st.markdown(data["answer"])

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("SQL Evidence")
                if data.get("sql"):
                    st.code(data["sql"]["query"], language="sql")
                    if data["sql"]["rows"]:
                        st.dataframe(pd.DataFrame(data["sql"]["rows"], columns=data["sql"]["columns"]), use_container_width=True)
                else:
                    st.caption("SQL was not invoked for this route.")
            with c2:
                st.subheader("PDF Citations")
                if data.get("citations"):
                    for cite in data["citations"]:
                        with st.expander(f"{cite['doc']} — Page {cite['page']} ({cite['score']})"):
                            st.write(cite["excerpt"])
                else:
                    st.caption("No PDF chunks retrieved for this route.")

with tab_schema:
    schema = requests.get(f"{API_BASE}/schema", timeout=10).json()
    st.write(f"**Database:** `{schema.get('database')}` · **Role:** `{schema.get('role')}`")
    for tbl in schema.get("tables", []):
        with st.expander(f"{tbl['name']} ({tbl['row_count']:,} rows)"):
            st.dataframe(pd.DataFrame(tbl["columns"]), use_container_width=True)

with tab_eval:
    eval_res = requests.get(f"{API_BASE}/eval/results", timeout=10).json()
    if eval_res.get("is_preview"):
        st.warning(eval_res.get("message", "Run evaluation/run_eval.py to generate authentic metrics."))
    else:
        st.json(eval_res)
