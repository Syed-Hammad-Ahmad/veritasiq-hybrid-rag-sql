# VeritasIQ — Hybrid RAG + Text-to-SQL Intelligence Engine

An end-to-end AI business intelligence system that answers plain-English questions across **structured relational SQL databases** (PostgreSQL / SQLite) and **unstructured PDF reports** (ChromaDB + BM25 Hybrid RAG + Cross-Encoder Reranking), backed by AST-level SQL security guardrails, verifiable `[SQL]` and `[PDF, p.X]` citations, a FastAPI REST backend, a high-craft interactive Web UI (+ Streamlit companion), and a 50-question automated evaluation framework.

## Key Capabilities

- **Structured Database Intelligence (Text-to-SQL)**: Live schema inspection, Olist business-rule grounding, `sqlglot` AST read-only validation, `LIMIT 100` enforcement, PostgreSQL `readonly_user` (`SELECT`-only + 10s `statement_timeout`), and 1-attempt SQL self-correction retry.
- **Hybrid Document Intelligence (RAG)**: Page-preserving PDF extraction (`PyMuPDF`), overlapping chunking with immutable `(doc_name, page_number, chunk_id)` metadata, local `BAAI/bge-small-en-v1.5` embeddings in ChromaDB, `rank-bm25` keyword search, Reciprocal Rank Fusion (RRF), and optional Cross-Encoder reranking (`ms-marco-MiniLM-L6-v2`).
- **Hybrid Query Router & Synthesizer**: Classifies queries into `SQL`, `RAG`, or `HYBRID`, decomposes cross-source queries, attributes every claim explicitly to `[SQL]` or `[Filename, p.X]`, and abstains when evidence is missing.
- **Automated 50-Question Evaluation Framework**: Locked `benchmark_50.json` (separate from `dev_set.json`) measuring SQL Execution Accuracy, Recall@5, Precision@5, Routing Accuracy, Hallucination Rate, and Mean/p50/p95 Latency across Baseline vs. Improved pipelines.
- **Interactive BI Frontend**: High-craft Web UI served directly at `http://127.0.0.1:8000/` (plus optional decoupled Streamlit app at `frontend/streamlit_app.py`).

## Authentic Public Datasets Used

| Source | Publisher & URL | License | Usage |
| :--- | :--- | :--- | :--- |
| **Brazilian E-Commerce Public Dataset by Olist** | Olist · [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) | CC BY-NC-SA 4.0 | 9 normalized SQL tables (~100k real anonymized orders, 2016–2018) |
| **Digital Economy Report 2024** | UNCTAD · [Official PDF](https://unctad.org/system/files/official-document/der2024_en.pdf) | UN Public Report (attribution required) | Unstructured PDF corpus for RAG & Hybrid benchmarking |
| **MercadoLibre, Inc. Form 10-K (FY 2025)** | SEC EDGAR · [Official Filing](https://www.sec.gov/Archives/edgar/data/1099590/000109959026000006/meli-20251231.htm) | Public U.S. SEC Filing | LatAm e-commerce/fintech narrative & risk factors |

*Authenticity Note: Olist SQL data (2016–2018) and external UNCTAD/MercadoLibre reports (2024–2025) belong to different organizations and timeframes. Hybrid queries are explicitly framed as internal historical performance vs. external industry benchmarks.*

## Quickstart on Windows (PowerShell)

1. **Run one-time setup** (creates `.venv`, installs pinned dependencies, creates `.env`, runs tests):
   ```powershell
   .\setup_windows.ps1
   ```
2. **Add your LLM API key** in `.env`:
   ```env
   LLM_PROVIDER=gemini
   GEMINI_API_KEY=your_real_gemini_api_key
   ```
3. **Load the Olist dataset** (unzip all 9 Kaggle CSVs into `data\raw\olist\`):
   ```powershell
   # Zero-install SQLite mode (fastest start):
   python scripts/load_olist_data.py --backend sqlite

   # Or PostgreSQL production mode (after running scripts/init_db.sql):
   python scripts/load_olist_data.py --backend postgresql
   ```
4. **Ingest PDF reports** (drop PDFs into `data\pdfs\` or upload directly in the Web UI):
   ```powershell
   python scripts/ingest_pdfs.py
   ```
5. **Launch VeritasIQ**:
   ```powershell
   .\run_local.ps1
   ```
   - Open **VeritasIQ Web UI**: `http://127.0.0.1:8000`
   - Open **FastAPI Swagger Docs**: `http://127.0.0.1:8000/docs`
   - Optional Streamlit UI: `streamlit run frontend/streamlit_app.py`

## Running Automated Evaluation (Real Metrics)

Never fabricate benchmark scores—run the locked 50-question suite against your live database and API key:
```powershell
python evaluation/run_eval.py
```
This writes authentic results to `evaluation/reports/eval_report.json` and `evaluation/reports/eval_report.md`. You can import `eval_report.json` directly into the **Evaluation Lab** tab in the UI.

## Docker Deployment (PostgreSQL + FastAPI + Streamlit)

```powershell
cd docker
docker compose up --build
```

## Further Documentation

- `docs/ARCHITECTURE.md` — System Architecture, Workflow, Database ER Diagram, and REST API Reference
- `docs/INTERVIEW_PACK.md` — Resume Bullets, LinkedIn Description, Live Demo Script, and 30 Technical Interview Q&As
