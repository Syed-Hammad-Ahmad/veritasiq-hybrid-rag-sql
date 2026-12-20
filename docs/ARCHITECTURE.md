# VeritasIQ Architecture, ER Diagram & API Reference

## 1. System Architecture

```mermaid
flowchart TD
    UI["VeritasIQ Web UI (HTML/JS) & Streamlit Companion"] -->|HTTP REST JSON| API["FastAPI Backend (/api/v1)"]
    UI -->|Multipart PDF Upload| ING["PyMuPDF Page Extractor + Overlapping Chunker"]
    ING --> CHROMA["ChromaDB Vector Store (bge-small-en-v1.5)"]
    ING --> BM25["BM25 Keyword Index (rank-bm25)"]

    API --> ROUTER["Hybrid Query Router (SQL / RAG / HYBRID)"]
    ROUTER -->|SQL / HYBRID| SQLGEN["Text-to-SQL Generator + 1-Retry Self-Correction"]
    SQLGEN --> SQLVAL["SQLGlot AST Read-Only Validator + LIMIT 100"]
    SQLVAL --> DB["PostgreSQL readonly_user / SQLite mode=ro"]

    ROUTER -->|RAG / HYBRID| RET["Hybrid Retriever (Dense + BM25 + RRF)"]
    RET --> RERANK["Optional Cross-Encoder Reranker"]

    DB --> SYNTH["Evidence-Grounded Synthesizer ([SQL] vs [PDF p.X])"]
    RERANK --> SYNTH
    SYNTH --> API
```

## 2. Olist Database Entity-Relationship (ER) Diagram

```mermaid
erDiagram
    customers ||--o{ orders : places
    orders ||--|{ order_items : contains
    orders ||--|{ order_payments : paid_by
    orders ||--o{ order_reviews : reviewed_by
    products ||--o{ order_items : included_in
    sellers ||--o{ order_items : fulfills
    product_category_name_translation ||--o{ products : translates

    customers {
        varchar customer_id PK
        varchar customer_unique_id
        varchar customer_city
        char customer_state
    }
    orders {
        varchar order_id PK
        varchar customer_id FK
        varchar order_status
        timestamp order_purchase_timestamp
    }
    order_items {
        varchar order_id PK,FK
        int order_item_id PK
        varchar product_id FK
        varchar seller_id FK
        numeric price
        numeric freight_value
    }
    order_payments {
        varchar order_id PK,FK
        int payment_sequential PK
        varchar payment_type
        int payment_installments
        numeric payment_value
    }
    products {
        varchar product_id PK
        varchar product_category_name FK
    }
    sellers {
        varchar seller_id PK
        varchar seller_city
        char seller_state
    }
```

## 3. REST API Reference (`/api/v1`)

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Returns DB connectivity, LLM provider/live status, vector backend, and active document counts. |
| `GET` | `/api/v1/schema` | Returns live inspected SQL tables, column types, PK/FK constraints, and exact row counts. |
| `POST` | `/api/v1/query` | Runs Hybrid Router -> SQL/RAG -> Grounded Synthesizer. Returns answer, SQL rows, PDF citations, and latency trace. |
| `GET` | `/api/v1/documents` | Lists all indexed PDF reports with page counts, chunk counts, and active state. |
| `POST` | `/api/v1/documents/upload` | Accepts multipart `.pdf` upload + chunk config, extracts pages, and indexes into ChromaDB + BM25. |
| `PATCH` | `/api/v1/documents/{doc_id}` | Enables or excludes a specific PDF from RAG retrieval. |
| `DELETE` | `/api/v1/documents/{doc_id}` | Removes a document's chunks from ChromaDB and BM25. |
| `DELETE` | `/api/v1/documents` | Purges the entire vector & BM25 index. |
| `GET` | `/api/v1/eval/results` | Returns latest `evaluation/reports/eval_report.json` (or preview notice if not yet run). |
| `GET` / `PUT` | `/api/v1/settings` | Reads or updates runtime timeout, Top-K, reranker, strict grounding, and retry settings. |
