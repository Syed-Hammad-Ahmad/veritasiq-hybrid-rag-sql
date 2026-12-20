# VeritasIQ — Portfolio, Resume & Technical Interview Prep Pack

## 1. Resume-Ready Project Description (Truthful & Placeholder-Free)

*(Replace bracketed evaluation percentages ONLY after running `python evaluation/run_eval.py` locally.)*

**VeritasIQ — Hybrid RAG + Text-to-SQL Intelligence Engine** | *Python, FastAPI, PostgreSQL, ChromaDB, BM25, SQLGlot, Google Gemini API, Docker*
- Architected an end-to-end hybrid AI intelligence engine combining read-only **Text-to-SQL** over a 9-table normalized e-commerce database (Olist, ~100k orders) with **Hybrid RAG** (ChromaDB + `BAAI/bge-small-en-v1.5` dense search + `rank-bm25` lexical search + Reciprocal Rank Fusion + Cross-Encoder reranking) over public financial/industry PDFs.
- Implemented multi-layer SQL security guardrails using `sqlglot` AST parsing (blocking DDL/DML, stacked statements, and system functions, enforcing `LIMIT 100`) paired with a least-privilege PostgreSQL `readonly_user` role and 10-second `statement_timeout`.
- Built a decoupled **FastAPI** backend and high-craft interactive BI frontend with verifiable `[SQL]` vs. `[PDF, p.X]` source attribution, step-by-step latency tracing, and strict abstention on missing data.
- Engineered an automated 50-question evaluation benchmark (`dev_set.json` separated from locked `benchmark_50.json`) comparing baseline vs. improved pipelines across SQL Execution Accuracy, Recall@5, Precision@5, Routing Accuracy, Hallucination Rate, and p95 latency.

## 2. LinkedIn Project Summary

Built **VeritasIQ**, a full-stack Hybrid RAG + Text-to-SQL Intelligence Engine designed to solve a real enterprise analytics gap: querying structured PostgreSQL tables and unstructured PDF financial reports through one verifiable natural-language interface. Every answer is backed by either read-only AST-validated SQL queries with returned rows, or page-cited PDF excerpts retrieved via Dense + BM25 Reciprocal Rank Fusion and Cross-Encoder reranking. Includes a 50-question automated evaluation harness, FastAPI REST API, Docker Compose setup, and an interactive BI dashboard.

## 3. 30 Technical Interview Questions & Answers

1. **Why combine Text-to-SQL and RAG instead of embedding SQL tables into a vector database?**
   Vector search cannot reliably compute exact `SUM`, `AVG`, `COUNT DISTINCT`, or multi-table joins across 100k+ rows. SQL handles exact structured aggregation deterministically, while RAG handles unstructured prose in PDFs.
2. **Why did you avoid LangChain/LlamaIndex for core orchestration?**
   Writing modular Python with Pydantic v2 gave full transparency over prompts, AST SQL validation, RRF math, and millisecond latency tracing without fighting breaking framework abstractions.
3. **How do you prevent SQL injection or destructive LLM queries?**
   Defense in depth: (1) `sqlglot` parses the SQL into an AST and allows strictly one `SELECT` node, blocking `DROP/DELETE/UPDATE/INSERT/ALTER` and stacked `;` queries; (2) automatic `LIMIT 100` injection; (3) PostgreSQL `readonly_user` with `GRANT SELECT` only and `default_transaction_read_only = on`; (4) 10-second `statement_timeout`.
4. **Why use `sqlglot` AST validation instead of regex keyword blocking?**
   Regex breaks on SQL comments (`/* DELETE */`), string literals containing keywords (`WHERE note = 'delete'`), CTEs, and nested subqueries. An AST parser understands SQL grammar structurally.
5. **What is the difference between `customer_id` and `customer_unique_id` in Olist?**
   Olist generates a new `customer_id` per order; `customer_unique_id` identifies the actual person. Counting repeat buyers with `customer_id` silently returns zero repeat buyers.
6. **Why filter `order_status = 'delivered'` for revenue?**
   Including `canceled` or `unavailable` orders inflates reported revenue. We encode this rule explicitly in the schema prompt.
7. **How does your SQL self-correction loop work?**
   If PostgreSQL/SQLite returns a syntax or column error, we feed the failed SQL + exact database error message + schema back to the LLM for 1 controlled retry, re-running AST safety checks before executing.
8. **Why use Hybrid Retrieval (Dense + BM25) instead of vector search alone?**
   Dense embeddings capture semantic meaning (synonyms/paraphrases) but miss exact numbers, acronyms (`EBITDA`, `10-K`), and codes. BM25 excels at exact lexical matches.
9. **How does Reciprocal Rank Fusion (RRF) work?**
   For each candidate chunk, $\text{RRF}(d) = \sum \frac{1}{k + \text{rank}_i(d)}$ (with $k=60$). It combines rankings without requiring dense cosine scores and unbounded BM25 scores to be on the same scale.
10. **What is the trade-off of adding a Cross-Encoder reranker?**
    Cross-Encoders jointly attend to `(query, chunk)` pairs, boosting Precision@K and Recall@K, but add CPU inference latency (typically 200–500 ms for top-15 candidates). That's why we toggle and A/B benchmark it.
11. **Why choose `BAAI/bge-small-en-v1.5` for embeddings?**
    It is a compact 384-dimensional open model that runs locally on a Windows CPU with zero API cost while outperforming older `all-MiniLM-L6-v2` on retrieval benchmarks.
12. **Why ChromaDB over FAISS for this project?**
    ChromaDB offers native disk persistence (`PersistentClient`), built-in metadata filtering (`doc_id`, `page_number`), and cleaner Windows installation than FAISS.
13. **How do you guarantee PDF citations don't hallucinate page numbers?**
    We extract text page-by-page (`PyMuPDF`), never merge text across page boundaries during chunking, attach immutable `{"doc_name", "page_number"}` metadata to every chunk, and pass those exact IDs to the synthesizer.
14. **How do you choose chunk size and overlap?**
    Default 800 characters with 150-character overlap preserves paragraph context while avoiding cutting key sentences in half; both are configurable and validated (`overlap < chunk_size`).
15. **How does the Hybrid Query Router work?**
    It receives the user question, available SQL table names, and active PDF names, returning structured JSON (`route`, `reasoning`, `sql_subquery`, `rag_subquery`) so hybrid questions can dispatch clean sub-queries to each branch.
16. **How do you handle questions that neither SQL nor PDFs can answer?**
    Strict grounding + deterministic abstention gate: if neither branch returns supporting evidence (or timeframe/metric is absent, like 2025 Olist profit), the engine explicitly states what is missing instead of guessing.
17. **Why separate `dev_set.json` from `benchmark_50.json`?**
    Tuning prompts on the same questions you report as your final score causes data leakage and inflated metrics. Keeping a locked benchmark mirrors ML train/test discipline.
18. **How do you measure SQL Execution Accuracy?**
    Execute both the LLM-generated SQL and a human-verified golden SQL against the same database, normalize rows (rounding floats, lowercasing strings, order-independent sets), and check exact set equality.
19. **What is the difference between Recall@K and Precision@K in RAG?**
    Recall@K measures what fraction of all relevant pages/chunks appeared in the top K results; Precision@K measures what fraction of the top K retrieved chunks were actually relevant.
20. **What are the limitations of LLM-as-a-judge (e.g., Ragas Faithfulness)?**
    LLM judges can exhibit self-preference bias, verbosity bias, and non-determinism across runs. That's why we pair automated metrics with deterministic claim-number checks and human audit sampling.
21. **Why report p50 and p95 latency instead of only average latency?**
    Averages hide slow tail queries (like Hybrid + Rerank + SQL retry). p95 reveals the real worst-case user experience.
22. **Why decouple the frontend from FastAPI instead of putting all AI logic inside Streamlit?**
    Decoupling allows multiple clients (Web UI, Streamlit, automated eval scripts, future mobile/Slack bots) to share one validated API, improves testability via `TestClient`, and mirrors production architecture.
23. **How do you handle CORS and error sanitization in FastAPI?**
    FastAPI middleware configures CORS cleanly, Pydantic v2 validates inputs with automatic `422` errors, and database/LLM exceptions are caught and returned as actionable messages without leaking stack traces or credentials.
24. **Why did you use `google-genai` instead of `google-generativeai`?**
    The legacy `google-generativeai` SDK reached End-of-Life on November 30, 2025; `google-genai` is Google's active official SDK.
25. **How would you scale this system to 10,000+ PDFs and 100 concurrent users?**
    Replace local ChromaDB/BM25 with a managed hybrid vector DB (e.g., Qdrant, Weaviate, or PostgreSQL `pgvector` + `tsvector`), move PDF ingestion to async background workers (Celery/Redis), add semantic caching, and use connection pooling (`pgbouncer`).
26. **What happens if a user uploads a scanned (image-only) PDF?**
    `extract_pdf_pages` detects zero extracted text and returns a clear `400` error explaining that OCR is required rather than silently indexing empty chunks.
27. **How do you prevent secrets from leaking to GitHub?**
    All keys live in `.env` (listed in `.gitignore`), `.env.example` contains only placeholders, and Pydantic/config loads secrets strictly from environment variables.
28. **How do you test the backend reliably without burning LLM API quota in CI?**
    `LLMClient` supports a deterministic `mock` provider mode so `pytest` can test routing, SQL AST security, real SQLite execution, PDF ingestion, RRF fusion, and every FastAPI route offline in <1 second.
29. **Why keep SQLite fallback alongside PostgreSQL?**
    PostgreSQL provides true role-based `readonly_user` security for production and Docker, while SQLite `mode=ro` lets any developer or recruiter clone and run the entire stack locally in 2 minutes.
30. **What is the biggest remaining limitation of VeritasIQ today?**
    Complex multi-hop financial reasoning across scanned PDF tables (requiring vision-LLM table parsing) and ambiguous user phrasing (which could be improved with interactive clarification turns before SQL generation).
