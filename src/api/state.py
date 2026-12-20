"""Application Engine coordinating DB, Hybrid RAG, Document Registry, Router, and Synthesizer."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.api.schemas import (
    CitationSchema,
    DocumentRecord,
    QueryRequest,
    QueryResponse,
    SQLEvidenceSchema,
    TraceStepSchema,
)
from src.config import PROJECT_ROOT, Settings, get_settings
from src.hybrid_engine.router import QueryRouter
from src.hybrid_engine.synthesizer import AnswerSynthesizer
from src.llm.client import LLMClient
from src.rag_engine.chunker import chunk_pages
from src.rag_engine.keyword_store import BM25KeywordStore
from src.rag_engine.pdf_parser import extract_pdf_pages
from src.rag_engine.retriever import HybridRetriever
from src.rag_engine.vector_store import VectorStore
from src.sql_engine.generator import TextToSQLEngine

logger = logging.getLogger("veritasiq.engine")


class VeritasEngine:
    """Central singleton orchestrating SQL, RAG, Hybrid routing, documents, and evaluation state."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.llm = LLMClient(self.settings)
        self.sql_engine = TextToSQLEngine(self.settings, self.llm)
        self.vector_store = VectorStore(self.settings)
        self.keyword_store = BM25KeywordStore(self.settings)
        self.retriever = HybridRetriever(self.settings, self.vector_store, self.keyword_store)
        self.router = QueryRouter(self.llm)
        self.synthesizer = AnswerSynthesizer(self.llm)

        self.pdf_dir = Path(self.settings.pdf_storage_dir)
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = Path(self.settings.chroma_persist_dir).parent / "documents_registry.json"
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.documents: list[dict[str, Any]] = self._load_registry()
        self.history: list[dict[str, Any]] = []

    def _load_registry(self) -> list[dict[str, Any]]:
        if self.registry_path.exists():
            try:
                return json.loads(self.registry_path.read_text(encoding="utf-8"))
            except Exception:
                return []
        return []

    def _save_registry(self) -> None:
        self.registry_path.write_text(json.dumps(self.documents, indent=2), encoding="utf-8")

    def list_documents(self) -> list[DocumentRecord]:
        return [DocumentRecord(**d) for d in self.documents]

    def get_active_doc_ids(self) -> set[str]:
        return {d["id"] for d in self.documents if d.get("active", True)}

    def ingest_pdf(
        self,
        pdf_path: Path,
        display_name: str,
        category: str = "Annual Financial Report (10-K)",
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> DocumentRecord:
        c_size = chunk_size or self.settings.rag_chunk_size
        c_overlap = chunk_overlap if chunk_overlap is not None else self.settings.rag_chunk_overlap
        if c_overlap >= c_size:
            raise ValueError(f"Chunk overlap ({c_overlap}) must be smaller than chunk size ({c_size}).")

        pages = extract_pdf_pages(pdf_path)
        if not pages:
            raise ValueError(
                f"No extractable text found in '{display_name}'. If this is a scanned image PDF, run OCR first."
            )

        slug = re.sub(r"[^a-z0-9]+", "_", display_name.lower()).strip("_")[:28]
        doc_id = f"doc_{slug}_{uuid.uuid4().hex[:6]}"
        chunks = chunk_pages(
            pages=pages,
            doc_id=doc_id,
            doc_name=display_name,
            category=category,
            chunk_size=c_size,
            chunk_overlap=c_overlap,
        )

        self.vector_store.add_chunks(chunks)
        self.keyword_store.add_chunks(chunks)

        record = {
            "id": doc_id,
            "name": display_name,
            "category": category,
            "pages": len(pages),
            "chunks": len(chunks),
            "active": True,
            "indexed_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        }
        self.documents.insert(0, record)
        self._save_registry()
        logger.info("Indexed PDF '%s': %d pages, %d chunks", display_name, len(pages), len(chunks))
        return DocumentRecord(**record)

    def toggle_document(self, doc_id: str, active: bool) -> DocumentRecord | None:
        for d in self.documents:
            if d["id"] == doc_id:
                d["active"] = active
                self._save_registry()
                return DocumentRecord(**d)
        return None

    def delete_document(self, doc_id: str) -> bool:
        before = len(self.documents)
        self.documents = [d for d in self.documents if d["id"] != doc_id]
        if len(self.documents) == before:
            return False
        self.vector_store.delete_document(doc_id)
        self.keyword_store.delete_document(doc_id)
        self._save_registry()
        return True

    def clear_index(self) -> None:
        self.vector_store.clear()
        self.keyword_store.clear()
        self.documents = []
        self._save_registry()

    def run_query(self, req: QueryRequest) -> QueryResponse:
        total_start = time.perf_counter()
        trace: list[dict[str, Any]] = []

        schema_meta = self.sql_engine.inspector.get_schema_metadata()
        table_names = [t["name"] for t in schema_meta.get("tables", [])]
        active_docs = [d["name"] for d in self.documents if d.get("active", True)]
        active_doc_ids = self.get_active_doc_ids()

        # 1. Route Query
        decision = self.router.route(
            question=req.question,
            available_tables=table_names,
            active_documents=active_docs,
            override=req.route_override,
        )
        trace.append(
            {
                "step": "Query Router",
                "detail": f"Route: {decision.route} — {decision.reasoning}",
                "ms": decision.latency_ms,
            }
        )

        # If RAG is requested/routed but zero active PDFs exist, return actionable error
        if decision.route == "RAG" and not active_doc_ids:
            elapsed = int((time.perf_counter() - total_start) * 1000)
            return QueryResponse(
                id=f"msg_{uuid.uuid4().hex[:8]}",
                query=req.question,
                route="RAG",
                routing_reason=decision.reasoning,
                answer="",
                abstained=True,
                latency_ms=elapsed,
                llm_mode=self.llm.provider,
                trace=[TraceStepSchema(**t) for t in trace],
                error="No active PDF documents are indexed in your Knowledge Base.",
                suggested_fix="Open the Knowledge & PDFs tab and upload/enable at least one PDF report before running RAG queries.",
            )

        sql_output = None
        rag_chunks: list[dict[str, Any]] = []

        # 2. Execute SQL Branch (SQL or HYBRID)
        if decision.route in {"SQL", "HYBRID"}:
            sql_output = self.sql_engine.run(decision.sql_subquery or req.question)
            trace.extend(sql_output.trace)
            if sql_output.error and sql_output.status == "BLOCKED BY SECURITY GUARDRAIL":
                elapsed = int((time.perf_counter() - total_start) * 1000)
                return QueryResponse(
                    id=f"msg_{uuid.uuid4().hex[:8]}",
                    query=req.question,
                    route=decision.route,
                    routing_reason=decision.reasoning,
                    answer="",
                    abstained=True,
                    latency_ms=elapsed,
                    llm_mode=self.llm.provider,
                    sql=SQLEvidenceSchema(
                        status=sql_output.status,
                        query=sql_output.sql,
                        columns=[],
                        rows=[],
                        row_count=0,
                    ),
                    trace=[TraceStepSchema(**t) for t in trace],
                    error=sql_output.error,
                    suggested_fix=sql_output.suggested_fix,
                )

        # 3. Execute RAG Branch (RAG or HYBRID)
        if decision.route in {"RAG", "HYBRID"} and active_doc_ids:
            rag_chunks, rag_trace = self.retriever.retrieve(
                query=decision.rag_subquery or req.question,
                top_k=req.top_k or self.settings.rag_top_k,
                active_doc_ids=active_doc_ids,
                use_reranker=req.use_reranker,
            )
            trace.extend(rag_trace)

        # 4. Synthesize Grounded Answer
        synth = self.synthesizer.synthesize(
            question=req.question,
            route=decision.route,
            sql_output=sql_output,
            rag_chunks=rag_chunks,
            strict_grounding=self.settings.strict_grounding,
        )
        trace.append(
            {
                "step": "Evidence Synthesizer",
                "detail": "Abstained due to missing evidence" if synth.abstained else "Generated source-attributed answer",
                "ms": synth.latency_ms,
            }
        )

        total_ms = int((time.perf_counter() - total_start) * 1000)
        resp = QueryResponse(
            id=f"msg_{uuid.uuid4().hex[:8]}",
            query=req.question,
            route=decision.route,
            routing_reason=decision.reasoning,
            answer=synth.answer,
            abstained=synth.abstained,
            latency_ms=total_ms,
            llm_mode=self.llm.provider,
            sql=(
                SQLEvidenceSchema(
                    status=sql_output.status,
                    query=sql_output.sql,
                    columns=sql_output.columns,
                    rows=sql_output.rows,
                    row_count=sql_output.row_count,
                )
                if sql_output is not None
                else None
            ),
            citations=[
                CitationSchema(
                    doc=c["doc_name"],
                    page=int(c["page_number"]),
                    chunk_id=c["chunk_id"],
                    score=str(c.get("score_label", c.get("rrf_score", ""))),
                    excerpt=c["text"][:360],
                )
                for c in rag_chunks
            ],
            trace=[TraceStepSchema(**t) for t in trace],
            error=sql_output.error if (sql_output and sql_output.error and decision.route == "SQL") else None,
            suggested_fix=sql_output.suggested_fix if (sql_output and sql_output.error) else None,
        )

        self.history.append(resp.model_dump())
        if len(self.history) > 100:
            self.history = self.history[-100:]
        return resp

    def load_latest_eval_report(self) -> dict[str, Any]:
        report_file = PROJECT_ROOT / "evaluation/reports/eval_report.json"
        if report_file.exists():
            try:
                data = json.loads(report_file.read_text(encoding="utf-8"))
                data["is_preview"] = False
                return data
            except Exception:
                pass
        return {
            "is_preview": True,
            "message": "No local evaluation report found yet. Run `python evaluation/run_eval.py` to generate authentic metrics.",
        }
