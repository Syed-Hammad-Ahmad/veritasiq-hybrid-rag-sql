"""FastAPI REST API routes for VeritasIQ Hybrid RAG + Text-to-SQL Intelligence Engine."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from src.api.schemas import (
    DocumentRecord,
    DocumentToggleRequest,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SettingsUpdateRequest,
)
from src.api.state import VeritasEngine

router = APIRouter(prefix="/api/v1", tags=["VeritasIQ Intelligence API"])


def get_engine(request: Request) -> VeritasEngine:
    return request.app.state.engine


@router.get("/health", response_model=HealthResponse)
def health_check(engine: VeritasEngine = Depends(get_engine)) -> HealthResponse:
    schema = engine.sql_engine.inspector.get_schema_metadata()
    docs = engine.list_documents()
    active_count = sum(1 for d in docs if d.active)
    return HealthResponse(
        status="ok",
        llm_provider=engine.llm.provider,
        llm_live=engine.llm.is_live,
        db_backend=engine.settings.db_backend,
        db_connected=bool(schema.get("connected")),
        vector_backend=engine.vector_store.backend_name,
        indexed_documents=len(docs),
        active_documents=active_count,
    )


@router.get("/schema")
def get_database_schema(engine: VeritasEngine = Depends(get_engine)) -> dict[str, Any]:
    return engine.sql_engine.inspector.get_schema_metadata()


@router.post("/query", response_model=QueryResponse)
def execute_hybrid_query(payload: QueryRequest, engine: VeritasEngine = Depends(get_engine)) -> QueryResponse:
    return engine.run_query(payload)


@router.get("/history")
def get_query_history(engine: VeritasEngine = Depends(get_engine)) -> list[dict[str, Any]]:
    return engine.history


@router.delete("/history")
def clear_query_history(engine: VeritasEngine = Depends(get_engine)) -> dict[str, str]:
    engine.history = []
    return {"status": "cleared"}


@router.get("/documents", response_model=list[DocumentRecord])
def list_documents(engine: VeritasEngine = Depends(get_engine)) -> list[DocumentRecord]:
    return engine.list_documents()


@router.post("/documents/upload", response_model=DocumentRecord)
async def upload_pdf_document(
    file: UploadFile = File(...),
    category: str = Form("Annual Financial Report (10-K)"),
    chunk_size: int = Form(800),
    chunk_overlap: int = Form(150),
    engine: VeritasEngine = Depends(get_engine),
) -> DocumentRecord:
    filename = file.filename or "uploaded.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only .pdf files are supported so page numbers can be preserved for citations.",
        )
    if chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=400,
            detail=f"Chunk overlap ({chunk_overlap}) must be smaller than chunk size ({chunk_size}).",
        )

    safe_name = Path(filename).name
    dest_path = engine.pdf_dir / f"{uuid.uuid4().hex[:6]}_{safe_name}"
    try:
        with dest_path.open("wb") as out_f:
            shutil.copyfileobj(file.file, out_f)
        return engine.ingest_pdf(
            pdf_path=dest_path,
            display_name=safe_name,
            category=category,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except ValueError as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"PDF ingestion failed: {exc}") from exc


@router.patch("/documents/{doc_id}", response_model=DocumentRecord)
def toggle_document_active(
    doc_id: str,
    payload: DocumentToggleRequest,
    engine: VeritasEngine = Depends(get_engine),
) -> DocumentRecord:
    updated = engine.toggle_document(doc_id, payload.active)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return updated


@router.delete("/documents/{doc_id}")
def delete_single_document(doc_id: str, engine: VeritasEngine = Depends(get_engine)) -> dict[str, str]:
    if not engine.delete_document(doc_id):
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return {"status": "deleted", "doc_id": doc_id}


@router.delete("/documents")
def clear_all_documents(engine: VeritasEngine = Depends(get_engine)) -> dict[str, str]:
    engine.clear_index()
    return {"status": "index_cleared"}


@router.get("/eval/results")
def get_eval_results(engine: VeritasEngine = Depends(get_engine)) -> dict[str, Any]:
    return engine.load_latest_eval_report()


@router.get("/settings")
def get_runtime_settings(engine: VeritasEngine = Depends(get_engine)) -> dict[str, Any]:
    s = engine.settings
    return {
        "llm_provider": s.llm_provider,
        "db_backend": s.db_backend,
        "sql_timeout_seconds": s.sql_timeout_seconds,
        "sql_max_rows": s.sql_max_rows,
        "rag_top_k": s.rag_top_k,
        "use_reranker": s.use_reranker,
        "strict_grounding": s.strict_grounding,
        "sql_self_correction_retries": s.sql_self_correction_retries,
    }


@router.put("/settings")
def update_runtime_settings(
    payload: SettingsUpdateRequest,
    engine: VeritasEngine = Depends(get_engine),
) -> dict[str, Any]:
    s = engine.settings
    if payload.llm_provider is not None and payload.llm_provider != s.llm_provider:
        s.llm_provider = payload.llm_provider
        engine.llm = engine.llm.__class__(s)
        engine.sql_engine.llm = engine.llm
        engine.router.llm = engine.llm
        engine.synthesizer.llm = engine.llm
    if payload.sql_timeout_seconds is not None:
        s.sql_timeout_seconds = payload.sql_timeout_seconds
    if payload.rag_top_k is not None:
        s.rag_top_k = payload.rag_top_k
    if payload.use_reranker is not None:
        s.use_reranker = payload.use_reranker
    if payload.strict_grounding is not None:
        s.strict_grounding = payload.strict_grounding
    if payload.sql_self_correction_retries is not None:
        s.sql_self_correction_retries = payload.sql_self_correction_retries
    return get_runtime_settings(engine)
