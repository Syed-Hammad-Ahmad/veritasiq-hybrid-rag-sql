"""Strict Pydantic v2 request and response schemas for VeritasIQ FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=2000, description="Natural language question")
    route_override: Literal["AUTO", "SQL", "RAG", "HYBRID"] = "AUTO"
    use_reranker: bool | None = None
    top_k: int | None = Field(default=None, ge=1, le=15)


class SQLEvidenceSchema(BaseModel):
    status: str
    query: str
    columns: list[str]
    rows: list[list[Any]]
    row_count: int


class CitationSchema(BaseModel):
    doc: str
    page: int
    chunk_id: str
    score: str
    excerpt: str


class TraceStepSchema(BaseModel):
    step: str
    detail: str
    ms: int


class QueryResponse(BaseModel):
    id: str
    query: str
    route: Literal["SQL", "RAG", "HYBRID"]
    routing_reason: str
    answer: str
    abstained: bool
    latency_ms: int
    llm_mode: str
    sql: SQLEvidenceSchema | None = None
    citations: list[CitationSchema] = []
    trace: list[TraceStepSchema] = []
    error: str | None = None
    suggested_fix: str | None = None


class DocumentRecord(BaseModel):
    id: str
    name: str
    category: str
    pages: int
    chunks: int
    active: bool = True
    indexed_at: str


class DocumentToggleRequest(BaseModel):
    active: bool


class SettingsUpdateRequest(BaseModel):
    llm_provider: Literal["gemini", "openai", "mock"] | None = None
    sql_timeout_seconds: int | None = Field(default=None, ge=2, le=60)
    rag_top_k: int | None = Field(default=None, ge=1, le=15)
    use_reranker: bool | None = None
    strict_grounding: bool | None = None
    sql_self_correction_retries: int | None = Field(default=None, ge=0, le=3)


class HealthResponse(BaseModel):
    status: str
    llm_provider: str
    llm_live: bool
    db_backend: str
    db_connected: bool
    vector_backend: str
    indexed_documents: int
    active_documents: int
