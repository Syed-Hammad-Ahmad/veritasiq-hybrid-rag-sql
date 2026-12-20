"""Centralized application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root if present
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _as_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _as_int(value: str | None, default: int) -> int:
    try:
        return int(value) if value is not None else default
    except ValueError:
        return default


@dataclass
class Settings:
    """Application settings with safe defaults and runtime mutability for Settings API."""

    # LLM
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini").lower())
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))

    # Database
    db_backend: str = field(default_factory=lambda: os.getenv("DB_BACKEND", "sqlite").lower())
    sqlite_db_path: str = field(
        default_factory=lambda: os.getenv("SQLITE_DB_PATH", str(PROJECT_ROOT / "data/processed/olist_ecommerce.db"))
    )
    postgres_host: str = field(default_factory=lambda: os.getenv("POSTGRES_HOST", "127.0.0.1"))
    postgres_port: int = field(default_factory=lambda: _as_int(os.getenv("POSTGRES_PORT"), 5432))
    postgres_db: str = field(default_factory=lambda: os.getenv("POSTGRES_DB", "olist_ecommerce"))
    postgres_readonly_user: str = field(default_factory=lambda: os.getenv("POSTGRES_READONLY_USER", "readonly_user"))
    postgres_readonly_password: str = field(default_factory=lambda: os.getenv("POSTGRES_READONLY_PASSWORD", ""))

    # SQL Safety
    sql_timeout_seconds: int = field(default_factory=lambda: _as_int(os.getenv("SQL_TIMEOUT_SECONDS"), 10))
    sql_max_rows: int = field(default_factory=lambda: _as_int(os.getenv("SQL_MAX_ROWS"), 100))
    sql_self_correction_retries: int = field(default_factory=lambda: _as_int(os.getenv("SQL_SELF_CORRECTION_RETRIES"), 1))

    # Hybrid RAG
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    reranker_model: str = field(default_factory=lambda: os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2"))
    use_reranker: bool = field(default_factory=lambda: _as_bool(os.getenv("USE_RERANKER"), True))
    strict_grounding: bool = field(default_factory=lambda: _as_bool(os.getenv("STRICT_GROUNDING"), True))
    chroma_persist_dir: str = field(
        default_factory=lambda: os.getenv("CHROMA_PERSIST_DIR", str(PROJECT_ROOT / "data/processed/chroma_db"))
    )
    bm25_index_path: str = field(
        default_factory=lambda: os.getenv("BM25_INDEX_PATH", str(PROJECT_ROOT / "data/processed/bm25_index.json"))
    )
    pdf_storage_dir: str = field(
        default_factory=lambda: os.getenv("PDF_STORAGE_DIR", str(PROJECT_ROOT / "data/pdfs"))
    )
    rag_top_k: int = field(default_factory=lambda: _as_int(os.getenv("RAG_TOP_K"), 5))
    rag_chunk_size: int = field(default_factory=lambda: _as_int(os.getenv("RAG_CHUNK_SIZE"), 800))
    rag_chunk_overlap: int = field(default_factory=lambda: _as_int(os.getenv("RAG_CHUNK_OVERLAP"), 150))

    # Server
    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: _as_int(os.getenv("API_PORT"), 8000))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    @property
    def postgres_readonly_dsn(self) -> str:
        return (
            f"postgresql+psycopg://{self.postgres_readonly_user}:{self.postgres_readonly_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


def get_settings() -> Settings:
    return Settings()
