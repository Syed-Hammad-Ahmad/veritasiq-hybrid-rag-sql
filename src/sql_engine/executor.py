"""Read-only SQL executor supporting PostgreSQL (SQLAlchemy + readonly_user) and SQLite (mode=ro)."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import Settings


@dataclass
class SQLExecutionResult:
    success: bool
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    execution_ms: int
    status_text: str
    error: str | None = None


class SQLExecutor:
    """Executes validated read-only SELECT queries with strict timeout and row capping."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def execute(self, validated_sql: str) -> SQLExecutionResult:
        start = time.perf_counter()
        if self.settings.db_backend == "postgresql":
            return self._execute_postgresql(validated_sql, start)
        return self._execute_sqlite(validated_sql, start)

    def _execute_sqlite(self, sql: str, start: float) -> SQLExecutionResult:
        db_path = Path(self.settings.sqlite_db_path)
        if not db_path.exists():
            return SQLExecutionResult(
                success=False,
                columns=[],
                rows=[],
                row_count=0,
                execution_ms=0,
                status_text="ERROR",
                error=f"SQLite database not found at {db_path}. Run scripts/load_olist_data.py first.",
            )

        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=self.settings.sql_timeout_seconds)
        # Enforce query timeout via SQLite progress handler
        deadline = time.perf_counter() + self.settings.sql_timeout_seconds

        def _timeout_guard() -> int:
            return 1 if time.perf_counter() > deadline else 0

        conn.set_progress_handler(_timeout_guard, 10000)
        try:
            cur = conn.cursor()
            cur.execute(sql)
            columns = [desc[0] for desc in (cur.description or [])]
            fetched = cur.fetchmany(self.settings.sql_max_rows)
            rows = [[_serialize_cell(v) for v in row] for row in fetched]
            elapsed = int((time.perf_counter() - start) * 1000)
            return SQLExecutionResult(
                success=True,
                columns=columns,
                rows=rows,
                row_count=len(rows),
                execution_ms=elapsed,
                status_text=f"EXECUTED ({len(rows)} rows in {elapsed} ms)",
            )
        except sqlite3.OperationalError as exc:
            elapsed = int((time.perf_counter() - start) * 1000)
            return SQLExecutionResult(
                success=False,
                columns=[],
                rows=[],
                row_count=0,
                execution_ms=elapsed,
                status_text="EXECUTION ERROR",
                error=str(exc),
            )
        finally:
            conn.close()

    def _execute_postgresql(self, sql: str, start: float) -> SQLExecutionResult:
        from sqlalchemy import create_engine, text

        timeout_ms = int(self.settings.sql_timeout_seconds * 1000)
        engine = create_engine(
            self.settings.postgres_readonly_dsn,
            connect_args={"options": f"-c statement_timeout={timeout_ms} -c default_transaction_read_only=on"},
            pool_pre_ping=True,
        )
        try:
            with engine.connect() as conn:
                result = conn.execute(text(sql))
                columns = list(result.keys())
                fetched = result.fetchmany(self.settings.sql_max_rows)
                rows = [[_serialize_cell(v) for v in row] for row in fetched]
                elapsed = int((time.perf_counter() - start) * 1000)
                return SQLExecutionResult(
                    success=True,
                    columns=columns,
                    rows=rows,
                    row_count=len(rows),
                    execution_ms=elapsed,
                    status_text=f"EXECUTED ({len(rows)} rows in {elapsed} ms)",
                )
        except Exception as exc:
            elapsed = int((time.perf_counter() - start) * 1000)
            return SQLExecutionResult(
                success=False,
                columns=[],
                rows=[],
                row_count=0,
                execution_ms=elapsed,
                status_text="EXECUTION ERROR",
                error=str(exc),
            )
        finally:
            engine.dispose()


def _serialize_cell(val: Any) -> Any:
    if val is None or isinstance(val, (str, int, float, bool)):
        return val
    return str(val)
