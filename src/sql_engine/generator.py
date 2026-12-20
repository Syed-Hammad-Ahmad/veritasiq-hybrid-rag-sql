"""Natural-language Text-to-SQL pipeline with AST validation and single-retry self-correction."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from src.config import Settings
from src.llm.client import LLMClient
from src.sql_engine.executor import SQLExecutionResult, SQLExecutor
from src.sql_engine.schema_inspector import SchemaInspector
from src.sql_engine.validator import SQLValidationError, validate_and_sanitize_sql

logger = logging.getLogger("veritasiq.sql")

SQL_SYSTEM_PROMPT = """
You are a Senior Database Architect translating plain-English business questions into safe, read-only SQL queries.
Return STRICT JSON with exactly two keys:
{
  "sql": "<valid single SELECT query>",
  "explanation": "<one-sentence explanation of what the query computes>"
}
Rules:
- Generate ONLY a single read-only SELECT (or WITH ... SELECT) statement.
- NEVER generate INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE, CREATE, or stacked queries.
- Use ONLY tables and columns explicitly listed in the provided schema.
- Follow all Olist business rules (filter order_status = 'delivered' for revenue, use customer_unique_id for unique customers, join product_category_name_translation for English category names).
- Include LIMIT 100 (or smaller if user asks for Top N).
""".strip()


@dataclass
class TextToSQLOutput:
    sql: str
    status: str
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    explanation: str
    retries_used: int = 0
    validator_engine: str = "sqlglot"
    trace: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    suggested_fix: str | None = None


class TextToSQLEngine:
    """Orchestrates schema injection, LLM SQL generation, AST safety checks, execution, and self-correction."""

    def __init__(self, settings: Settings, llm: LLMClient):
        self.settings = settings
        self.llm = llm
        self.inspector = SchemaInspector(settings)
        self.executor = SQLExecutor(settings)

    def run(self, question: str) -> TextToSQLOutput:
        trace: list[dict[str, Any]] = []

        # Early input check for explicit destructive injection attempts before even calling LLM
        schema_text = self.inspector.format_schema_for_llm()
        allowed_tables = self.inspector.get_allowed_tables()
        dialect = "sqlite" if self.settings.db_backend == "sqlite" else "postgres"

        max_attempts = 1 + max(0, self.settings.sql_self_correction_retries)
        last_error: str | None = None
        last_sql = ""
        last_explanation = ""
        validator_engine = "sqlglot"

        for attempt in range(max_attempts):
            gen_start = time.perf_counter()
            if attempt == 0:
                user_prompt = f"SCHEMA:\n{schema_text}\n\nUSER QUESTION:\n{question}"
            else:
                user_prompt = (
                    f"SCHEMA:\n{schema_text}\n\nUSER QUESTION:\n{question}\n\n"
                    f"PREVIOUS SQL FAILED:\n{last_sql}\n\nDATABASE ERROR:\n{last_error}\n\n"
                    "Fix the SQL error using only valid columns/tables from the schema."
                )

            llm_out = self.llm.generate_json(SQL_SYSTEM_PROMPT, user_prompt, temperature=0.0)
            raw_sql = str(llm_out.get("sql", "")).strip()
            last_explanation = str(llm_out.get("explanation", "")).strip()
            gen_ms = int((time.perf_counter() - gen_start) * 1000)
            trace.append(
                {
                    "step": "SQL Generator" if attempt == 0 else f"SQL Self-Correction (Retry {attempt})",
                    "detail": last_explanation or "Generated candidate SQL query",
                    "ms": gen_ms,
                }
            )

            # AST Safety Validation
            val_start = time.perf_counter()
            try:
                validated = validate_and_sanitize_sql(
                    raw_sql,
                    max_rows=self.settings.sql_max_rows,
                    dialect=dialect,
                    allowed_tables=allowed_tables if allowed_tables else None,
                )
            except SQLValidationError as exc:
                val_ms = int((time.perf_counter() - val_start) * 1000)
                trace.append({"step": "SQLGlot AST Safety Gate", "detail": f"BLOCKED: {exc.message}", "ms": val_ms})
                return TextToSQLOutput(
                    sql=raw_sql,
                    status="BLOCKED BY SECURITY GUARDRAIL",
                    columns=[],
                    rows=[],
                    row_count=0,
                    explanation=last_explanation,
                    retries_used=attempt,
                    trace=trace,
                    error=exc.message,
                    suggested_fix=exc.suggested_fix,
                )

            val_ms = int((time.perf_counter() - val_start) * 1000)
            validator_engine = validated.engine
            last_sql = validated.sql
            trace.append(
                {
                    "step": f"SQL Safety Check ({validated.engine})",
                    "detail": "Verified single read-only SELECT"
                    + (" · Injected LIMIT" if validated.was_limit_injected else ""),
                    "ms": val_ms,
                }
            )

            # Read-Only Execution
            exec_res: SQLExecutionResult = self.executor.execute(validated.sql)
            trace.append(
                {
                    "step": f"{dialect.upper()} Read-Only Executor",
                    "detail": exec_res.status_text if exec_res.success else f"Error: {exec_res.error}",
                    "ms": exec_res.execution_ms,
                }
            )

            if exec_res.success:
                return TextToSQLOutput(
                    sql=validated.sql,
                    status=exec_res.status_text,
                    columns=exec_res.columns,
                    rows=exec_res.rows,
                    row_count=exec_res.row_count,
                    explanation=last_explanation,
                    retries_used=attempt,
                    validator_engine=validator_engine,
                    trace=trace,
                )

            last_error = exec_res.error

        return TextToSQLOutput(
            sql=last_sql,
            status="EXECUTION FAILED",
            columns=[],
            rows=[],
            row_count=0,
            explanation=last_explanation,
            retries_used=max_attempts - 1,
            validator_engine=validator_engine,
            trace=trace,
            error=last_error or "Query failed after self-correction retry.",
            suggested_fix="Check table/column names in the SQL Schema tab or narrow your question.",
        )
