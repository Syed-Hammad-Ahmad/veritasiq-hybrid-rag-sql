"""Read-only SQL AST validator with SQLGlot primary engine and defense-in-depth fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass

FORBIDDEN_KEYWORDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "TRUNCATE",
    "CREATE",
    "REPLACE",
    "GRANT",
    "REVOKE",
    "COMMIT",
    "ROLLBACK",
    "EXEC",
    "EXECUTE",
    "CALL",
    "COPY",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "VACUUM",
    "MERGE",
    "UPSERT",
    "LOCK",
    "SET",
}

FORBIDDEN_FUNCTIONS = {
    "pg_sleep",
    "pg_read_file",
    "pg_ls_dir",
    "pg_terminate_backend",
    "lo_import",
    "lo_export",
    "dblink",
    "dblink_exec",
    "load_extension",
}


class SQLValidationError(ValueError):
    """Raised when generated or user SQL violates read-only security guardrails."""

    def __init__(self, message: str, suggested_fix: str = ""):
        super().__init__(message)
        self.message = message
        self.suggested_fix = (
            suggested_fix
            or "Rephrase your request as a read-only analytical SELECT question (no writes, drops, or stacked statements)."
        )


@dataclass
class ValidatedSQL:
    sql: str
    was_limit_injected: bool
    engine: str  # "sqlglot" | "fallback_parser"


def _strip_sql_comments(sql: str) -> str:
    # Remove /* ... */ block comments and -- line comments
    no_block = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", " ", no_block)
    return no_line.strip()


def _check_forbidden_tokens(cleaned: str) -> None:
    lower = cleaned.lower()
    for fn in FORBIDDEN_FUNCTIONS:
        if re.search(rf"\b{re.escape(fn)}\s*\(", lower):
            raise SQLValidationError(
                f"Blocked potentially unsafe SQL function: {fn}().",
                "Remove system or sleep functions and ask a standard data aggregation question.",
            )

    # Remove single-quoted string literals before keyword scanning so e.g. 'delete' in text doesn't false-positive
    no_strings = re.sub(r"'(?:''|[^'])*'", "''", cleaned)
    tokens = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", no_strings)
    for tok in tokens:
        if tok.upper() in FORBIDDEN_KEYWORDS:
            raise SQLValidationError(
                f"Blocked non-read-only SQL keyword: {tok.upper()}.",
                "VeritasIQ runs strictly in read-only SELECT mode. Remove write/DDL operations and ask an analytical question.",
            )

    # Disallow SELECT ... INTO
    if re.search(r"\bSELECT\b.*\bINTO\b", no_strings, flags=re.IGNORECASE | re.DOTALL):
        raise SQLValidationError(
            "Blocked SELECT INTO statement (table creation is forbidden).",
            "Use a plain SELECT query without INTO.",
        )


def validate_and_sanitize_sql(
    raw_sql: str,
    max_rows: int = 100,
    dialect: str = "postgres",
    allowed_tables: set[str] | None = None,
) -> ValidatedSQL:
    """Strictly validate that SQL is a single read-only SELECT statement and enforce LIMIT."""
    if not raw_sql or not raw_sql.strip():
        raise SQLValidationError("Generated SQL query is empty.", "Try rephrasing your question with clearer metrics.")

    # Strip markdown fences if an LLM accidentally included them
    sql = raw_sql.strip()
    fence = re.search(r"```(?:sql)?\s*(.*?)```", sql, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        sql = fence.group(1).strip()

    cleaned = _strip_sql_comments(sql)
    # Remove single trailing semicolon
    cleaned = re.sub(r";\s*$", "", cleaned).strip()

    # Block stacked queries (any remaining semicolon outside string literals)
    no_strings = re.sub(r"'(?:''|[^'])*'", "''", cleaned)
    if ";" in no_strings:
        raise SQLValidationError(
            "Blocked stacked multi-statement SQL query (semicolon detected).",
            "Only one read-only SELECT statement is allowed per request.",
        )

    _check_forbidden_tokens(cleaned)

    # Primary AST Validation via SQLGlot (when installed)
    try:
        import sqlglot
        from sqlglot import exp

        target_dialect = "sqlite" if dialect == "sqlite" else "postgres"
        try:
            statements = sqlglot.parse(cleaned, read=target_dialect)
        except Exception as exc:
            raise SQLValidationError(
                f"SQL syntax parse error: {exc}",
                "Rephrase the question slightly so the LLM produces valid SQL syntax.",
            ) from exc
        if len(statements) != 1 or statements[0] is None:
            raise SQLValidationError("Expected exactly one SQL statement.")

        tree = statements[0]
        # Top-level must be SELECT or UNION/INTERSECT/EXCEPT of SELECTs
        if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
            raise SQLValidationError(
                f"Only SELECT queries are permitted (received {type(tree).__name__})."
            )

        # Verify no write/DDL nodes exist anywhere in the AST
        forbidden_nodes = (
            exp.Insert,
            exp.Update,
            exp.Delete,
            exp.Drop,
            exp.Alter,
            exp.Create,
            exp.Command,
            exp.Transaction,
            exp.Commit,
            exp.Rollback,
        )
        for node in tree.walk():
            if isinstance(node, forbidden_nodes):
                raise SQLValidationError(f"Blocked disallowed AST node: {type(node).__name__}.")

        # Optional table allow-list validation
        if allowed_tables:
            cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE) if cte.alias_or_name}
            for tbl in tree.find_all(exp.Table):
                tname = (tbl.name or "").lower()
                if tname and tname not in cte_names and tname not in allowed_tables:
                    raise SQLValidationError(
                        f"Referenced table '{tname}' does not exist in the allowed schema.",
                        f"Use one of the available tables: {', '.join(sorted(allowed_tables))}.",
                    )

        # Enforce row limit
        was_limit_injected = False
        existing_limit = tree.args.get("limit")
        if existing_limit is None:
            tree = tree.limit(max_rows)
            was_limit_injected = True
        else:
            try:
                lim_val = int(existing_limit.expression.name)
                if lim_val > max_rows:
                    tree = tree.limit(max_rows)
                    was_limit_injected = True
            except Exception:
                pass

        return ValidatedSQL(sql=tree.sql(dialect=target_dialect), was_limit_injected=was_limit_injected, engine="sqlglot")

    except ImportError:
        # Defense-in-depth pure-Python fallback validator (when sqlglot isn't installed in lightweight env)
        if not re.match(r"^(SELECT|WITH)\b", cleaned, flags=re.IGNORECASE):
            raise SQLValidationError(
                "Only SELECT (or WITH ... SELECT) queries are permitted."
            )

        was_limit_injected = False
        limit_match = re.search(r"\bLIMIT\s+(\d+)\s*$", cleaned, flags=re.IGNORECASE)
        if not limit_match:
            cleaned = f"{cleaned}\nLIMIT {max_rows}"
            was_limit_injected = True
        else:
            if int(limit_match.group(1)) > max_rows:
                cleaned = re.sub(r"\bLIMIT\s+\d+\s*$", f"LIMIT {max_rows}", cleaned, flags=re.IGNORECASE)
                was_limit_injected = True

        return ValidatedSQL(sql=cleaned, was_limit_injected=was_limit_injected, engine="fallback_parser")
