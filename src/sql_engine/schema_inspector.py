"""Live database schema inspector for PostgreSQL and SQLite."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from src.config import Settings

OLIST_BUSINESS_RULES = """
IMPORTANT OLIST SCHEMA & BUSINESS RULES:
1. Revenue calculations MUST filter on `orders.order_status = 'delivered'` unless the user explicitly asks about canceled or all orders.
2. Item revenue is `SUM(order_items.price)` (merchandise) or `SUM(order_items.price + order_items.freight_value)` (GMV including shipping). State clearly which you used.
3. Repeat/unique customer counts MUST use `customers.customer_unique_id` (NOT `customer_id`, because Olist assigns a new `customer_id` per order).
4. Product category names in `products.product_category_name` are in Portuguese; ALWAYS JOIN `product_category_name_translation` to return `product_category_name_english`.
5. Dataset timeframe is strictly 2016-09 to 2018-10 and currency is Brazilian Real (BRL / R$). Do not fabricate data for years outside this range.
""".strip()


class SchemaInspector:
    """Reads live table, column, key, and row-count metadata from SQLite or PostgreSQL."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def get_schema_metadata(self) -> dict[str, Any]:
        if self.settings.db_backend == "postgresql":
            return self._inspect_postgresql()
        return self._inspect_sqlite()

    def get_allowed_tables(self) -> set[str]:
        meta = self.get_schema_metadata()
        return {t["name"].lower() for t in meta.get("tables", [])}

    def format_schema_for_llm(self) -> str:
        meta = self.get_schema_metadata()
        lines = [f"Database Dialect: {meta['dialect'].upper()}", f"Database: {meta['database']}", "", "TABLES:"]
        for tbl in meta.get("tables", []):
            col_parts = []
            for c in tbl["columns"]:
                badge = f" [{c['key']}]" if c.get("key") else ""
                col_parts.append(f"{c['name']} ({c['type']}{badge})")
            lines.append(f"- {tbl['name']} ({tbl['row_count']:,} rows): " + ", ".join(col_parts))
        lines.append("")
        lines.append(OLIST_BUSINESS_RULES)
        return "\n".join(lines)

    def _inspect_sqlite(self) -> dict[str, Any]:
        db_path = Path(self.settings.sqlite_db_path)
        if not db_path.exists():
            return {
                "connected": False,
                "dialect": "sqlite",
                "database": str(db_path.name),
                "role": "read-only URI (mode=ro)",
                "tables": [],
                "error": f"SQLite database not found at {db_path}. Run scripts/load_olist_data.py first.",
            }

        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            table_rows = cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            tables: list[dict[str, Any]] = []
            for (tname,) in table_rows:
                cols_raw = cur.execute(f'PRAGMA table_info("{tname}")').fetchall()
                fks_raw = cur.execute(f'PRAGMA foreign_key_list("{tname}")').fetchall()
                fk_map = {row[3]: f"FK -> {row[2]}" for row in fks_raw}
                row_count = cur.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchone()[0]

                columns = []
                for col in cols_raw:
                    cname, ctype, is_pk = col[1], col[2] or "TEXT", col[5]
                    key_parts = []
                    if is_pk:
                        key_parts.append("PK")
                    if cname in fk_map:
                        key_parts.append(fk_map[cname])
                    columns.append(
                        {
                            "name": cname,
                            "type": ctype,
                            "key": " / ".join(key_parts),
                            "note": "",
                        }
                    )
                tables.append({"name": tname, "row_count": row_count, "columns": columns})

            return {
                "connected": True,
                "dialect": "sqlite",
                "database": db_path.name,
                "role": "read-only URI (mode=ro)",
                "tables": tables,
            }
        finally:
            conn.close()

    def _inspect_postgresql(self) -> dict[str, Any]:
        from sqlalchemy import create_engine, inspect, text

        engine = create_engine(self.settings.postgres_readonly_dsn, pool_pre_ping=True)
        try:
            insp = inspect(engine)
            table_names = sorted(insp.get_table_names(schema="public"))
            tables: list[dict[str, Any]] = []
            with engine.connect() as conn:
                for tname in table_names:
                    pk_cols = set(insp.get_pk_constraint(tname, schema="public").get("constrained_columns", []))
                    fk_map = {}
                    for fk in insp.get_foreign_keys(tname, schema="public"):
                        for col_name in fk.get("constrained_columns", []):
                            fk_map[col_name] = f"FK -> {fk.get('referred_table')}"
                    row_count = conn.execute(text(f'SELECT COUNT(*) FROM "{tname}"')).scalar() or 0
                    columns = []
                    for col in insp.get_columns(tname, schema="public"):
                        cname = col["name"]
                        key_parts = []
                        if cname in pk_cols:
                            key_parts.append("PK")
                        if cname in fk_map:
                            key_parts.append(fk_map[cname])
                        columns.append(
                            {
                                "name": cname,
                                "type": str(col["type"]),
                                "key": " / ".join(key_parts),
                                "note": "",
                            }
                        )
                    tables.append({"name": tname, "row_count": int(row_count), "columns": columns})

            return {
                "connected": True,
                "dialect": "postgresql",
                "database": self.settings.postgres_db,
                "role": f"{self.settings.postgres_readonly_user} (SELECT only)",
                "tables": tables,
            }
        except Exception as exc:
            return {
                "connected": False,
                "dialect": "postgresql",
                "database": self.settings.postgres_db,
                "role": self.settings.postgres_readonly_user,
                "tables": [],
                "error": str(exc),
            }
        finally:
            engine.dispose()
