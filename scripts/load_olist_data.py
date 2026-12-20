"""Load authentic Olist Brazilian E-Commerce CSVs into PostgreSQL or SQLite.

Dataset URL: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
License: CC BY-NC-SA 4.0

Usage:
    python scripts/load_olist_data.py --csv-dir data/raw/olist --backend sqlite
    python scripts/load_olist_data.py --csv-dir data/raw/olist --backend postgresql
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings

CSV_TABLE_MAP = [
    ("product_category_name_translation.csv", "product_category_name_translation"),
    ("olist_customers_dataset.csv", "customers"),
    ("olist_sellers_dataset.csv", "sellers"),
    ("olist_products_dataset.csv", "products"),
    ("olist_orders_dataset.csv", "orders"),
    ("olist_order_items_dataset.csv", "order_items"),
    ("olist_order_payments_dataset.csv", "order_payments"),
    ("olist_order_reviews_dataset.csv", "order_reviews"),
    ("olist_geolocation_dataset.csv", "geolocation"),
]

# Fix raw Olist CSV column typos cleanly during ingestion
COLUMN_RENAMES = {
    "product_name_lenght": "product_name_length",
    "product_description_lenght": "product_description_length",
}


def clean_dataframe(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    df = df.rename(columns=COLUMN_RENAMES)
    if table_name == "order_reviews":
        df = df.drop_duplicates(subset=["review_id", "order_id"])
    return df


def load_into_sqlite(csv_dir: Path, db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        for csv_file, table_name in CSV_TABLE_MAP:
            path = csv_dir / csv_file
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing {path}. Download the Olist dataset from "
                    "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce "
                    "and unzip all 9 CSV files into data/raw/olist/."
                )
            df = clean_dataframe(pd.read_csv(path), table_name)
            df.to_sql(table_name, conn, if_exists="replace", index=False)
            print(f"[SQLite] Loaded {len(df):>10,} rows -> {table_name}")

        # Add key indexes for fast queries
        index_sql = [
            "CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(order_status);",
            "CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id);",
            "CREATE INDEX IF NOT EXISTS idx_items_order ON order_items(order_id);",
            "CREATE INDEX IF NOT EXISTS idx_items_product ON order_items(product_id);",
            "CREATE INDEX IF NOT EXISTS idx_payments_order ON order_payments(order_id);",
            "CREATE INDEX IF NOT EXISTS idx_customers_unique ON customers(customer_unique_id);",
        ]
        for stmt in index_sql:
            conn.execute(stmt)
        conn.commit()
        print(f"\nSQLite database ready at: {db_path}")
    finally:
        conn.close()


def load_into_postgresql(csv_dir: Path) -> None:
    from sqlalchemy import create_engine, text

    settings = get_settings()
    admin_user = os.getenv("POSTGRES_ADMIN_USER", "postgres")
    admin_pass = os.getenv("POSTGRES_ADMIN_PASSWORD", "")
    dsn = (
        f"postgresql+psycopg://{admin_user}:{admin_pass}"
        f"@{settings.postgres_host}:{settings.postgres_port}/{settings.postgres_db}"
    )
    engine = create_engine(dsn)

    with engine.begin() as conn:
        for csv_file, table_name in CSV_TABLE_MAP:
            path = csv_dir / csv_file
            if not path.exists():
                raise FileNotFoundError(f"Missing {path}. Unzip all 9 Olist CSVs into {csv_dir}.")
            df = clean_dataframe(pd.read_csv(path), table_name)
            df.to_sql(table_name, conn, if_exists="append", index=False, method="multi", chunksize=2000)
            count = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}")).scalar()
            print(f"[PostgreSQL] Verified {count:>10,} rows -> {table_name}")

    print("\nPostgreSQL Olist ingestion complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Load Olist CSVs into SQLite or PostgreSQL.")
    parser.add_argument("--csv-dir", type=Path, default=PROJECT_ROOT / "data/raw/olist")
    parser.add_argument("--backend", choices=["sqlite", "postgresql"], default=None)
    args = parser.parse_args()

    settings = get_settings()
    backend = args.backend or settings.db_backend
    if backend == "sqlite":
        load_into_sqlite(args.csv_dir, Path(settings.sqlite_db_path))
    else:
        load_into_postgresql(args.csv_dir)


if __name__ == "__main__":
    main()
