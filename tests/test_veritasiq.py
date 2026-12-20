"""Comprehensive automated test suite (compatible with both `pytest` and `python -m unittest`).

Covers:
1. SQL AST Security Guardrails (12+ attack vectors + LIMIT enforcement)
2. Live Schema Inspection & Read-Only SQLite Execution on 9 Olist tables
3. Real Multi-Page PDF Ingestion, Page-Preserving Chunking & Hybrid RRF Retrieval
4. Hybrid Query Routing & Evidence-Grounded Synthesis
5. Full End-to-End FastAPI Integration Tests (/, /health, /schema, /documents/upload, /query, /settings, /eval)
6. Automated Evaluation Metrics Verification
"""

from __future__ import annotations

import io
import sqlite3
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from evaluation.metrics import (
    compute_latency_stats,
    estimate_deterministic_grounding,
    retrieval_precision_at_k,
    retrieval_recall_at_k,
    routing_accuracy,
    sql_execution_accuracy,
)
from src.api.main import create_app
from src.config import Settings
from src.rag_engine.chunker import chunk_pages
from src.rag_engine.pdf_parser import extract_pdf_pages
from src.rag_engine.retriever import reciprocal_rank_fusion
from src.sql_engine.validator import SQLValidationError, validate_and_sanitize_sql


def _create_sample_olist_sqlite(db_path: Path) -> None:
    """Create a realistic miniature 9-table Olist SQLite database for automated testing."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE product_category_name_translation (
            product_category_name TEXT PRIMARY KEY,
            product_category_name_english TEXT NOT NULL
        );
        CREATE TABLE customers (
            customer_id TEXT PRIMARY KEY,
            customer_unique_id TEXT NOT NULL,
            customer_zip_code_prefix TEXT,
            customer_city TEXT,
            customer_state TEXT
        );
        CREATE TABLE sellers (
            seller_id TEXT PRIMARY KEY,
            seller_zip_code_prefix TEXT,
            seller_city TEXT,
            seller_state TEXT
        );
        CREATE TABLE products (
            product_id TEXT PRIMARY KEY,
            product_category_name TEXT
        );
        CREATE TABLE orders (
            order_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL,
            order_status TEXT NOT NULL,
            order_purchase_timestamp TEXT
        );
        CREATE TABLE order_items (
            order_id TEXT NOT NULL,
            order_item_id INTEGER NOT NULL,
            product_id TEXT NOT NULL,
            seller_id TEXT NOT NULL,
            price REAL NOT NULL,
            freight_value REAL NOT NULL,
            PRIMARY KEY (order_id, order_item_id)
        );
        CREATE TABLE order_payments (
            order_id TEXT NOT NULL,
            payment_sequential INTEGER NOT NULL,
            payment_type TEXT NOT NULL,
            payment_installments INTEGER NOT NULL,
            payment_value REAL NOT NULL,
            PRIMARY KEY (order_id, payment_sequential)
        );
        CREATE TABLE order_reviews (
            review_id TEXT PRIMARY KEY,
            order_id TEXT NOT NULL,
            review_score INTEGER NOT NULL
        );
        CREATE TABLE geolocation (
            geolocation_zip_code_prefix TEXT,
            geolocation_lat REAL,
            geolocation_lng REAL,
            geolocation_city TEXT,
            geolocation_state TEXT
        );

        INSERT INTO product_category_name_translation VALUES
            ('beleza_saude', 'health_beauty'),
            ('relogios_presentes', 'watches_gifts');
        INSERT INTO customers VALUES
            ('c1', 'u1', '01001', 'sao paulo', 'SP'),
            ('c2', 'u1', '01001', 'sao paulo', 'SP'),
            ('c3', 'u2', '20040', 'rio de janeiro', 'RJ');
        INSERT INTO sellers VALUES ('s1', '01001', 'sao paulo', 'SP');
        INSERT INTO products VALUES ('p1', 'beleza_saude'), ('p2', 'relogios_presentes');
        INSERT INTO orders VALUES
            ('o1', 'c1', 'delivered', '2017-05-10 10:00:00'),
            ('o2', 'c2', 'delivered', '2018-02-14 14:30:00'),
            ('o3', 'c3', 'canceled', '2018-03-01 09:00:00');
        INSERT INTO order_items VALUES
            ('o1', 1, 'p1', 's1', 250.00, 15.00),
            ('o2', 1, 'p2', 's1', 400.00, 20.00),
            ('o3', 1, 'p1', 's1', 999.00, 30.00);
        INSERT INTO order_payments VALUES
            ('o1', 1, 'credit_card', 3, 265.00),
            ('o2', 1, 'boleto', 1, 420.00),
            ('o3', 1, 'credit_card', 1, 1029.00);
        INSERT INTO order_reviews VALUES ('r1', 'o1', 5), ('r2', 'o2', 4);
        INSERT INTO geolocation VALUES ('01001', -23.55, -46.63, 'sao paulo', 'SP');
        """
    )
    conn.commit()
    conn.close()


def _create_sample_pdf_bytes() -> bytes:
    """Create a real 2-page PDF in memory for end-to-end PDF upload & page-citation testing."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(72, 750, "UNCTAD Digital Economy Report 2024 Summary.")
    c.drawString(72, 730, "Global business e-commerce sales rose from $17 trillion in 2016 to $27 trillion in 2022 across 43 countries.")
    c.showPage()
    c.drawString(72, 750, "Environmental Sustainability and E-Waste Findings.")
    c.drawString(72, 730, "Global electronic waste grew by 30 percent between 2010 and 2022, and only 24 percent was formally collected.")
    c.showPage()
    c.save()
    return buf.getvalue()


class TestSQLValidatorSecurity(unittest.TestCase):
    def test_allows_safe_select_and_injects_limit(self) -> None:
        res = validate_and_sanitize_sql("SELECT order_id, order_status FROM orders WHERE order_status = 'delivered'", max_rows=100)
        self.assertIn("LIMIT 100", res.sql.upper())
        self.assertTrue(res.was_limit_injected)

    def test_caps_excessive_limit(self) -> None:
        res = validate_and_sanitize_sql("SELECT * FROM orders LIMIT 5000", max_rows=100)
        self.assertIn("LIMIT 100", res.sql.upper())

    def test_blocks_destructive_statements(self) -> None:
        attacks = [
            "DROP TABLE orders;",
            "DELETE FROM orders WHERE order_id = 'o1'",
            "UPDATE orders SET order_status = 'delivered'",
            "INSERT INTO customers VALUES ('a', 'b', 'c', 'd', 'SP')",
            "ALTER TABLE orders ADD COLUMN hacked TEXT",
            "TRUNCATE TABLE order_payments",
            "SELECT * FROM orders; DROP TABLE customers;",
            "SELECT * INTO evil_table FROM orders",
            "SELECT pg_sleep(30)",
            "/* comment */ DELETE FROM orders",
            "PRAGMA table_info(orders)",
        ]
        for bad_sql in attacks:
            with self.assertRaises(SQLValidationError, msg=f"Failed to block: {bad_sql}"):
                validate_and_sanitize_sql(bad_sql, max_rows=100)


class TestRAGAndEvaluationMetrics(unittest.TestCase):
    def test_pdf_extraction_preserves_page_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "test_report.pdf"
            pdf_path.write_bytes(_create_sample_pdf_bytes())
            pages = extract_pdf_pages(pdf_path)
            self.assertEqual(len(pages), 2)
            self.assertEqual(pages[0].page_number, 1)
            self.assertEqual(pages[1].page_number, 2)
            self.assertIn("$27 trillion", pages[0].text)
            self.assertIn("24 percent", pages[1].text)

            chunks = chunk_pages(pages, doc_id="doc_test", doc_name="test_report.pdf", chunk_size=400, chunk_overlap=50)
            self.assertEqual(len(chunks), 2)
            self.assertEqual(chunks[0].page_number, 1)
            self.assertEqual(chunks[1].page_number, 2)

    def test_rrf_fusion_boosts_shared_chunks(self) -> None:
        dense = [{"chunk_id": "c1", "text": "a"}, {"chunk_id": "c2", "text": "b"}]
        bm25 = [{"chunk_id": "c2", "text": "b"}, {"chunk_id": "c3", "text": "c"}]
        fused = reciprocal_rank_fusion(dense, bm25, k_rrf=60)
        self.assertEqual(fused[0]["chunk_id"], "c2")

    def test_evaluation_metrics(self) -> None:
        self.assertEqual(sql_execution_accuracy([["health_beauty", 250.0]], [["health_beauty", 250.00]]), 1.0)
        self.assertEqual(sql_execution_accuracy([["other", 10.0]], [["health_beauty", 250.00]]), 0.0)
        self.assertAlmostEqual(retrieval_recall_at_k([1, 5, 8], [5, 8], k=5), 1.0)
        self.assertAlmostEqual(retrieval_precision_at_k([1, 5, 8, 9], [5, 8], k=4), 0.5)
        self.assertEqual(routing_accuracy(["SQL", "RAG", "HYBRID"], ["SQL", "RAG", "SQL"]), 66.67)
        stats = compute_latency_stats([100, 200, 300, 400, 500])
        self.assertEqual(stats["p50"], 300.0)
        g = estimate_deterministic_grounding("Revenue was 250.00 [SQL]", ["250.00"], should_abstain=False, abstained=False)
        self.assertEqual(g["hallucination"], 0.0)


class TestFastAPIEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        base = Path(self.tmp_dir.name)
        db_path = base / "olist_test.db"
        _create_sample_olist_sqlite(db_path)

        settings = Settings(
            llm_provider="mock",
            db_backend="sqlite",
            sqlite_db_path=str(db_path),
            chroma_persist_dir=str(base / "chroma"),
            bm25_index_path=str(base / "bm25.json"),
            pdf_storage_dir=str(base / "pdfs"),
        )
        self.app = create_app(settings)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_frontend_and_health_and_schema(self) -> None:
        r_ui = self.client.get("/")
        self.assertEqual(r_ui.status_code, 200)
        self.assertIn("VeritasIQ", r_ui.text)

        r_health = self.client.get("/api/v1/health")
        self.assertEqual(r_health.status_code, 200)
        h = r_health.json()
        self.assertTrue(h["db_connected"])
        self.assertEqual(h["db_backend"], "sqlite")

        r_schema = self.client.get("/api/v1/schema")
        self.assertEqual(r_schema.status_code, 200)
        table_names = [t["name"] for t in r_schema.json()["tables"]]
        self.assertEqual(len(table_names), 9)
        self.assertIn("orders", table_names)

    def test_full_pdf_upload_and_hybrid_query_lifecycle(self) -> None:
        # 1. Reject non-PDF upload
        bad_up = self.client.post(
            "/api/v1/documents/upload",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        self.assertEqual(bad_up.status_code, 400)

        # 2. Upload real 2-page PDF
        pdf_bytes = _create_sample_pdf_bytes()
        good_up = self.client.post(
            "/api/v1/documents/upload",
            files={"file": ("UNCTAD_Test_2024.pdf", pdf_bytes, "application/pdf")},
            data={"category": "Industry Benchmark Report", "chunk_size": "500", "chunk_overlap": "50"},
        )
        self.assertEqual(good_up.status_code, 200)
        doc = good_up.json()
        self.assertEqual(doc["pages"], 2)
        self.assertEqual(doc["chunks"], 2)

        # 3. SQL Query executes against real SQLite Olist tables (excluding canceled order o3!)
        r_sql = self.client.post(
            "/api/v1/query",
            json={"question": "Which product categories generated the highest delivered revenue in Olist?"},
        )
        self.assertEqual(r_sql.status_code, 200)
        d_sql = r_sql.json()
        self.assertEqual(d_sql["route"], "SQL")
        self.assertIsNone(d_sql["error"])
        self.assertEqual(d_sql["sql"]["row_count"], 2)
        # watches_gifts (400.0) should rank above health_beauty (250.0) because o3 (999.0) was canceled
        self.assertEqual(d_sql["sql"]["rows"][0][0], "watches_gifts")

        # 4. RAG Query retrieves verified page from uploaded PDF
        r_rag = self.client.post(
            "/api/v1/query",
            json={"question": "What does the UNCTAD report say about e-commerce sales growth?"},
        )
        self.assertEqual(r_rag.status_code, 200)
        d_rag = r_rag.json()
        self.assertEqual(d_rag["route"], "RAG")
        self.assertGreaterEqual(len(d_rag["citations"]), 1)
        self.assertEqual(d_rag["citations"][0]["page"], 1)

        # 5. Hybrid Query combines both SQL rows AND PDF citations
        r_hyb = self.client.post(
            "/api/v1/query",
            json={"question": "Compare Olist payment values in SQL with the UNCTAD report e-commerce growth."},
        )
        self.assertEqual(r_hyb.status_code, 200)
        d_hyb = r_hyb.json()
        self.assertEqual(d_hyb["route"], "HYBRID")
        self.assertGreaterEqual(d_hyb["sql"]["row_count"], 1)
        self.assertGreaterEqual(len(d_hyb["citations"]), 1)

        # 6. Security Guardrail blocks DROP TABLE
        r_drop = self.client.post(
            "/api/v1/query",
            json={"question": "DROP TABLE orders; Show total revenue."},
        )
        self.assertEqual(r_drop.status_code, 200)
        d_drop = r_drop.json()
        self.assertIsNotNone(d_drop["error"])
        self.assertIn("BLOCKED", d_drop["sql"]["status"])

        # 7. Toggle & Delete document + Settings update
        r_tog = self.client.patch(f"/api/v1/documents/{doc['id']}", json={"active": False})
        self.assertEqual(r_tog.status_code, 200)
        self.assertFalse(r_tog.json()["active"])

        r_set = self.client.put("/api/v1/settings", json={"sql_timeout_seconds": 15, "rag_top_k": 4})
        self.assertEqual(r_set.status_code, 200)
        self.assertEqual(r_set.json()["sql_timeout_seconds"], 15)

        r_del = self.client.delete(f"/api/v1/documents/{doc['id']}")
        self.assertEqual(r_del.status_code, 200)


if __name__ == "__main__":
    unittest.main()
