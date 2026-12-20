"""Batch-ingest all PDF reports in data/pdfs/ into ChromaDB and BM25.

Usage:
    python scripts/ingest_pdfs.py --pdf-dir data/pdfs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.api.state import VeritasEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-ingest PDFs into VeritasIQ Hybrid RAG index.")
    parser.add_argument("--pdf-dir", type=Path, default=PROJECT_ROOT / "data/pdfs")
    args = parser.parse_args()

    engine = VeritasEngine()
    pdfs = sorted(args.pdf_dir.glob("*.pdf"))
    if not pdfs:
        print(f"No PDF files found in {args.pdf_dir}. Drop your UNCTAD or 10-K PDFs there and re-run.")
        return

    for pdf_path in pdfs:
        rec = engine.ingest_pdf(pdf_path=pdf_path, display_name=pdf_path.name, category="Indexed Report")
        print(f"[OK] {rec.name} -> {rec.pages} pages, {rec.chunks} chunks (id={rec.id})")


if __name__ == "__main__":
    main()
