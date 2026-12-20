"""Page-preserving PDF text extractor using PyMuPDF (primary) with pypdf fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExtractedPage:
    page_number: int  # 1-indexed
    text: str


def clean_extracted_text(text: str) -> str:
    """Normalize whitespace and strip null bytes while preserving paragraph boundaries."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_pages(pdf_path: Path) -> list[ExtractedPage]:
    """Extract cleaned text page-by-page with 1-indexed page numbers."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pages: list[ExtractedPage] = []

    # Primary: PyMuPDF (fitz) — fastest and highest layout accuracy
    try:
        import pymupdf  # type: ignore

        with pymupdf.open(pdf_path) as doc:
            for idx, page in enumerate(doc, start=1):
                raw_text = page.get_text("text") or ""
                cleaned = clean_extracted_text(raw_text)
                if cleaned:
                    pages.append(ExtractedPage(page_number=idx, text=cleaned))
        return pages
    except ImportError:
        pass

    # Fallback: pypdf (pure Python)
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = clean_extracted_text(raw_text)
        if cleaned:
            pages.append(ExtractedPage(page_number=idx, text=cleaned))
    return pages
