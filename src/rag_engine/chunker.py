"""Overlapping document chunker preserving immutable source and page metadata."""

from __future__ import annotations

from dataclasses import dataclass

from src.rag_engine.pdf_parser import ExtractedPage


@dataclass
class DocumentChunk:
    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int
    category: str
    text: str

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "doc_name": self.doc_name,
            "page_number": self.page_number,
            "category": self.category,
            "text": self.text,
        }


def chunk_pages(
    pages: list[ExtractedPage],
    doc_id: str,
    doc_name: str,
    category: str = "Document",
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Split each page into overlapping chunks while never mixing pages inside a single chunk."""
    if chunk_overlap >= chunk_size:
        raise ValueError(f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size}).")

    chunks: list[DocumentChunk] = []
    step = chunk_size - chunk_overlap

    for page in pages:
        text = page.text.strip()
        if not text:
            continue

        if len(text) <= chunk_size:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}_p{page.page_number}_c01",
                    doc_id=doc_id,
                    doc_name=doc_name,
                    page_number=page.page_number,
                    category=category,
                    text=text,
                )
            )
            continue

        c_idx = 1
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            # Snap cleanly to sentence or word boundary near end
            if end < len(text):
                boundary = max(text.rfind(". ", start + int(chunk_size * 0.6), end), text.rfind(" ", start + int(chunk_size * 0.7), end))
                if boundary > start:
                    end = boundary + 1

            segment = text[start:end].strip()
            if segment:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc_id}_p{page.page_number}_c{c_idx:02d}",
                        doc_id=doc_id,
                        doc_name=doc_name,
                        page_number=page.page_number,
                        category=category,
                        text=segment,
                    )
                )
                c_idx += 1

            if end >= len(text):
                break
            start = max(start + step, end - chunk_overlap)

    return chunks
