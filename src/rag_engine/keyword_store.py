"""BM25 lexical keyword index with persistence and pure-Python BM25Okapi fallback."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.config import Settings
from src.rag_engine.chunker import DocumentChunk


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25KeywordStore:
    """Persisted BM25 keyword search index over document chunks."""

    def __init__(self, settings: Settings):
        self.index_path = Path(settings.bm25_index_path)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self.index_path.exists():
            try:
                self.records = json.loads(self.index_path.read_text(encoding="utf-8"))
            except Exception:
                self.records = []

    def _save(self) -> None:
        self.index_path.write_text(json.dumps(self.records), encoding="utf-8")

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0
        incoming_ids = {c.chunk_id for c in chunks}
        self.records = [r for r in self.records if r["chunk_id"] not in incoming_ids]
        for c in chunks:
            self.records.append(c.to_dict())
        self._save()
        return len(chunks)

    def delete_document(self, doc_id: str) -> None:
        self.records = [r for r in self.records if r.get("doc_id") != doc_id]
        self._save()

    def clear(self) -> None:
        self.records = []
        self._save()

    def search(self, query: str, top_k: int = 10, active_doc_ids: set[str] | None = None) -> list[dict[str, Any]]:
        candidates = [
            r for r in self.records if (active_doc_ids is None or r.get("doc_id") in active_doc_ids)
        ]
        if not candidates:
            return []

        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        corpus_tokens = [_tokenize(r["text"]) for r in candidates]

        # Prefer rank_bm25 if installed; otherwise exact BM25Okapi formula
        try:
            from rank_bm25 import BM25Okapi  # type: ignore

            bm25 = BM25Okapi(corpus_tokens)
            scores = bm25.get_scores(q_tokens)
        except ImportError:
            scores = _pure_python_bm25(corpus_tokens, q_tokens)

        ranked = []
        for rec, score in zip(candidates, scores):
            if float(score) > 0:
                item = dict(rec)
                item["bm25_score"] = round(float(score), 4)
                ranked.append(item)

        ranked.sort(key=lambda x: x["bm25_score"], reverse=True)
        return ranked[:top_k]


def _pure_python_bm25(corpus: list[list[str]], query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    n_docs = len(corpus)
    avgdl = sum(len(doc) for doc in corpus) / max(1, n_docs)
    df: Counter[str] = Counter()
    for doc in corpus:
        for tok in set(doc):
            df[tok] += 1

    scores: list[float] = []
    for doc in corpus:
        tf = Counter(doc)
        dl = len(doc)
        score = 0.0
        for tok in query_tokens:
            if tok not in tf:
                continue
            idf = math.log((n_docs - df[tok] + 0.5) / (df[tok] + 0.5) + 1.0)
            freq = tf[tok]
            score += idf * ((freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * (dl / max(1e-9, avgdl)))))
        scores.append(score)
    return scores
