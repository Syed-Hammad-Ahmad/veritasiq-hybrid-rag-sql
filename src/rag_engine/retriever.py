"""Hybrid Retriever combining ChromaDB semantic search + BM25 via RRF + optional Cross-Encoder reranking."""

from __future__ import annotations

import logging
import time
from typing import Any

from src.config import Settings
from src.rag_engine.keyword_store import BM25KeywordStore
from src.rag_engine.vector_store import VectorStore

logger = logging.getLogger("veritasiq.retriever")


class HybridRetriever:
    """Combines dense semantic retrieval and BM25 lexical retrieval using Reciprocal Rank Fusion."""

    def __init__(self, settings: Settings, vector_store: VectorStore, keyword_store: BM25KeywordStore):
        self.settings = settings
        self.vector_store = vector_store
        self.keyword_store = keyword_store
        self._reranker: Any = None
        self._reranker_loaded = False

    def _get_reranker(self) -> Any:
        if self._reranker_loaded:
            return self._reranker
        self._reranker_loaded = True
        try:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(self.settings.reranker_model)
            logger.info("Loaded Cross-Encoder reranker: %s", self.settings.reranker_model)
        except Exception as exc:
            logger.warning("Cross-Encoder reranker unavailable (%s); continuing with RRF scores.", exc)
            self._reranker = None
        return self._reranker

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        active_doc_ids: set[str] | None = None,
        use_reranker: bool | None = None,
        mode: str = "hybrid",  # "hybrid" | "dense" | "bm25" (used in evaluation ablation!)
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return (top_chunks, trace_steps)."""
        k = top_k or self.settings.rag_top_k
        rerank_flag = self.settings.use_reranker if use_reranker is None else use_reranker
        candidate_k = max(k * 3, 15)
        trace: list[dict[str, Any]] = []

        t0 = time.perf_counter()
        dense_hits = (
            self.vector_store.search(query, top_k=candidate_k, active_doc_ids=active_doc_ids)
            if mode in {"hybrid", "dense"}
            else []
        )
        bm25_hits = (
            self.keyword_store.search(query, top_k=candidate_k, active_doc_ids=active_doc_ids)
            if mode in {"hybrid", "bm25"}
            else []
        )
        fused = reciprocal_rank_fusion(dense_hits, bm25_hits, k_rrf=60)
        ret_ms = int((time.perf_counter() - t0) * 1000)
        trace.append(
            {
                "step": f"Hybrid Retrieval ({mode.upper()})",
                "detail": f"Dense ({len(dense_hits)} hits) + BM25 ({len(bm25_hits)} hits) -> {len(fused)} RRF candidates",
                "ms": ret_ms,
            }
        )

        if not fused:
            return [], trace

        # Optional Cross-Encoder Reranking
        if rerank_flag:
            t1 = time.perf_counter()
            reranker = self._get_reranker()
            if reranker is not None:
                pairs = [(query, c["text"]) for c in fused[:candidate_k]]
                ce_scores = reranker.predict(pairs)
                for c, s in zip(fused[:candidate_k], ce_scores):
                    c["final_score"] = round(float(s), 4)
                    c["score_label"] = f"{float(s):.2f} (Reranked)"
                fused = sorted(fused[:candidate_k], key=lambda x: x["final_score"], reverse=True)
                trace.append(
                    {
                        "step": "Cross-Encoder Reranker",
                        "detail": f"Reranked top-{min(len(fused), candidate_k)} -> top-{k}",
                        "ms": int((time.perf_counter() - t1) * 1000),
                    }
                )
            else:
                for c in fused:
                    c["final_score"] = c["rrf_score"]
                    c["score_label"] = f"{c['rrf_score']:.3f} (RRF)"
                trace.append(
                    {
                        "step": "Reranker",
                        "detail": "Cross-Encoder model not installed locally; kept RRF ordering",
                        "ms": int((time.perf_counter() - t1) * 1000),
                    }
                )
        else:
            for c in fused:
                c["final_score"] = c["rrf_score"]
                c["score_label"] = f"{c['rrf_score']:.3f} (RRF)"

        return fused[:k], trace


def reciprocal_rank_fusion(
    dense_hits: list[dict[str, Any]],
    bm25_hits: list[dict[str, Any]],
    k_rrf: int = 60,
) -> list[dict[str, Any]]:
    """Fuse dense and lexical rankings using Reciprocal Rank Fusion (RRF)."""
    merged: dict[str, dict[str, Any]] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        cid = hit["chunk_id"]
        entry = merged.setdefault(cid, dict(hit))
        entry["rrf_score"] = entry.get("rrf_score", 0.0) + (1.0 / (k_rrf + rank))

    for rank, hit in enumerate(bm25_hits, start=1):
        cid = hit["chunk_id"]
        entry = merged.setdefault(cid, dict(hit))
        entry["rrf_score"] = entry.get("rrf_score", 0.0) + (1.0 / (k_rrf + rank))

    results = list(merged.values())
    for r in results:
        r["rrf_score"] = round(float(r.get("rrf_score", 0.0)), 5)
    results.sort(key=lambda x: x["rrf_score"], reverse=True)
    return results
