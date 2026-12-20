"""Dense vector store backed by ChromaDB + SentenceTransformers (with persisted NumPy fallback)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np

from src.config import Settings
from src.rag_engine.chunker import DocumentChunk

logger = logging.getLogger("veritasiq.vector_store")


class VectorStore:
    """Stores and searches dense chunk embeddings with document/page metadata filtering."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.persist_dir = Path(settings.chroma_persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._backend = "numpy_fallback"
        self._chroma_collection: Any = None
        self._embedder: Any = None
        self._fallback_file = self.persist_dir / "fallback_vectors.json"
        self._fallback_records: list[dict[str, Any]] = []
        self._init_backend()

    def _init_backend(self) -> None:
        try:
            import chromadb
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.settings.embedding_model)
            client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._chroma_collection = client.get_or_create_collection(
                name="veritasiq_docs",
                metadata={"hnsw:space": "cosine"},
            )
            self._backend = "chromadb"
            logger.info("VectorStore initialized with ChromaDB + %s", self.settings.embedding_model)
        except Exception as exc:
            logger.warning("ChromaDB/SentenceTransformers unavailable (%s); using persisted NumPy cosine store.", exc)
            self._backend = "numpy_fallback"
            self._load_fallback()

    @property
    def backend_name(self) -> str:
        return self._backend

    def _embed_fallback(self, text: str, dim: int = 384) -> list[float]:
        """Deterministic hashed bag-of-ngrams L2-normalized vector for offline/unit-test environments."""
        vec = np.zeros(dim, dtype=np.float32)
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % dim] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def _load_fallback(self) -> None:
        if self._fallback_file.exists():
            try:
                self._fallback_records = json.loads(self._fallback_file.read_text(encoding="utf-8"))
            except Exception:
                self._fallback_records = []

    def _save_fallback(self) -> None:
        self._fallback_file.write_text(json.dumps(self._fallback_records), encoding="utf-8")

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0

        if self._backend == "chromadb" and self._chroma_collection is not None:
            texts = [c.text for c in chunks]
            embeddings = self._embedder.encode(texts, normalize_embeddings=True).tolist()
            self._chroma_collection.upsert(
                ids=[c.chunk_id for c in chunks],
                documents=texts,
                embeddings=embeddings,
                metadatas=[
                    {
                        "doc_id": c.doc_id,
                        "doc_name": c.doc_name,
                        "page_number": c.page_number,
                        "category": c.category,
                    }
                    for c in chunks
                ],
            )
            return len(chunks)

        # Fallback store
        existing_ids = {r["chunk_id"] for r in self._fallback_records}
        for c in chunks:
            if c.chunk_id in existing_ids:
                self._fallback_records = [r for r in self._fallback_records if r["chunk_id"] != c.chunk_id]
            rec = c.to_dict()
            rec["vector"] = self._embed_fallback(c.text)
            self._fallback_records.append(rec)
        self._save_fallback()
        return len(chunks)

    def delete_document(self, doc_id: str) -> None:
        if self._backend == "chromadb" and self._chroma_collection is not None:
            self._chroma_collection.delete(where={"doc_id": doc_id})
            return
        self._fallback_records = [r for r in self._fallback_records if r.get("doc_id") != doc_id]
        self._save_fallback()

    def clear(self) -> None:
        if self._backend == "chromadb" and self._chroma_collection is not None:
            all_ids = self._chroma_collection.get().get("ids", [])
            if all_ids:
                self._chroma_collection.delete(ids=all_ids)
            return
        self._fallback_records = []
        self._save_fallback()

    def search(self, query: str, top_k: int = 10, active_doc_ids: set[str] | None = None) -> list[dict[str, Any]]:
        if self._backend == "chromadb" and self._chroma_collection is not None:
            q_emb = self._embedder.encode([query], normalize_embeddings=True).tolist()
            where_filter = {"doc_id": {"$in": list(active_doc_ids)}} if active_doc_ids else None
            try:
                res = self._chroma_collection.query(
                    query_embeddings=q_emb,
                    n_results=top_k,
                    where=where_filter,
                )
            except Exception:
                return []
            ids = (res.get("ids") or [[]])[0]
            docs = (res.get("documents") or [[]])[0]
            metas = (res.get("metadatas") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]
            hits = []
            for cid, text, meta, dist in zip(ids, docs, metas, dists):
                hits.append(
                    {
                        "chunk_id": cid,
                        "doc_id": meta.get("doc_id", ""),
                        "doc_name": meta.get("doc_name", ""),
                        "page_number": int(meta.get("page_number", 1)),
                        "category": meta.get("category", "Document"),
                        "text": text,
                        "dense_score": round(max(0.0, 1.0 - float(dist)), 4),
                    }
                )
            return hits

        # Fallback NumPy cosine search
        candidates = [
            r for r in self._fallback_records if (active_doc_ids is None or r.get("doc_id") in active_doc_ids)
        ]
        if not candidates:
            return []
        q_vec = np.array(self._embed_fallback(query), dtype=np.float32)
        scored = []
        for rec in candidates:
            v = np.array(rec["vector"], dtype=np.float32)
            sim = float(np.dot(q_vec, v))
            scored.append(
                {
                    "chunk_id": rec["chunk_id"],
                    "doc_id": rec["doc_id"],
                    "doc_name": rec["doc_name"],
                    "page_number": int(rec["page_number"]),
                    "category": rec.get("category", "Document"),
                    "text": rec["text"],
                    "dense_score": round(max(0.0, sim), 4),
                }
            )
        scored.sort(key=lambda x: x["dense_score"], reverse=True)
        return scored[:top_k]
