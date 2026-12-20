"""Automated evaluation metrics for VeritasIQ (SQL, Retrieval, Routing, Latency, Faithfulness & Hallucination)."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np


def normalize_sql_result(rows: list[list[Any]]) -> set[tuple[str, ...]]:
    """Normalize SQL result rows for order-independent exact-set comparison."""
    normalized: set[tuple[str, ...]] = set()
    for row in rows:
        norm_row = []
        for cell in row:
            if cell is None:
                norm_row.append("NULL")
            elif isinstance(cell, float):
                norm_row.append(f"{cell:.2f}")
            else:
                norm_row.append(str(cell).strip().lower())
        normalized.add(tuple(norm_row))
    return normalized


def sql_execution_accuracy(predicted_rows: list[list[Any]], expected_rows: list[list[Any]]) -> float:
    """Return 1.0 if predicted SQL result set matches golden SQL result set, else 0.0."""
    if not expected_rows and not predicted_rows:
        return 1.0
    return 1.0 if normalize_sql_result(predicted_rows) == normalize_sql_result(expected_rows) else 0.0


def retrieval_recall_at_k(retrieved_pages: list[int], expected_pages: list[int], k: int = 5) -> float:
    """Fraction of expected relevant pages present in the top-K retrieved chunks."""
    if not expected_pages:
        return 1.0
    top_k_pages = set(retrieved_pages[:k])
    expected_set = set(expected_pages)
    return len(top_k_pages & expected_set) / len(expected_set)


def retrieval_precision_at_k(retrieved_pages: list[int], expected_pages: list[int], k: int = 5) -> float:
    """Fraction of top-K retrieved chunks that come from expected relevant pages."""
    top_k = retrieved_pages[:k]
    if not top_k:
        return 0.0 if expected_pages else 1.0
    expected_set = set(expected_pages)
    relevant_hits = sum(1 for p in top_k if p in expected_set)
    return relevant_hits / len(top_k)


def routing_accuracy(predicted_routes: list[str], expected_routes: list[str]) -> float:
    if not expected_routes:
        return 0.0
    correct = sum(1 for p, e in zip(predicted_routes, expected_routes) if p.upper() == e.upper())
    return round((correct / len(expected_routes)) * 100.0, 2)


def compute_latency_stats(latencies_ms: list[int | float]) -> dict[str, float]:
    """Compute mean, p50 (median), and p95 latency in milliseconds."""
    if not latencies_ms:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    arr = np.array(latencies_ms, dtype=float)
    return {
        "mean": round(float(np.mean(arr)), 1),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
    }


def estimate_deterministic_grounding(answer: str, evidence_texts: list[str], should_abstain: bool, abstained: bool) -> dict[str, float]:
    """Reproducible claim-level grounding & hallucination check (separate from Ragas LLM-as-a-judge).

    Methodology:
    - If `should_abstain` is True (hallucination trap / missing info), failing to abstain counts as a hallucination (1.0).
    - Otherwise, extract numerical tokens (>= 2 digits) from the answer and verify whether they appear
      in the concatenated SQL/PDF evidence strings. Unsupported numeric claims contribute to hallucination_rate.
    """
    if should_abstain:
        hallucinated = 0.0 if abstained else 1.0
        faithfulness = 1.0 if abstained else 0.0
        return {"faithfulness": faithfulness, "hallucination": hallucinated}

    if not answer.strip():
        return {"faithfulness": 0.0, "hallucination": 0.0}

    evidence_blob = " ".join(evidence_texts).lower().replace(",", "")
    nums = re.findall(r"\b\d+(?:\.\d+)?\b", answer.replace(",", ""))
    significant_nums = [n for n in nums if len(n) >= 2]
    if not significant_nums:
        # Check citation presence when no numbers are claimed
        has_cite = bool(re.search(r"\[SQL\]|\[.+?,\s*p\.\s*\d+\]", answer))
        return {"faithfulness": 1.0 if has_cite else 0.75, "hallucination": 0.0 if has_cite else 0.25}

    supported = sum(1 for n in significant_nums if n in evidence_blob)
    faith = supported / len(significant_nums)
    return {"faithfulness": round(faith, 4), "hallucination": round(1.0 - faith, 4)}


def compute_answer_relevancy_lexical(question: str, answer: str) -> float:
    """Lightweight lexical overlap proxy for answer relevancy when Ragas LLM-judge is offline."""
    stop = {"the", "a", "an", "in", "of", "to", "for", "and", "or", "is", "are", "was", "were", "what", "which", "how", "our"}
    q_toks = {t for t in re.findall(r"[a-z0-9]+", question.lower()) if t not in stop and len(t) > 2}
    a_toks = set(re.findall(r"[a-z0-9]+", answer.lower()))
    if not q_toks:
        return 1.0
    overlap = len(q_toks & a_toks) / len(q_toks)
    return round(min(1.0, math.sqrt(overlap)), 4)
