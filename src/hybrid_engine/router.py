"""Hybrid Query Router deciding between SQL, RAG, and HYBRID execution paths."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from src.llm.client import LLMClient

ROUTER_SYSTEM_PROMPT = """
You are the Query Router for VeritasIQ, a Hybrid RAG + Text-to-SQL Intelligence Engine.
Classify the user's question into one of three routes:
- "SQL": Exact calculations, counts, aggregations, filtering, rankings, or joins over the structured Olist relational database (orders, customers, products, categories, payments, sellers, reviews, geolocation).
- "RAG": Narrative interpretation, growth commentary, policies, risk factors, or statistics mentioned inside uploaded PDF reports.
- "HYBRID": Questions that explicitly compare, reconcile, or combine SQL database figures with information from uploaded PDF reports.

Return STRICT JSON:
{
  "route": "SQL" | "RAG" | "HYBRID",
  "reasoning": "<1 concise sentence explaining the choice>",
  "sql_subquery": "<focused question for SQL engine if route is SQL or HYBRID, else empty string>",
  "rag_subquery": "<focused question for RAG engine if route is RAG or HYBRID, else empty string>"
}
""".strip()


@dataclass
class RouteDecision:
    route: str  # "SQL" | "RAG" | "HYBRID"
    reasoning: str
    sql_subquery: str
    rag_subquery: str
    latency_ms: int


class QueryRouter:
    """Classifies user questions into SQL, RAG, or HYBRID routes."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def route(
        self,
        question: str,
        available_tables: list[str],
        active_documents: list[str],
        override: str = "AUTO",
    ) -> RouteDecision:
        t0 = time.perf_counter()
        normalized_override = (override or "AUTO").upper()
        if normalized_override in {"SQL", "RAG", "HYBRID"}:
            return RouteDecision(
                route=normalized_override,
                reasoning=f"User manually forced {normalized_override} route.",
                sql_subquery=question if normalized_override in {"SQL", "HYBRID"} else "",
                rag_subquery=question if normalized_override in {"RAG", "HYBRID"} else "",
                latency_ms=int((time.perf_counter() - t0) * 1000),
            )

        user_prompt = (
            f"AVAILABLE SQL TABLES: {', '.join(available_tables) if available_tables else 'None'}\n"
            f"ACTIVE PDF DOCUMENTS: {', '.join(active_documents) if active_documents else 'None'}\n\n"
            f"USER QUESTION: {question}"
        )
        raw: dict[str, Any] = self.llm.generate_json(ROUTER_SYSTEM_PROMPT, user_prompt, temperature=0.0)
        chosen = str(raw.get("route", "SQL")).upper()
        if chosen not in {"SQL", "RAG", "HYBRID"}:
            chosen = "SQL"

        return RouteDecision(
            route=chosen,
            reasoning=str(raw.get("reasoning", f"Classified as {chosen}.")),
            sql_subquery=str(raw.get("sql_subquery") or (question if chosen in {"SQL", "HYBRID"} else "")),
            rag_subquery=str(raw.get("rag_subquery") or (question if chosen in {"RAG", "HYBRID"} else "")),
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
