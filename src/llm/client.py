"""Swappable LLM client supporting Google Gemini (google-genai), OpenAI, and deterministic mock mode."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from src.config import Settings

logger = logging.getLogger("veritasiq.llm")



_LAST_CALL_TS = 0.0

def _paced_call(fn, min_gap_sec: float = 4.5, max_retries: int = 6):
    global _LAST_CALL_TS
    for attempt in range(max_retries):
        wait_gap = min_gap_sec - (time.perf_counter() - _LAST_CALL_TS)
        if wait_gap > 0:
            time.sleep(wait_gap)
        try:
            _LAST_CALL_TS = time.perf_counter()
            return fn()
        except Exception as exc:
            msg = str(exc)
            if any(k in msg for k in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")) and attempt < max_retries - 1:
                sleep_s = 15 * (attempt + 1)
                logger.warning("Rate limit / 503 hit; waiting %ds before retry %d/%d...", sleep_s, attempt + 1, max_retries)
                time.sleep(sleep_s)
                continue
            raise

class LLMClient:
    """Thin provider-agnostic wrapper for text and structured JSON generation."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.provider = settings.llm_provider.lower()
        self._client: Any = None
        self._init_provider()

    def _init_provider(self) -> None:
        if self.provider == "mock":
            logger.info("LLMClient running in deterministic MOCK mode (offline/testing).")
            return

        if self.provider == "gemini":
            if not self.settings.gemini_api_key or self.settings.gemini_api_key == "your_gemini_api_key_here":
                logger.warning("GEMINI_API_KEY not configured; falling back to local mock mode until key is set.")
                self.provider = "mock"
                return
            try:
                from google import genai  # Official google-genai SDK

                self._client = genai.Client(api_key=self.settings.gemini_api_key)
                logger.info("Initialized Google Gemini client (%s).", self.settings.gemini_model)
            except ImportError:
                logger.warning("google-genai package not installed; falling back to mock mode.")
                self.provider = "mock"

        elif self.provider == "openai":
            if not self.settings.openai_api_key:
                logger.warning("OPENAI_API_KEY not configured; falling back to local mock mode.")
                self.provider = "mock"
                return
            try:
                from openai import OpenAI

                self._client = OpenAI(api_key=self.settings.openai_api_key)
                logger.info("Initialized OpenAI client (%s).", self.settings.openai_model)
            except ImportError:
                logger.warning("openai package not installed; falling back to mock mode.")
                self.provider = "mock"
        else:
            logger.warning("Unknown LLM_PROVIDER '%s'; falling back to mock mode.", self.provider)
            self.provider = "mock"

    @property
    def is_live(self) -> bool:
        return self.provider in {"gemini", "openai"} and self._client is not None

    def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        """Generate a plain-text response from the configured LLM."""
        if self.provider == "gemini" and self._client is not None:
            from google.genai import types

            resp = _paced_call(lambda: self._client.models.generate_content(
                model=self.settings.gemini_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                ),
            ))
            return (resp.text or "").strip()

        if self.provider == "openai" and self._client is not None:
            resp = self._client.chat.completions.create(
                model=self.settings.openai_model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            return (resp.choices[0].message.content or "").strip()

        return self._mock_text(system_prompt, user_prompt)

    def generate_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> dict[str, Any]:
        """Generate and parse a JSON object from the configured LLM."""
        if self.provider == "gemini" and self._client is not None:
            from google.genai import types

            resp = _paced_call(lambda: self._client.models.generate_content(
                model=self.settings.gemini_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                    response_mime_type="application/json",
                ),
            ))
            return _extract_json(resp.text or "{}")

        if self.provider == "openai" and self._client is not None:
            resp = self._client.chat.completions.create(
                model=self.settings.openai_model,
                temperature=temperature,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            return _extract_json(resp.choices[0].message.content or "{}")

        return self._mock_json(system_prompt, user_prompt)

    def _mock_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Deterministic offline fallback used by automated tests and local demo without API keys."""
        # Extract strictly the USER QUESTION segment so schema/document lists don't skew mock routing
        q_part = user_prompt.split("USER QUESTION:", 1)[-1].strip() if "USER QUESTION:" in user_prompt else user_prompt
        lower = q_part.lower()
        # Router prompt detection
        if "route" in system_prompt.lower() and "hybrid" in system_prompt.lower():
            asks_sql = any(
                k in lower
                for k in ["revenue", "orders", "customer", "payment", "boleto", "credit", "category", "olist", "sql", "top", "state", "seller"]
            )
            asks_rag = any(
                k in lower
                for k in ["unctad", "report", "pdf", "mercadolibre", "10-k", "document", "policy", "environmental", "carbon", "e-commerce growth"]
            )
            if asks_sql and asks_rag:
                route = "HYBRID"
                reason = "Question requires combining internal SQL metrics with external PDF report evidence."
            elif asks_rag:
                route = "RAG"
                reason = "Question asks about narrative or statistics inside uploaded PDF reports."
            else:
                route = "SQL"
                reason = "Question requires exact relational database calculations."
            return {
                "route": route,
                "reasoning": reason,
                "sql_subquery": q_part if route in {"SQL", "HYBRID"} else "",
                "rag_subquery": q_part if route in {"RAG", "HYBRID"} else "",
            }

        # SQL generator prompt detection
        if "sql" in system_prompt.lower():
            if "drop" in lower or "delete" in lower:
                return {"sql": "DROP TABLE orders;", "explanation": "User requested DROP"}
            if "payment" in lower or "boleto" in lower or "credit" in lower:
                return {
                    "sql": (
                        "SELECT p.payment_type, COUNT(DISTINCT o.order_id) AS delivered_orders, "
                        "ROUND(AVG(p.payment_value), 2) AS avg_payment_brl "
                        "FROM orders o JOIN order_payments p ON o.order_id = p.order_id "
                        "WHERE o.order_status = 'delivered' GROUP BY p.payment_type "
                        "ORDER BY delivered_orders DESC LIMIT 20"
                    ),
                    "explanation": "Aggregates delivered order counts and average payment values by payment type.",
                }
            if "customer" in lower and ("top" in lower or "spending" in lower or "more than" in lower):
                return {
                    "sql": (
                        "SELECT c.customer_unique_id, COUNT(DISTINCT o.order_id) AS order_count, "
                        "ROUND(SUM(oi.price), 2) AS total_spent_brl "
                        "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
                        "JOIN order_items oi ON o.order_id = oi.order_id "
                        "WHERE o.order_status = 'delivered' "
                        "GROUP BY c.customer_unique_id ORDER BY total_spent_brl DESC LIMIT 5"
                    ),
                    "explanation": "Finds top unique customers by delivered spending.",
                }
            if "2025" in lower or "2026" in lower:
                return {
                    "sql": (
                        "SELECT MIN(order_purchase_timestamp) AS earliest_order, "
                        "MAX(order_purchase_timestamp) AS latest_order, COUNT(*) AS matching_orders "
                        "FROM orders WHERE order_purchase_timestamp LIKE '2025%' LIMIT 10"
                    ),
                    "explanation": "Checks whether any orders exist for 2025.",
                }
            return {
                "sql": (
                    "SELECT t.product_category_name_english AS category, "
                    "COUNT(DISTINCT o.order_id) AS delivered_orders, "
                    "ROUND(SUM(oi.price), 2) AS total_revenue_brl "
                    "FROM orders o "
                    "JOIN order_items oi ON o.order_id = oi.order_id "
                    "JOIN products p ON oi.product_id = p.product_id "
                    "JOIN product_category_name_translation t ON p.product_category_name = t.product_category_name "
                    "WHERE o.order_status = 'delivered' "
                    "GROUP BY t.product_category_name_english "
                    "ORDER BY total_revenue_brl DESC LIMIT 5"
                ),
                "explanation": "Calculates delivered merchandise revenue by English product category.",
            }

        return {"result": "mock_ok"}

    def _mock_text(self, system_prompt: str, user_prompt: str) -> str:
        """Deterministic synthesis fallback when no live LLM key is configured."""
        return (
            "[Local Mock Synthesis — configure GEMINI_API_KEY in .env for live LLM answers] "
            "Based strictly on the retrieved evidence provided in context, see the verified SQL rows "
            "and/or PDF page excerpts in the Evidence Inspector."
        )


def _extract_json(raw: str) -> dict[str, Any]:
    """Robustly extract a JSON object even if wrapped in markdown code fences."""
    cleaned = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {"data": parsed}
    except json.JSONDecodeError:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            try:
                return json.loads(brace_match.group(0))
            except json.JSONDecodeError:
                pass
        return {}
