"""Evidence-grounded answer synthesizer separating [SQL] and [PDF, p.X] claims."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from src.llm.client import LLMClient
from src.sql_engine.generator import TextToSQLOutput

SYNTHESIZER_SYSTEM_PROMPT = """
You are VeritasIQ's Evidence-Grounded Intelligence Synthesizer.
Answer the user's question using ONLY the verified SQL query results and/or retrieved PDF passages provided below.

STRICT GROUNDING RULES:
1. NEVER invent numbers, dates, citations, or page numbers not explicitly present in the provided evidence.
2. For claims derived from the SQL database, append `[SQL]`.
3. For claims derived from PDF passages, append `[<exact_doc_name>, p. <exact_page_number>]`.
4. For HYBRID answers, clearly separate **Internal Database Findings [SQL]** from **Document Findings [PDF]**, and explicitly note if timeframes or organizations differ (e.g., Olist 2016-2018 internal orders vs. external 2024-2025 industry reports).
5. If the retrieved evidence does not contain enough information to answer the question, explicitly state what is missing and refuse to guess.
6. Keep prose clear, concise, and executive-ready.
""".strip()


@dataclass
class SynthesisOutput:
    answer: str
    abstained: bool
    latency_ms: int


class AnswerSynthesizer:
    """Synthesizes final natural-language responses strictly grounded in SQL + RAG evidence."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def synthesize(
        self,
        question: str,
        route: str,
        sql_output: TextToSQLOutput | None,
        rag_chunks: list[dict[str, Any]],
        strict_grounding: bool = True,
    ) -> SynthesisOutput:
        t0 = time.perf_counter()

        has_sql_rows = bool(sql_output and sql_output.row_count > 0 and not sql_output.error)
        has_rag_chunks = len(rag_chunks) > 0

        # Deterministic abstention gate when strict grounding is on and zero evidence exists
        if strict_grounding and not has_sql_rows and not has_rag_chunks:
            reason = (
                "I cannot answer this reliably because neither the SQL database nor the indexed PDF documents "
                "returned supporting evidence for your question."
            )
            if sql_output and sql_output.error:
                reason += f" (SQL details: {sql_output.error})"
            return SynthesisOutput(
                answer=reason,
                abstained=True,
                latency_ms=int((time.perf_counter() - t0) * 1000),
            )

        # Build structured evidence payload
        evidence_blocks: list[str] = []
        if sql_output is not None:
            preview_rows = sql_output.rows[:25]
            evidence_blocks.append(
                "=== SQL EVIDENCE ===\n"
                f"Status: {sql_output.status}\n"
                f"Query:\n{sql_output.sql}\n"
                f"Columns: {sql_output.columns}\n"
                f"Rows (showing up to 25 of {sql_output.row_count}):\n"
                f"{json.dumps(preview_rows, indent=2)}"
            )

        if rag_chunks:
            chunk_lines = []
            for c in rag_chunks:
                chunk_lines.append(
                    f"[{c['doc_name']}, p. {c['page_number']} | chunk={c['chunk_id']}]\n{c['text']}"
                )
            evidence_blocks.append("=== PDF DOCUMENT EVIDENCE ===\n" + "\n\n".join(chunk_lines))

        user_prompt = f"ROUTE: {route}\nQUESTION: {question}\n\n" + "\n\n".join(evidence_blocks)

        if self.llm.is_live:
            answer = self.llm.generate_text(SYNTHESIZER_SYSTEM_PROMPT, user_prompt, temperature=0.1)
        else:
            # Rich deterministic summary when running in local mock/offline test mode
            parts: list[str] = []
            if has_sql_rows and sql_output is not None:
                top_row = dict(zip(sql_output.columns, sql_output.rows[0]))
                parts.append(
                    f"**Database Findings [SQL]:** Executed read-only query returning **{sql_output.row_count} row(s)**. "
                    f"Top result: `{json.dumps(top_row)}`."
                )
            elif sql_output is not None:
                parts.append("**Database Findings [SQL]:** Query executed but returned 0 matching rows.")

            if has_rag_chunks:
                top_c = rag_chunks[0]
                snippet = top_c["text"][:260].strip().replace("\n", " ")
                parts.append(
                    f"**Document Evidence [{top_c['doc_name']}, p. {top_c['page_number']}]:** "
                    f"\"{snippet}...\""
                )

            answer = "\n\n".join(parts)

        abstained = any(
            phrase in answer.lower()
            for phrase in ["cannot answer", "do not contain", "does not contain", "insufficient information", "0 matching rows"]
        )
        return SynthesisOutput(
            answer=answer,
            abstained=abstained,
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
