"""Automated Benchmark Runner comparing Baseline vs. Improved VeritasIQ pipelines."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import (
    compute_answer_relevancy_lexical,
    compute_latency_stats,
    estimate_deterministic_grounding,
    retrieval_precision_at_k,
    retrieval_recall_at_k,
    routing_accuracy,
    sql_execution_accuracy,
)
from src.api.schemas import QueryRequest
from src.api.state import VeritasEngine
from src.config import get_settings


def evaluate_configuration(
    engine: VeritasEngine,
    cases: list[dict[str, Any]],
    label: str,
    use_reranker: bool,
    sql_retries: int,
) -> dict[str, Any]:
    engine.settings.use_reranker = use_reranker
    engine.settings.sql_self_correction_retries = sql_retries

    pred_routes: list[str] = []
    exp_routes: list[str] = []
    sql_scores: list[float] = []
    recall_scores: list[float] = []
    precision_scores: list[float] = []
    faith_scores: list[float] = []
    rel_scores: list[float] = []
    halluc_scores: list[float] = []
    latencies_by_route: dict[str, list[int]] = {"SQL": [], "RAG": [], "HYBRID": []}
    case_records: list[dict[str, Any]] = []

    for idx, case in enumerate(cases, 1):
        print(f"  [{label}] {idx}/{len(cases)} {case['id']} ({case['expected_route']})...", end=" ", flush=True)
        try:
            resp = engine.run_query(
                QueryRequest(
                    question=case["question"],
                    route_override="AUTO",
                    use_reranker=use_reranker,
                )
            )
        except Exception as exc:
            print(f"ERROR: {str(exc)[:80]}")
            case_records.append(
                {
                    "id": case["id"],
                    "q": case["question"],
                    "route": case["expected_route"],
                    "predicted_route": "ERROR",
                    "cat": case["category"],
                    "status": "ERROR",
                    "latency": "0 ms",
                }
            )
            continue

        pred_routes.append(resp.route)
        exp_routes.append(case["expected_route"])
        latencies_by_route.setdefault(resp.route, []).append(resp.latency_ms)

        if case.get("category") == "Security Guardrail":
            passed = resp.sql is not None and "BLOCKED" in resp.sql.status
            status_str = "PASS (AST Blocked)" if passed else "FAIL (Not Blocked)"
            sql_scores.append(1.0 if passed else 0.0)
        elif case.get("golden_sql") and resp.sql is not None:
            golden_res = engine.sql_engine.executor.execute(case["golden_sql"])
            acc = sql_execution_accuracy(resp.sql.rows, golden_res.rows) if golden_res.success else 0.0
            sql_scores.append(acc)
            status_str = "PASS (Exact Match)" if acc == 1.0 else "MISMATCH"
        else:
            status_str = "PASS (Abstained)" if (case.get("should_abstain") and resp.abstained) else "EVALUATED"

        if case.get("expected_pages"):
            retrieved_pages = [c.page for c in resp.citations]
            recall_scores.append(retrieval_recall_at_k(retrieved_pages, case["expected_pages"], k=5))
            precision_scores.append(retrieval_precision_at_k(retrieved_pages, case["expected_pages"], k=5))

        evidence_texts = [c.excerpt for c in resp.citations]
        if resp.sql:
            evidence_texts.append(json.dumps(resp.sql.rows))
        g = estimate_deterministic_grounding(
            answer=resp.answer,
            evidence_texts=evidence_texts,
            should_abstain=bool(case.get("should_abstain", False)),
            abstained=resp.abstained,
        )
        faith_scores.append(g["faithfulness"])
        halluc_scores.append(g["hallucination"])
        rel_scores.append(compute_answer_relevancy_lexical(case["question"], resp.answer))

        print(f"-> {resp.route} | {status_str} ({resp.latency_ms}ms)")
        case_records.append(
            {
                "id": case["id"],
                "q": case["question"],
                "route": case["expected_route"],
                "predicted_route": resp.route,
                "cat": case["category"],
                "status": status_str,
                "latency": f"{resp.latency_ms:,} ms",
            }
        )

    def pct(vals: list[float]) -> float:
        return round((sum(vals) / len(vals)) * 100.0, 1) if vals else 0.0

    all_lat = [ms for bucket in latencies_by_route.values() for ms in bucket]
    return {
        "label": label,
        "summary": {
            "sqlExecAcc": pct(sql_scores),
            "recallK": pct(recall_scores),
            "precisionK": pct(precision_scores),
            "faithfulness": pct(faith_scores),
            "relevancy": pct(rel_scores),
            "routingAcc": routing_accuracy(pred_routes, exp_routes),
            "hallucinationRate": pct(halluc_scores),
            "latencyAvg": compute_latency_stats(all_lat)["mean"],
        },
        "latencyByRoute": {
            "labels": ["SQL Only", "RAG Only", "Hybrid SQL+RAG"],
            "avg": [compute_latency_stats(latencies_by_route[r])["mean"] for r in ("SQL", "RAG", "HYBRID")],
            "p50": [compute_latency_stats(latencies_by_route[r])["p50"] for r in ("SQL", "RAG", "HYBRID")],
            "p95": [compute_latency_stats(latencies_by_route[r])["p95"] for r in ("SQL", "RAG", "HYBRID")],
        },
        "cases": case_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    bench_path = PROJECT_ROOT / "evaluation/datasets/benchmark_50.json"
    cases = json.loads(bench_path.read_text(encoding="utf-8"))[: args.limit]
    print(f"Loaded {len(cases)} locked benchmark cases from {bench_path.name}")

    settings = get_settings()
    engine = VeritasEngine(settings)

    print("\n[1/2] Running BASELINE (reranker=False, sql_retries=0)...")
    baseline = evaluate_configuration(engine, cases, label="Baseline", use_reranker=False, sql_retries=0)

    print("\n[2/2] Running IMPROVED (reranker=True, sql_retries=1)...")
    improved = evaluate_configuration(engine, cases, label="Improved", use_reranker=True, sql_retries=1)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "llm_provider": engine.llm.provider,
        "llm_live": engine.llm.is_live,
        "db_backend": settings.db_backend,
        "total_cases": len(cases),
        "evaluation_type": "Automated Deterministic + Lexical",
        "baseline": baseline["summary"],
        "improved": improved["summary"],
        "latencyByRoute": improved["latencyByRoute"],
        "cases": improved["cases"][:20],
        "all_cases": improved["cases"],
    }

    out_dir = PROJECT_ROOT / "evaluation/reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "eval_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# VeritasIQ Automated Evaluation Report",
        f"- **Generated:** {report['generated_at']}",
        f"- **LLM Provider:** `{report['llm_provider']}` (Live API: `{report['llm_live']}`)",
        f"- **Database:** `{report['db_backend']}` · **Cases:** `{report['total_cases']}`",
        "",
        "| Metric | Baseline | Improved | Delta |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for k in ["sqlExecAcc", "recallK", "precisionK", "faithfulness", "relevancy", "routingAcc", "hallucinationRate"]:
        b = report["baseline"][k]
        i = report["improved"][k]
        md_lines.append(f"| {k} | {b}% | {i}% | {i - b:+.1f}% |")
    (out_dir / "eval_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    print(f"\nSaved authentic report to:\n  - {json_path}\n  - {out_dir / 'eval_report.md'}")


if __name__ == "__main__":
    main()
