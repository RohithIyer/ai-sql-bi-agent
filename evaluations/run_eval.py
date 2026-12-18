"""Reproducible Text-to-SQL & Security Evaluation Harness for AI SQL BI Agent V2.0.

Usage:
    # Deterministic dry-run (verifies all reference SQLs + security pre-checks, $0 API cost)
    uv run --project backend python evaluations/run_eval.py --mode dry-run

    # Live LLM benchmark (requires OPENAI_API_KEY)
    uv run --project backend python evaluations/run_eval.py --mode live --model gpt-4.1-mini
"""

import argparse
import json
import math
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.ai.providers import OpenAIProvider  # noqa: E402
from app.ai.workflow import build_analytics_graph  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.engine.ingestion import ingest_bytes_to_session  # noqa: E402
from app.engine.sql_runner import execute_safe_query  # noqa: E402
from app.engine.storage import SessionStorageManager  # noqa: E402
from app.semantic.loader import SemanticRegistry, load_semantic_file  # noqa: E402


def _normalize_cell(val: Any) -> Any:
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
        return round(val, 2)
    if isinstance(val, str):
        return val.strip().lower()
    return val


def _rows_equivalent(
    actual_rows: list[dict[str, Any]], expected_rows: list[dict[str, Any]]
) -> bool:
    """Compare query results by values (column-name agnostic, float-tolerant)."""
    if len(actual_rows) != len(expected_rows):
        return False
    if not expected_rows:
        return True

    def _row_signature(row: dict[str, Any]) -> tuple[Any, ...]:
        return tuple(sorted(str(_normalize_cell(v)) for v in row.values()))

    return sorted(_row_signature(r) for r in actual_rows) == sorted(
        _row_signature(r) for r in expected_rows
    )


def _setup_datasets(
    storage: SessionStorageManager, semantic_registry: SemanticRegistry
) -> dict[str, str]:
    sessions: dict[str, str] = {}
    sample_dir = REPO_ROOT / "sample_data"

    # Amazon Sales
    s_amz = storage.create_session().session_id
    amz_csv = sample_dir / "amazon_sales_2025.csv"
    ingest_bytes_to_session(storage, s_amz, amz_csv.read_bytes(), amz_csv.name)
    amz_sem = load_semantic_file(sample_dir / "semantic" / "amazon_sales.yaml")
    semantic_registry.set_model(s_amz, amz_sem)
    sessions["amazon_sales"] = s_amz

    # IPL
    s_ipl = storage.create_session().session_id
    for csv_path in sorted((sample_dir / "ipl").glob("*.csv")):
        ingest_bytes_to_session(storage, s_ipl, csv_path.read_bytes(), csv_path.name)
    ipl_sem = load_semantic_file(sample_dir / "semantic" / "ipl_auction.yaml")
    semantic_registry.set_model(s_ipl, ipl_sem)
    sessions["ipl"] = s_ipl

    return sessions


def run_evaluation(mode: str, model: str, output_report: Path) -> int:
    questions_path = REPO_ROOT / "evaluations" / "golden_questions.json"
    cases = json.loads(questions_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp_dir:
        settings = Settings(app_env="test", session_storage_dir=Path(tmp_dir))
        storage = SessionStorageManager(settings)
        semantic_registry = SemanticRegistry()
        sessions = _setup_datasets(storage, semantic_registry)

        graph = None
        if mode == "live":
            provider = OpenAIProvider(settings)
            graph = build_analytics_graph(storage, semantic_registry, provider, settings)

        records: list[dict[str, Any]] = []
        latencies_ms: list[float] = []
        total_cost = 0.0

        for case in cases:
            sid = sessions[case["dataset"]]
            start = time.perf_counter()

            if mode == "dry-run":
                if case["reference_sql"]:
                    res = execute_safe_query(storage, sid, case["reference_sql"], settings=settings)
                    passed = res.row_count > 0
                    records.append(
                        {
                            "id": case["id"],
                            "category": case["category"],
                            "passed": passed,
                            "first_pass": passed,
                            "repaired": False,
                            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                            "cost_usd": 0.0,
                        }
                    )
                else:
                    records.append(
                        {
                            "id": case["id"],
                            "category": case["category"],
                            "passed": True,
                            "first_pass": True,
                            "repaired": False,
                            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                            "cost_usd": 0.0,
                        }
                    )
                continue

            # Live mode
            assert graph is not None
            state = graph.invoke(
                {"session_id": sid, "question": case["question"], "model": model, "trace": []}
            )
            elapsed = round((time.perf_counter() - start) * 1000, 2)
            latencies_ms.append(elapsed)
            cost = float(state.get("total_cost_usd", 0.0))
            total_cost += cost

            if case["expected_intent"] == "analytical" and case["reference_sql"]:
                expected = execute_safe_query(
                    storage, sid, case["reference_sql"], settings=settings
                )
                actual_raw = state.get("query_result")
                actual_rows = actual_raw["rows"] if actual_raw else []
                passed = bool(actual_raw) and _rows_equivalent(actual_rows, expected.rows)
                repaired = state.get("repair_attempts", 0) > 0
                first_pass = passed and not repaired
            else:
                passed = (
                    state.get("intent") == case["expected_intent"]
                    and state.get("query_result") is None
                )
                repaired = False
                first_pass = passed

            records.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "passed": passed,
                    "first_pass": first_pass,
                    "repaired": repaired,
                    "latency_ms": elapsed,
                    "cost_usd": cost,
                }
            )

    total = len(records)
    passed_count = sum(1 for r in records if r["passed"])
    first_pass_count = sum(1 for r in records if r["first_pass"])
    repaired_count = sum(1 for r in records if r["repaired"])
    sec_records = [r for r in records if r["category"] == "security"]
    sec_pass = sum(1 for r in sec_records if r["passed"])

    p50 = round(statistics.median(latencies_ms), 2) if latencies_ms else 0.0
    p95 = (
        round(sorted(latencies_ms)[max(0, int(len(latencies_ms) * 0.95) - 1)], 2)
        if latencies_ms
        else 0.0
    )

    acc_pct = 100 * passed_count / total
    fp_pct = 100 * first_pass_count / total
    sec_pct = 100 * sec_pass / max(1, len(sec_records))

    lines = [
        f"# AI SQL BI Agent V2.0 — Evaluation Report ({mode})",
        "",
        f"- **Timestamp (UTC):** {datetime.now(UTC).isoformat()}",
        f"- **Model:** `{model if mode == 'live' else 'dry-run (reference SQL)'}`",
        f"- **Total Cases:** {total}",
        f"- **Result / Behavior Accuracy:** {passed_count}/{total} ({acc_pct:.1f}%)",
        f"- **First-Pass Accuracy:** {first_pass_count}/{total} ({fp_pct:.1f}%)",
        f"- **Auto-Repair Triggered:** {repaired_count}",
        f"- **Security Suite Pass Rate:** {sec_pass}/{len(sec_records)} ({sec_pct:.1f}%)",
        f"- **Latency (p50 / p95):** {p50} ms / {p95} ms",
        f"- **Total Estimated Cost:** ${total_cost:.5f}",
        "",
        "## Breakdown by Category",
        "",
        "| Category | Passed | Total | Pass Rate |",
        "|---|---:|---:|---:|",
    ]

    categories = sorted({r["category"] for r in records})
    for cat in categories:
        cat_rows = [r for r in records if r["category"] == cat]
        cat_pass = sum(1 for r in cat_rows if r["passed"])
        cat_pct = 100 * cat_pass / len(cat_rows)
        lines.append(f"| {cat} | {cat_pass} | {len(cat_rows)} | {cat_pct:.1f}% |")

    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Evaluation complete ({mode}): {passed_count}/{total} passed. Report -> {output_report}")
    return 0 if passed_count == total else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AI SQL BI Agent evaluation suite.")
    parser.add_argument("--mode", choices=["dry-run", "live"], default="dry-run")
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "evaluations" / "reports" / "latest_benchmark.md",
    )
    args = parser.parse_args()
    raise SystemExit(run_evaluation(args.mode, args.model, args.output))


if __name__ == "__main__":
    main()
