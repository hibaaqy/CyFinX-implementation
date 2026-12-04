"""Sequential comparison of the three CyFinX model candidates.

Only one FAA candidate is loaded at a time; the dedicated retrieval model is
reused on GPU 1. The optional evaluation key is read only
after inference has completed and is never passed to the investigation model.
"""

import argparse
import csv
import gc
import json
from pathlib import Path
from datetime import datetime

from scripts.benchmark_qwen_framework import run_benchmark


MANDATORY_ALERTS = {
    "ALT0000002", "ALT0000003", "ALT0000007"
}
CANDIDATES = (
    "qwen3-14b-awq",
    "phi-4",
    "qwen3.5-4b",
)


def load_candidate(candidate):
    if candidate == "qwen3-14b-awq":
        from app.llm.qwen3_vllm_client import Qwen3VLLMClient
        return Qwen3VLLMClient.load()
    if candidate == "phi-4":
        from app.llm.transformers_text_client import TransformersTextClient
        return TransformersTextClient.load("microsoft/phi-4")
    if candidate == "qwen3.5-4b":
        from app.llm.qwen_client import QwenClient
        return QwenClient.load("Qwen/Qwen3.5-4B")
    raise ValueError(f"Unknown candidate: {candidate}")


def _result_row(candidate, result):
    metrics = result.get("performance_metrics", {}) or {}
    decision_obj = result.get("detective_decision") or {}
    reports = result.get("reports") or {}
    quality = metrics.get("quality_counters") or {}
    report_notes = reports.get("report_validation_notes") or []
    return {
        "candidate": candidate,
        "alert_id": result.get("alert_id"),
        "status": result.get("status"),
        "detective_decision": (
            decision_obj.get("decision", "")
            if isinstance(decision_obj, dict) else ""
        ),
        "needs_human_review": (
            decision_obj.get("needs_human_review", "")
            if isinstance(decision_obj, dict) else ""
        ),
        "model_calls": metrics.get("model_call_count", 0),
        "input_tokens": metrics.get("total_input_tokens", 0),
        "output_tokens": metrics.get("total_output_tokens", 0),
        "wall_seconds": metrics.get("framework_wall_time_seconds", 0),
        "minimum_gpu_free_after_call_gib": metrics.get(
            "minimum_gpu_free_after_call_gib"
        ),
        "gpu_total_gib": metrics.get("gpu_total_gib"),
        "retrieval_repairs": metrics.get("retrieval_request_retry_count", 0),
        "retrieval_failures": metrics.get("retrieval_failed_steps", 0),
        "duplicate_queries_removed": quality.get(
            "duplicate_retrieval_operations_removed", 0
        ),
        "no_progress_stops": sum(
            bool(step.get("no_progress_guard", {}).get("triggered"))
            for step in result.get("steps", [])
        ),
        "unsupported_report_claim_flags": len(report_notes),
        "investigation_steps": len(result.get("steps", [])),
        "model_id": result.get("model_id"),
        "model_backend": result.get("model_backend"),
        "code_model_id": result.get("code_model_id"),
        "retrieval_model_calls": metrics.get("retrieval_model_call_count", 0),
        "schema_relationship_repairs": quality.get("schema_relationship_repairs", 0),
        "error": result.get("error", ""),
    }


def run_candidate_benchmark(
    alert_ids,
    *,
    candidates=CANDIDATES,
    output_dir=None,
    max_steps=12,
    faa_only=True,
    evaluation_key=None,
    code_model_client=None,
):
    alert_ids = [str(value).strip() for value in alert_ids if str(value).strip()]
    if len(alert_ids) != 10 or len(set(alert_ids)) != 10:
        raise ValueError("The comparison requires exactly 10 unique Alert_ID values.")
    missing = MANDATORY_ALERTS - set(alert_ids)
    if missing:
        raise ValueError(
            "The 10-case comparison must include ALT0000002, ALT0000003 and "
            f"ALT0000007. Missing: {sorted(missing)}"
        )
    unknown = set(candidates) - set(CANDIDATES)
    if unknown:
        raise ValueError(f"Unknown model candidates: {sorted(unknown)}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(output_dir or Path("reports") / "model_candidate_benchmark" / stamp)
    root.mkdir(parents=True, exist_ok=True)
    comparison_rows = []
    all_results = {}
    owns_code_model = code_model_client is None
    if code_model_client is None:
        from app.llm.code_model_client import CodeModelClient
        code_model_client = CodeModelClient.load()

    for candidate in candidates:
        print("\n" + "#" * 80)
        print(f"MODEL CANDIDATE: {candidate}")
        print("#" * 80)
        model_client = load_candidate(candidate)
        candidate_output = root / candidate
        try:
            benchmark = run_benchmark(
                alert_ids=alert_ids,
                max_steps=max_steps,
                model_client=model_client,
                code_model_client=code_model_client,
                output_dir=candidate_output,
                resume=False,
                faa_only=faa_only,
                enable_vision=False,
            )
            results = benchmark.get("results", [])
            all_results[candidate] = results
            comparison_rows.extend(
                _result_row(candidate, item) for item in results
            )
        finally:
            close_client = getattr(model_client, "close", None)
            if callable(close_client):
                close_client()
            del model_client
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    if owns_code_model:
        close_code_model = getattr(code_model_client, "close", None)
        if callable(close_code_model):
            close_code_model()
        del code_model_client
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    evaluation = None
    if evaluation_key:
        # This key is intentionally read after all model runs have completed.
        # It is never included in prompts, model kwargs or investigation inputs.
        expected = {}
        with Path(evaluation_key).open("r", newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                alert = str(row.get("Alert_ID", "")).strip()
                decision = str(row.get("expected_decision", "")).strip().lower()
                if alert and decision in {"fraudulent", "legitimate", "inconclusive"}:
                    expected[alert] = decision
        evaluation = {}
        for candidate, results in all_results.items():
            compared = []
            for result in results:
                alert = result.get("alert_id")
                actual = (result.get("detective_decision") or {}).get("decision")
                if alert in expected and actual:
                    compared.append(actual == expected[alert])
            evaluation[candidate] = {
                "compared_cases": len(compared),
                "decision_accuracy": (
                    round(sum(compared) / len(compared), 4) if compared else None
                ),
            }

    comparison_csv = root / "model_comparison.csv"
    fields = list(comparison_rows[0]) if comparison_rows else []
    with comparison_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(comparison_rows)

    summary = {
        "alert_ids": alert_ids,
        "mandatory_alerts": sorted(MANDATORY_ALERTS),
        "candidates": list(candidates),
        "max_steps": max_steps,
        "faa_only": bool(faa_only),
        "ground_truth_used_during_investigation": False,
        "evaluation_key_applied_after_inference": bool(evaluation_key),
        "post_run_decision_accuracy": evaluation,
        "comparison_csv": str(comparison_csv),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    (root / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (root / "all_candidate_results.json").write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print("\nMODEL CANDIDATE COMPARISON COMPLETE")
    print("CSV:", comparison_csv)
    print("Summary:", root / "benchmark_summary.json")
    return {
        "output_dir": str(root),
        "comparison_csv": str(comparison_csv),
        "summary": summary,
        "rows": comparison_rows,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare Qwen3-14B-AWQ, Phi-4 and Qwen3.5-4B on ten CyFinX alerts."
    )
    parser.add_argument("--alert-ids", required=True,
                        help="Exactly ten comma-separated Alert_ID values.")
    parser.add_argument(
        "--candidates", default=",".join(CANDIDATES),
        help="Comma-separated subset: qwen3-14b-awq,phi-4,qwen3.5-4b",
    )
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--full", action="store_true",
                        help="Run RGA and Detective; default is FAA-only.")
    parser.add_argument("--evaluation-key", default=None,
                        help="Optional CSV with Alert_ID,expected_decision; read after inference.")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    run_candidate_benchmark(
        [value.strip() for value in args.alert_ids.split(",") if value.strip()],
        candidates=[value.strip() for value in args.candidates.split(",") if value.strip()],
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        faa_only=not args.full,
        evaluation_key=args.evaluation_key,
    )


if __name__ == "__main__":
    main()
