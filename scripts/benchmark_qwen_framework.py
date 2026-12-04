"""Benchmark the schema-registry CyFinX FAA framework.

Only operational Alert_ID values are passed to agents. Ground-truth/evaluation
labels are never loaded by this script.
"""

import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path
from time import perf_counter

from app.main import run_investigation
from app.utils.performance_metrics import summarize_model_calls

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_benchmark(
    alert_ids,
    max_steps=12,
    model_client=None,
    evaluate_evidence=False,
    output_dir=None,
    resume=True,
    gemma_client=None,
    enable_vision=False,
    faa_only=False,
    code_model_client=None,
):
    """Run one investigation per alert, reusing both model clients.

    ``code_model_client`` generates retrieval JSON only; Python validates it
    and builds read-only SQL. ``faa_only=True`` skips RGA and Detective.
    """
    if model_client is not None and gemma_client is not None:
        raise ValueError("Pass model_client only; do not pass both client arguments.")
    if model_client is None:
        model_client = gemma_client

    alert_ids = [str(value).strip() for value in alert_ids if str(value).strip()]
    if not alert_ids:
        raise ValueError("Provide at least one Alert_ID.")
    if len(set(alert_ids)) != len(alert_ids):
        raise ValueError("Alert_ID list contains duplicates.")

    if model_client is None:
        from app.llm.qwen3_vllm_client import Qwen3VLLMClient
        model_client = Qwen3VLLMClient.load()
    if code_model_client is None:
        from app.llm.code_model_client import CodeModelClient
        code_model_client = CodeModelClient.load()

    model_id = getattr(model_client, "load_metrics", {}).get(
        "model_id", type(model_client).__name__
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if output_dir is None:
        output_dir = PROJECT_ROOT / "reports" / "benchmarks" / f"qwen3_14b_awq_{timestamp}"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "summary.csv"
    results_path = output_dir / "all_results.json"
    summary_by_alert = {}
    results_by_alert = {}
    if resume and summary_path.is_file():
        with summary_path.open("r", newline="", encoding="utf-8") as csv_file:
            for row in csv.DictReader(csv_file):
                if row.get("alert_id") in alert_ids:
                    summary_by_alert[row["alert_id"]] = row
    if resume and results_path.is_file():
        for item in json.loads(results_path.read_text(encoding="utf-8")):
            if item.get("alert_id") in alert_ids:
                results_by_alert[item.get("alert_id", "")] = item

    def already_completed_for_this_config(row):
        return bool(
            row
            and row.get("status") in ("completed", "completed_faa_only")
            and str(row.get("faa_only", "False")).lower() == str(bool(faa_only)).lower()
            and str(row.get("max_steps")) == str(max_steps)
            and str(row.get("evaluate_evidence", "")).lower()
            == str(bool(evaluate_evidence)).lower()
            and row.get("model_id") == model_id
            and str(row.get("enable_vision", "")).lower()
            == str(bool(enable_vision)).lower()
        )

    for index, alert_id in enumerate(alert_ids, start=1):
        previous = summary_by_alert.get(alert_id)
        if already_completed_for_this_config(previous):
            print(f"Skipping completed case with matching settings: {alert_id}")
            continue

        print("\n" + "#" * 76)
        print(f"QWEN FAA BENCHMARK — CASE {index}/{len(alert_ids)} — {alert_id}")
        print("#" * 76)
        call_metrics = getattr(model_client, "call_metrics", [])
        first_call_index = len(call_metrics)
        case_started = perf_counter()

        try:
            result = run_investigation(
                alert_id=alert_id,
                max_steps=max_steps,
                model_client=model_client,
                code_model_client=code_model_client,
                evaluate_evidence=evaluate_evidence,
                enable_vision=enable_vision,
                **({"faa_only": True} if faa_only else {}),
            )
            case_elapsed = perf_counter() - case_started
            metrics = result.get("performance_metrics", {})
            status = result.get("status", "unknown")
            decision_obj = result.get("detective_decision") or {}
            decision = (
                decision_obj.get("decision", "")
                if isinstance(decision_obj, dict) else ""
            )
            needs_review = (
                bool(decision_obj.get("needs_human_review"))
                if isinstance(decision_obj, dict) else ""
            )
            error = ""
        except Exception as exc:
            case_elapsed = perf_counter() - case_started
            new_calls = list(getattr(model_client, "call_metrics", []))[first_call_index:]
            metrics = summarize_model_calls(new_calls)
            metrics["framework_wall_time_seconds"] = round(case_elapsed, 3)
            status = "error"
            decision = ""
            needs_review = ""
            error = f"{type(exc).__name__}: {exc}"
            result = {
                "alert_id": alert_id,
                "status": status,
                "error": error,
                "performance_metrics": metrics,
            }
            print("CASE FAILED:", error)

        safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", alert_id)
        case_path = output_dir / f"{safe_id}.json"
        case_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

        row = {
            "alert_id": alert_id,
            "run_id": result.get("run_id", ""),
            "status": status,
            "decision": decision,
            "needs_human_review": needs_review,
            "model_id": model_id,
            "code_model_id": result.get("code_model_id") or "",
            "retrieval_model_calls": metrics.get("retrieval_model_call_count", 0),
            "retrieval_model_inference_seconds": metrics.get(
                "retrieval_model_inference_seconds", 0
            ),
            "max_steps": max_steps,
            "evaluate_evidence": bool(evaluate_evidence),
            "enable_vision": bool(enable_vision),
            "faa_only": bool(faa_only),
            "investigation_steps": len(result.get("steps", [])),
            "unsupported_report_claim_flags": len(
                (result.get("reports") or {}).get("report_validation_notes", [])
            ),
            "model_backend": result.get("model_backend", ""),
            "model_calls": metrics.get("model_call_count", 0),
            "successful_model_calls": metrics.get("successful_model_calls", 0),
            "failed_model_calls": metrics.get("failed_model_calls", 0),
            "input_tokens": metrics.get("total_input_tokens", 0),
            "output_tokens": metrics.get("total_output_tokens", 0),
            "model_inference_seconds": metrics.get("total_model_inference_seconds", 0),
            "average_call_latency_seconds": metrics.get("average_call_latency_seconds", 0),
            "output_tokens_per_second": metrics.get("overall_output_tokens_per_second", 0),
            "framework_wall_time_seconds": metrics.get(
                "framework_wall_time_seconds", round(case_elapsed, 3)
            ),
            "peak_gpu_memory_allocated_gib": (
                metrics.get("run_peak_gpu_memory_allocated_gib")
                or metrics.get("max_gpu_memory_allocated_after_call_gib")
            ),
            "minimum_gpu_free_after_call_gib": metrics.get(
                "minimum_gpu_free_after_call_gib"
            ),
            "gpu_total_gib": metrics.get("gpu_total_gib"),
            "code_execution_seconds": metrics.get("information_gathering_execution_seconds", 0),
            **{
                f"qc_{key}": value
                for key, value in (metrics.get("quality_counters") or {}).items()
            },
            "retrieval_request_retries": metrics.get("retrieval_request_retry_count", 0),
            "vision_agent_invocations": metrics.get("vision_agent_invocations", 0),
            "error": error,
            "result_file": str(case_path),
        }
        summary_by_alert[alert_id] = row
        results_by_alert[alert_id] = result
        summary_rows = [summary_by_alert[value] for value in alert_ids if value in summary_by_alert]
        case_results = [results_by_alert[value] for value in alert_ids if value in results_by_alert]

        # Checkpoint after each alert for safe resumption after notebook disconnects.
        fieldnames = list(dict.fromkeys(
            key for summary_row in summary_rows for key in summary_row.keys()
        ))
        with summary_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(
                {field: row.get(field, "") for field in fieldnames}
                for row in summary_rows
            )
        results_path.write_text(
            json.dumps(case_results, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

        print("Case status:", status)
        print("Steps:", row["investigation_steps"], "| Model calls:", row["model_calls"])
        print("Wall time (s):", row["framework_wall_time_seconds"])

    summary_rows = [summary_by_alert[value] for value in alert_ids if value in summary_by_alert]
    case_results = [results_by_alert[value] for value in alert_ids if value in results_by_alert]
    benchmark_info = {
        "model": model_id,
        "model_load_metrics": getattr(model_client, "load_metrics", {}),
        "architecture": "dual_model_live_schema_registry_retrieval",
        "retrieval_model": getattr(code_model_client, "model_id", None),
        "retrieval_model_load_metrics": getattr(
            code_model_client, "load_metrics", None
        ),
        "alert_ids": alert_ids,
        "max_steps_safety_cap": max_steps,
        "evaluate_evidence": evaluate_evidence,
        "enable_vision": bool(enable_vision),
        "faa_only": bool(faa_only),
        "ground_truth_used_during_investigation": False,
        "resume_enabled": bool(resume),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "summary_csv": str(summary_path),
        "all_results_json": str(results_path),
    }
    (output_dir / "benchmark_info.json").write_text(
        json.dumps(benchmark_info, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nBENCHMARK COMPLETE")
    print("Summary CSV:", summary_path)
    print("Full results:", results_path)
    return {
        "output_dir": str(output_dir),
        "summary_csv": str(summary_path),
        "all_results_json": str(results_path),
        "rows": summary_rows,
        "results": case_results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark Qwen3-14B-AWQ on CyFinX FAA investigations."
    )
    parser.add_argument(
        "--alert-ids",
        required=True,
        help="Comma-separated Alert_ID values, e.g. ALT0000089,ALT0000090",
    )
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--evaluate-evidence", action="store_true")
    parser.add_argument(
        "--faa-only", action="store_true",
        help="Skip RGA and Detective (FAA Analysis evaluation mode).",
    )
    args = parser.parse_args()
    ids = [value.strip() for value in args.alert_ids.split(",") if value.strip()]
    run_benchmark(
        alert_ids=ids,
        max_steps=args.max_steps,
        evaluate_evidence=args.evaluate_evidence,
        faa_only=args.faa_only,
    )


if __name__ == "__main__":
    main()
