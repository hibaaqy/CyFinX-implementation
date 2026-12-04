"""Single entry point for the integrated CyFinX FAA investigation system."""

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from app.agents import (
    DetectiveAgent,
    EvidenceQualityEvaluator,
    ReportGenerator,
    StagedFraudAnalystAssistant as FraudAnalystAssistant,
)
from app.utils.performance_metrics import summarize_model_calls

ROOT = Path(__file__).resolve().parents[1]


def run_investigation(
    alert_id,
    max_steps=12,
    model_client=None,
    evaluate_evidence=False,
    gemma_client=None,
    enable_vision=False,
    faa_only=False,
    code_model_client=None,
):
    """Run a staged schema-grounded dual-model FAA investigation.

    Qwen3-14B performs Planning and Analysis as separate calls, plus RGA and
    Detective. DeepSeek-Coder emits structured retrieval JSON only. Python
    validates requests, constructs parameterised read-only SQL, validates
    temporal scope and records source/derived evidence in an append-only ledger.
    """
    if model_client is not None and gemma_client is not None:
        raise ValueError("Pass model_client only; gemma_client is a legacy alias.")
    if model_client is None:
        model_client = gemma_client
    if enable_vision:
        raise ValueError(
            "Qwen3-14B-AWQ is text-only. Vision/chart analysis is not enabled "
            "in the v3.3.2 staged release."
        )

    from app.database.connection import OPERATIONAL_DB_PATH
    if not OPERATIONAL_DB_PATH.is_file():
        raise FileNotFoundError(
            f"Operational database not found: {OPERATIONAL_DB_PATH}. "
            "Place cyfinx_operational_v1.db in the configured runtime data "
            "directory or set CYFINX_OPERATIONAL_DB before importing the app."
        )

    if model_client is None:
        from app.llm.qwen3_vllm_client import Qwen3VLLMClient
        model_client = Qwen3VLLMClient.load()

    if code_model_client is None:
        enabled = os.getenv("CYFINX_CODE_MODEL_ENABLED", "1").strip().lower()
        if enabled not in {"1", "true", "yes", "on"}:
            raise RuntimeError(
                "The dedicated retrieval/code model is required in v3.3.2. "
                "Set CYFINX_CODE_MODEL_ENABLED=1 or pass code_model_client. "
                "The FAA Qwen model is not used as a retrieval-model fallback."
            )
        from app.llm.code_model_client import CodeModelClient
        code_model_client = CodeModelClient.load()

    if code_model_client is model_client:
        raise ValueError(
            "The FAA model and retrieval/code model must be separate clients."
        )

    run_id = uuid4().hex[:12]
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    model_id = getattr(model_client, "load_metrics", {}).get(
        "model_id", type(model_client).__name__
    )

    report_generator = None if faa_only else ReportGenerator(model_client)
    detective_agent = None if faa_only else DetectiveAgent(model_client)
    # The current v3.3.2 Kaggle release is text-only; the optional Vision hook is disabled.
    function_calling_tool = None

    # Capture per-investigation model telemetry. The model is loaded once and
    # may be reused across several alerts in a benchmark run.
    call_metrics = getattr(model_client, "call_metrics", [])
    first_call_index = len(call_metrics)
    code_call_metrics = getattr(code_model_client, "call_metrics", [])
    first_code_call_index = len(code_call_metrics)
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        torch = None

    faa = FraudAnalystAssistant(
        model_client=model_client,
        code_model_client=code_model_client,
        report_generator=report_generator,
        detective_agent=detective_agent,
        function_calling_tool=function_calling_tool,
        step_output_dir=ROOT / "reports" / "step_artifacts",
        run_id=run_id,
    )

    framework_started = perf_counter()
    if faa_only:
        result = faa.investigate(
            alert_id=alert_id, max_steps=max_steps, faa_only=True
        )
    else:
        result = faa.investigate(alert_id=alert_id, max_steps=max_steps)
    framework_elapsed = perf_counter() - framework_started

    evidence_evaluation_seconds = 0.0
    if evaluate_evidence and result["status"] == "completed":
        evaluator = EvidenceQualityEvaluator(model_client)
        evaluation_started = perf_counter()
        result["evidence_quality_evaluation"] = evaluator.evaluate(
            result["reports"]["unfiltered_report"],
            evidence_manifest=result["reports"].get("evidence_manifest", []),
        )
        evidence_evaluation_seconds = perf_counter() - evaluation_started

    new_calls = list(getattr(model_client, "call_metrics", []))[first_call_index:]
    performance = summarize_model_calls(new_calls)
    new_code_calls = (
        list(getattr(code_model_client, "call_metrics", []))[first_code_call_index:]
        if code_model_client is not None and code_model_client is not model_client
        else []
    )
    retrieval_metrics = summarize_model_calls(new_code_calls)
    performance["faa_model_call_count"] = performance.get("model_call_count", 0)
    performance["retrieval_model"] = {
        **retrieval_metrics,
        "model_id": getattr(code_model_client, "model_id", None)
        if code_model_client is not None and code_model_client is not model_client
        else None,
        "load_metrics": getattr(code_model_client, "load_metrics", {})
        if code_model_client is not None and code_model_client is not model_client
        else {},
        "fallback_to_faa_model": False,
    }
    performance["retrieval_model_call_count"] = retrieval_metrics.get(
        "model_call_count", 0
    )
    performance["total_model_call_count"] = (
        performance.get("faa_model_call_count", 0)
        + performance["retrieval_model_call_count"]
    )
    # Keep the historic top-level counters inclusive of both models.
    for key in ("model_call_count", "successful_model_calls", "failed_model_calls",
                "total_input_tokens", "total_output_tokens",
                "total_model_inference_seconds"):
        performance[key] = performance.get(key, 0) + retrieval_metrics.get(key, 0)
    performance["retrieval_model_inference_seconds"] = retrieval_metrics.get(
        "total_model_inference_seconds", 0
    )
    gpu_free_samples = [
        item.get("gpu_free_after_call_gib")
        for item in new_calls
        if isinstance(item.get("gpu_free_after_call_gib"), (int, float))
    ]
    performance["minimum_gpu_free_after_call_gib"] = (
        min(gpu_free_samples) if gpu_free_samples else None
    )
    performance["gpu_total_gib"] = (
        getattr(model_client, "load_metrics", {}).get("gpu_total_gib")
    )
    counters = quality_counters(result)
    performance.update({
        "framework_wall_time_seconds": round(framework_elapsed, 3),
        "optional_evidence_evaluation_seconds": round(evidence_evaluation_seconds, 3),
        "investigation_step_count": len(result.get("steps", [])),
        "information_gathering_execution_seconds": round(
            sum(
                float(step.get("information_gathering_execution_seconds") or 0)
                for step in result.get("steps", [])
            ),
            3,
        ),
        # No model-generated Python is executed in the structured retrieval path.
        "code_generation_retry_count": 0,
        "retrieval_request_retry_count": sum(
            max(int(step.get("retrieval_request_attempts", 1)) - 1, 0)
            for step in result.get("steps", [])
        ),
        "planning_stage_call_count": sum(
            1 for item in new_calls
            if str(item.get("stage", "")).startswith("FAA Planning")
        ),
        "analysis_stage_call_count": sum(
            1 for item in new_calls
            if str(item.get("stage", "")).startswith("FAA Analysis")
        ),
        "planning_stage_repair_count": sum(
            max(int(((step.get("planning") or {}).get("json_generation") or {}).get("repair_attempts", 0)), 0)
            for step in result.get("steps", [])
        ),
        "analysis_stage_repair_count": sum(
            max(int(((step.get("analysis") or {}).get("json_generation") or {}).get("repair_attempts", 0)), 0)
            for step in result.get("steps", [])
        ),
        "retrieval_stage_repair_count": sum(
            max(int((step.get("retrieval_generation") or {}).get("repair_attempts", 0)), 0)
            for step in result.get("steps", [])
        ),
        "combined_faa_step_count": 0,
        "combined_faa_step_repair_count": 0,
        "retrieval_query_cache_hits": sum(
            int(step.get("query_cache_hits", 0) or 0)
            for step in result.get("steps", [])
        ),
        "retrieval_query_cache_misses": sum(
            int(step.get("query_cache_misses", 0) or 0)
            for step in result.get("steps", [])
        ),
        "retrieval_queries_executed": sum(
            1 for step in result.get("steps", [])
            for item in (step.get("retrieval_execution_log") or [])
            if str(item.get("status", "")).startswith("executed_")
        ),
        "retrieval_empty_queries": sum(
            1 for step in result.get("steps", [])
            for item in (step.get("retrieval_execution_log") or [])
            if item.get("status") in {"executed_empty", "reused_cached_empty"}
        ),
        "retrieval_failed_steps": counters["retrieval_failures"],
        "faa_validation_failed_steps": counters["faa_validation_failed_steps"],
        "planning_stage_failures": counters["planning_stage_failures"],
        "information_gathering_stage_failures": counters["information_gathering_stage_failures"],
        "analysis_stage_failures": counters["analysis_stage_failures"],
        "relationship_bootstrap_failures": counters["relationship_bootstrap_failures"],
        "schema_cache_hit": bool(getattr(faa, "schema_cache_hit", False)),
        "schema_table_count": int(getattr(faa, "schema_table_count", 0) or 0),
        "schema_registry": getattr(faa, "schema_registry_info", {}),
        "vision_agent_invocations": sum(
            1 for step in result.get("steps", []) if step.get("vision_agent_invoked")
        ),
        "model_load": getattr(model_client, "load_metrics", {}),
        "quality_counters": counters,
    })
    try:
        if torch is not None and torch.cuda.is_available():
            performance["run_peak_gpu_memory_allocated_gib"] = round(
                torch.cuda.max_memory_allocated() / (1024 ** 3), 3
            )
            performance["run_peak_gpu_memory_reserved_gib"] = round(
                torch.cuda.max_memory_reserved() / (1024 ** 3), 3
            )
    except Exception:
        pass

    result["run_id"] = run_id
    result["created_at"] = created_at
    result["vision_enabled"] = bool(enable_vision)
    result["faa_only"] = bool(faa_only)
    result["model_id"] = model_id
    result["code_model_id"] = (
        getattr(code_model_client, "model_id", None)
        if code_model_client is not None and code_model_client is not model_client
        else None
    )
    result["code_model_backend"] = (
        getattr(code_model_client, "load_metrics", {}).get("backend")
        if code_model_client is not None and code_model_client is not model_client
        else "dedicated_retrieval_model"
    )
    result["model_backend"] = getattr(
        model_client, "load_metrics", {}
    ).get("backend", type(model_client).__name__)
    # Keep the legacy high-level architecture label for downstream consumers;
    # expose the actual staged workflow explicitly as a separate field.
    result["architecture"] = "dual_model_live_schema_registry_retrieval"
    result["workflow_architecture"] = "staged_faa_planning_deepseek_retrieval_python_execution_qwen_analysis"
    result["schema_registry"] = getattr(faa, "schema_registry_info", {})
    result["performance_metrics"] = performance

    safe_alert_id = re.sub(r"[^A-Za-z0-9_.-]", "_", alert_id)
    output_dir = ROOT / "reports" / safe_alert_id / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    output_path = output_dir / "investigation_result.json"
    result["saved_result_path"] = str(output_path)
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return result


def quality_counters(result):
    """Count reliability events per investigation for regression tracking."""
    counters = {
        "planning_json_repairs": 0,
        "analysis_json_repairs": 0,
        "plan_structural_columns_added": 0,
        "planning_refs_dropped": 0,
        "analysis_normalization_notes": 0,
        "retrieval_json_repairs": 0,
        "combined_step_json_repairs": 0,
        "retrieval_failures": 0,
        "faa_validation_failed_steps": 0,
        "combined_faa_validation_failures": 0,
        "information_gathering_stage_failures": 0,
        "planning_stage_failures": 0,
        "analysis_stage_failures": 0,
        "relationship_bootstrap_failures": 0,
        "retrieval_empty_queries": 0,
        "retrieval_query_cache_hits": 0,
        "retrieval_time_scope_corrections": 0,
        "duplicate_retrieval_operations_removed": 0,
        "auth_only_legitimacy_relabelled": 0,
        "findings_total": 0,
        "unresolved_questions_final_step": 0,
        "limitations_total": 0,
        "schema_relationship_repairs": 0,
        "temporal_validation_failures": 0,
        "velocity_windows_validated": 0,
        "velocity_comparisons_computed": 0,
        "evidence_ledger_raw_records": int(result.get("evidence_ledger_raw_record_count", 0) or 0),
        "evidence_ledger_derived_facts": int(result.get("evidence_ledger_derived_fact_count", 0) or 0),
        "planning_action_ids": {},
    }
    retrieval_stages = {
        "information_gathering_or_execution",
        "retrieval_validation_or_execution",
        "trusted_evidence_verification",
        "read_only_database_execution",
    }
    steps = result.get("steps", []) or []
    for step in steps:
        plan = step.get("planning", {}) or {}
        analysis = step.get("analysis", {}) or {}
        retrieval = step.get("retrieval_generation", {}) or {}
        temporal = step.get("temporal_validation") or {}
        failure = step.get("retrieval_failure") or {}
        failure_stage = failure.get("stage")

        if temporal and not temporal.get("valid", True):
            counters["temporal_validation_failures"] += 1
        counters["velocity_windows_validated"] += int(
            len(temporal.get("checked_windows", []) or [])
            if temporal.get("velocity_validation", {}).get("required") else 0
        )
        if (plan.get("action") or {}).get("action_id"):
            action_id = plan["action"]["action_id"]
            counters["planning_action_ids"][action_id] = counters["planning_action_ids"].get(action_id, 0) + 1
        if (plan.get("json_generation") or {}).get("repaired"):
            counters["planning_json_repairs"] += 1
        if (analysis.get("json_generation") or {}).get("repaired"):
            counters["analysis_json_repairs"] += 1
        counters["plan_structural_columns_added"] += sum(
            len(cols) for cols in (plan.get("auto_added_columns") or {}).values()
        )
        counters["planning_refs_dropped"] += len(plan.get("dropped_evidence_refs") or [])
        counters["schema_relationship_repairs"] += len(
            plan.get("schema_relationship_repairs") or []
        )
        counters["analysis_normalization_notes"] += len(
            (analysis.get("json_generation") or {}).get("normalization_notes") or []
        )
        counters["retrieval_json_repairs"] += int(retrieval.get("repair_attempts", 0) or 0)
        counters["retrieval_query_cache_hits"] += int(step.get("query_cache_hits", 0) or 0)
        counters["retrieval_empty_queries"] += sum(
            1 for item in (step.get("retrieval_execution_log") or [])
            if item.get("status") in {"executed_empty", "reused_cached_empty"}
        )
        for note in retrieval.get("normalization_notes", []) or []:
            if "Enforced " in str(note) or "Removed lower time restrictions" in str(note):
                counters["retrieval_time_scope_corrections"] += 1
            if "Removed duplicate retrieval operation" in str(note):
                counters["duplicate_retrieval_operations_removed"] += 1
        for finding in analysis.get("new_findings", []) or []:
            counters["findings_total"] += 1
            if finding.get("reclassified_from") == "legitimate_supporting":
                counters["auth_only_legitimacy_relabelled"] += 1
        counters["limitations_total"] += len(analysis.get("limitations") or [])
        facts = step.get("deterministic_facts") or {}
        counters["velocity_comparisons_computed"] += len(
            facts.get("transaction_velocity_comparisons", []) or []
        )

        if step.get("faa_validation_failure") or failure_stage == "faa_combined_assessment_planning_validation":
            counters["faa_validation_failed_steps"] += 1
            counters["planning_stage_failures"] += 1
        if step.get("information_gathering_stage_failure") or failure_stage in retrieval_stages:
            counters["information_gathering_stage_failures"] += 1
        if step.get("analysis_stage_failure") or failure_stage == "analysis":
            counters["analysis_stage_failures"] += 1
        if failure_stage == "trusted_case_relationship_resolution":
            counters["relationship_bootstrap_failures"] += 1
        if failure_stage in retrieval_stages or failure_stage == "temporal_validation":
            counters["retrieval_failures"] += 1
        if failure_stage == "faa_combined_assessment_planning_validation":
            counters["combined_faa_validation_failures"] += 1

    if steps:
        counters["unresolved_questions_final_step"] = len(
            (steps[-1].get("analysis") or {}).get("unresolved_questions") or []
        )
    return counters


def main():
    parser = argparse.ArgumentParser(
        description="Run a dynamic FAA investigation for one CyFinX alert."
    )
    parser.add_argument(
        "--alert-id",
        required=True,
        help="Alert_ID from the operational Fraud_Alerts table.",
    )
    parser.add_argument(
        "--evaluate-evidence",
        action="store_true",
        help=(
            "Optionally evaluate every evidence point using the paper's "
            "four Likert-scale evidence-quality aspects."
        ),
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=12,
        help=(
            "Safety cap. If the FAA still chooses continue at this limit, "
            "the investigation is paused without an RGA or Detective decision."
        ),
    )
    parser.add_argument(
        "--faa-only",
        action="store_true",
        help=(
            "Evaluation mode: run the combined FAA assessment/retrieval steps "
            "only and skip the RGA report and Detective decision."
        ),
    )
    args = parser.parse_args()

    result = run_investigation(
        alert_id=args.alert_id,
        max_steps=args.max_steps,
        evaluate_evidence=args.evaluate_evidence,
        faa_only=args.faa_only,
    )

    print("\n" + "=" * 72)
    print("CYFINX FAA INVESTIGATION RESULT")
    print("=" * 72)
    print("Alert:", result["alert_id"])
    print("Run ID:", result["run_id"])
    print("Model:", result["model_id"])
    print("Status:", result["status"])

    if result["status"] == "completed":
        print("\nFINAL RGA REPORT:\n")
        print(result["reports"]["final_report"])
        print("\nDETECTIVE DECISION:\n")
        print(json.dumps(result["detective_decision"], indent=2, ensure_ascii=False))
    else:
        print("\n", result.get("message", "Investigation paused."))
        if result.get("open_questions"):
            print("\nOPEN QUESTIONS:")
            for question in result["open_questions"]:
                print("-", question)

    print("\nSaved result:", result["saved_result_path"])


if __name__ == "__main__":
    main()
