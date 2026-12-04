import csv, json
from pathlib import Path

# Local output mapping only. Does not mutate the original investigation.
from datetime import datetime, timezone
from statistics import mean

DIRECTION_LABELS = {
    "fraud_supporting": "fraudulent",
    "legitimate_supporting": "legitimate",
}
SUPPORT_LEVELS = {"none": 0, "limited": 1, "moderate": 2, "strong": 3}
RC2_SOURCE_SHA256 = "9c2318c1d855d292db243cd42f56a6b81997dfbc983caeff346a6ce48ba5073a"
MANUAL_OUTPUT = Path("/kaggle/working/CyFinX_RC2_Manual")
LEGACY_PROGRESS_COLUMNS = ['case_id', 'alert_id', 'alert_type', 'status', 'detective_decision', 'ground_truth', 'decision_correct', 'scenario_id', 'investigation_steps', 'llm_calls', 'llm_calls_failed', 'json_repair_calls', 'code_repair_calls', 'validation_repair_calls', 'truncated_outputs', 'total_input_tokens', 'total_output_tokens', 'max_prompt_tokens', 'llm_seconds', 'mean_call_seconds', 'max_call_seconds', 'wall_seconds', 'evidence_queries', 'failed_queries', 'empty_queries', 'repeated_identical_queries', 'other_customer_rows', 'vision_notice_calls', 'robustness_events', 'error']
PROGRESS_COLUMNS = LEGACY_PROGRESS_COLUMNS + [
    "run_id", "version", "direction", "final_prediction", "fraud_support",
    "benign_support", "confidence", "evidence_sufficiency",
    "case_disposition", "human_review_required", "risk_score", "missing_checks",
    "bounded_repair_calls", "output_budget_hits", "historical_queries",
    "history_empty_queries", "history_failed_queries", "telemetry_complete",
    "additional_decision_llm_calls", "source_sha256", "completed_at_utc",
]
CALL_COLUMNS = [
    "run_id", "alert_id", "call_number", "stage", "status", "input_tokens",
    "output_tokens", "max_new_tokens_requested", "max_new_tokens_effective",
    "latency_seconds", "output_tokens_per_second", "gpu_free_after_call_gib", "error",
]

def get_final_decision(result):
    direction = result.get("evidence_direction")
    # An invalid or absent assessment never becomes an invented binary label.
    if result.get("status") not in ("completed", "completed_with_human_review"):
        prediction = "inconclusive"
    else:
        prediction = DIRECTION_LABELS.get(direction, "inconclusive")
    print("\nEvidence direction:", direction)
    print("Final prediction:", prediction)
    print("Original Detective decision:", (result.get("detective_decision") or {}).get("decision"))
    print("Original disposition:", result.get("case_disposition"))
    return prediction


def _manual_write_csv(path, rows, columns):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def record_progress(result, prediction, output_dir=MANUAL_OUTPUT):
    """Save per-run telemetry, without model calls or database queries."""
    root = Path(output_dir)
    checkpoints = root / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    run_id = result["run_id"]
    alert_id = result["alert_id"]
    calls = result.get("model_calls") or []
    steps = result.get("steps") or []
    decision = result.get("detective_decision") or {}
    hypotheses = decision.get("hypotheses") or {}
    case = result.get("case_context") or {}
    alert = case.get("alert") or {}
    logs = [q for s in steps for q in s.get("execution_log", [])]
    hist = [c for c in result.get("coverage", []) if str(c.get("check", "")).startswith("history_")]
    failure = result.get("status") == "technical_failure"
    def observed(key):
        values = [m.get(key) for m in calls]
        return values if values and all(isinstance(v, (int, float)) for v in values) else []
    def aggregate(key, fn):
        values = observed(key)
        return fn(values) if values else None
    def is_failed(q):
        return q.get("status") not in ("executed_with_rows", "executed_empty", "success", "cached")
    signatures = [json.dumps({k:v for k,v in s["query"].items() if k != "name"}, sort_keys=True, default=str) for s in steps if s.get("query")]
    owner = alert.get("Customer_ID")
    other_rows = sum(str(r["Customer_ID"]) != str(owner) for s in steps for e in s.get("evidence", {}).values() for r in e.get("rows", []) if owner and r.get("Customer_ID") is not None)
    budgets_known = bool(calls) and all(isinstance(m.get("output_tokens"), int) and isinstance(m.get("max_new_tokens_effective"), int) for m in calls)
    row = dict(
        run_id=run_id, alert_id=alert_id, alert_type=alert.get("Alert_type"),
        version=result.get("version"), status=result.get("status"),
        detective_decision=decision.get("decision"), direction=result.get("evidence_direction"),
        final_prediction=prediction, confidence=decision.get("confidence"),
        evidence_sufficiency=decision.get("evidence_sufficiency"),
        fraud_support=SUPPORT_LEVELS.get(hypotheses.get("fraud", {}).get("support")),
        benign_support=SUPPORT_LEVELS.get(hypotheses.get("benign", {}).get("support")),
        case_disposition=result.get("case_disposition"), human_review_required=result.get("needs_human_review"),
        risk_score=(result.get("risk_assessment") or {}).get("score"),
        missing_checks=json.dumps(result.get("missing_required_checks")),
        investigation_steps=len(steps), llm_calls=len(calls),
        llm_calls_failed=sum(m.get("status") != "success" for m in calls) if calls and all(m.get("status") for m in calls) else None,
        total_input_tokens=aggregate("input_tokens", sum), total_output_tokens=aggregate("output_tokens", sum),
        max_prompt_tokens=aggregate("input_tokens", max), llm_seconds=aggregate("latency_seconds", lambda v: round(sum(v), 3)),
        mean_call_seconds=aggregate("latency_seconds", lambda v: round(mean(v), 3)), max_call_seconds=aggregate("latency_seconds", max),
        wall_seconds=result.get("wall_seconds"), evidence_queries=len(logs),
        failed_queries=None if failure else sum(is_failed(q) for q in logs),
        empty_queries=sum(q.get("status") == "executed_empty" for q in logs),
        repeated_identical_queries=len(signatures)-len(set(signatures)), other_customer_rows=other_rows if owner else None,
        historical_queries=len(hist), history_empty_queries=sum(q.get("status") == "executed_empty" for q in hist),
        history_failed_queries=None if failure else sum(is_failed(q) for q in hist),
        bounded_repair_calls=sum("repair" in str(m.get("stage", "")).lower() for m in calls),
        output_budget_hits=sum(m["output_tokens"] >= m["max_new_tokens_effective"] for m in calls) if budgets_known else None,
        code_repair_calls=0, vision_notice_calls=0,
        telemetry_complete=bool(calls) and all(observed(k) for k in ("input_tokens", "output_tokens", "latency_seconds")),
        robustness_events=json.dumps({"planning_overrides":len(result.get("planning_overrides", []))}),
        additional_decision_llm_calls=0, error=result.get("human_review_reason"),
        source_sha256=RC2_SOURCE_SHA256, completed_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    # Labels, case IDs, scenario IDs, exact JSON/validation repair split and confirmed
    # truncations are not supplied by the original run. Keep those fields blank.
    cp = checkpoints / (run_id + ".json")
    temp = cp.with_suffix(".tmp")
    temp.write_text(json.dumps({"row": row, "calls": [dict(m, run_id=run_id, alert_id=alert_id) for m in calls]}, indent=2, default=str), encoding="utf-8")
    temp.replace(cp)
    records = [json.loads(p.read_text()) for p in checkpoints.glob("*.json")]
    records.sort(key=lambda x: (x["row"]["completed_at_utc"], x["row"]["run_id"]))
    _manual_write_csv(root / "progress.csv", [r["row"] for r in records], PROGRESS_COLUMNS)
    _manual_write_csv(root / "llm_calls.csv", [c for r in records for c in r["calls"]], CALL_COLUMNS)
    print("\nSaved progress:", root / "progress.csv")
    print("Model calls:", row["llm_calls"], "| Input tokens:", row["total_input_tokens"], "| Output tokens:", row["total_output_tokens"])
    print("LLM seconds:", row["llm_seconds"], "| Runtime seconds:", row["wall_seconds"])
    return row

print("RC2 direction check and manual progress logger ready.")