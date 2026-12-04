"""Live regression run for the previously evaluated CyFinX alerts.

Run in the target runtime (two Kaggle T4 GPUs: Qwen3-14B-AWQ via vLLM on
GPU 0 and DeepSeek-Coder via Transformers NF4 on GPU 1) with the operational
database mounted and CYFINX_OPERATIONAL_DB set before importing app modules.

This script does NOT use or load ground-truth labels and does NOT judge
whether a decision is correct. It checks process/contract properties linked to
the problems observed in the previous evaluation:

* retrieval requests that require a schema/permission repair;
* evidence references that are not retrieved source records;
* FAA Analysis JSON repairs and failures;
* records later than the alert timestamp in velocity evidence (stale or
  future data);
* authentication-only legitimacy findings;
* reports dropping FAA unresolved questions (full mode only).

Default mode is FAA-only (no RGA/Detective) for fast Analysis evaluation.
"""

import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_ALERT_IDS = [
    "ALT0000001", "ALT0000002", "ALT0000003", "ALT0000004",
    "ALT0000005", "ALT0000009", "ALT0000010",
]


def _post_alert_records(result):
    """Count evidence rows whose table time column is after the alert time."""
    from app.agents.investigation_playbooks import TIME_COLUMNS

    alert_time = str(
        (result.get("case_context", {}).get("alert") or {}).get("Alert_timestamp") or ""
    )
    if not alert_time:
        return 0
    count = 0

    def visit(item):
        nonlocal count
        if isinstance(item, dict):
            table = item.get("table")
            rows = item.get("rows")
            column = TIME_COLUMNS.get(table) if isinstance(table, str) else None
            if column and isinstance(rows, list):
                for row in rows:
                    value = row.get(column) if isinstance(row, dict) else None
                    if value is not None and str(value)[:19] > alert_time[:19]:
                        count += 1
            for child in item.values():
                visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)

    for step in result.get("steps", []):
        visit(step.get("evidence", {}))
    return count


def contract_checks(result):
    """Process checks only; no fraud labels are consulted."""
    from app.utils.evidence_references import EXCLUDED_REFERENCE_FIELDS

    steps = result.get("steps", []) or []
    known_sources = set()
    for step in steps:
        known_sources.update(step.get("source_record_ids", []))
    from app.utils.evidence_references import extract_record_identifiers
    known_sources.update(extract_record_identifiers(result.get("case_context", {})))

    from app.utils.evidence_provenance import legitimacy_support, subject_ids

    case = result.get("case_context", {}) or {}
    subjects = subject_ids(case.get("alert"), case.get("transaction"))
    require_identity = result.get("alert_family") == "identity_reverification"
    unknown_refs = []
    auth_only_legitimacy = 0
    column_repairs = 0
    retrieval_repair_attempts = 0
    retrieval_failures = 0
    empty_queries = 0
    query_cache_hits = 0
    time_scope_corrections = 0
    for step in steps:
        analysis = step.get("analysis", {}) or {}
        sources = step.get("source_records", {}) or {}
        for finding in analysis.get("new_findings", []) or []:
            refs = finding.get("evidence_refs", []) or []
            for ref in refs:
                if ref not in known_sources or ref in EXCLUDED_REFERENCE_FIELDS:
                    unknown_refs.append(ref)
            if finding.get("direction") == "legitimate_supporting" and refs:
                support = legitimacy_support(
                    refs, sources, subjects, require_identity=require_identity
                )
                if not support["supports_legitimacy"]:
                    auth_only_legitimacy += 1
        attempts = step.get(
            "retrieval_request_attempts",
            step.get("code_generation_attempts", 1),
        )
        if int(attempts) > 1:
            column_repairs += 1
        retrieval_repair_attempts += max(int(attempts) - 1, 0)
        retrieval_failures += int(bool(step.get("retrieval_failure")))
        query_cache_hits += int(step.get("query_cache_hits", 0) or 0)
        empty_queries += sum(
            1 for item in (step.get("retrieval_execution_log") or [])
            if item.get("status") in {"executed_empty", "reused_cached_empty"}
        )
        time_scope_corrections += sum(
            1 for note in (
                (step.get("retrieval_generation") or {}).get("normalization_notes") or []
            )
            if "Enforced " in str(note) or "Removed lower time restrictions" in str(note)
        )

    checks = {
        "alert_family": result.get("alert_family"),
        "steps": len(steps),
        "non_source_refs_in_findings": len(unknown_refs),
        # Legitimacy findings lacking independent (non-auth, non-subject) or,
        # for identity alerts, KYC provenance. Expected to be 0.
        "auth_only_legitimacy_findings": auth_only_legitimacy,
        "steps_needing_retrieval_request_repair": column_repairs,
        "steps_needing_code_repair": column_repairs,  # legacy CSV alias
        "retrieval_repair_attempts_total": retrieval_repair_attempts,
        "retrieval_failures": retrieval_failures,
        "successfully_executed_empty_queries": empty_queries,
        "retrieval_query_cache_hits": query_cache_hits,
        "retrieval_time_scope_corrections": time_scope_corrections,
        # Should be 0: the executor enforces the alert-time boundary.
        "post_alert_evidence_rows": _post_alert_records(result),
        "faa_open_questions": len(result.get("open_questions", []) or []),
        "faa_limitations": len(result.get("evidence_limitations", []) or []),
    }
    reports = result.get("reports") or {}
    if reports:
        final = reports.get("final_report", "")
        dropped = [
            q for q in result.get("open_questions", []) or [] if q not in final
        ]
        checks["report_dropped_open_questions"] = len(dropped)
        checks["report_confidence"] = reports.get("confidence")
        detective = result.get("detective_decision") or {}
        checks["detective_confidence"] = detective.get("confidence")
        checks["detective_warnings"] = len(detective.get("decision_warnings", []) or [])
        checks["needs_human_review"] = bool(detective.get("needs_human_review"))
        checks["human_review_reason"] = detective.get("human_review_reason") or ""
    checks.update({
        f"qc_{k}": v
        for k, v in (result.get("performance_metrics", {}).get("quality_counters") or {}).items()
    })
    return checks


def run_regression(alert_ids=None, model_client=None, max_steps=12,
                   faa_only=True, output_dir=None, code_model_client=None):
    from app.main import run_investigation

    alert_ids = list(alert_ids or DEFAULT_ALERT_IDS)
    if model_client is None:
        from app.llm.qwen3_vllm_client import Qwen3VLLMClient
        model_client = Qwen3VLLMClient.load()
    if code_model_client is None:
        from app.llm.code_model_client import CodeModelClient
        code_model_client = CodeModelClient.load()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(output_dir or PROJECT_ROOT / "reports" / "regression" / stamp)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for alert_id in alert_ids:
        print(f"\n### REGRESSION {alert_id} (faa_only={faa_only})")
        try:
            result = run_investigation(
                alert_id=alert_id, max_steps=max_steps,
                model_client=model_client,
                code_model_client=code_model_client,
                faa_only=faa_only, enable_vision=False,
            )
            row = {"alert_id": alert_id, "status": result.get("status"), "error": ""}
            row.update(contract_checks(result))
            metrics = result.get("performance_metrics", {})
            row["model_calls"] = metrics.get("model_call_count")
            row["retrieval_model_calls"] = metrics.get("retrieval_model_call_count", 0)
            row["retrieval_model_id"] = result.get("code_model_id") or ""
            row["input_tokens"] = metrics.get("total_input_tokens")
            row["output_tokens"] = metrics.get("total_output_tokens")
            row["wall_seconds"] = metrics.get("framework_wall_time_seconds")
        except Exception as error:  # record and continue with the next alert
            result = {"alert_id": alert_id, "status": "error",
                      "error": f"{type(error).__name__}: {error}"}
            row = {"alert_id": alert_id, "status": "error", "error": result["error"]}
            print("FAILED:", result["error"])
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", alert_id)
        (output_dir / f"{safe}.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        rows.append(row)

    fields = sorted({key for row in rows for key in row}, key=lambda k: (k != "alert_id", k))
    with (output_dir / "regression_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("\nRegression summary:", output_dir / "regression_summary.csv")
    return {"output_dir": str(output_dir), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--alert-ids", default=",".join(DEFAULT_ALERT_IDS))
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--full", action="store_true",
                        help="Also run RGA and Detective (default: FAA-only).")
    args = parser.parse_args()
    run_regression(
        alert_ids=[a.strip() for a in args.alert_ids.split(",") if a.strip()],
        max_steps=args.max_steps,
        faa_only=not args.full,
    )


if __name__ == "__main__":
    main()
