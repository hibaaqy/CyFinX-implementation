
"""Track B runner: the project's FAA pipeline, end to end, one model.

Track B = dynamic retrieval.  For each alert-sourced case the unmodified FAA
(app.main.run_investigation) runs Planning -> Information-Gathering ->
Analysis until the FAA stops, then the RGA and the Detective Agent.  The
model is loaded with the Track A loader and wrapped by HarnessModelClient,
and every evidence query goes through the observation-time TimeFirewall so
the FAA can only see the database as of Case_created_timestamp.

This module adds only harness concerns (no FAA logic is changed):
  * case selection (alert-sourced cases only - the FAA starts from an Alert_ID)
  * an optional per-case wall-clock budget, checked BEFORE each model call
  * resumable, incremental result files
  * offline scoring against Ground_Truth.csv AFTER the run (never visible to
    the FAA: the operational database has no ground-truth table)
"""
from __future__ import annotations

import csv
import json
import sqlite3
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

STATUS_COMPLETED = "completed"
STATUS_PAUSED = "paused_max_steps"
STATUS_BUDGET = "stopped_time_budget"
STATUS_ERROR = "error"


class CaseTimeBudgetExceeded(RuntimeError):
    """Raised before a model call when the per-case wall-clock budget is spent."""


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------- cases
def load_alert_cases(db_path):
    """All alert-sourced cases with their firewall cutoff (from the operational DB)."""
    con = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            """
            SELECT c.Case_ID, c.Customer_ID, c.Alert_ID, c.Case_created_timestamp,
                   c.Case_priority, a.Alert_type, a.Transaction_ID
            FROM Cases c JOIN Fraud_Alerts a ON a.Alert_ID = c.Alert_ID
            WHERE c.Case_source = 'alert' AND c.Alert_ID IS NOT NULL
            ORDER BY c.Case_ID
            """
        ).fetchall()
    finally:
        con.close()
    cases = []
    for r in rows:
        cutoff = str(r["Case_created_timestamp"]).replace("T", " ")[:19]
        cases.append({
            "case_id": r["Case_ID"],
            "alert_id": r["Alert_ID"],
            "customer_id": r["Customer_ID"],
            "cutoff": cutoff,
            "alert_type": r["Alert_type"],
            "transaction_id": r["Transaction_ID"],
            "case_priority": r["Case_priority"],
        })
    return cases


def select_cases(all_cases, mode, case_ids=None, limit=None):
    by_id = {c["case_id"]: c for c in all_cases}
    if mode == "custom":
        missing = [c for c in (case_ids or []) if c not in by_id]
        if missing:
            raise ValueError(f"Not alert-sourced or unknown case(s): {missing}")
        chosen = [by_id[c] for c in case_ids]
    elif mode == "pilot":
        # The alert-sourced cases of the Track A pilot (3 fraud, 2 legitimate),
        # so Track A and Track B results can be compared case by case.
        pilot = ["CASE0000001", "CASE0000007", "CASE0000010", "CASE0000021", "CASE0000025"]
        chosen = [by_id[c] for c in pilot if c in by_id]
    elif mode == "full":
        chosen = list(all_cases)
    else:
        raise ValueError(f"Unknown case mode: {mode}")
    return chosen[:limit] if limit else chosen


# ---------------------------------------------------------- budget wrapper
class BudgetedClient:
    """Delegates to HarnessModelClient; refuses NEW calls after the case budget.

    A call already running is never interrupted (that would corrupt the GPU
    state); the budget is checked before each call starts.
    """

    def __init__(self, inner, budget_seconds=None):
        self._inner = inner
        self.budget_seconds = budget_seconds
        self._case_started = None

    def start_case(self):
        self._case_started = perf_counter()

    def elapsed(self):
        return 0.0 if self._case_started is None else perf_counter() - self._case_started

    def _check(self, stage):
        if self.budget_seconds and self.elapsed() > self.budget_seconds:
            raise CaseTimeBudgetExceeded(
                f"Per-case time budget of {self.budget_seconds:.0f}s exceeded "
                f"before stage '{stage}' ({self.elapsed():.0f}s elapsed)."
            )

    def generate_with_stage(self, stage, prompt, max_new_tokens=512):
        self._check(stage)
        return self._inner.generate_with_stage(stage, prompt, max_new_tokens)

    def generate(self, prompt, max_new_tokens=512):
        return self.generate_with_stage("unspecified", prompt, max_new_tokens)

    def generate_image_with_stage(self, stage, image_path, prompt, max_new_tokens=512):
        return self._inner.generate_image_with_stage(stage, image_path, prompt, max_new_tokens)

    def generate_with_image(self, image_path, prompt, max_new_tokens=512):
        return self._inner.generate_with_image(image_path, prompt, max_new_tokens)

    def __getattr__(self, name):          # call_metrics, load_metrics, responses ...
        return getattr(self._inner, name)


# ----------------------------------------------------------------- metrics
def _stage_kind(stage):
    s = (stage or "").lower()
    if "validation repair" in s:
        return "validation_repair"
    if "json repair" in s:
        return "json_repair"
    if "code repair" in s:
        return "code_repair"
    if "planning" in s:
        return "planning"
    if "information-gathering" in s:
        return "code_generation"
    if "analysis" in s:
        return "analysis"
    if "rga" in s:
        return "report"
    if "detective" in s:
        return "detective"
    if "vision" in s:
        return "vision"
    return "other"


def summarize_calls(calls):
    calls = list(calls)
    kinds = Counter(_stage_kind(c.get("stage")) for c in calls)
    lat = [float(c.get("latency_seconds") or 0) for c in calls]
    inp = [int(c.get("input_tokens") or 0) for c in calls]
    out = [int(c.get("output_tokens") or 0) for c in calls]
    return {
        "llm_calls": len(calls),
        "llm_calls_failed": sum(1 for c in calls if c.get("status") != "success"),
        "llm_calls_by_kind": dict(kinds),
        "json_repair_calls": kinds.get("json_repair", 0),
        "code_repair_calls": kinds.get("code_repair", 0),
        "validation_repair_calls": kinds.get("validation_repair", 0),
        "truncated_outputs": sum(1 for c in calls if c.get("truncated")),
        "total_input_tokens": sum(inp),
        "total_output_tokens": sum(out),
        "max_prompt_tokens": max(inp) if inp else 0,
        "llm_seconds": round(sum(lat), 1),
        "mean_call_seconds": round(sum(lat) / len(lat), 1) if lat else 0.0,
        "max_call_seconds": round(max(lat), 1) if lat else 0.0,
    }


def summarize_queries(query_log):
    ok = [q for q in query_log if q.get("ok")]
    keys = [json.dumps([q.get("function"), q.get("request")], sort_keys=True, default=str)
            for q in query_log]
    counts = Counter(keys)
    # FAA case loading (alert + linked transaction) is not an investigative query.
    load_stage = [q for q in query_log if q.get("stage") is None]
    return {
        "evidence_queries": len(query_log),
        "case_loading_queries": len(load_stage),
        "failed_queries": len(query_log) - len(ok),
        "empty_queries": sum(1 for q in ok if q.get("rows", 0) == 0),
        "rows_returned": sum(int(q.get("rows", 0)) for q in ok),
        "other_customer_rows": sum(int(q.get("other_customer_rows", 0)) for q in ok),
        "repeated_identical_queries": sum(n - 1 for n in counts.values() if n > 1),
    }


def ground_truth_map(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return {r["Case_ID"]: r for r in csv.DictReader(fh)}


def score_case(record, gt):
    """Attach offline correctness (ground truth used ONLY after the run)."""
    row = gt.get(record["case_id"])
    if row is None:
        return record
    truth = "fraudulent" if str(row["is_fraud"]).strip().lower() == "yes" else "legitimate"
    record["ground_truth"] = truth
    record["scenario_id"] = row.get("Scenario_ID")
    decision = record.get("detective_decision")
    record["decision_correct"] = (decision == truth) if decision else None
    return record


# ------------------------------------------------------------------ one case
def run_case(case, client, tool_module, firewall_cls, db_path, run_investigation,
             max_steps=12, out_dir=None, ground_truth=None, extras_fn=None):
    """Run the FAA on one case inside the time firewall. Never raises.

    ground_truth (optional) is applied only AFTER the FAA has finished, purely
    to store the offline score with the case files.
    """
    inner = getattr(client, "_inner", client)
    first_call = len(inner.call_metrics)
    first_resp = len(getattr(inner, "responses", []))
    vision_before = getattr(inner, "vision_notice_calls", 0)
    first_event = len(getattr(inner, "events", []) or [])   # robustness-layer events

    def stage_getter():
        # The stage of the most recent model call: while generated code runs,
        # that is the Information-Gathering code-generation call.
        calls = inner.call_metrics[first_call:]
        return calls[-1]["stage"] if calls else None

    record = {
        "case_id": case["case_id"], "alert_id": case["alert_id"],
        "customer_id": case["customer_id"], "cutoff": case["cutoff"],
        "alert_type": case.get("alert_type"), "started_at": utc_now(),
        "model_key": getattr(inner, "model_key", None),
        "model_id": getattr(inner, "model_id", None),
        "max_steps": max_steps,
    }
    result = None
    firewall = None
    started = perf_counter()
    if hasattr(client, "start_case"):
        client.start_case()
    try:
        firewall = firewall_cls(tool_module, db_path, case["cutoff"],
                                customer_id=case["customer_id"], stage_getter=stage_getter)
        with firewall:
            result = run_investigation(alert_id=case["alert_id"], max_steps=max_steps,
                                       gemma_client=client)
        record["status"] = result.get("status")
        record["error"] = None
    except CaseTimeBudgetExceeded as exc:
        record["status"] = STATUS_BUDGET
        record["error"] = str(exc)
    except Exception as exc:                     # FAA validation errors, OOM, ...
        record["status"] = STATUS_ERROR
        record["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        record["traceback"] = traceback.format_exc()[-6000:]
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    record["wall_seconds"] = round(perf_counter() - started, 1)
    record["finished_at"] = utc_now()

    calls = inner.call_metrics[first_call:]
    record.update(summarize_calls(calls))
    record["vision_notice_calls"] = getattr(inner, "vision_notice_calls", 0) - vision_before
    events = list(getattr(inner, "events", []) or [])[first_event:]
    record["robustness_events"] = dict(Counter(e.get("action") for e in events))
    qlog = firewall.query_log if firewall is not None else []
    record.update(summarize_queries(qlog))

    steps = (result or {}).get("steps", [])
    record["investigation_steps"] = len(steps)
    record["leads"] = [s.get("planning", {}).get("selected_lead") for s in steps]
    decision = (result or {}).get("detective_decision") or {}
    record["detective_decision"] = decision.get("decision")
    record["detective_reasoning"] = decision.get("reasoning")
    if extras_fn is not None:              # e.g. ML-planner bridge statistics for this case
        try:
            record.update(extras_fn() or {})
        except Exception as exc:
            record["extras_error"] = f"{type(exc).__name__}: {exc}"
    if ground_truth is not None:
        score_case(record, ground_truth)

    if out_dir is not None:
        out_dir = Path(out_dir)
        (out_dir / "cases").mkdir(parents=True, exist_ok=True)
        detail = {
            "record": record,
            "faa_result": result,
            "call_metrics": calls,
            "model_responses": [
                {"call_number": n, "stage": s, "text": t}
                for n, s, t in getattr(inner, "responses", [])[first_resp:]
            ],
            "firewall_query_log": [
                {k: v for k, v in q.items() if k != "row_fingerprints"} for q in qlog
            ],
        }
        tmp = out_dir / "cases" / f"{case['case_id']}.json.tmp"
        tmp.write_text(json.dumps(detail, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        tmp.replace(out_dir / "cases" / f"{case['case_id']}.json")
    return record


# ---------------------------------------------------------------- progress
PROGRESS_FIELDS = [
    "case_id", "alert_id", "alert_type", "status", "detective_decision", "ground_truth",
    "decision_correct", "scenario_id", "investigation_steps", "llm_calls", "llm_calls_failed",
    "json_repair_calls", "code_repair_calls", "validation_repair_calls", "truncated_outputs",
    "total_input_tokens", "total_output_tokens", "max_prompt_tokens", "llm_seconds",
    "mean_call_seconds", "max_call_seconds", "wall_seconds", "evidence_queries", "failed_queries",
    "empty_queries", "repeated_identical_queries", "other_customer_rows", "vision_notice_calls",
    "robustness_events", "planner_mode", "planner_terminal", "planner_decisions",
    "planner_llm_stop_overridden", "planner_llm_continue_overridden", "planner_advice_followed_rate",
    "planner_gathering_failures", "planner_latency_ms_mean", "error",
]


def _progress_lines(out_dir):
    path = Path(out_dir) / "progress.jsonl"
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def completed_case_ids(out_dir, retry_errors=False):
    """Case ids that need no re-run.  With retry_errors=True, cases whose
    LATEST attempt ended in an error are run again."""
    latest = {r["case_id"]: r for r in _progress_lines(out_dir)}
    if not retry_errors:
        return set(latest)
    return {c for c, r in latest.items() if r.get("status") != STATUS_ERROR}


def append_progress(out_dir, record):
    out_dir = Path(out_dir)
    with (out_dir / "progress.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    csv_path = out_dir / "progress.csv"
    new = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PROGRESS_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(record)


def load_progress(out_dir):
    """Latest record per case (a retried case replaces its earlier attempt)."""
    latest = {}
    for r in _progress_lines(out_dir):
        latest[r["case_id"]] = r
    return list(latest.values())


def run_cases(cases, client, run_dir, tool_module, firewall_cls, db_path, run_investigation,
              ground_truth=None, max_steps=12, retry_errors=False, log=print, after_case=None,
              extras_fn=None):
    """Run every not-yet-done case of `cases`, appending results to run_dir."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    done = completed_case_ids(run_dir, retry_errors=retry_errors)
    pending = [c for c in cases if c["case_id"] not in done]
    log(f"Cases: {len(cases)} selected, {len(cases) - len(pending)} already done, {len(pending)} to run")
    for i, case in enumerate(pending, 1):
        bar = "#" * 78
        log(f"\n{bar}\n# [{i}/{len(pending)}] {case['case_id']}  {case['alert_id']}  "
            f"{case.get('alert_type')}  cutoff {case['cutoff']}\n{bar}")
        record = run_case(case, client, tool_module, firewall_cls, db_path, run_investigation,
                          max_steps=max_steps, out_dir=run_dir, ground_truth=ground_truth,
                          extras_fn=extras_fn)
        append_progress(run_dir, record)
        log(f"--> status={record['status']}  decision={record['detective_decision']}  "
            f"truth={record.get('ground_truth')}  correct={record.get('decision_correct')}  "
            f"steps={record['investigation_steps']}  calls={record['llm_calls']}  "
            f"wall={record['wall_seconds'] / 60:.1f} min  robustness={record.get('robustness_events')}")
        if record.get("error"):
            log("    error: " + str(record["error"])[:400])
        if after_case is not None:
            after_case(record)
    return load_progress(run_dir)


def run_summary(records):
    n = len(records)
    if not n:
        return {}
    done = [r for r in records if r.get("status") == STATUS_COMPLETED]
    scored = [r for r in done if r.get("decision_correct") is not None]

    def mean(key, rows):
        vals = [float(r.get(key) or 0) for r in rows]
        return round(sum(vals) / len(vals), 2) if vals else None

    return {
        "cases_run": n,
        "status_counts": dict(Counter(r.get("status") for r in records)),
        "completed_rate": round(len(done) / n, 3),
        "decision_accuracy_on_completed": (round(sum(r["decision_correct"] for r in scored) / len(scored), 3)
                                           if scored else None),
        "decision_accuracy_on_all_cases": round(sum(bool(r.get("decision_correct")) for r in records) / n, 3),
        "mean_wall_minutes_per_case": round((mean("wall_seconds", records) or 0) / 60, 1),
        "mean_llm_calls_per_case": mean("llm_calls", records),
        "mean_investigation_steps": mean("investigation_steps", records),
        "mean_input_tokens_per_case": mean("total_input_tokens", records),
        "mean_output_tokens_per_case": mean("total_output_tokens", records),
        "mean_max_prompt_tokens": mean("max_prompt_tokens", records),
        "json_repair_calls_total": sum(int(r.get("json_repair_calls") or 0) for r in records),
        "code_repair_calls_total": sum(int(r.get("code_repair_calls") or 0) for r in records),
        "validation_repair_calls_total": sum(int(r.get("validation_repair_calls") or 0) for r in records),
        "truncated_outputs_total": sum(int(r.get("truncated_outputs") or 0) for r in records),
        "repeated_identical_queries_total": sum(int(r.get("repeated_identical_queries") or 0) for r in records),
        "other_customer_rows_total": sum(int(r.get("other_customer_rows") or 0) for r in records),
    }
