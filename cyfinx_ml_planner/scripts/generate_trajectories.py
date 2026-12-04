"""Phase 3-4: generate reference trajectories for all cases, validate them,
and write the decision dataset, provenance/review sheet and summary.

Usage:  python scripts/generate_trajectories.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from planner.actions import ALL_ACTIONS, WORKFLOW_ACTIONS  # noqa: E402
from planner.case_loader import IntakeIndex  # noqa: E402
from planner.evidence_store import EvidenceStore  # noqa: E402
from planner.feature_extractor import extract_features  # noqa: E402
from planner.state_schema import CaseState  # noqa: E402
from planner.trajectory_generator import generate_case, replay_faa_alt0000003  # noqa: E402
from planner.trajectory_loader import check_for_leakage  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "generated"
GROUND_TRUTH = ROOT / "data" / "evaluation_only" / "Ground_Truth.csv"


def state_hash(features: dict) -> str:
    return hashlib.sha1(json.dumps(features, sort_keys=True, default=str).encode()).hexdigest()[:16]


def validate_record(rec: dict) -> list[str]:
    """Return a list of validation problems (empty = valid)."""
    problems = []
    st = rec["state_before_action"]
    try:
        check_for_leakage(st)
    except ValueError as exc:
        problems.append(str(exc))
    if rec["proposed_action"] not in ALL_ACTIONS:
        problems.append("unknown action")
    if rec["proposed_action"] not in rec["eligible_actions"]:
        problems.append("label not eligible")
    if not set(st["evidence"]).issubset(set(st["completed_actions"])):
        problems.append("future evidence in state")
    anchor = pd.Timestamp(st["intake_data"]["case_created_timestamp"])
    for action, payload in st["evidence"].items():
        end = payload.get("window_end") if isinstance(payload, dict) else None
        if end and pd.Timestamp(end) > anchor:
            problems.append(f"{action} window beyond anchor")
    if st["step_count"] != rec["decision_step"]:
        problems.append("step mismatch")
    return problems


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    store = EvidenceStore(RAW)
    intake = IntakeIndex(RAW)
    trajectories, records, excluded = [], [], []

    for case_id in intake.case_ids():
        try:
            initial = intake.load(case_id)
        except ValueError as exc:
            excluded.append({"case_id": case_id, "reason": str(exc)})
            continue
        for traj in generate_case(store, initial):
            ok = True
            for rec in traj:
                problems = validate_record(rec)
                if problems:
                    ok = False
                    excluded.append({"case_id": case_id, "trajectory_id": rec["trajectory_id"],
                                     "decision_step": rec["decision_step"], "reason": "; ".join(problems)})
            if not ok:
                continue
            trajectories.append({
                "trajectory_id": traj[0]["trajectory_id"],
                "case_id": case_id,
                "variant": traj[0]["variant"],
                "review_status": traj[0]["review_status"],
                "label_generation_method": traj[0]["label_generation_method"],
                "steps": traj,
            })
            records.extend(traj)

    # ---- features and flat decision table (model input X + label y)
    rows = []
    for rec in records:
        state = CaseState(**rec["state_before_action"])
        feats = extract_features(state)
        rows.append({
            "trajectory_id": rec["trajectory_id"], "case_id": rec["case_id"], "variant": rec["variant"],
            "decision_step": rec["decision_step"], "label": rec["proposed_action"],
            "alternatives": "|".join(rec["alternative_acceptable_actions"]),
            "eligible_actions": "|".join(rec["eligible_actions"]),
            "completed_actions": "|".join(state.completed_actions),
            "failed_actions": "|".join(state.failed_actions),
            "followup_completed": "|".join(state.followup_completed),
            "state_hash": state_hash(feats),
            "label_generation_method": rec["label_generation_method"],
            "review_status": rec["review_status"],
            **{f"f__{k}": v for k, v in feats.items()},
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "decision_dataset.csv", index=False)

    # ---- provenance / review sheet (one row per label)
    sheet = pd.DataFrame([{
        "trajectory_id": r["trajectory_id"], "case_id": r["case_id"], "variant": r["variant"],
        "decision_step": r["decision_step"],
        "intake": r["state_before_action"]["intake_data"].get("alert_type")
        or r["state_before_action"]["intake_data"].get("complaint_type"),
        "prior_actions": " > ".join(q["action"] + ("[followup]" if q["is_followup"] else "")
                                    + ("[FAILED]" if q["execution_status"] not in ("success", "no_records") else "")
                                    for q in r["state_before_action"]["query_log"]),
        "eligible_actions": "|".join(r["eligible_actions"]),
        "observed_faa_action": r["observed_faa_action"],
        "proposed_action": r["proposed_action"],
        "alternative_acceptable_actions": "|".join(r["alternative_acceptable_actions"]),
        "question": r["question"], "rationale": r["rationale"],
        "supporting_evidence": " || ".join(r["supporting_evidence"]),
        "source_record_refs": "|".join(r["source_record_refs"]),
        "label_generation_method": r["label_generation_method"],
        "review_status": r["review_status"],
        "reviewer_decision (approve/correct)": "",
        "human_approved_action": "",
        "reviewer_notes": "",
    } for r in records])
    sheet.to_csv(OUT / "label_provenance_review_sheet.csv", index=False)

    with (OUT / "trajectories.json").open("w", encoding="utf-8") as fh:
        json.dump({"policy": "rule_policy_v1", "label_status": "provisional_rule_generated",
                   "trajectories": trajectories}, fh, default=str)

    # ---- observed FAA run (kept separate; never a training label)
    faa_rows = replay_faa_alt0000003(store, intake.load("CASE0000009"))
    with (OUT / "faa_observed_ALT0000003.json").open("w", encoding="utf-8") as fh:
        json.dump(faa_rows, fh, indent=1, default=str)

    # ---- dataset summary (Ground_Truth joined OFFLINE for coverage only)
    gt = pd.read_csv(GROUND_TRUTH)
    cases = pd.read_csv(RAW / "Cases.csv")
    m = df.merge(gt[["Case_ID", "is_fraud", "Scenario_ID"]], left_on="case_id", right_on="Case_ID", how="left")
    feature_cols = [c for c in df.columns if c.startswith("f__")]
    dup = df.groupby("state_hash")["label"].agg(["count", "nunique"])
    missing = (df[feature_cols].isna().mean() * 100).round(1)
    summary = {
        "generated_at_seconds": round(time.time() - t0, 1),
        "label_status": "PROVISIONAL rule-generated reference proposals (rule_policy_v1); "
                        "0 human-approved labels",
        "original_cases_in_dataset": int(len(cases)),
        "cases_with_trajectories": int(df["case_id"].nunique()),
        "trajectories": int(df["trajectory_id"].nunique()),
        "trajectories_by_variant": df.groupby("variant")["trajectory_id"].nunique().to_dict(),
        "decision_records": int(len(df)),
        "decision_records_by_variant": df["variant"].value_counts().to_dict(),
        "steps_per_trajectory": df.groupby("trajectory_id").size().describe().round(2).to_dict(),
        "fraud_cases": int(gt.loc[gt.Case_ID.isin(df.case_id), "is_fraud"].eq("Yes").sum()),
        "legitimate_cases": int(gt.loc[gt.Case_ID.isin(df.case_id), "is_fraud"].eq("No").sum()),
        "scenario_coverage_cases": m.groupby("Scenario_ID")["case_id"].nunique().to_dict(),
        "scenario_coverage_records": m["Scenario_ID"].value_counts().to_dict(),
        "examples_per_action": df["label"].value_counts().reindex(ALL_ACTIONS, fill_value=0).to_dict(),
        "actions_never_labelled": [a for a in ALL_ACTIONS if a not in set(df["label"])],
        "records_with_alternatives": int((df["alternatives"] != "").sum()),
        "followup_labels": int(sum(r["is_followup_query"] for r in records)),
        "unique_states": int(df["state_hash"].nunique()),
        "duplicate_state_records": int(len(df) - df["state_hash"].nunique()),
        "duplicate_states_with_conflicting_labels": int((dup["nunique"] > 1).sum()),
        "feature_count": len(feature_cols),
        "features_always_missing_pct_top": missing.sort_values(ascending=False).head(15).to_dict(),
        "mean_missing_feature_pct": float(missing.mean().round(2)),
        "label_provenance_counts": {
            "observed_faa_action (separate file, not used for training)": len(faa_rows),
            **df["label_generation_method"].value_counts().to_dict(),
            "human_approved": 0,
        },
        "excluded_or_invalid_records": excluded,
        "terminal_action_by_scenario": m[m["label"].isin(WORKFLOW_ACTIONS)]
        .groupby(["Scenario_ID", "variant"])["label"].value_counts().unstack(fill_value=0)
        .reset_index().to_dict(orient="records"),
    }
    with (OUT / "dataset_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)

    print(json.dumps({k: summary[k] for k in (
        "cases_with_trajectories", "trajectories", "decision_records", "unique_states",
        "duplicate_state_records", "duplicate_states_with_conflicting_labels", "examples_per_action",
        "actions_never_labelled", "followup_labels", "fraud_cases", "legitimate_cases")}, indent=1))
    print("excluded:", len(excluded), "| time", summary["generated_at_seconds"], "s")


if __name__ == "__main__":
    main()
