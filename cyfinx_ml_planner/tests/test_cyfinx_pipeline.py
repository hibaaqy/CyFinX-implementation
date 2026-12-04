"""Pytest suite for the CyFinX ML Investigation Planner pipeline.

Requires generated artefacts:  scripts/generate_trajectories.py,
scripts/make_split.py and scripts/train_models.py --labels provisional.
"""
import copy
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from planner import ml_pipeline as mp  # noqa: E402
from planner import reference_policy as policy  # noqa: E402
from planner.action_masking import get_action_mask, get_valid_actions, is_redundant  # noqa: E402
from planner.actions import ALL_ACTIONS, EVIDENCE_ACTIONS, WORKFLOW_ACTIONS  # noqa: E402
from planner.case_loader import IntakeIndex  # noqa: E402
from planner.evidence_store import EvidenceStore  # noqa: E402
from planner.feature_extractor import extract_features  # noqa: E402
from planner.investigation import InvestigationSession  # noqa: E402
from planner.ml_planner import MLPlanner, load_bundle  # noqa: E402
from planner.preprocessing import transform_features  # noqa: E402
from planner.rollout import rollout  # noqa: E402
from planner.state_schema import CaseState  # noqa: E402
from planner.trajectory_generator import generate_case  # noqa: E402
from planner.trajectory_loader import check_for_leakage  # noqa: E402

RAW = ROOT / "data" / "raw"
SPLIT = json.loads((ROOT / "data" / "splits" / "split_manifest.json").read_text())
TIME_COLS = {
    "Transactions": "Timestamp", "Authentication_Logs": "Event_timestamp", "Network_Sessions": "Session_start",
    "Biometric_Logs": "Event_Timestamp", "Beneficiaries": "Beneficiary_added_time",
    "Customer_Device": "First_seen", "Complaints": "Complaint_timestamp", "Fraud_Alerts": "Alert_timestamp",
}


@pytest.fixture(scope="session")
def store():
    return EvidenceStore(RAW)


@pytest.fixture(scope="session")
def intake():
    return IntakeIndex(RAW)


@pytest.fixture(scope="session")
def examples():
    return mp.load_examples(ROOT / "data" / "generated" / "trajectories.json", ("provisional_rule_generated",))


# ------------------------------------------------------------------ splitting
def test_case_based_split_has_no_overlap():
    tr, va, te = (set(SPLIT[k]) for k in ("train_case_ids", "validation_case_ids", "test_case_ids"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert len(tr | va | te) == 210


def test_examples_of_one_case_stay_in_one_partition(examples):
    part = {c: p for p, key in (("train", "train_case_ids"), ("val", "validation_case_ids"),
                                ("test", "test_case_ids")) for c in SPLIT[key]}
    seen = {}
    for e in examples:
        seen.setdefault(e["case_id"], set()).add(part[e["case_id"]])
    assert all(len(v) == 1 for v in seen.values())


def test_related_case_groups_do_not_cross_partitions():
    df = pd.read_csv(ROOT / "data" / "splits" / "split_manifest.csv")
    assert (df.groupby("group")["partition"].nunique() == 1).all()


# ------------------------------------------------------------------ leakage
def test_ground_truth_not_in_runtime_directory(tmp_path):
    assert not (RAW / "Ground_Truth.csv").exists()
    for f in RAW.glob("*.csv"):
        (tmp_path / f.name).write_bytes(f.read_bytes())
    (tmp_path / "Ground_Truth.csv").write_text("Case_ID,is_fraud\n")
    with pytest.raises(RuntimeError):
        EvidenceStore(tmp_path)


def test_feature_names_contain_no_outcome_fields(intake):
    feats = extract_features(intake.load("CASE0000001"))
    banned = ("is_fraud", "fraud_type", "scenario", "ground_truth", "validation_notes", "final_verdict")
    assert not [f for f in feats if any(b in f.lower() for b in banned)]


def test_leakage_checker_rejects_outcome_fields():
    with pytest.raises(ValueError):
        check_for_leakage({"evidence": {"x": {"is_fraud": "Yes"}}})


def test_no_future_evidence_returned(store, intake):
    for cid in ("CASE0000001", "CASE0000013", "CASE0000017", "CASE0000015"):
        state = intake.load(cid)
        anchor = pd.Timestamp(state.intake_data["case_created_timestamp"])
        state.evidence["GET_TRANSACTION_DETAILS"] = store.execute(state, "GET_TRANSACTION_DETAILS")
        state.completed_actions.append("GET_TRANSACTION_DETAILS")
        for action in EVIDENCE_ACTIONS:
            res = store.execute(state, action)
            for rec in res.get("records", []):
                for col in TIME_COLS.values():
                    if rec.get(col):
                        assert pd.Timestamp(rec[col]) <= anchor, (cid, action, col)


def test_states_only_contain_past_evidence(examples):
    for e in examples[:600]:
        st = e["state"]
        assert set(st.evidence) <= set(st.completed_actions)
        assert len(st.query_log) == st.step_count


# ------------------------------------------------------------------ actions & masking
def test_all_labels_are_catalogue_actions(examples):
    assert {e["action"] for e in examples} <= set(ALL_ACTIONS)
    assert len(ALL_ACTIONS) == 14


def test_labels_are_eligible_in_their_state(examples):
    for e in examples:
        assert get_action_mask(e["state"])[e["action"]], e["trajectory_id"]


def test_masking_rules(store, intake):
    state = intake.load("CASE0000013")
    mask = get_action_mask(state)
    assert mask["CHECK_RETAILER_ACTIVITY"] is False          # no Agent_ID known yet
    assert mask["RECOMMEND_REPORT_GENERATION"] is False      # no evidence yet
    assert mask["RECOMMEND_HUMAN_REVIEW"] is True
    s = InvestigationSession(store, state)
    s.execute("GET_TRANSACTION_DETAILS")
    mask = get_action_mask(state)
    assert mask["GET_TRANSACTION_DETAILS"] is False          # already completed
    assert mask["CHECK_RETAILER_ACTIVITY"] is True           # agent now known
    assert mask["RECOMMEND_REPORT_GENERATION"] is True
    s.execute("RECOMMEND_HUMAN_REVIEW")
    assert get_valid_actions(state) == []                    # case no longer active


# ------------------------------------------------------------------ state updates
def test_state_update_after_evidence_retrieval(store, intake):
    state = intake.load("CASE0000001")
    s = InvestigationSession(store, state)
    res = s.execute("CHECK_AUTHENTICATION_LOGS")
    assert state.completed_actions == ["CHECK_AUTHENTICATION_LOGS"]
    assert state.step_count == 1 and len(state.query_log) == 1
    assert state.evidence["CHECK_AUTHENTICATION_LOGS"]["returned_record_count"] == res["returned_record_count"]
    assert set(res["source_record_ids"]) <= set(state.evidence_record_refs)
    f = extract_features(state)
    assert f["done_CHECK_AUTHENTICATION_LOGS"] == 1
    assert f["failed_authentication_events"] is not None


def test_repeated_identical_query_is_refused_but_followup_allowed(store, intake):
    state = intake.load("CASE0000001")
    s = InvestigationSession(store, state)
    s.execute("CHECK_DEVICE_HISTORY")
    assert is_redundant(state, "CHECK_DEVICE_HISTORY")
    with pytest.raises(ValueError):
        s.execute("CHECK_DEVICE_HISTORY")
    # Follow-up with a NEW scope is allowed once when justified.
    s.execute("CHECK_NETWORK_SESSIONS")
    state.followup_available.append("CHECK_NETWORK_SESSIONS")
    assert get_action_mask(state)["CHECK_NETWORK_SESSIONS"] is True
    res = s.execute("CHECK_NETWORK_SESSIONS")
    assert res["applied_scope"] == "extended_30d"
    assert state.completed_actions.count("CHECK_NETWORK_SESSIONS") == 1
    assert get_action_mask(state)["CHECK_NETWORK_SESSIONS"] is False
    with pytest.raises(ValueError):
        state.update_after_action("CHECK_NETWORK_SESSIONS", {}, scope="extended_30d")


def test_empty_evidence_result_is_recorded_explicitly(store):
    state = CaseState(case_id="X", case_source="alert", customer_id="C_DOES_NOT_EXIST",
                      transaction_id=None, intake_data={"case_created_timestamp": "2026-10-05 00:00:00",
                                                        "alert_type": "new_device_activity"})
    s = InvestigationSession(store, state)
    res = s.execute("CHECK_AUTHENTICATION_LOGS")
    assert res["execution_status"] == "no_records" and res["returned_record_count"] == 0
    assert res["applied_scope"] == "default" and res["window_start"] is not None
    # Empty bounded window opens a justified wider-scope follow-up.
    assert "CHECK_AUTHENTICATION_LOGS" in state.followup_available


def test_tool_failure_is_not_treated_as_empty_result(store, intake):
    state = intake.load("CASE0000001")
    s = InvestigationSession(store, state)
    s.execute("CHECK_AUTHENTICATION_LOGS")
    s.execute("CHECK_DEVICE_HISTORY", simulate_failure="schema_validation_error")
    assert "CHECK_DEVICE_HISTORY" in state.failed_actions
    assert "CHECK_DEVICE_HISTORY" not in state.evidence
    # one retry is permitted (replan with verified schema) - not an escalation yet
    assert "CHECK_DEVICE_HISTORY" in state.retry_available
    assert "EVIDENCE_UNAVAILABLE" not in state.review_flags
    s.execute("CHECK_DEVICE_HISTORY", simulate_failure="schema_validation_error")
    assert "CHECK_DEVICE_HISTORY" not in state.retry_available
    assert "EVIDENCE_UNAVAILABLE" in state.review_flags
    assert is_redundant(state, "CHECK_DEVICE_HISTORY")


def test_transient_failure_recovers_on_retry(store, intake):
    state = intake.load("CASE0000001")
    s = InvestigationSession(store, state, failure_plan={"CHECK_DEVICE_HISTORY": "transient"})
    first = s.execute("CHECK_DEVICE_HISTORY")
    assert first["execution_status"] == "schema_validation_error"
    second = s.execute("CHECK_DEVICE_HISTORY")
    assert second["execution_status"] == "success"
    assert "CHECK_DEVICE_HISTORY" in state.completed_actions
    assert "CHECK_DEVICE_HISTORY" not in state.failed_actions


def test_reference_trajectories_vary_with_evidence(store, intake):
    seqs = set()
    for cid in ("CASE0000001", "CASE0000003", "CASE0000005", "CASE0000009", "CASE0000010", "CASE0000013"):
        traj = generate_case(store, intake.load(cid), include_failure_variant=False)[0]
        seqs.add(tuple(r["proposed_action"] for r in traj))
    assert len(seqs) == 6


# ------------------------------------------------------------------ features
def test_missing_feature_values_are_handled(intake):
    bundle = load_bundle(ROOT / "models" / "final_model.joblib")
    state = intake.load("CASE0000002")
    f = extract_features(state)
    assert f["transaction_amount"] is None and f["device_count"] is None
    proba = mp.predict_full_proba(bundle, [f])
    assert proba.shape == (1, 14) and np.isfinite(proba).all()


# ------------------------------------------------------------------ models
@pytest.mark.parametrize("name", mp.MODEL_NAMES)
def test_model_save_load_roundtrip(name, tmp_path, examples):
    b = load_bundle(ROOT / "models" / f"{name}.joblib")
    feats = [e["features"] for e in examples[:20]]
    p1 = mp.predict_full_proba(b, feats)
    joblib.dump(b, tmp_path / "m.joblib")
    p2 = mp.predict_full_proba(joblib.load(tmp_path / "m.joblib"), feats)
    assert np.allclose(p1, p2)
    assert b["label_mapping"] == mp.ID_TO_ACTION
    assert np.allclose(p1.sum(axis=1), 1.0, atol=1e-6)


@pytest.mark.parametrize("name", mp.MODEL_NAMES)
def test_all_four_models_recommend_eligible_actions(name, store, intake):
    planner = MLPlanner(load_bundle(ROOT / "models" / f"{name}.joblib"))
    state = intake.load(SPLIT["test_case_ids"][0])
    rec = planner.recommend(state)
    assert rec["recommended_action"] in rec["eligible_actions"]
    assert rec["selection_type"] == "model"
    assert all(r["action_id"] in ALL_ACTIONS for r in rec["ranked_actions"])


def test_probability_columns_map_to_action_ids():
    b = load_bundle(ROOT / "models" / "xgboost.joblib")
    assert list(b["model"].classes_) == list(range(14))


def test_approved_only_loading_is_default():
    ex = mp.load_examples(ROOT / "data" / "generated" / "trajectories.json")
    assert ex == []  # no human-approved labels exist; provisional must be explicit


# ------------------------------------------------------------------ unseen case demo
def test_unseen_test_case_full_investigation_without_llm(store, intake):
    bundle = load_bundle(ROOT / "models" / "final_model.joblib")
    cid = SPLIT["test_case_ids"][1]
    assert cid not in bundle["train_cases"]
    planner = MLPlanner(bundle)
    out = rollout(store, intake.load(cid),
                  lambda s: (planner.recommend(s)["recommended_action"], planner.recommend(s)["selection_type"]))
    assert out["terminal_action"] in WORKFLOW_ACTIONS
    assert out["evidence_steps"] >= 2
    assert "openai" not in sys.modules and "anthropic" not in sys.modules


# ------------------------------------------------------------------ legacy scripts
LEGACY = ["test_action_masking.py", "test_feature_extractor.py", "test_model_training.py", "test_planner.py",
          "test_preprocessing.py", "test_trajectory_loader.py"]


@pytest.mark.parametrize("script", LEGACY)
def test_legacy_iteration2_scripts_still_pass(script):
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "legacy_iteration2" / script)], cwd=ROOT, capture_output=True, text=True,
                       env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    assert r.returncode == 0, r.stderr[-2000:]


def test_legacy_dataset_pipeline_script():
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "legacy_iteration2" / "test_dataset_pipeline.py"),
                        str(ROOT / "data" / "CyFinX_V3_Final_2500_14_CSVs.zip")], cwd=ROOT, capture_output=True,
                       text=True, env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    assert r.returncode == 0, r.stderr[-2000:]
