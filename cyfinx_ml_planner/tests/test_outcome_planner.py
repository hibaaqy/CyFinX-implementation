"""Tests for the outcome-driven (hybrid) planner components."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from planner import ml_pipeline as mp  # noqa: E402
from planner import outcome_training as ot  # noqa: E402
from planner.case_loader import IntakeIndex  # noqa: E402
from planner.compliance import compliance_status, policy_mask  # noqa: E402
from planner.evidence_store import EvidenceStore  # noqa: E402
from planner.fast_inference import FastEncoder  # noqa: E402
from planner.investigation import InvestigationSession  # noqa: E402
from planner.ml_planner import MLPlanner, load_bundle  # noqa: E402
from planner.outcome_oracle import JUDGE_FEATURES, CaseOracle, EvidenceJudge, load_cache  # noqa: E402
from planner.outcomes import ConcludedCaseOutcomes, GroundTruthOutcomes, concluded_case_record  # noqa: E402
from planner.preprocessing import transform_features  # noqa: E402

RAW = ROOT / "data" / "raw"
SPLIT = json.loads((ROOT / "data" / "splits" / "split_manifest.json").read_text())
OUTCOME_MODELS = ROOT / "models" / "outcome"


@pytest.fixture(scope="session")
def store():
    return EvidenceStore(RAW)


@pytest.fixture(scope="session")
def intake():
    return IntakeIndex(RAW)


@pytest.fixture(scope="session")
def cache():
    return load_cache(ROOT / "data" / "generated" / "evidence_cache.pkl")


@pytest.fixture(scope="session")
def gt():
    return GroundTruthOutcomes(ROOT / "data" / "evaluation_only" / "Ground_Truth.csv")


@pytest.fixture(scope="session")
def judge(cache, gt):
    return EvidenceJudge().fit_cases(cache, SPLIT["train_case_ids"], gt, n_subsets=30)


# ------------------------------------------------------------- fast encoder
@pytest.mark.parametrize("name", mp.MODEL_NAMES)
def test_fast_encoder_matches_sklearn(name):
    b = load_bundle(ROOT / "models" / f"{name}.joblib")
    ex = mp.load_examples(ROOT / "data" / "generated" / "trajectories.json", ("provisional_rule_generated",))
    rows = mp.model_feature_rows([e["features"] for e in ex[:500]], set(b["dropped_features"]))
    a = transform_features(b["preprocessor"], rows)
    f = FastEncoder(b["preprocessor"]).transform(rows)
    assert np.allclose(a, f)


# ------------------------------------------------------------- compliance
def test_report_blocked_until_mandatory_evidence(store, intake):
    st = intake.load("CASE0000001")   # unusual_account_access_activity
    s = InvestigationSession(store, st)
    s.execute("GET_TRANSACTION_DETAILS")
    assert policy_mask(st)["RECOMMEND_REPORT_GENERATION"] is False
    # discretionary escalation also waits for the mandatory evidence packet
    assert policy_mask(st)["RECOMMEND_HUMAN_REVIEW"] is False
    for a in ("CHECK_DEVICE_HISTORY", "CHECK_AUTHENTICATION_LOGS", "CHECK_BENEFICIARY_HISTORY"):
        s.execute(a)
    assert compliance_status(st)["report_allowed"] is True
    assert policy_mask(st)["RECOMMEND_REPORT_GENERATION"] is True
    assert policy_mask(st)["RECOMMEND_HUMAN_REVIEW"] is True


def test_mandatory_escalation_flag_blocks_report(store, intake):
    st = intake.load("CASE0000015")   # cross-agent biometric contradiction
    s = InvestigationSession(store, st)
    s.execute("GET_TRANSACTION_DETAILS")
    s.execute("CHECK_BIOMETRIC_LOGS")
    c = compliance_status(st)
    assert "CONTRADICTORY_BIOMETRIC_AUDIT_TRAIL" in c["escalation_flags"]
    assert c["must_escalate"] and not c["report_allowed"]
    assert policy_mask(st)["RECOMMEND_HUMAN_REVIEW"] is True   # mandatory escalation is immediate


def test_persistent_failure_of_mandatory_evidence_forces_escalation(store, intake):
    st = intake.load("CASE0000001")
    s = InvestigationSession(store, st, failure_plan={"CHECK_DEVICE_HISTORY": "persistent"})
    s.execute("CHECK_DEVICE_HISTORY")
    assert compliance_status(st)["must_escalate"] is False      # retry still possible
    s.execute("CHECK_DEVICE_HISTORY")
    c = compliance_status(st)
    assert ["CHECK_DEVICE_HISTORY"] in c["unsatisfiable_groups"] and c["must_escalate"]


def test_persistent_failure_of_optional_evidence_does_not_force_escalation(store, intake):
    st = intake.load("CASE0000001")
    s = InvestigationSession(store, st, failure_plan={"CHECK_FRAUD_ALERTS": "persistent"})
    s.execute("CHECK_FRAUD_ALERTS")
    s.execute("CHECK_FRAUD_ALERTS")
    assert compliance_status(st)["must_escalate"] is False


# ------------------------------------------------------------- judge / oracle
def test_judge_sees_only_evidence_features():
    from planner.ml_pipeline import INTAKE_FEATURES
    assert not set(JUDGE_FEATURES) & set(INTAKE_FEATURES)
    from planner.actions import EVIDENCE_ACTIONS
    from planner.feature_extractor import _progress_features
    from planner.state_schema import CaseState
    progress = set(_progress_features(CaseState(case_id="x", case_source="alert")))
    order = {f"{p}_{a}" for p in ("done", "observed", "failed") for a in EVIDENCE_ACTIONS}
    order |= {"step_count", "completed_action_count", "failed_action_count"}
    assert not set(JUDGE_FEATURES) & (progress | order)
    assert not [f for f in JUDGE_FEATURES if any(b in f for b in ("scenario", "is_fraud", "fraud_type", "ground"))]


def test_judge_is_uncertain_without_evidence(cache, judge):
    from planner.outcome_oracle import case_blocks
    base, _ = case_blocks(cache["CASE0000001"])
    p = judge.proba([base])[0]
    assert 0.1 < p < 0.9


def test_oracle_never_reports_a_wrong_or_unsupported_conclusion(store, cache, judge, gt):
    for cid in SPLIT["train_case_ids"][:25]:
        o = CaseOracle(cache[cid], judge, gt(cid))
        r = ot.run_rollout(store, ot.initial_state(cache, cid), ot.oracle_chooser(o))
        if r["terminal"] == "RECOMMEND_REPORT_GENERATION":
            p = judge.proba_state(r["state"])
            assert (p >= 0.9) if gt(cid) == "fraud" else (p <= 0.1), cid
            assert compliance_status(r["state"])["report_allowed"]


def test_oracle_labels_are_eligible_and_acceptable(store, cache, judge, gt):
    cid = SPLIT["train_case_ids"][0]
    o = CaseOracle(cache[cid], judge, gt(cid))
    st = ot.initial_state(cache, cid)
    s = InvestigationSession(store, st)
    for _ in range(12):
        m = policy_mask(st)
        lab = o.label(st, m)
        assert m[lab["action"]] and lab["action"] in lab["acceptable"]
        s.execute(lab["action"])
        if lab["action"].startswith("RECOMMEND"):
            break
    assert np.isfinite(o.optimal_cost_from_start())


# ------------------------------------------------------------- outcome sources
def test_concluded_case_source_only_uses_verified_memory(tmp_path):
    p = tmp_path / "cc.jsonl"
    recs = [{"case_id": "A", "final_outcome": "fraud", "analyst_verified": True},
            {"case_id": "B", "final_outcome": "fraud", "analyst_verified": False},
            {"case_id": "C", "final_outcome": "legitimate", "analyst_verified": True, "exclude_from_memory": True}]
    p.write_text("\n".join(json.dumps(r) for r in recs))
    src = ConcludedCaseOutcomes(p)
    assert src("A") == "fraud" and src("B") is None and src("C") is None


def test_concluded_case_record_has_no_planner_verdict(store, intake):
    st = intake.load("CASE0000001")
    InvestigationSession(store, st).execute("CHECK_DEVICE_HISTORY")
    rec = concluded_case_record(st, "investigating", {"model": "x"}, exclude_from_memory=True)
    assert rec["final_outcome"] is None and rec["analyst_verified"] is False and rec["exclude_from_memory"]
    assert rec["trajectory"][0]["action"] == "CHECK_DEVICE_HISTORY"


def test_xgboost_handles_classes_missing_from_training(store, intake):
    ex = mp.load_examples(ROOT / "data" / "generated" / "trajectories.json", ("provisional_rule_generated",))
    sub = [e for e in ex if e["action"] != "CHECK_KYC_RECORDS"][:600]
    b = mp.fit_bundle("xgboost", {"n_estimators": 20, "max_depth": 3}, sub)
    p = mp.predict_full_proba(b, [e["features"] for e in sub[:5]])
    assert p.shape == (5, 14) and np.allclose(p[:, mp.ACTION_TO_ID["CHECK_KYC_RECORDS"]], 0)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-5)


# ------------------------------------------------------------- trained outcome models
needs_models = pytest.mark.skipif(not (OUTCOME_MODELS / "final_model.joblib").exists(),
                                  reason="run scripts/train_outcome_planner.py first")


@needs_models
@pytest.mark.parametrize("name", mp.MODEL_NAMES)
def test_outcome_models_respect_compliance_in_full_investigations(name, store, cache):
    planner = MLPlanner(load_bundle(OUTCOME_MODELS / f"{name}.joblib"))
    for cid in SPLIT["test_case_ids"][:5]:
        r = ot.run_rollout(store, ot.initial_state(cache, cid), ot.planner_chooser(planner))
        assert r["terminal"] in ("RECOMMEND_REPORT_GENERATION", "RECOMMEND_HUMAN_REVIEW")
        if r["terminal"] == "RECOMMEND_REPORT_GENERATION":
            assert compliance_status(r["state"])["report_allowed"]


@needs_models
def test_outcome_final_model_fast_and_never_sees_test_cases():
    b = load_bundle(OUTCOME_MODELS / "final_model.joblib")
    assert b.get("fast_encoder") is not None
    assert not set(b["train_cases"]) & set(SPLIT["test_case_ids"])


def test_every_planner_completes_mandatory_packet_before_discretionary_escalation(store, cache):
    choosers = {"rule": ot.rule_chooser(), "all_evidence": ot.all_evidence_chooser()}
    if (OUTCOME_MODELS / "final_model.joblib").exists():
        choosers["v2"] = ot.planner_chooser(MLPlanner(load_bundle(OUTCOME_MODELS / "final_model.joblib")))
    for name, ch in choosers.items():
        for cid in ("CASE0000017", "CASE0000007", "CASE0000013", "CASE0000003"):
            r = ot.run_rollout(store, ot.initial_state(cache, cid), ch)
            assert r["terminal"] is not None, (name, cid)
            c = compliance_status(r["state"])
            if r["terminal"] == "RECOMMEND_HUMAN_REVIEW" and not c["must_escalate"]:
                assert not c["outstanding_groups"], (name, cid, c["outstanding_groups"])
