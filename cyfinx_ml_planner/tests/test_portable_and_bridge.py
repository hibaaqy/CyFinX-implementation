"""Portable model export and FAA-bridge logic (no FAA code needed: a stand-in FAA class is used)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from planner import ml_pipeline as mp  # noqa: E402
from planner.actions import EVIDENCE_ACTIONS, WORKFLOW_ACTIONS  # noqa: E402
from planner.case_loader import IntakeIndex  # noqa: E402
from planner.evidence_store import EvidenceStore  # noqa: E402
from planner.faa_bridge import ACTION_TABLES, MODES, FAAPlannerBridge  # noqa: E402
from planner.ml_planner import MLPlanner, load_bundle  # noqa: E402
from planner.portable import load_portable  # noqa: E402

PORTABLE = ROOT / "models" / "outcome" / "portable"
TABLES = ["Agent_Retailers", "Authentication_Logs", "Beneficiaries", "Biometric_Logs", "Cases", "Complaints",
          "Customer_Device", "Devices", "Fraud_Alerts", "KYC_records", "Network_Sessions", "Transactions",
          "customers"]


@pytest.fixture(scope="module")
def planner():
    return MLPlanner(load_portable(PORTABLE))


@pytest.fixture(scope="module")
def store():
    return EvidenceStore(ROOT / "data" / "raw")


@pytest.fixture(scope="module")
def intake():
    return IntakeIndex(ROOT / "data" / "raw")


def test_portable_model_matches_joblib_bundle():
    joblib_bundle = load_bundle(ROOT / "models" / "outcome" / "final_model.joblib")
    portable = load_portable(PORTABLE)
    ex = mp.load_examples(ROOT / "data" / "generated" / "trajectories.json", ("provisional_rule_generated",))
    feats = [e["features"] for e in ex[:400]]
    assert np.allclose(mp.predict_full_proba(joblib_bundle, feats), mp.predict_full_proba(portable, feats))
    assert portable["preprocessor"] is None and portable["fast_encoder"] is not None


def test_every_evidence_action_maps_to_real_tables():
    assert set(ACTION_TABLES) == set(EVIDENCE_ACTIONS)
    for tables in ACTION_TABLES.values():
        assert tables and all(t in TABLES for t in tables)


class FakeFAA:
    """Mimics the FraudAnalystAssistant methods the bridge patches."""
    code_retries = 2

    def investigate(self, alert_id, max_steps=12):
        return {"status": "completed", "steps": []}

    def _planning_phase(self, case_context, schemas, previous_steps, step_number):
        return {"selected_lead": "llm lead", "tables_to_inspect": ["Authentication_Logs"],
                "columns_to_retrieve": {"Authentication_Logs": []}}

    def _information_gathering_phase(self, case_context, schemas, previous_steps, plan, step_number):
        return {"evidence_results": {"rows": []}}

    def _analysis_phase(self, case_context, previous_steps, plan, gathering, vision, step_number):
        return {"investigation_decision": "stop", "decision_reason": "llm stop", "next_investigative_lead": None}

    @staticmethod
    def _validate_plan(plan, schemas):
        for t in plan["tables_to_inspect"]:
            assert t in schemas and set(plan["columns_to_retrieve"][t]) <= {c["name"] for c in schemas[t]["columns"]}


def fake_schemas():
    return {t: {"columns": [{"name": "Customer_ID"}, {"name": f"{t}_ID"}]} for t in TABLES}


def test_replace_mode_builds_valid_plan_and_overrides_llm_stop(planner, store, intake):
    bridge = FAAPlannerBridge(planner, store, intake, mode="replace")
    bridge.install(FakeFAA)
    try:
        faa = FakeFAA()
        bridge.start_case("ALT0000001")                        # CASE0000001
        assert "GET_TRANSACTION_DETAILS" in bridge.session.state.completed_actions   # FAA pre-loads the txn
        plan = faa._planning_phase({}, fake_schemas(), [], 1)
        assert plan["ml_planner_action"] in EVIDENCE_ACTIONS
        assert plan["tables_to_inspect"] == ACTION_TABLES[plan["ml_planner_action"]]
        faa._information_gathering_phase({}, fake_schemas(), [], plan, 1)
        assert plan["ml_planner_action"] in bridge.session.state.completed_actions   # shadow state synced
        analysis = faa._analysis_phase({}, [], plan, {}, None, 1)
        # mandatory evidence is still outstanding after one step -> planner overrides the LLM's stop
        assert analysis["investigation_decision"] == "continue"
        assert analysis["llm_original_decision"] == "stop"
        assert bridge.case_extras()["planner_llm_stop_overridden"] == 1
    finally:
        bridge.uninstall(FakeFAA)
    assert FakeFAA._planning_phase.__qualname__ == "FakeFAA._planning_phase"


def test_replace_mode_reaches_a_terminal_decision(planner, store, intake):
    bridge = FAAPlannerBridge(planner, store, intake, mode="replace_retrieval")
    bridge.install(FakeFAA)
    try:
        faa = FakeFAA()
        bridge.start_case("ALT0000001")
        decision = None
        for step in range(1, 12):
            plan = faa._planning_phase({}, fake_schemas(), [], step)
            g = faa._information_gathering_phase({}, fake_schemas(), [], plan, step)
            assert g["code_generation_attempts"] == 0 and "findings" in g["evidence_results"]
            analysis = faa._analysis_phase({}, [], plan, g, None, step)
            if analysis["investigation_decision"] == "stop":
                decision = bridge.trace["terminal"]
                break
        assert decision in WORKFLOW_ACTIONS
        assert len(bridge.session.state.query_log) <= 10
    finally:
        bridge.uninstall(FakeFAA)


def test_advise_mode_injects_advice_and_keeps_llm_plan(planner, store, intake):
    seen = {}

    class AdviseFAA(FakeFAA):
        def _planning_phase(self, case_context, schemas, previous_steps, step_number):
            seen["advice"] = case_context.get("ml_planner_advice")
            return super()._planning_phase(case_context, schemas, previous_steps, step_number)

    bridge = FAAPlannerBridge(planner, store, intake, mode="advise")
    bridge.install(AdviseFAA)
    try:
        bridge.start_case("ALT0000001")
        plan = AdviseFAA()._planning_phase({"alert": {}}, fake_schemas(), [], 1)
        assert plan["selected_lead"] == "llm lead"
        assert seen["advice"]["recommended_next_action"] in EVIDENCE_ACTIONS + WORKFLOW_ACTIONS
        assert len(seen["advice"]["top3"]) == 3
    finally:
        bridge.uninstall(AdviseFAA)


def test_off_mode_patches_nothing(planner, store, intake):
    before = FakeFAA._analysis_phase
    FAAPlannerBridge(planner, store, intake, mode="off").install(FakeFAA)
    assert FakeFAA._analysis_phase is before
    assert MODES == ("off", "advise", "replace", "replace_retrieval")
