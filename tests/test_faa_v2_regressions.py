"""Mocked regression tests for problems observed in the previous evaluation.

MOCKED: every test here uses scripted model responses and an in-memory fake
evidence tool built from the SQLAlchemy schema. No operational database and no
Qwen model are used, so these tests verify control flow, validation and
normalisation logic only, not live investigation quality.

Observed problems covered:
- missing columns selected during Planning
- hallucinated Beneficiaries.City
- Customer IDs used as evidence references
- malformed FAA Analysis JSON / failed repair attempts
- stale historical data in velocity analysis (case-time anchoring guidance)
- MPIN authentication treated as identity reverification / legitimacy
- reports dropping unresolved questions and overstating confidence
"""

import json

import pytest

from app.agents.detective_agent import DetectiveAgent
from app.agents.fraud_analyst_assistant import FraudAnalystAssistant
from app.agents.report_generator import ReportGenerator
from app.database.models import Base

SCHEMA = {
    t.name: [
        {"name": c.name, "type": str(c.type), "primary_key": c.primary_key}
        for c in t.columns
    ]
    for t in Base.metadata.sorted_tables
}

ALERT = {
    "Alert_ID": "ALT0000005", "Customer_ID": "C000111",
    "Transaction_ID": "TX000114002", "Alert_timestamp": "2026-05-01 10:22:00",
    "Alert_type": "unusual_cashout_velocity", "Criticality_score": 0.8,
    "Criticality_level": "high", "Alert_source": "rules", "Alert_status": "open",
}
TRANSACTION = {
    "Transaction_ID": "TX000114002", "Customer_ID": "C000111",
    "Session_ID": "SES000900", "Beneficiary_ID": None, "Agent_ID": "AG0001",
    "Receiver_ID": None, "Timestamp": "2026-05-01 10:19:00",
    "Transaction_Type": "cash_out", "Amount": 9000, "Currency": "PKR",
    "Channel": "agent", "Transaction_status": "success",
    "Sender_balance_before": 9800, "Sender_balance_after": 800,
}


class SchemaTool:
    """Fake evidence tool with the real table/column schema (MOCKED)."""

    def __init__(self, evidence=None, alert=None):
        self.evidence = evidence or {
            "window": {"from": "2026-05-01 09:19:00", "to": "2026-05-01 10:22:00"},
            "transactions": {"table": "Transactions", "rows": [
                {"Transaction_ID": "TX000114001", "Customer_ID": "C000111",
                 "Timestamp": "2026-05-01 10:05:00", "Transaction_Type": "cash_in",
                 "Amount": 9500, "Agent_ID": "AG0001", "Session_ID": "SES000900"},
                {"Transaction_ID": "TX000114002", "Customer_ID": "C000111",
                 "Timestamp": "2026-05-01 10:19:00", "Transaction_Type": "cash_out",
                 "Amount": 9000, "Agent_ID": "AG0001", "Session_ID": "SES000900"},
            ]},
            "biometric": {"table": "Biometric_Logs", "rows": [
                {"Biometric_event_ID": "BIO00014497", "Transaction_ID": "TX000114002",
                 "Customer_ID": "C000111", "Result": "success", "Failed_attempts": 0},
            ]},
        }
        self.alert = alert or ALERT
        self.executions = []

    def list_tables(self):
        return sorted(SCHEMA)

    def describe_table(self, table):
        return {"table": table, "columns": SCHEMA[table], "foreign_keys": []}

    def query_evidence(self, table, columns, filters=None, limit=100, **kwargs):
        if table == "Fraud_Alerts":
            return {"table": table, "rows": [dict(self.alert)]}
        return {"table": table, "rows": [dict(TRANSACTION)]}

    def execute_generated_code(self, code, output_dir, timeout_seconds=30,
                               allowed_tables=None, allowed_columns=None):
        self.executions.append({"tables": allowed_tables, "columns": allowed_columns})
        return {"evidence_results": self.evidence, "stdout": "",
                "chart_path": None, "generated_code": code}


class ScriptedModel:
    """Returns scripted responses in order and records prompts (MOCKED)."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate_with_stage(self, stage, prompt, max_new_tokens=512):
        self.calls.append({"stage": stage, "prompt": prompt, "budget": max_new_tokens})
        return self.responses.pop(0)


def plan_json(**overrides):
    plan = {
        "selected_lead": "Measure cash-in/cash-out velocity in the alert session.",
        "reason": "A cash-in followed by cash-out may indicate pass-through movement.",
        "evidence_refs": ["TX000114002"],
        "tables_to_inspect": ["Transactions"],
        "columns_to_retrieve": {"Transactions": ["Amount", "Transaction_Type"]},
        "expected_insight": "Count, intervals and cumulative amount before the alert.",
    }
    plan.update(overrides)
    return json.dumps(plan)


def analysis_json(**overrides):
    analysis = {
        "integrated_assessment": "A cash-in preceded the cash-out by 14 minutes at the same agent.",
        "new_findings": [{
            "finding": "Cash-in TX000114001 preceded cash-out TX000114002 by 14 minutes.",
            "kind": "observation",
            "direction": "fraud_supporting",
            "evidence_refs": ["TX000114001", "TX000114002"],
        }],
        "decision_evidence_refs": ["TX000114002"],
        "unresolved_questions": ["Who was physically present at the agent?"],
        "limitations": [],
        "investigation_decision": "stop",
        "decision_reason": "No further available source is likely to change the assessment.",
        "next_investigative_lead": None,
    }
    analysis.update(overrides)
    return json.dumps(analysis)


def make_faa(model, tool=None, tmp_path=None, **kwargs):
    return FraudAnalystAssistant(
        model_client=model,
        evidence_tool=tool or SchemaTool(),
        step_output_dir=tmp_path or "reports/test_artifacts",
        **kwargs,
    )


# --- Planning ---------------------------------------------------------------

def test_planning_adds_structural_columns_needed_by_information_gathering(tmp_path):
    tool = SchemaTool()
    model = ScriptedModel([plan_json(), "evidence_results = {}", analysis_json()])
    result = make_faa(model, tool, tmp_path).investigate("ALT0000005", faa_only=True)
    columns = result["steps"][0]["planning"]["columns_to_retrieve"]["Transactions"]
    for column in ("Transaction_ID", "Timestamp", "Customer_ID", "Session_ID", "Agent_ID"):
        assert column in columns
    assert tool.executions[0]["columns"]["Transactions"] == columns
    assert "Transactions" in result["steps"][0]["planning"]["auto_added_columns"]


def test_hallucinated_beneficiaries_city_is_rejected_then_repaired(tmp_path):
    bad = plan_json(
        tables_to_inspect=["Beneficiaries"],
        columns_to_retrieve={"Beneficiaries": ["Beneficiary_ID", "City"]},
    )
    good = plan_json(
        tables_to_inspect=["Beneficiaries"],
        columns_to_retrieve={"Beneficiaries": ["Beneficiary_ID", "Beneficiary_added_time"]},
    )
    model = ScriptedModel([bad, good, "evidence_results = {}", analysis_json(
        new_findings=[], decision_evidence_refs=["TX000114002"])])
    result = make_faa(model, tmp_path=tmp_path).investigate("ALT0000005", faa_only=True)
    repair = model.calls[1]
    assert repair["stage"] == "FAA Planning JSON/schema repair"
    assert "do not exist in Beneficiaries: ['City']" in repair["prompt"]
    assert "Beneficiary_added_time" in repair["prompt"]  # real columns listed
    planned = result["steps"][0]["planning"]["columns_to_retrieve"]["Beneficiaries"]
    assert "City" not in planned


def test_customer_id_in_planning_refs_is_dropped_not_cited(tmp_path):
    model = ScriptedModel([
        plan_json(evidence_refs=["C000111", "TX000114002"]),
        "evidence_results = {}",
        analysis_json(),
    ])
    result = make_faa(model, tmp_path=tmp_path).investigate("ALT0000005", faa_only=True)
    plan = result["steps"][0]["planning"]
    assert plan["evidence_refs"] == ["TX000114002"]
    assert plan["dropped_evidence_refs"] == ["C000111"]
    assert plan["json_generation"]["repaired"] is False


# --- Analysis ---------------------------------------------------------------

def test_analysis_drops_customer_id_reference_but_preserves_finding():
    sources = {"TX1": {"table": "Transactions"}}
    result, notes = FraudAnalystAssistant._normalize_analysis_result(json.loads(analysis_json(
        new_findings=[{"finding": "x", "kind": "observation",
                       "direction": "neutral_unresolved",
                       "evidence_refs": ["C000111", "TX1"]}],
        decision_evidence_refs=["TX1"],
    )), sources)
    assert result["new_findings"][0]["evidence_refs"] == ["TX1"]
    assert result["new_findings"][0]["finding"] == "x"
    assert notes
    FraudAnalystAssistant._validate_analysis_result(result, list(sources))


def test_relationship_only_citation_fails_with_specific_explanation():
    sources = {"AUTH1": {"table": "Authentication_Logs"}}
    raw = json.loads(analysis_json(
        new_findings=[{"finding": "Device D1 is shared", "kind": "interpretation",
                       "direction": "fraud_supporting", "evidence_refs": ["D1"]}],
        decision_evidence_refs=["AUTH1"],
    ))
    result, _ = FraudAnalystAssistant._normalize_analysis_result(
        raw, sources, {"Device_ID": ["D1"]})
    with pytest.raises(ValueError, match="Device_ID relationship"):
        FraudAnalystAssistant._validate_analysis_result(
            result, list(sources), {"Device_ID": ["D1"]})


def test_mpin_or_biometric_success_alone_is_not_legitimacy_evidence():
    sources = {
        "AUTH00155867": {"table": "Authentication_Logs"},
        "BIO00014497": {"table": "Biometric_Logs"},
        "TX1": {"table": "Transactions"},
    }
    raw = json.loads(analysis_json(
        new_findings=[
            {"finding": "MPIN login succeeded on the first attempt.",
             "kind": "observation", "direction": "legitimate_supporting",
             "evidence_refs": ["AUTH00155867"]},
            {"finding": "Biometric matched with no failures.",
             "kind": "observation", "direction": "legitimate",
             "evidence_refs": ["BIO00014497"]},
            {"finding": "Transfer to a beneficiary used for months.",
             "kind": "observation", "direction": "legitimate_supporting",
             "evidence_refs": ["TX1"]},
        ],
        decision_evidence_refs=["TX1"],
    ))
    result, notes = FraudAnalystAssistant._normalize_analysis_result(raw, sources)
    directions = [f["direction"] for f in result["new_findings"]]
    assert directions == ["neutral_unresolved", "neutral_unresolved", "legitimate_supporting"]
    assert result["new_findings"][0]["reclassified_from"] == "legitimate_supporting"
    assert "does not by itself establish" in result["new_findings"][0]["interpretation_caution"]


def test_malformed_analysis_json_is_repaired_locally_without_extra_model_call(tmp_path):
    sloppy = analysis_json().replace('"next_investigative_lead": null',
                                     '"next_investigative_lead": None,')
    sloppy = "<think></think>```json\n" + sloppy + "\n```"
    model = ScriptedModel([plan_json(), "evidence_results = {}", sloppy])
    result = make_faa(model, tmp_path=tmp_path).investigate("ALT0000005", faa_only=True)
    analysis = result["steps"][0]["analysis"]
    assert analysis["json_generation"]["model_calls"] == 1
    assert analysis["new_findings"][0]["evidence_refs"] == ["TX000114001", "TX000114002"]


def test_truncated_analysis_json_gets_one_full_budget_concise_repair(tmp_path):
    truncated = analysis_json()[:180]
    model = ScriptedModel([plan_json(), "evidence_results = {}", truncated, analysis_json()])
    faa = make_faa(model, tmp_path=tmp_path)
    result = faa.investigate("ALT0000005", faa_only=True)
    repair = model.calls[3]
    assert repair["stage"] == "FAA Analysis JSON/schema repair"
    assert repair["budget"] == faa.ANALYSIS_MAX_TOKENS
    assert "cut off" in repair["prompt"]
    assert "CITABLE SOURCE RECORD IDS" in repair["prompt"]
    # The repair prompt does not resend the whole investigation context.
    assert "INVESTIGATION CONTEXT" not in repair["prompt"]
    assert result["steps"][0]["analysis"]["json_generation"]["repaired"] is True


def test_failed_repair_still_raises_and_does_not_weaken_validation(tmp_path):
    bad = analysis_json(decision_evidence_refs=["NOT-RETRIEVED"],
                        new_findings=[{"finding": "x", "kind": "observation",
                                       "direction": "fraud_supporting",
                                       "evidence_refs": ["NOT-RETRIEVED"]}])
    model = ScriptedModel([plan_json(), "evidence_results = {}", bad, bad])
    with pytest.raises(ValueError, match="absent from evidence"):
        make_faa(model, tmp_path=tmp_path).investigate("ALT0000005", faa_only=True)


def test_stop_is_not_a_legitimacy_conclusion_and_lead_is_cleared():
    raw = json.loads(analysis_json(next_investigative_lead="null"))
    result, _ = FraudAnalystAssistant._normalize_analysis_result(
        raw, {"TX000114001": {}, "TX000114002": {}})
    assert result["next_investigative_lead"] is None


def test_velocity_prompts_are_case_time_anchored(tmp_path):
    model = ScriptedModel([plan_json(), "evidence_results = {}", analysis_json()])
    make_faa(model, tmp_path=tmp_path).investigate("ALT0000005", faa_only=True)
    planning, code, analysis = (call["prompt"] for call in model.calls)
    assert "ALERT GUIDANCE (cashout_velocity)" in planning
    assert "case_time_anchor" in planning
    assert "shift_timestamp" in code and "Never include records after the alert" in code
    assert "minutes_between" in code
    assert "do not apply an invented threshold" in analysis
    assert "STOP means no further useful evidence" in analysis


def test_history_does_not_resend_raw_evidence_payloads(tmp_path):
    model = ScriptedModel([
        plan_json(), "evidence_results = {}",
        analysis_json(investigation_decision="continue",
                      next_investigative_lead="Review biometric attempts."),
        plan_json(selected_lead="Review biometric attempts.",
                  tables_to_inspect=["Biometric_Logs"],
                  columns_to_retrieve={"Biometric_Logs": ["Result"]}),
        "evidence_results = {}",
        analysis_json(),
    ])
    result = make_faa(model, tmp_path=tmp_path).investigate("ALT0000005", faa_only=True)
    second_planning = model.calls[3]["prompt"]
    assert '"Sender_balance_before":9800' in second_planning  # case transaction
    assert '"Transaction_Type":"cash_in"' not in second_planning  # step-1 payload
    assert "Transactions: 2 rows" in second_planning
    assert len(result["steps"]) == 2


def test_faa_only_mode_skips_reports_and_preserves_open_questions(tmp_path):
    model = ScriptedModel([plan_json(), "evidence_results = {}", analysis_json(
        limitations=["No agent CCTV or presence record exists in the schema."])])
    result = make_faa(model, tmp_path=tmp_path).investigate("ALT0000005", faa_only=True)
    assert result["status"] == "completed_faa_only"
    assert "reports" not in result and "detective_decision" not in result
    assert result["open_questions"] == ["Who was physically present at the agent?"]
    assert result["evidence_limitations"]
    assert result["alert_family"] == "cashout_velocity"
    assert "not a legitimacy or fraud conclusion" in result["message"]


def test_full_mode_requires_report_generator_and_detective(tmp_path):
    with pytest.raises(ValueError, match="required unless faa_only"):
        make_faa(ScriptedModel([]), tmp_path=tmp_path).investigate("ALT0000005")


def test_column_error_hint_names_real_columns():
    schemas = {"Beneficiaries": {"columns": SCHEMA["Beneficiaries"]}}
    plan = {"columns_to_retrieve": {"Beneficiaries": ["Beneficiary_ID"]}}
    hint = FraudAnalystAssistant._column_error_hint(
        ValueError("Column 'City' does not exist in 'Beneficiaries'"), plan, schemas)
    assert "Beneficiaries has no column City" in hint
    hint = FraudAnalystAssistant._column_error_hint(
        ValueError("Column was not selected during Planning: Beneficiaries.Beneficiary_status"),
        plan, schemas)
    assert "exists but was not planned" in hint


# --- Reports and Detective ----------------------------------------------------

def _steps_with(questions, findings, limitations=()):
    return [{
        "step_number": 1,
        "planning": {"selected_lead": "Velocity"},
        "evidence": {"transactions": {"table": "Transactions", "rows": [
            {"Transaction_ID": "TX1", "Customer_ID": "C1", "Session_ID": "S1"}]}},
        "analysis": {
            "integrated_assessment": "a", "new_findings": findings,
            "unresolved_questions": list(questions), "limitations": list(limitations),
            "investigation_decision": "stop", "decision_reason": "r",
        },
    }]


def test_report_preserves_faa_questions_and_caps_overstated_confidence():
    findings = [
        {"finding": "Cash-in then cash-out", "kind": "observation",
         "direction": "fraud_supporting", "evidence_refs": ["TX1"]},
        {"finding": "Same long-used agent", "kind": "interpretation",
         "direction": "legitimate_supporting", "evidence_refs": ["TX1"]},
    ]
    model = ScriptedModel(["Step narrative.", json.dumps({
        "executive_summary": "Suspicious pass-through movement.",
        "confidence": "high",
        "selected_evidence_ids": ["STEP_01_EVIDENCE_01"],
        "fraud_supporting_evidence_ids": ["STEP_01_EVIDENCE_01"],
        "legitimacy_supporting_evidence_ids": [],
        "material_limitations": [],
        "unresolved_questions": [],
    })])
    reports = ReportGenerator(model).generate_reports(
        alert={"Alert_ID": "A"}, transaction={"Transaction_ID": "TX1"},
        investigation_steps=_steps_with(["Who was present?"], findings,
                                        ["No presence record."]),
    )
    final = reports["final_report"]
    assert reports["confidence"] == "medium"
    assert reports["confidence_calibration"]["capped"] is True
    assert "Who was present? (carried forward from FAA Analysis)" in final
    assert "No presence record. (recorded by FAA Analysis)" in final
    assert "### Contradictory Evidence" in final
    assert "[observation]" in final and "[interpretation]" in final
    assert "C1" not in reports["evidence_manifest"][0]["source_record_ids"]
    assert reports["evidence_manifest"][0]["source_record_ids"] == ["TX1"]


def test_neutral_only_findings_cap_confidence_at_low():
    findings = [{"finding": "Record exists", "kind": "observation",
                 "direction": "neutral_unresolved", "evidence_refs": ["TX1"]}]
    model = ScriptedModel(["n", json.dumps({
        "executive_summary": "s", "confidence": "medium",
        "selected_evidence_ids": ["STEP_01_EVIDENCE_01"],
        "fraud_supporting_evidence_ids": [], "legitimacy_supporting_evidence_ids": [],
        "material_limitations": [], "unresolved_questions": [],
    })])
    reports = ReportGenerator(model).generate_reports(
        alert={}, transaction={}, investigation_steps=_steps_with([], findings))
    assert reports["confidence"] == "low"


def test_rga_selection_normalisation_keeps_directional_ids_consistent():
    selection, notes = ReportGenerator._normalize_selection({
        "executive_summary": "s", "confidence": "Medium",
        "selected_evidence_ids": [],
        "fraud_supporting_evidence_ids": ["STEP_01_EVIDENCE_01"],
        "legitimacy_supporting_evidence_ids": [],
        "material_limitations": None, "unresolved_questions": "Open?",
        "extra": 1,
    }, ["STEP_01_EVIDENCE_01"])
    validated = ReportGenerator._validate_selection(selection, ["STEP_01_EVIDENCE_01"])
    assert validated["selected_evidence_ids"] == ["STEP_01_EVIDENCE_01"]
    assert validated["unresolved_questions"] == ["Open?"]
    assert validated["confidence"] == "medium"


def test_detective_confidence_never_exceeds_report_confidence():
    model = ScriptedModel([json.dumps({
        "decision": "fraudulent", "confidence": "high",
        "reasoning": "Pass-through cash movement.",
        "fraud_supporting_evidence": ["STEP_01_EVIDENCE_01: cash-in then cash-out"],
        "legitimacy_supporting_evidence": [],
        "unresolved_questions": ["Who was present?"],
        "limitations": [],
    })])
    result = DetectiveAgent(model).assess("FINAL RGA REPORT text", report_confidence="medium")
    assert result["decision"] == "fraudulent"  # traceable directional support is retained
    assert result["confidence"] == "medium"
    assert result["confidence_calibration"]["capped"] is True


def test_detective_flags_legitimacy_resting_only_on_authentication():
    # v3: judged by structured provenance of the cited IDs, not by wording.
    from app.utils.evidence_provenance import build_provenance_index

    manifest = [{"evidence_id": "STEP_01_EVIDENCE_01", "payload": {
        "table": "Authentication_Logs",
        "rows": [{"Auth_event_ID": "AUTH00155867", "Result": "success"}]}},
        {"evidence_id": "STEP_01_EVIDENCE_02", "payload": {
        "table": "Biometric_Logs",
        "rows": [{"Biometric_event_ID": "BIO00014497", "Result": "success"}]}}]
    provenance = build_provenance_index(manifest)
    model = ScriptedModel([json.dumps({
        "decision": "legitimate", "confidence": "high",
        "reasoning": "Customer authenticated.",
        "fraud_supporting_evidence": [],
        "legitimacy_supporting_evidence": [
            "AUTH00155867: login event", "STEP_01_EVIDENCE_02: matched",
        ],
        "limitations": [],
    })])
    result = DetectiveAgent(model).assess(
        "FINAL RGA REPORT text", report_confidence="high",
        evidence_provenance=provenance)
    assert result["decision"] == "inconclusive"
    assert result["confidence"] == "low"
    assert result["needs_human_review"] is True
    assert "authentication" in result["human_review_reason"]


def test_detective_flags_decision_without_supporting_evidence():
    model = ScriptedModel([json.dumps({
        "decision": "legitimate", "reasoning": "Inconclusive.",
        "fraud_supporting_evidence": ["STEP_01_EVIDENCE_01"],
        "legitimacy_supporting_evidence": [], "limitations": [],
    })])
    result = DetectiveAgent(model).assess("FINAL RGA REPORT text")
    assert result["decision"] == "inconclusive"
    assert result["confidence"] == "low"
    assert result["decision_warnings"]
    assert result["unresolved_questions"] == []
