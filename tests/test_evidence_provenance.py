"""Structured provenance: authentication alone never establishes legitimacy.

MOCKED: scripted model outputs, no database, no Qwen.
"""

import json

from app.agents.detective_agent import DetectiveAgent
from app.agents.fraud_analyst_assistant import FraudAnalystAssistant
from app.agents.report_generator import ReportGenerator
from app.utils.evidence_provenance import (
    build_provenance_index,
    item_support,
    legitimacy_support,
    requires_identity_provenance,
)

SOURCES = {
    "ALT1": {"table": "Fraud_Alerts"},
    "TX_SUBJECT": {"table": "Transactions"},
    "TX_PRIOR": {"table": "Transactions"},
    "AUTH1": {"table": "Authentication_Logs"},
    "BIO1": {"table": "Biometric_Logs"},
    "KYC1": {"table": "KYC_records"},
    "CD1": {"table": "Customer_Device"},
}
SUBJECTS = {"ALT1", "TX_SUBJECT"}


def test_mixed_auth_and_subject_refs_do_not_support_legitimacy():
    result = legitimacy_support(["AUTH1", "TX_SUBJECT", "ALT1"], SOURCES, SUBJECTS)
    assert result["supports_legitimacy"] is False
    assert result["categories"] == {
        "AUTH1": "authentication", "TX_SUBJECT": "subject", "ALT1": "subject",
    }


def test_mixed_auth_and_independent_refs_can_support_legitimacy():
    result = legitimacy_support(["AUTH1", "TX_PRIOR"], SOURCES, SUBJECTS)
    assert result["supports_legitimacy"] is True
    assert result["independent_refs"] == ["TX_PRIOR"]


def test_identity_legitimacy_requires_kyc_provenance():
    assert not legitimacy_support(
        ["AUTH1", "CD1"], SOURCES, SUBJECTS, require_identity=True
    )["supports_legitimacy"]
    assert legitimacy_support(
        ["AUTH1", "KYC1"], SOURCES, SUBJECTS, require_identity=True
    )["supports_legitimacy"]
    assert requires_identity_provenance("identity_reverification_required")
    assert not requires_identity_provenance("unusual_cashout_velocity")


def _analysis(findings):
    return {
        "integrated_assessment": "a", "new_findings": findings,
        "decision_evidence_refs": ["TX_PRIOR"], "unresolved_questions": [],
        "investigation_decision": "stop", "decision_reason": "r",
        "next_investigative_lead": None,
    }


def test_analysis_relabels_mixed_auth_subject_legitimacy_regardless_of_wording():
    findings = [
        # Wording never mentions authentication; provenance still decides.
        {"finding": "Customer behaved normally for this payment.",
         "kind": "interpretation", "direction": "legitimate_supporting",
         "evidence_refs": ["AUTH1", "TX_SUBJECT"]},
        # Wording mentions MPIN, but cites an independent prior transaction.
        {"finding": "MPIN login; same beneficiary paid last month.",
         "kind": "observation", "direction": "legitimate_supporting",
         "evidence_refs": ["AUTH1", "TX_PRIOR"]},
    ]
    result, _ = FraudAnalystAssistant._normalize_analysis_result(
        _analysis(findings), SOURCES, subjects=SUBJECTS)
    first, second = result["new_findings"]
    assert first["direction"] == "neutral_unresolved"
    assert first["reclassified_from"] == "legitimate_supporting"
    assert first["provenance"]["supports_legitimacy"] is False
    assert second["direction"] == "legitimate_supporting"
    assert second["provenance"]["categories"]["TX_PRIOR"] == "independent"


def test_analysis_identity_alert_requires_kyc_for_legitimacy():
    findings = [{"finding": "Reactivation completed with OTP on a linked device.",
                 "kind": "observation", "direction": "legitimate_supporting",
                 "evidence_refs": ["AUTH1", "CD1"]}]
    result, _ = FraudAnalystAssistant._normalize_analysis_result(
        _analysis(findings), SOURCES, subjects=SUBJECTS, require_identity=True)
    assert result["new_findings"][0]["direction"] == "neutral_unresolved"
    assert "KYC_records" in result["new_findings"][0]["interpretation_caution"]


def test_analysis_relabels_missing_data_as_neutral_not_fraud_supporting():
    finding = {
        "finding": "The alert lacks supporting device linkage data because no session rows were returned.",
        "kind": "interpretation",
        "direction": "fraud_supporting",
        "evidence_refs": ["TX_PRIOR"],
    }
    result, notes = FraudAnalystAssistant._normalize_analysis_result(
        _analysis([finding]), SOURCES, subjects=SUBJECTS
    )
    normalized = result["new_findings"][0]
    assert normalized["direction"] == "neutral_unresolved"
    assert normalized["reclassified_from"] == "fraud_supporting"
    assert "Missing or unavailable records" in normalized["interpretation_caution"]
    assert any("missing-data statement" in note for note in notes)


def _manifest():
    return [
        {"evidence_id": "STEP_01_EVIDENCE_01", "payload": {
            "table": "Authentication_Logs",
            "rows": [{"Auth_event_ID": "AUTH1", "Result": "success"}]}},
        {"evidence_id": "STEP_01_EVIDENCE_02", "payload": {
            "table": "Transactions",
            "rows": [{"Transaction_ID": "TX_SUBJECT", "Amount": 1}]}},
        {"evidence_id": "STEP_02_EVIDENCE_01", "payload": {
            "table": "Transactions",
            "rows": [{"Transaction_ID": "TX_PRIOR", "Amount": 1}]}},
    ]


def _provenance(alert_type="unusual_authenticated_transaction"):
    return build_provenance_index(
        _manifest(),
        alert={"Alert_ID": "ALT1", "Transaction_ID": "TX_SUBJECT", "Alert_type": alert_type},
        transaction={"Transaction_ID": "TX_SUBJECT"},
    )


def test_provenance_index_classifies_step_items_by_their_records():
    index = _provenance()["index"]
    assert index["STEP_01_EVIDENCE_01"]["categories"] == ["authentication"]
    assert index["STEP_01_EVIDENCE_02"]["categories"] == ["subject"]
    assert index["STEP_02_EVIDENCE_01"]["categories"] == ["independent"]
    support = item_support("STEP_01_EVIDENCE_01 and TX_SUBJECT", _provenance())
    assert support["verifiable"] and not support["independent"]


def test_rga_removes_legitimacy_label_from_auth_or_subject_only_items():
    valid = [item["evidence_id"] for item in _manifest()]
    selection, notes = ReportGenerator._normalize_selection({
        "executive_summary": "s", "confidence": "medium",
        "selected_evidence_ids": valid,
        "fraud_supporting_evidence_ids": [],
        "legitimacy_supporting_evidence_ids": valid,
        "material_limitations": [], "unresolved_questions": [],
    }, valid, provenance=_provenance())
    assert selection["legitimacy_supporting_evidence_ids"] == ["STEP_02_EVIDENCE_01"]
    assert set(selection["selected_evidence_ids"]) == set(valid)
    assert any("legitimacy label removed" in note for note in notes)


class _Model:
    def __init__(self, payload):
        self.payload = payload

    def generate(self, prompt, max_new_tokens=512):
        return json.dumps(self.payload)


def _detective(payload, **kwargs):
    return DetectiveAgent(_Model(payload)).assess("FINAL RGA REPORT text", **kwargs)


def _decision(decision, legit=(), fraud=(), confidence="high", questions=()):
    return {"decision": decision, "confidence": confidence, "reasoning": "r",
            "fraud_supporting_evidence": list(fraud),
            "legitimacy_supporting_evidence": list(legit),
            "unresolved_questions": list(questions), "limitations": []}


def test_detective_mixed_auth_and_subject_legitimacy_needs_review():
    result = _detective(
        _decision("legitimate", legit=["STEP_01_EVIDENCE_01 + STEP_01_EVIDENCE_02"]),
        report_confidence="high", evidence_provenance=_provenance())
    assert result["decision"] == "inconclusive"
    assert result["confidence"] == "low"
    assert result["needs_human_review"] is True
    assert "authentication" in result["human_review_reason"]


def test_detective_independent_legitimacy_is_not_flagged():
    result = _detective(
        _decision("legitimate", legit=["STEP_01_EVIDENCE_01; STEP_02_EVIDENCE_01"]),
        report_confidence="high", evidence_provenance=_provenance())
    assert result["confidence"] == "high"
    assert result["needs_human_review"] is False
    assert result["human_review_reason"] is None


def test_detective_abstains_when_no_directional_support_is_cited():
    result = _detective(
        _decision("legitimate", legit=[]),
        report_confidence="low", evidence_provenance=_provenance())
    assert result["decision"] == "inconclusive"
    assert result["proposed_decision"] == "legitimate"
    assert result["needs_human_review"] is True
    assert "no supporting evidence" in result["human_review_reason"].lower()


def test_detective_identity_legitimacy_without_kyc_needs_review():
    result = _detective(
        _decision("legitimate", legit=["STEP_02_EVIDENCE_01"]),
        report_confidence="high",
        evidence_provenance=_provenance("identity_reverification_required"))
    assert result["needs_human_review"] is True
    assert "KYC" in result["human_review_reason"]


def test_detective_fraud_decision_may_cite_authentication_failures():
    result = _detective(
        _decision("fraudulent", fraud=["STEP_01_EVIDENCE_01: repeated failures"]),
        report_confidence="medium", evidence_provenance=_provenance())
    assert result["confidence"] == "medium"
    assert result["needs_human_review"] is False


def test_detective_untraceable_support_needs_review():
    result = _detective(
        _decision("fraudulent", fraud=["Something looked odd"]),
        report_confidence="high", evidence_provenance=_provenance())
    assert result["needs_human_review"] is True
    assert "traceable" in " ".join(result["confidence_calibration"]["reasons"])


def test_detective_low_report_confidence_needs_review_with_reason():
    result = _detective(
        _decision("fraudulent", fraud=["STEP_02_EVIDENCE_01"]),
        report_confidence="low", evidence_provenance=_provenance())
    assert result["needs_human_review"] is True
    assert "report evidence confidence is low" in result["human_review_reason"]


def test_detective_no_longer_uses_wording_heuristics_without_provenance():
    # Without provenance only structural checks apply; "MPIN" wording alone
    # neither triggers nor clears a flag.
    result = _detective(
        _decision("legitimate", legit=["MPIN login succeeded"]),
        report_confidence="high")
    assert result["confidence"] == "high"
    assert result["needs_human_review"] is False
