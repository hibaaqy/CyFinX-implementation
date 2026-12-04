import json

import pytest

from app.agents.report_generator import ReportGenerator


class FakeModel:
    def __init__(self, responses):
        self.responses = list(responses)

    def generate(self, prompt, max_new_tokens=512):
        return self.responses.pop(0)


def test_rga_preserves_original_evidence_payloads_and_selects_by_id():
    evidence_payload = {
        "table": "Transactions",
        "returned_records": 1,
        "rows": [{"Transaction_ID": "TX1", "Amount": 12500}],
    }
    model = FakeModel([
        "Step 1 examined the linked transaction record.",
        json.dumps({
            "executive_summary": "One linked transaction was retrieved.",
            "confidence": "low",
            "selected_evidence_ids": ["STEP_01_EVIDENCE_01"],
            "fraud_supporting_evidence_ids": [],
            "legitimacy_supporting_evidence_ids": ["STEP_01_EVIDENCE_01"],
            "material_limitations": ["One transaction record alone is inconclusive."],
            "unresolved_questions": ["Is there related activity?"],
        }),
    ])
    generator = ReportGenerator(model)
    reports = generator.generate_reports(
        alert={"Alert_ID": "ALT1"},
        transaction={"Transaction_ID": "TX1"},
        investigation_steps=[{
            "step_number": 1,
            "planning": {"selected_lead": "Inspect transaction"},
            "evidence": {"transaction_query": evidence_payload},
            "analysis": {"investigation_decision": "stop"},
        }],
    )
    assert reports["evidence_manifest"][0]["evidence_id"] == "STEP_01_EVIDENCE_01"
    assert reports["evidence_manifest"][0]["payload"] == evidence_payload
    assert reports["evidence_manifest"][0]["source_record_ids"] == ["TX1"]
    assert "Source record IDs: TX1" in reports["final_report"]
    assert "**Evidence confidence:** Low" in reports["final_report"]
    assert "Is there related activity?" in reports["final_report"]
    assert '"Amount": 12500' in reports["final_report"]
    assert "STEP_01_EVIDENCE_01" in reports["final_report"]


def test_rga_rejects_unknown_evidence_ids():
    with pytest.raises(ValueError, match="unknown IDs"):
        ReportGenerator._validate_selection({
            "executive_summary": "Summary",
            "confidence": "low",
            "selected_evidence_ids": ["NOT_REAL"],
            "fraud_supporting_evidence_ids": [],
            "legitimacy_supporting_evidence_ids": [],
            "material_limitations": [],
            "unresolved_questions": [],
        }, ["STEP_01_EVIDENCE_01"])


def test_rga_does_not_directionally_classify_empty_query_results():
    manifest = [{
        "evidence_id": "STEP_01_EVIDENCE_01",
        "payload": {
            "table": "Network_Sessions",
            "returned_records": 0,
            "rows": [],
        },
    }]
    selection, notes = ReportGenerator._normalize_selection({
        "executive_summary": "No sessions were returned.",
        "confidence": "low",
        "selected_evidence_ids": ["STEP_01_EVIDENCE_01"],
        "fraud_supporting_evidence_ids": ["STEP_01_EVIDENCE_01"],
        "legitimacy_supporting_evidence_ids": [],
        "material_limitations": ["No session rows were returned."],
        "unresolved_questions": ["Does older session history exist?"],
    }, ["STEP_01_EVIDENCE_01"], evidence_manifest=manifest)

    assert selection["selected_evidence_ids"] == ["STEP_01_EVIDENCE_01"]
    assert selection["fraud_supporting_evidence_ids"] == []
    assert any("empty query evidence" in note for note in notes)


def test_rga_summary_guard_blocks_unverified_device_id_and_all_history_claim():
    manifest = [{
        "evidence_id": "STEP_01_EVIDENCE_01",
        "payload": {
            "table": "Network_Sessions",
            "returned_records": 0,
            "rows": [],
            "time_window_applied": {
                "column": "Session_start",
                "anchor": "alert_timestamp",
                "hours_before": 24,
                "from": "2026-10-01 03:49:39",
                "to": "2026-10-02 03:49:39",
            },
        },
    }]
    selection = {
        "executive_summary": (
            "Zero Network_Sessions records exist for Device_ID D00234 "
            "across all time windows."
        ),
        "confidence": "low",
    }
    steps = [{
        "planning": {
            "selected_lead": "Query Network_Sessions for Device_ID D001234 with no time filter."
        },
        "retrieval_request": {"queries": [{
            "table": "Network_Sessions",
            "filters": [{"column": "Device_ID", "operator": "=", "value": "D001234"}],
            "time_window": None,
        }]},
        "evidence": {"sessions": manifest[0]["payload"]},
    }]
    guarded = ReportGenerator._guard_executive_summary(
        selection, manifest, steps,
        {"alert": {"Alert_ID": "ALT0000002"}, "transaction": {"Transaction_ID": "TX000114002"}},
    )

    assert "D001234" in guarded["executive_summary"]
    assert "not independently verified" in guarded["executive_summary"]
    assert "D00234" not in guarded["executive_summary"]
    assert "24-hour pre-alert window" in guarded["executive_summary"]
    assert "older matching records exist" in guarded["executive_summary"]
    assert guarded["confidence"] == "low"
    assert guarded["report_validation_notes"]


def test_rga_summary_guard_accepts_all_history_claim_after_unbounded_empty_query():
    bounded = {
        "table": "Network_Sessions", "query_name": "bounded",
        "returned_records": 0, "rows": [],
        "time_window_applied": {"column": "Session_start", "hours_before": 24},
    }
    unbounded = {
        "table": "Network_Sessions", "query_name": "all_history",
        "returned_records": 0, "rows": [],
    }
    device_link = {
        "table": "Customer_Device", "query_name": "device_link",
        "returned_records": 1,
        "rows": [{
            "Customer_Device_ID": "CD000001", "Customer_ID": "C002322",
            "Device_ID": "D001234", "First_seen": "2026-01-01 00:00:00",
            "Last_seen": "2026-10-01 00:00:00", "Link_status": "active",
        }],
    }
    manifest = [
        {"evidence_id": "STEP_01_EVIDENCE_01", "payload": bounded},
        {"evidence_id": "STEP_02_EVIDENCE_01", "payload": unbounded},
        {"evidence_id": "STEP_03_EVIDENCE_01", "payload": device_link},
    ]
    steps = [
        {
            "retrieval_request": {"queries": [{
                "name": "bounded", "table": "Network_Sessions",
                "filters": [{"column": "Device_ID", "operator": "=", "value": "D001234"}],
                "time_window": {"column": "Session_start", "anchor": "alert_timestamp", "hours_before": 24},
            }]},
            "evidence": {"bounded": bounded},
        },
        {
            "retrieval_request": {"queries": [{
                "name": "all_history", "table": "Network_Sessions",
                "filters": [{"column": "Device_ID", "operator": "=", "value": "D001234"}],
            }]},
            "evidence": {"all_history": unbounded},
        },
        {
            "retrieval_request": {"queries": [{
                "name": "device_link", "table": "Customer_Device",
                "filters": [{"column": "Device_ID", "operator": "=", "value": "D001234"}],
            }]},
            "evidence": {"device_link": device_link},
        },
    ]
    selection = {
        "executive_summary": "No Network_Sessions records exist for Device_ID D001234 across all history.",
        "confidence": "low",
    }
    guarded = ReportGenerator._guard_executive_summary(
        selection, manifest, steps,
        {"alert": {"Alert_ID": "ALT0000002"}},
    )
    assert guarded["executive_summary"] == selection["executive_summary"]
    assert "report_validation_notes" not in guarded
