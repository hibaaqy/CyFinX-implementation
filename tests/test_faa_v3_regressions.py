"""MOCKED v3 regressions: scripted model + fake evidence tool (no DB, no Qwen)."""

import json

import pytest

from app.agents.fraud_analyst_assistant import (
    FraudAnalystAssistant,
    _normalise_multi_account_device_time_scope,
)
from app.agents.investigation_playbooks import classify_alert_type, playbook_for_alert
from app.utils.evidence_boundary import EvidenceBoundaryError
from test_faa_v2_regressions import (
    ALERT, ScriptedModel, SchemaTool, analysis_json, make_faa, plan_json,
)


def _long_evidence(n=60, include_after=False):
    rows = [{
        "Transaction_ID": f"TXL{i:04d}", "Customer_ID": "C000111",
        "Timestamp": f"2026-05-01 09:{i % 60:02d}:00", "Transaction_Type": "cash_out",
        "Amount": 10 + i, "Agent_ID": "AG0001", "Session_ID": "SES000900",
    } for i in range(n)]
    if include_after:
        rows.append({"Transaction_ID": "TX_LATE", "Customer_ID": "C000111",
                     "Timestamp": "2026-05-01 11:00:00", "Transaction_Type": "cash_out",
                     "Amount": 99999, "Agent_ID": "AG0001", "Session_ID": "SES000900"})
    return {"transactions": {"table": "Transactions", "limit": 100, "rows": rows}}


def test_fake_tool_without_cutoff_support_still_cannot_leak_post_alert_rows(tmp_path):
    tool = SchemaTool(evidence=_long_evidence(5, include_after=True))
    model = ScriptedModel([plan_json(), "evidence_results = {}", analysis_json(
        new_findings=[], decision_evidence_refs=["TX000114002"])])
    result = make_faa(model, tool, tmp_path).investigate("ALT0000005", faa_only=True)
    step = result["steps"][0]
    ids = [r["Transaction_ID"] for r in step["evidence"]["transactions"]["rows"]]
    assert "TX_LATE" not in ids and len(ids) == 5
    assert step["evidence_boundary"]["sql_level_enforced"] is False
    assert step["evidence_boundary"]["faa_check"]["rows_removed"] == 1
    analysis_prompt = model.calls[2]["prompt"]
    assert "TX_LATE" not in analysis_prompt and "99999" not in analysis_prompt
    assert "TX_LATE" not in step["source_record_ids"]


def test_alert_at_boundary_with_inconsistent_formats(tmp_path):
    alert = dict(ALERT, Alert_timestamp="2026-05-01T15:22:00+05:00")  # 10:22 UTC
    evidence = {"tx": {"table": "Transactions", "rows": [
        {"Transaction_ID": "TX_B", "Timestamp": "2026-05-01 10:21:00"},
        {"Transaction_ID": "TX_AT", "Timestamp": "2026-05-01T10:22:00.000000"},
        {"Transaction_ID": "TX_A", "Timestamp": "2026-05-01T10:23:00Z"},
        {"Transaction_ID": "TX_BAD", "Timestamp": "01/05/2026 09:00"},
    ]}}
    model = ScriptedModel([plan_json(), "evidence_results = {}", analysis_json(
        new_findings=[], decision_evidence_refs=["TX000114002"])])
    result = make_faa(model, SchemaTool(evidence=evidence, alert=alert), tmp_path
                      ).investigate("ALT0000005", faa_only=True)
    kept = [r["Transaction_ID"] for r in result["steps"][0]["evidence"]["tx"]["rows"]]
    assert kept == ["TX_B", "TX_AT"]
    assert result["case_context"]["case_time_anchor"]["evidence_cutoff"] == "2026-05-01 10:22:00"


@pytest.mark.parametrize("bad", ["", None, "01/05/2026 10:22", "yesterday"])
def test_investigation_refuses_alert_without_parseable_timestamp(tmp_path, bad):
    alert = dict(ALERT, Alert_timestamp=bad)
    with pytest.raises(EvidenceBoundaryError):
        make_faa(ScriptedModel([]), SchemaTool(alert=alert), tmp_path
                 ).investigate("ALT0000005", faa_only=True)


def test_alerted_transaction_after_alert_is_flagged_as_data_quality_issue(tmp_path):
    alert = dict(ALERT, Alert_timestamp="2026-05-01 10:00:00")  # before TX 10:19
    model = ScriptedModel([plan_json(), "evidence_results = {}", analysis_json(
        new_findings=[], decision_evidence_refs=["TX000114002"])])
    result = make_faa(model, SchemaTool(evidence={}, alert=alert), tmp_path
                      ).investigate("ALT0000005", faa_only=True)
    assert "data_quality_warning" in result["case_context"]["case_time_anchor"]


def test_long_evidence_reaches_analysis_as_full_data_summary(tmp_path):
    tool = SchemaTool(evidence=_long_evidence(60))
    model = ScriptedModel([plan_json(), "evidence_results = {}", analysis_json(
        new_findings=[{"finding": "60 cash-outs at one agent within an hour.",
                       "kind": "observation", "direction": "fraud_supporting",
                       "evidence_refs": ["TXL0045"]}],
        decision_evidence_refs=["TXL0045"])])
    result = make_faa(model, tool, tmp_path).investigate("ALT0000005", faa_only=True)
    prompt = model.calls[2]["prompt"]
    assert "summary_of_all_rows" in prompt and '"rows_total":60' in prompt
    assert f'"sum":{sum(10 + i for i in range(60))}' in prompt
    assert prompt.count('"Transaction_ID":"TXL') <= 10
    analysis = result["steps"][0]["analysis"]
    # A row not shown in the sample is still a valid, retrieved source record.
    assert analysis["new_findings"][0]["evidence_refs"] == ["TXL0045"]
    assert analysis["evidence_summarization"]["summarized"][0]["rows_total"] == 60
    assert len(result["steps"][0]["evidence"]["transactions"]["rows"]) == 60


@pytest.mark.parametrize("alert_type", [
    "brand_new_rule_xyz", "", "   ", None, 12345, "UNUSUAL-Wallet Activity",
    "suspicious_merchant_category", "ÜNBEKANNT",
])
def test_unknown_alert_categories_use_general_guidance(alert_type):
    assert classify_alert_type(alert_type) == "general"
    guidance = playbook_for_alert(alert_type)
    assert guidance["alert_family"] == "general"
    assert guidance["useful_columns"] == {}
    assert any("authentication" in c for c in guidance["cautions"])


@pytest.mark.parametrize("alert_type, family", [
    ("UNUSUAL-CASHOUT-VELOCITY", "cashout_velocity"),
    ("Identity Reverification Required", "identity_reverification"),
    ("repeated biometric attempts", "biometric"),
])
def test_alert_type_spelling_variants_are_normalised(alert_type, family):
    assert classify_alert_type(alert_type) == family


def test_unknown_alert_category_runs_end_to_end(tmp_path):
    alert = dict(ALERT, Alert_type="never_seen_before_rule")
    model = ScriptedModel([plan_json(), "evidence_results = {}", analysis_json()])
    result = make_faa(model, SchemaTool(alert=alert), tmp_path
                      ).investigate("ALT0000005", faa_only=True)
    assert result["alert_family"] == "general"
    assert "ALERT GUIDANCE (general)" in model.calls[0]["prompt"]
    assert result["status"] == "completed_faa_only"


def _device_request():
    return {
        "queries": [
            {
                "name": "device_links",
                "operation": "query",
                "table": "Customer_Device",
                "columns": [
                    "Customer_Device_ID", "Customer_ID", "Device_ID",
                    "First_seen", "Last_seen", "Link_status",
                ],
                "filters": [
                    {"column": "Device_ID", "operator": "=", "value": "D001234"},
                    {"column": "First_seen", "operator": ">=", "value": "2026-10-01 03:49:39"},
                ],
                "time_window": {
                    "column": "First_seen",
                    "anchor": "alert_timestamp",
                    "hours_before": 24,
                },
                "limit": 100,
            },
            {
                "name": "device_sessions",
                "operation": "query",
                "table": "Network_Sessions",
                "columns": [
                    "Session_ID", "Customer_ID", "Device_ID", "Session_start",
                    "IP_address", "City",
                ],
                "filters": [
                    {"column": "Device_ID", "operator": "=", "value": "D001234"},
                ],
                "time_window": {
                    "column": "Session_start",
                    "anchor": "alert_timestamp",
                    "hours_before": 24,
                },
                "limit": 100,
            },
        ]
    }


def test_multi_account_device_scope_does_not_window_customer_device_links():
    request = _device_request()
    cleaned, notes = _normalise_multi_account_device_time_scope(
        request,
        "Investigate Network_Sessions for Device_ID D001234 within the 24-hour "
        "window before alert, using Customer_Device rows linked to C002322.",
        "multi_account_device",
    )

    device_query = next(q for q in cleaned["queries"] if q["table"] == "Customer_Device")
    session_query = next(q for q in cleaned["queries"] if q["table"] == "Network_Sessions")

    assert "time_window" not in device_query
    assert not any(
        f.get("column") in {"First_seen", "Last_seen"}
        for f in device_query["filters"]
    )
    assert device_query["filters"] == [
        {"column": "Device_ID", "operator": "=", "value": "D001234"}
    ]
    # The session-overlap question remains 24-hour scoped.
    assert session_query["time_window"]["hours_before"] == 24
    assert any("Customer_Device" in note for note in notes)
    # The original model response remains available for debugging.
    assert request["queries"][0]["time_window"]["hours_before"] == 24


def test_multi_account_device_all_session_ids_removes_session_lower_bound():
    request = _device_request()
    cleaned, notes = _normalise_multi_account_device_time_scope(
        request,
        "Query Network_Sessions for all Session_IDs linked to the Device_ID "
        "found in the Customer_Device row for C002322.",
        "multi_account_device",
    )

    session_query = next(q for q in cleaned["queries"] if q["table"] == "Network_Sessions")
    device_query = next(q for q in cleaned["queries"] if q["table"] == "Customer_Device")

    assert "time_window" not in session_query
    assert not any(
        f.get("column") in {"Session_start", "Session_end"}
        for f in session_query["filters"]
    )
    assert "time_window" not in device_query
    assert any("all sessions" in note.lower() or "all session" in note.lower()
               for note in notes)


def test_multi_account_device_scope_does_not_change_other_alert_families():
    request = _device_request()
    cleaned, notes = _normalise_multi_account_device_time_scope(
        request,
        "Query Network_Sessions for all Session_IDs.",
        "account_access",
    )
    assert cleaned == request
    assert notes == []


def test_multi_account_device_network_sessions_defaults_to_24h_without_explicit_scope():
    request = {"queries": [{
        "name": "device_sessions",
        "operation": "query",
        "table": "Network_Sessions",
        "columns": ["Session_ID", "Device_ID", "Session_start"],
        "filters": [{"column": "Device_ID", "operator": "=", "value": "D001234"}],
        "limit": 100,
    }]}
    cleaned, notes = _normalise_multi_account_device_time_scope(
        request, "Check session overlap for the device.", "multi_account_device"
    )
    query = cleaned["queries"][0]
    assert query["time_window"] == {
        "column": "Session_start", "anchor": "alert_timestamp", "hours_before": 24
    }
    assert any("default 24-hour" in note for note in notes)


def test_multi_account_device_network_sessions_preserves_explicit_bounded_window():
    request = _device_request()
    session_query = next(q for q in request["queries"] if q["table"] == "Network_Sessions")
    session_query["time_window"]["hours_before"] = 48
    cleaned, _ = _normalise_multi_account_device_time_scope(
        request,
        "Review session overlap in the last 48 hours before the alert.",
        "multi_account_device",
    )
    query = next(q for q in cleaned["queries"] if q["table"] == "Network_Sessions")
    assert query["time_window"]["hours_before"] == 48


def test_multi_account_device_all_available_history_removes_session_lower_bound():
    request = _device_request()
    cleaned, notes = _normalise_multi_account_device_time_scope(
        request,
        "Review all available pre-alert history for Network_Sessions.",
        "multi_account_device",
    )
    query = next(q for q in cleaned["queries"] if q["table"] == "Network_Sessions")
    assert "time_window" not in query
    assert not any(
        item.get("column") in {"Session_start", "Session_end"}
        for item in query["filters"]
    )
    assert any("all sessions/device history" in note for note in notes)
