"""v3.3.2 regression tests reproducing Kaggle run ALT0000003 (v3.3.1).

Observed failure (beneficiary_relationships lead, DeepSeek prefill active):
1. DeepSeek returned a correct two-query request with one lexical defect,
   ``"hours_before": 24,,``. The outer decode failed, duplicate commas were not
   repaired, and the "later object" fallback returned the FIRST NESTED QUERY
   object. The envelope check then rejected it ("required 'queries' key is
   missing") and the second query was silently lost.
2. The Temporal Validator rejected valid repairs for reasons the model could
   never fix: a missing Customer_ID column was reported as "a different
   Customer_ID", and the word "versus" in a non-velocity lead demanded two
   baseline Transactions windows.
3. A specific Beneficiary_ID lookup inherited a 24-hour lower bound, so an
   older beneficiary would have returned zero rows ("not recently added").

All data here is SYNTHETIC (SQLite fixture built from app/database/models.py).
"""

import json
from datetime import datetime

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.agents.fraud_analyst_assistant import _normalise_beneficiary_record_time_scope
from app.database import models
from app.tools import code_execution_tool as tool
from app.utils.model_output import (
    JSONExtractionError,
    extract_json_object,
    generate_validated_json,
)
from app.utils.temporal_validator import validate_temporal_scope

ALERT_TS = "2026-05-01 10:22:00"
ANCHOR = {"alert_timestamp": ALERT_TS, "transaction_timestamp": "2026-05-01 10:19:00",
          "evidence_cutoff": ALERT_TS}

# Shape of the ALT0000003 attempt-1 response (identifiers are synthetic).
ALT3_RAW = (
    '{"queries": [\n'
    '  {"name": "beneficiary_added", "table": "Beneficiaries", "operation": "query",\n'
    '   "columns": ["Beneficiary_ID", "Customer_ID", "Beneficiary_added_time", "Beneficiary_status"],\n'
    '   "filters": [{"column": "Beneficiary_ID", "operator": "=", "value": "B1"}],\n'
    '   "time_window": {"column": "Beneficiary_added_time", "anchor": "alert_timestamp", "hours_before": 24}},\n'
    '  {"name": "prior_transfers", "table": "Transactions", "operation": "query",\n'
    '   "columns": ["Transaction_ID", "Beneficiary_ID", "Timestamp", "Amount"],\n'
    '   "filters": [{"column": "Beneficiary_ID", "operator": "=", "value": "B1"}],\n'
    '   "time_window": {"column": "Timestamp", "anchor": "alert_timestamp", "hours_before": 24,,\n'
    '                   "offset_hours": 0}}\n'
    ']}'
)


# ---------------------------------------------------------------------------
# 1. JSON extraction
# ---------------------------------------------------------------------------
def test_alt3_double_comma_is_repaired_and_both_queries_kept():
    value = extract_json_object(ALT3_RAW)
    assert list(value) == ["queries"]
    assert [q["name"] for q in value["queries"]] == ["beneficiary_added", "prior_transfers"]
    assert value["queries"][1]["time_window"]["hours_before"] == 24


def test_invalid_outer_object_never_returns_nested_query():
    # A defect the lexical repair does not cover (missing comma) must fail
    # extraction, not return the first nested object.
    raw = '{"queries": [{"name": "a", "table": "Beneficiaries" "operation": "query"}, {"name": "b"}]}'
    with pytest.raises(JSONExtractionError):
        extract_json_object(raw)


def test_later_complete_object_after_first_span_is_still_recovered():
    assert extract_json_object('example {not json} answer {"queries": []}') == {"queries": []}


def test_double_comma_inside_string_is_preserved():
    assert extract_json_object('{"note": "a,,b", "n": 1,, "m": 2}') == {"note": "a,,b", "n": 1, "m": 2}


def test_whitespace_separated_duplicate_comma_repaired():
    assert extract_json_object('{"a": [1, , 2], "b": 3}') == {"a": [1, 2], "b": 3}


def test_truncated_json_is_still_not_auto_completed():
    with pytest.raises(JSONExtractionError) as info:
        extract_json_object('{"queries": [{"name": "a", "table": "Beneficiaries",,')
    assert info.value.truncated


def test_alt3_response_accepted_on_first_call_without_repair():
    calls = []

    class Coder:
        def generate_with_stage(self, stage, prompt, max_new_tokens=512, response_prefix=None):
            calls.append(prompt)
            return ALT3_RAW

    def validator(value):
        tool.check_retrieval_request_envelope(value)
        return value

    value, info = generate_validated_json(
        Coder(), "retrieval", "PROMPT", validator=validator,
        output_contract='{"queries": [...]}', max_repair_attempts=2,
        max_new_tokens=512,
    )
    assert len(calls) == 1
    assert len(value["queries"]) == 2
    assert info["attempt_log"][-1]["phase"] == "accepted"


# ---------------------------------------------------------------------------
# 2. Temporal Validator false positives
# ---------------------------------------------------------------------------
def _tx_window():
    return {"column": "Timestamp", "anchor": "alert_timestamp", "hours_before": 24}


def _validate(lead, queries, rows_by_name, **kwargs):
    evidence = {
        name: {
            "rows": rows,
            "source_record_ids": [row.get("Transaction_ID") for row in rows],
            "execution_status": "executed_with_rows" if rows else "executed_empty",
            # What the trusted executor reports for a 24-hour alert-anchored window.
            "time_window_applied": {
                "from": "2026-04-30 10:22:00", "to": ALERT_TS,
                "lower_inclusive": True, "upper_inclusive": True,
            },
        }
        for name, rows in rows_by_name.items()
    }
    log = [
        {"query_name": name, "status": evidence[name]["execution_status"]}
        for name in rows_by_name
    ]
    return validate_temporal_scope(
        retrieval_request={"queries": queries},
        evidence_results=evidence,
        execution_log=log,
        selected_lead=lead,
        alert_timestamp=ALERT_TS,
        case_time_anchor=ANCHOR,
        **kwargs,
    )


TX_QUERY_NO_CUSTOMER = {
    "name": "prior_transfers", "table": "Transactions", "operation": "query",
    "columns": ["Transaction_ID", "Beneficiary_ID", "Timestamp", "Amount"],
    "filters": [{"column": "Beneficiary_ID", "operator": "=", "value": "B1"}],
    "time_window": _tx_window(),
}
TX_ROW_NO_CUSTOMER = {"Transaction_ID": "TX2", "Beneficiary_ID": "B1",
                      "Timestamp": "2026-05-01 10:19:00", "Amount": 1000}


def test_missing_customer_id_column_is_not_a_different_customer():
    result = _validate(
        "Check prior transfers to Beneficiary_ID B1.",
        [TX_QUERY_NO_CUSTOMER], {"prior_transfers": [TX_ROW_NO_CUSTOMER]},
        case_customer_id="C1", case_transaction_id="TX2",
    )
    assert not any("different Customer_ID" in issue for issue in result["issues"]), result["issues"]
    assert result["valid"], result["issues"]


def test_present_different_customer_id_is_still_rejected():
    row = dict(TX_ROW_NO_CUSTOMER, Customer_ID="C7")
    query = dict(TX_QUERY_NO_CUSTOMER, columns=TX_QUERY_NO_CUSTOMER["columns"] + ["Customer_ID"])
    result = _validate(
        "Check prior transfers to Beneficiary_ID B1.",
        [query], {"prior_transfers": [row]},
        case_customer_id="C1", case_transaction_id="TX2",
    )
    assert any("different Customer_ID" in issue for issue in result["issues"])
    assert not result["valid"]


def test_versus_in_non_velocity_lead_does_not_demand_baseline_windows():
    lead = ("Compare the Beneficiary_added_time of B1 versus the alerted transfer "
            "time and check prior transfers to the same Beneficiary_ID.")
    result = _validate(lead, [TX_QUERY_NO_CUSTOMER], {"prior_transfers": [TX_ROW_NO_CUSTOMER]},
                       case_customer_id="C1", case_transaction_id="TX2")
    assert not result["velocity_validation"]["baseline_requested"]
    assert not any("baseline" in issue.lower() for issue in result["issues"]), result["issues"]


def test_velocity_baseline_comparison_still_enforced():
    lead = "Compare transaction velocity in the 24 hours before the alert versus the prior period."
    query = {
        "name": "current", "table": "Transactions", "operation": "query",
        "columns": ["Transaction_ID", "Customer_ID", "Timestamp"],
        "filters": [{"column": "Customer_ID", "operator": "=", "value": "C1"}],
        "time_window": _tx_window(),
    }
    row = {"Transaction_ID": "TX2", "Customer_ID": "C1", "Timestamp": "2026-05-01 10:19:00"}
    result = _validate(lead, [query], {"current": [row]},
                       case_customer_id="C1", case_transaction_id="TX2")
    assert result["velocity_validation"]["baseline_requested"]
    assert "A baseline comparison requires at least two Transactions windows." in result["issues"]


def test_explicit_baseline_without_velocity_still_enforced():
    lead = "Compare the customer's transfer amounts against their baseline."
    query = dict(TX_QUERY_NO_CUSTOMER, name="current")
    result = _validate(lead, [query], {"current": [TX_ROW_NO_CUSTOMER]},
                       case_customer_id="C1", case_transaction_id="TX2")
    assert "A baseline comparison requires at least two Transactions windows." in result["issues"]


def test_post_cutoff_row_still_rejected():
    late = dict(TX_ROW_NO_CUSTOMER, Transaction_ID="TX9", Timestamp="2026-05-01 11:00:00")
    result = _validate("Check prior transfers to Beneficiary_ID B1.",
                       [TX_QUERY_NO_CUSTOMER], {"prior_transfers": [late]},
                       case_customer_id="C1", case_transaction_id="TX2")
    assert not result["valid"]


# ---------------------------------------------------------------------------
# 3. Beneficiary record lookup time scope
# ---------------------------------------------------------------------------
def test_beneficiary_id_lookup_drops_behavioural_lower_bound():
    request = extract_json_object(ALT3_RAW)
    normalized, notes = _normalise_beneficiary_record_time_scope(request)
    beneficiary, transactions = normalized["queries"]
    assert "time_window" not in beneficiary
    assert notes and "upper cutoff" in notes[0]
    # Behavioural Transactions windows are untouched.
    assert transactions["time_window"]["hours_before"] == 24
    # Input is not mutated.
    assert "time_window" in request["queries"][0]


def test_broad_beneficiary_scan_keeps_its_window():
    request = {"queries": [{
        "name": "recent_beneficiaries", "table": "Beneficiaries", "operation": "query",
        "columns": ["Beneficiary_ID", "Beneficiary_added_time"],
        "filters": [{"column": "Customer_ID", "operator": "=", "value": "C1"}],
        "time_window": {"column": "Beneficiary_added_time", "anchor": "alert_timestamp", "hours_before": 24},
    }]}
    normalized, notes = _normalise_beneficiary_record_time_scope(request)
    assert normalized == request
    assert notes == []


def _build_beneficiary_db(path):
    engine = create_engine(f"sqlite:///{path}")
    models.Base.metadata.create_all(engine)
    ts = datetime.fromisoformat
    with Session(engine) as session:
        session.add(models.Customers(
            Customer_ID="C1", Reg_Date=ts("2025-01-01 00:00:00"),
            Acc_Status="active", City="Lahore", Customer_segment="retail",
        ))
        session.flush()
        for bid, added in (("B1", "2026-03-01 09:00:00"),     # 2 months before alert
                           ("B2", "2026-05-02 09:00:00")):    # AFTER the alert
            session.add(models.Beneficiaries(
                Beneficiary_ID=bid, Customer_ID="C1", Beneficiary_customer_ID=None,
                Beneficiary_account="ACC-" + bid, Beneficiary_type="bank",
                Beneficiary_added_time=ts(added), Beneficiary_status="active",
            ))
        session.commit()
    engine.dispose()


def _run_beneficiary_lookup(tmp_path, monkeypatch, beneficiary_id):
    path = tmp_path / "beneficiaries.db"
    _build_beneficiary_db(path)
    monkeypatch.setattr(tool, "OPERATIONAL_DB_PATH", path)
    request = {"queries": [{
        "name": "beneficiary_added", "table": "Beneficiaries", "operation": "query",
        "columns": ["Beneficiary_ID", "Customer_ID", "Beneficiary_added_time"],
        "filters": [{"column": "Beneficiary_ID", "operator": "=", "value": beneficiary_id}],
        "time_window": {"column": "Beneficiary_added_time", "anchor": "alert_timestamp", "hours_before": 24},
    }]}
    normalized, _ = _normalise_beneficiary_record_time_scope(request)
    columns = ["Beneficiary_ID", "Customer_ID", "Beneficiary_added_time"]
    result = tool.execute_retrieval_request(
        normalized, tmp_path,
        allowed_tables=["Beneficiaries"],
        allowed_columns={"Beneficiaries": columns},
        evidence_cutoff=ALERT_TS,
        case_time_anchor=ANCHOR,
    )
    return json.loads(json.dumps(result, default=str))


def _beneficiary_rows(result):
    payload = (result.get("evidence_results") or result.get("results") or {}).get("beneficiary_added", {})
    return payload.get("rows", [])


def test_older_beneficiary_record_is_returned_with_its_added_time(tmp_path, monkeypatch):
    rows = _beneficiary_rows(_run_beneficiary_lookup(tmp_path, monkeypatch, "B1"))
    assert [row["Beneficiary_ID"] for row in rows] == ["B1"]
    assert str(rows[0]["Beneficiary_added_time"]).startswith("2026-03-01")


def test_post_alert_beneficiary_record_is_still_excluded(tmp_path, monkeypatch):
    assert _beneficiary_rows(_run_beneficiary_lookup(tmp_path, monkeypatch, "B2")) == []
