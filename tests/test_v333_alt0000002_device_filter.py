"""v3.3.3 regression tests reproducing Kaggle run ALT0000002 on v3.3.2.

Observed: Qwen Planning returned selected_lead="cross_account_device" (the
action ID itself) and selected Customer_Device, Network_Sessions and
Transactions. With no real lead, DeepSeek filtered every table by the known
Device_ID, including Transactions, which has no Device_ID column. The
validator answered "Filter column was not selected during Planning:
Transactions.Device_ID", which reads as a permissions problem, so both repairs
repeated the same request and the case stopped for human review.

All data is the SYNTHETIC shared-device SQLite fixture from the v3.3.1 tests.
"""

import copy
import json

import pytest

from app.agents.fraud_analyst_assistant import (
    FraudAnalystAssistant,
    repair_transactions_device_filter,
)
from app.agents.single_call_fraud_analyst_assistant import StagedFraudAnalystAssistant
from app.tools import code_execution_tool as tool

from test_v331_retrieval_contract import (  # noqa: F401  (pytest fixture import)
    ANALYSIS, PLAN, VALID_REQUEST, QwenStub, SequenceCoder, shared_device_db,
)

TX_COLUMNS = ["Transaction_ID", "Customer_ID", "Session_ID", "Timestamp", "Amount"]

ACTION_ID_LEAD_PLAN = copy.deepcopy(PLAN)
ACTION_ID_LEAD_PLAN["selected_lead"] = "cross_account_device"
ACTION_ID_LEAD_PLAN["tables_to_inspect"] = ["Customer_Device", "Network_Sessions", "Transactions"]
ACTION_ID_LEAD_PLAN["columns_to_retrieve"]["Transactions"] = list(TX_COLUMNS)

FIXED_PLAN = copy.deepcopy(ACTION_ID_LEAD_PLAN)
FIXED_PLAN["selected_lead"] = (
    "Check whether Device_ID D1 is linked to multiple customer accounts in Customer_Device, "
    "list Network_Sessions on D1 and the Transactions of those sessions in the last 24 hours "
    "before the alert."
)

DEVICE_FILTERED_TX = {
    "name": "device_transactions", "operation": "query", "table": "Transactions",
    "columns": list(TX_COLUMNS),
    "filters": [{"column": "Device_ID", "operator": "=", "value": "D1"}],
    "limit": 100,
    "time_window": {"column": "Timestamp", "anchor": "alert_timestamp", "hours_before": 24},
}
OBSERVED_REQUEST = copy.deepcopy(VALID_REQUEST)
OBSERVED_REQUEST["queries"].append(DEVICE_FILTERED_TX)


def _faa(tmp_path, qwen_responses, coder_responses):
    qwen = QwenStub(qwen_responses)
    coder = SequenceCoder(coder_responses)
    faa = StagedFraudAnalystAssistant(model_client=qwen, code_model_client=coder,
                                      step_output_dir=tmp_path / "artifacts", run_id="alt2")
    return faa, qwen, coder


def _schemas(tmp_path):
    faa, _, _ = _faa(tmp_path, [], [])
    return faa._load_schemas()


CASE_CONTEXT = {
    "alert": {"Alert_ID": "ALT-MAD", "Customer_ID": "C1", "Transaction_ID": "TX2"},
    "transaction": {"Transaction_ID": "TX2", "Customer_ID": "C1", "Session_ID": "S1"},
    "relationship_resolution": {"resolved_device_id": "D1", "status": "resolved"},
    "resolved_relationships": {"Network_Sessions": {"rows": [
        {"Session_ID": "S1", "Customer_ID": "C1", "Device_ID": "D1"}]}},
}


# ---------------------------------------------------------------------------
# End-to-end reproduction
# ---------------------------------------------------------------------------
def test_alt2_action_id_lead_is_repaired_and_device_filter_scoped(tmp_path, shared_device_db):
    faa, qwen, coder = _faa(
        tmp_path,
        [json.dumps(ACTION_ID_LEAD_PLAN), json.dumps(FIXED_PLAN), json.dumps(ANALYSIS)],
        [json.dumps(OBSERVED_REQUEST)],
    )
    result = faa.investigate("ALT-MAD", max_steps=1, faa_only=True)
    step = result["steps"][0]

    # Planning: the bare action ID was rejected and repaired by Qwen.
    assert [stage for stage, _ in qwen.prompts][:2] == ["FAA Planning", "FAA Planning JSON/schema repair"]
    assert "is not a lead" in qwen.prompts[1][1]
    assert step["planning"]["selected_lead"] == FIXED_PLAN["selected_lead"]

    # Retrieval: DeepSeek's first answer (with Transactions.Device_ID) is accepted
    # after the trusted repair; no DeepSeek repair call was needed.
    assert len(coder.prompts) == 1
    assert step["retrieval_failure"] is None
    tx_query = next(q for q in step["retrieval_request"]["queries"] if q["table"] == "Transactions")
    assert all(f["column"] != "Device_ID" for f in tx_query["filters"])
    assert any(f["column"] in {"Session_ID", "Customer_ID"} for f in tx_query["filters"])
    notes = json.dumps(step.get("retrieval_generation") or {}) + json.dumps(step)
    assert "Transactions has no Device_ID column" in notes

    tx_rows = step["evidence"]["device_transactions"]["rows"]
    assert {row["Transaction_ID"] for row in tx_rows} <= {"TX2", "TX21", "TX31"}
    assert "TX35" not in {row["Transaction_ID"] for row in tx_rows}      # post-alert excluded
    assert step["temporal_validation"]["valid"] is True
    assert result["status"] == "completed_faa_only"


def test_v332_behaviour_reproduced_without_the_repair(tmp_path, shared_device_db, monkeypatch):
    """Guard: without the repair the observed request still fails with a precise message."""
    import app.agents.fraud_analyst_assistant as faa_module
    monkeypatch.setattr(faa_module, "repair_transactions_device_filter",
                        lambda request, **kwargs: (request, []))
    faa, _, coder = _faa(
        tmp_path, [json.dumps(FIXED_PLAN), json.dumps(ANALYSIS)], [json.dumps(OBSERVED_REQUEST)] * 3,
    )
    result = faa.investigate("ALT-MAD", max_steps=1, faa_only=True)
    error = result["steps"][0]["retrieval_failure"]["error"]
    assert result["status"] == "stopped_for_human_review"
    assert "Transactions has no column Device_ID" in error
    assert "Network_Sessions" in error
    # The repair prompt now tells DeepSeek where Device_ID actually is.
    repair_prompt = [p for s, p in coder.prompts if "repair" in s][0]
    assert "Transactions has no column Device_ID" in repair_prompt


# ---------------------------------------------------------------------------
# Planning lead validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("lead", ["cross_account_device", "CROSS_ACCOUNT_DEVICE", "device_linkage",
                                  "Transactions.Device_ID", "S00142467"])
def test_identifier_only_lead_is_rejected(tmp_path, shared_device_db, lead):
    schemas = _schemas(tmp_path)
    plan = copy.deepcopy(PLAN)
    plan["selected_lead"] = lead
    with pytest.raises(ValueError, match="is not a lead"):
        FraudAnalystAssistant._validate_plan(plan, schemas, ["S1"])


def test_short_real_lead_is_still_accepted(tmp_path, shared_device_db):
    schemas = _schemas(tmp_path)
    plan = copy.deepcopy(PLAN)
    plan["selected_lead"] = "Inspect device D1 links."
    FraudAnalystAssistant._validate_plan(plan, schemas, ["S1"])


# ---------------------------------------------------------------------------
# Deterministic Transactions.Device_ID repair
# ---------------------------------------------------------------------------
def test_verified_device_filter_is_removed_from_transactions(tmp_path, shared_device_db):
    schemas = _schemas(tmp_path)
    request = {"queries": [copy.deepcopy(DEVICE_FILTERED_TX)]}
    repaired, notes = repair_transactions_device_filter(
        request, schemas=schemas, case_context=CASE_CONTEXT, previous_steps=[])
    assert repaired["queries"][0]["filters"] == []
    assert notes and "Transactions has no Device_ID column" in notes[0]
    assert request["queries"][0]["filters"]                 # input not mutated


def test_unverified_device_filter_is_left_for_the_validator(tmp_path, shared_device_db):
    schemas = _schemas(tmp_path)
    query = copy.deepcopy(DEVICE_FILTERED_TX)
    query["filters"][0]["value"] = "D9"                      # not evidenced anywhere
    repaired, notes = repair_transactions_device_filter(
        {"queries": [query]}, schemas=schemas, case_context=CASE_CONTEXT, previous_steps=[])
    assert repaired["queries"][0]["filters"][0]["value"] == "D9"
    assert notes == []


def test_device_filter_on_tables_that_have_device_id_is_untouched(tmp_path, shared_device_db):
    schemas = _schemas(tmp_path)
    request = copy.deepcopy(VALID_REQUEST)
    repaired, notes = repair_transactions_device_filter(
        request, schemas=schemas, case_context=CASE_CONTEXT, previous_steps=[])
    assert repaired == request and notes == []


def test_existing_session_filter_is_kept_when_device_filter_removed(tmp_path, shared_device_db):
    schemas = _schemas(tmp_path)
    query = copy.deepcopy(DEVICE_FILTERED_TX)
    query["filters"].append({"column": "Session_ID", "operator": "=", "value": "S1"})
    repaired, _ = repair_transactions_device_filter(
        {"queries": [query]}, schemas=schemas, case_context=CASE_CONTEXT, previous_steps=[])
    assert repaired["queries"][0]["filters"] == [{"column": "Session_ID", "operator": "=", "value": "S1"}]


def test_nonexistent_column_message_names_where_it_exists(shared_device_db):
    request = {"queries": [copy.deepcopy(DEVICE_FILTERED_TX)]}
    with pytest.raises(ValueError) as info:
        tool.validate_retrieval_request(
            request, allowed_tables=["Transactions"],
            allowed_columns={"Transactions": TX_COLUMNS},
            case_time_anchor={"alert_timestamp": "2026-05-01 10:22:00"},
        )
    message = str(info.value)
    assert "not selected during Planning" in message           # unchanged prefix
    assert "Transactions has no column Device_ID" in message
    assert "Network_Sessions" in message and "Customer_Device" in message
    assert "Session_ID" in message                               # its own allowed columns


def test_selected_but_unplanned_real_column_message_is_unchanged(shared_device_db):
    query = copy.deepcopy(DEVICE_FILTERED_TX)
    query["filters"] = [{"column": "Receiver_ID", "operator": "=", "value": "C9"}]
    with pytest.raises(ValueError) as info:
        tool.validate_retrieval_request(
            {"queries": [query]}, allowed_tables=["Transactions"],
            allowed_columns={"Transactions": TX_COLUMNS},
            case_time_anchor={"alert_timestamp": "2026-05-01 10:22:00"},
        )
    assert str(info.value) == "Filter column was not selected during Planning: Transactions.Receiver_ID"


def test_retrieval_contract_warns_transactions_has_no_device_id():
    from app.agents.fraud_analyst_assistant import _retrieval_output_contract
    assert "Transactions has NO Device_ID column" in _retrieval_output_contract()
