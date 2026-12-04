"""Integration test with a tiny SYNTHETIC SQLite fixture (not the operational DB).

The schema is created from app/database/models.py and filled with a handful of
invented rows. The real read-only executor, real Planning column closure and
real evidence attribution run end to end; only the model is scripted. This
verifies wiring, not investigation quality on the operational data.
"""

import json
import sqlite3
from datetime import datetime

import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.agents.fraud_analyst_assistant import FraudAnalystAssistant
from app.database import models
from app.tools import code_execution_tool as tool


def _build_fixture_db(path):
    engine = create_engine(f"sqlite:///{path}")
    models.Base.metadata.create_all(engine)
    ts = lambda text: datetime.fromisoformat(text)
    with Session(engine) as session:
        session.add_all([
            models.Customers(Customer_ID="C1", Reg_Date=ts("2025-01-01 00:00:00"),
                             Acc_Status="active", City="Lahore", Customer_segment="retail"),
            models.Devices(Device_ID="D1", Device_type="phone", Device_OS="android",
                           Device_model="M", Device_first_seen=ts("2025-01-01 00:00:00"),
                           Device_last_seen=ts("2026-05-01 10:30:00"), Device_status="active"),
            models.NetworkSessions(Session_ID="S1", Customer_ID="C1", Device_ID="D1",
                                   Session_start=ts("2026-05-01 10:00:00"),
                                   Session_end=ts("2026-05-01 10:40:00"),
                                   IP_address="10.0.0.1", City="Lahore",
                                   Network_type="wifi"),
            models.AgentRetailers(Agent_ID="AG1", Agent_name="A", Agent_location="L",
                                  City="Lahore", Agent_reg_date=ts("2024-01-01 00:00:00"),
                                  Agent_status="active", Agent_type="retail"),
        ])
        session.flush()
        rows = [
            ("TX0", "2026-03-01 09:00:00", "cash_out", 500),   # stale, outside window
            ("TX1", "2026-05-01 10:05:00", "cash_in", 9500),
            ("TX2", "2026-05-01 10:19:00", "cash_out", 9000),  # alerted
            ("TX3", "2026-05-01 11:30:00", "cash_out", 100),   # after the alert
        ]
        session.add(models.Customers(
            Customer_ID="C2", Reg_Date=ts("2025-02-01 00:00:00"),
            Acc_Status="active", City="Karachi", Customer_segment="retail",
        ))
        session.add(models.Beneficiaries(
            Beneficiary_ID="B1", Customer_ID="C1", Beneficiary_customer_ID="C2",
            Beneficiary_account="SYN1234567890", Beneficiary_type="internal",
            Beneficiary_added_time=ts("2026-05-01 09:00:00"),
            Beneficiary_status="active",
        ))
        for tid, when, kind, amount in rows:
            session.add(models.Transactions(
                Transaction_ID=tid, Customer_ID="C1", Session_ID="S1", Agent_ID="AG1",
                Beneficiary_ID="B1" if tid == "TX2" else None,
                Receiver_ID="C2" if tid == "TX2" else None,
                Timestamp=ts(when), Transaction_Type=kind, Amount=amount,
                Currency="PKR", Channel="agent", Transaction_status="success",
                Sender_balance_before=10000, Sender_balance_after=9000,
            ))
        session.flush()
        session.add(models.FraudAlerts(
            Alert_ID="ALT-FIX", Customer_ID="C1", Transaction_ID="TX2",
            Alert_timestamp=ts("2026-05-01 10:22:00"), Alert_type="unusual_cashout_velocity",
            Criticality_score=0.8, Criticality_level="high", Alert_source="rules",
            Alert_status="open",
        ))
        session.commit()
    engine.dispose()


GENERATED_CODE = '''
evidence_results = {}
anchor = "2026-05-01 10:19:00"
lower = shift_timestamp(anchor, hours=-24)
upper = "2026-05-01 10:22:00"
txs = query_evidence(
    table="Transactions",
    columns=["Transaction_ID", "Timestamp", "Transaction_Type", "Amount", "Agent_ID"],
    filters=[
        {"column": "Customer_ID", "operator": "=", "value": "C1"},
        {"column": "Timestamp", "operator": ">=", "value": lower},
        {"column": "Timestamp", "operator": "<=", "value": upper},
    ],
    order_by="Timestamp",
)
times = [row["Timestamp"] for row in txs["rows"]]
agents = set()
for row in txs["rows"]:
    agents.add(row["Agent_ID"])
evidence_results["window"] = {"from": lower, "to": upper}
evidence_results["transactions"] = txs
evidence_results["count"] = len(txs["rows"])
evidence_results["intervals_minutes"] = [
    minutes_between(times[i - 1], times[i]) for i in range(1, len(times))
]
evidence_results["cumulative_amount"] = sum(float(r["Amount"]) for r in txs["rows"])
evidence_results["distinct_agents"] = len(agents)
'''


class ScriptedModel:
    def __init__(self, responses):
        self.responses = list(responses)

    def generate(self, prompt, max_new_tokens=512):
        return self.responses.pop(0)


def test_end_to_end_velocity_step_on_synthetic_fixture(tmp_path, monkeypatch):
    db_path = tmp_path / "fixture.db"
    _build_fixture_db(db_path)
    monkeypatch.setattr(tool, "OPERATIONAL_DB_PATH", db_path)

    plan = {
        "selected_lead": "Cash movement velocity before the alerted cash-out.",
        "reason": "A cash-in shortly before the cash-out may indicate pass-through.",
        "evidence_refs": ["TX2"],
        "tables_to_inspect": ["Transactions"],
        # Deliberately incomplete: Customer_ID/Timestamp/Agent_ID are needed by
        # the code for filtering and are added by Planning column closure.
        "columns_to_retrieve": {"Transactions": ["Transaction_Type", "Amount"]},
        "expected_insight": "Count, intervals and cumulative amount in 24h.",
    }
    analysis = {
        "integrated_assessment": "Cash-in TX1 preceded cash-out TX2 by 14 minutes.",
        "new_findings": [{
            "finding": "TX1 cash-in then TX2 cash-out 14 minutes later, same agent.",
            "kind": "observation", "direction": "fraud_supporting",
            "evidence_refs": ["TX1", "TX2", "C1"],
        }],
        "decision_evidence_refs": ["TX2"],
        "unresolved_questions": ["Who was present at the agent?"],
        "investigation_decision": "stop",
        "decision_reason": "No other available source is likely to change this.",
        "next_investigative_lead": None,
    }
    model = ScriptedModel([json.dumps(plan), GENERATED_CODE, json.dumps(analysis)])
    faa = FraudAnalystAssistant(model_client=model, step_output_dir=tmp_path / "art")
    result = faa.investigate("ALT-FIX", max_steps=2, faa_only=True)

    step = result["steps"][0]
    planned = step["planning"]["columns_to_retrieve"]["Transactions"]
    assert {"Transaction_ID", "Timestamp", "Customer_ID", "Agent_ID"} <= set(planned)
    evidence = step["evidence"]
    ids = [row["Transaction_ID"] for row in evidence["transactions"]["rows"]]
    assert ids == ["TX1", "TX2"]  # stale TX0 and post-alert TX3 excluded
    assert evidence["intervals_minutes"] == [14.0]
    assert evidence["cumulative_amount"] == 18500.0
    assert evidence["distinct_agents"] == 1
    assert step["source_record_ids"] == ["TX1", "TX2"]
    assert "AG1" in step["relationship_identifiers"]["Agent_ID"]
    finding = step["analysis"]["new_findings"][0]
    assert finding["evidence_refs"] == ["TX1", "TX2"]  # Customer_ID removed
    assert step["evidence_boundary"]["sql_level_enforced"] is True
    assert step["evidence_boundary"]["cutoff"] == "2026-05-01 10:22:00"
    assert result["status"] == "completed_faa_only"
    assert result["open_questions"] == ["Who was present at the agent?"]


def test_structured_retrieval_request_uses_readonly_queries_and_alert_window(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "structured_fixture.db"
    _build_fixture_db(db_path)
    monkeypatch.setattr(tool, "OPERATIONAL_DB_PATH", db_path)

    request = {
        "queries": [{
            "name": "recent_customer_transactions",
            "operation": "query",
            "table": "Transactions",
            "columns": [
                "Transaction_ID", "Customer_ID", "Timestamp",
                "Transaction_Type", "Amount",
            ],
            "filters": [
                {"column": "Customer_ID", "operator": "=", "value": "C1"}
            ],
            "order_by": "Timestamp",
            "descending": False,
            "limit": 100,
            "time_window": {
                "column": "Timestamp",
                "anchor": "alert_timestamp",
                "hours_before": 24,
            },
        }]
    }
    allowed_columns = {
        "Transactions": [
            "Transaction_ID", "Customer_ID", "Timestamp",
            "Transaction_Type", "Amount",
        ]
    }
    case_anchor = {
        "transaction_timestamp": "2026-05-01 10:19:00",
        "alert_timestamp": "2026-05-01 10:22:00",
    }

    result = tool.execute_retrieval_request(
        request,
        output_dir=tmp_path / "retrieval_artifacts",
        allowed_tables=["Transactions"],
        allowed_columns=allowed_columns,
        evidence_cutoff="2026-05-01 10:22:00",
        case_time_anchor=case_anchor,
    )

    rows = result["evidence_results"]["recent_customer_transactions"]["rows"]
    assert [row["Transaction_ID"] for row in rows] == ["TX1", "TX2"]
    assert result["evidence_boundary"]["sql_level_enforced"] is True
    assert result["evidence_results"]["recent_customer_transactions"][
        "time_window_applied"
    ]["from"] == "2026-04-30 10:22:00.000000"
    assert result["generated_code"] == ""
    assert (
        tmp_path / "retrieval_artifacts" / "retrieval_request.json"
    ).is_file()


def test_structured_retrieval_repairs_twice_and_enforces_lead_time_scope(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "two_repairs_fixture.db"
    _build_fixture_db(db_path)
    monkeypatch.setattr(tool, "OPERATIONAL_DB_PATH", db_path)

    plan = {
        "selected_lead": (
            "Review the customer's transaction activity in the 24 hours before the alert."
        ),
        "reason": "The transaction sequence may clarify the alerted activity.",
        "evidence_refs": ["TX2"],
        "tables_to_inspect": ["Transactions"],
        "columns_to_retrieve": {
            "Transactions": ["Transaction_ID", "Customer_ID", "Timestamp", "Amount"]
        },
        "expected_insight": "Retrieve recent transactions and their timestamps.",
    }

    def retrieval_response(filters, order_by="Timestamp"):
        return json.dumps({
            "queries": [{
                "name": "recent_transactions",
                "operation": "query",
                "table": "Transactions",
                "columns": ["Transaction_ID", "Customer_ID", "Timestamp", "Amount"],
                "filters": filters,
                "order_by": order_by,
                "descending": False,
                "limit": 50,
            }]
        })

    class ScriptedRetrievalModel:
        def __init__(self, responses):
            self.responses = list(responses)
            self.prompts = []
            self.call_metrics = []

        def generate(self, prompt, max_new_tokens=512):
            self.prompts.append(prompt)
            return self.responses.pop(0)

    retrieval_model = ScriptedRetrievalModel([
        # Repair 1: Receiver_ID is a real Transactions column but was not
        # authorised by Planning.
        retrieval_response([{
            "column": "Receiver_ID", "operator": "=", "value": "C1"
        }]),
        # Repair 2: order_by must be a scalar allowed column, not a list.
        retrieval_response([{
            "column": "Customer_ID", "operator": "=", "value": "C1"
        }], order_by=["Timestamp"]),
        # Final request: valid, but deliberately omits time_window. Python
        # derives and enforces the 24-hour scope from the selected lead.
        retrieval_response([{
            "column": "Customer_ID", "operator": "=", "value": "C1"
        }]),
    ])
    qwen = ScriptedModel([])
    faa = FraudAnalystAssistant(
        model_client=qwen,
        code_model_client=retrieval_model,
        evidence_tool=tool,
        step_output_dir=tmp_path / "two_repair_artifacts",
    )
    case_context = {
        "alert": {"Alert_ID": "ALT-FIX", "Alert_timestamp": "2026-05-01 10:22:00"},
        "transaction": {"Timestamp": "2026-05-01 10:19:00"},
        "case_time_anchor": {
            "transaction_timestamp": "2026-05-01 10:19:00",
            "alert_timestamp": "2026-05-01 10:22:00",
        },
    }
    schemas = {"Transactions": tool.describe_table("Transactions")}

    result = faa._structured_information_gathering_phase(
        case_context, schemas, [], plan, 1
    )

    assert len(retrieval_model.prompts) == 3
    assert result["retrieval_generation"]["repair_attempts"] == 2
    assert result["retrieval_request_attempts"] == 3
    query = result["retrieval_request"]["queries"][0]
    assert query["time_window"] == {
        "column": "Timestamp",
        "anchor": "alert_timestamp",
        "hours_before": 24.0,
    }
    rows = result["evidence_results"]["recent_transactions"]["rows"]
    assert [row["Transaction_ID"] for row in rows] == ["TX1", "TX2"]
    assert result["retrieval_execution_log"][0]["status"] == "executed_with_rows"
    assert result["retrieval_execution_log"][0]["source_record_ids"] == ["TX1", "TX2"]
    assert any("Enforced 24-hour" in note for note in result["retrieval_normalization_notes"])


def test_query_level_sqlite_execution_error_is_sent_back_for_repair(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "execution_repair_fixture.db"
    _build_fixture_db(db_path)
    monkeypatch.setattr(tool, "OPERATIONAL_DB_PATH", db_path)
    original_query = tool.query_evidence
    query_calls = []

    def fail_once_then_execute(*args, **kwargs):
        query_calls.append(True)
        if len(query_calls) == 1:
            raise sqlite3.OperationalError("no such column: simulated_bad_column")
        return original_query(*args, **kwargs)

    monkeypatch.setattr(tool, "query_evidence", fail_once_then_execute)
    plan = {
        "selected_lead": "Review the customer's transaction activity in the 24 hours before the alert.",
        "reason": "Recent activity may change the assessment.",
        "evidence_refs": ["TX2"],
        "tables_to_inspect": ["Transactions"],
        "columns_to_retrieve": {
            "Transactions": ["Transaction_ID", "Customer_ID", "Timestamp"]
        },
        "expected_insight": "Retrieve the customer's recent transactions.",
    }
    valid = json.dumps({"queries": [{
        "name": "recent_transactions",
        "operation": "query",
        "table": "Transactions",
        "columns": ["Transaction_ID", "Customer_ID", "Timestamp"],
        "filters": [{"column": "Customer_ID", "operator": "=", "value": "C1"}],
        "limit": 50,
    }]})

    class ScriptedRetrievalModel:
        def __init__(self):
            self.responses = [valid, valid]
            self.prompts = []

        def generate(self, prompt, max_new_tokens=512):
            self.prompts.append(prompt)
            return self.responses.pop(0)

    retrieval_model = ScriptedRetrievalModel()
    faa = FraudAnalystAssistant(
        model_client=ScriptedModel([]),
        code_model_client=retrieval_model,
        evidence_tool=tool,
        step_output_dir=tmp_path / "execution_repair_artifacts",
    )
    case_context = {
        "alert": {"Alert_ID": "ALT-FIX", "Alert_timestamp": "2026-05-01 10:22:00"},
        "transaction": {"Timestamp": "2026-05-01 10:19:00"},
        "case_time_anchor": {
            "transaction_timestamp": "2026-05-01 10:19:00",
            "alert_timestamp": "2026-05-01 10:22:00",
        },
    }
    result = faa._structured_information_gathering_phase(
        case_context, {"Transactions": tool.describe_table("Transactions")},
        [], plan, 1,
    )

    assert len(retrieval_model.prompts) == 2
    assert "simulated_bad_column" in retrieval_model.prompts[1]
    assert result["retrieval_generation"]["repair_attempts"] == 1
    assert len(query_calls) == 2
    assert result["evidence_results"]["recent_transactions"]["execution_status"] == "executed_with_rows"


def test_retrieval_failure_after_two_repairs_stops_for_human_review(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "safe_stop_fixture.db"
    _build_fixture_db(db_path)
    monkeypatch.setattr(tool, "OPERATIONAL_DB_PATH", db_path)

    plan = {
        "selected_lead": "Review Transactions for activity in the last 24 hours.",
        "reason": "Recent activity may change the assessment.",
        "evidence_refs": ["TX2"],
        "tables_to_inspect": ["Transactions"],
        "columns_to_retrieve": {
            "Transactions": ["Transaction_ID", "Customer_ID", "Timestamp"]
        },
        "expected_insight": "Retrieve recent transaction activity.",
    }
    bad_request = json.dumps({"queries": [{
        "name": "bad_query",
        "operation": "query",
        "table": "Transactions",
        "columns": ["Transaction_ID", "Customer_ID", "Timestamp"],
        "filters": [{"column": "Ground_Truth", "operator": "=", "value": "fraud"}],
        "limit": 20,
    }]})

    class ScriptedModel:
        def __init__(self, responses):
            self.responses = list(responses)
            self.prompts = []

        def generate(self, prompt, max_new_tokens=512):
            self.prompts.append(prompt)
            return self.responses.pop(0)

    qwen = ScriptedModel([json.dumps(plan)])
    deepseek = ScriptedModel([bad_request, bad_request, bad_request])
    faa = FraudAnalystAssistant(
        model_client=qwen,
        code_model_client=deepseek,
        evidence_tool=tool,
        step_output_dir=tmp_path / "safe_stop_artifacts",
    )

    result = faa.investigate("ALT-FIX", max_steps=3, faa_only=True)

    assert result["status"] == "stopped_for_human_review"
    assert result["stop_reason"] == "deterministic_retrieval_failure"
    assert result["needs_human_review"] is True
    assert "reports" not in result and "detective_decision" not in result
    step = result["steps"][0]
    assert step["retrieval_failure"]["repair_attempts"] == 2
    assert step["retrieval_request_attempts"] == 3
    assert step["evidence"] == {}
    assert step["analysis"]["decision_source"] == "deterministic_retrieval_failure_guard"
    assert "zero-row result" in step["analysis"]["integrated_assessment"]


def test_readonly_retrieval_cache_reuses_empty_result_and_marks_it_explicitly(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "retrieval_cache_fixture.db"
    _build_fixture_db(db_path)
    monkeypatch.setattr(tool, "OPERATIONAL_DB_PATH", db_path)
    connect_calls = []
    original_connect = tool.connect_readonly

    def counted_connect():
        connect_calls.append(True)
        return original_connect()

    monkeypatch.setattr(tool, "connect_readonly", counted_connect)
    cache = {}
    allowed_columns = {
        "Transactions": ["Transaction_ID", "Customer_ID", "Timestamp"]
    }
    case_anchor = {
        "transaction_timestamp": "2026-05-01 10:19:00",
        "alert_timestamp": "2026-05-01 10:22:00",
    }

    def query(name, customer_id):
        return {
            "name": name,
            "operation": "query",
            "table": "Transactions",
            "columns": ["Transaction_ID", "Customer_ID", "Timestamp"],
            "filters": [{"column": "Customer_ID", "operator": "=", "value": customer_id}],
            "limit": 20,
        }

    first = tool.execute_retrieval_request(
        {"queries": [
            query("empty_first", "C-NOT-FOUND"),
            query("existing_customer", "C1"),
        ]}, tmp_path / "cache_first",
        allowed_tables=["Transactions"], allowed_columns=allowed_columns,
        evidence_cutoff="2026-05-01 10:22:00", case_time_anchor=case_anchor,
        query_cache=cache,
    )
    second = tool.execute_retrieval_request(
        {"queries": [query("empty_second", "C-NOT-FOUND")]}, tmp_path / "cache_second",
        allowed_tables=["Transactions"], allowed_columns=allowed_columns,
        evidence_cutoff="2026-05-01 10:22:00", case_time_anchor=case_anchor,
        query_cache=cache,
    )

    assert first["evidence_results"]["empty_first"]["execution_status"] == "executed_empty"
    assert second["evidence_results"]["empty_second"]["execution_status"] == "reused_cached_empty"
    assert first["retrieval_execution_log"][0]["status"] == "executed_empty"
    assert second["retrieval_execution_log"][0]["cache_hit"] is True
    assert first["query_cache_misses"] == 2
    assert second["query_cache_hits"] == 1
    assert len(connect_calls) == 1  # the second, cached call opens no connection


def test_transaction_relative_time_window_ends_at_transaction_not_alert(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "transaction_anchor_fixture.db"
    _build_fixture_db(db_path)
    engine = create_engine(f"sqlite:///{db_path}")
    with Session(engine) as session:
        session.add(models.Transactions(
            Transaction_ID="TX4", Customer_ID="C1", Session_ID="S1", Agent_ID="AG1",
            Timestamp=datetime.fromisoformat("2026-05-01 10:20:00"),
            Transaction_Type="cash_in", Amount=100, Currency="PKR", Channel="agent",
            Transaction_status="success", Sender_balance_before=9000,
            Sender_balance_after=8900,
        ))
        session.commit()
    engine.dispose()
    monkeypatch.setattr(tool, "OPERATIONAL_DB_PATH", db_path)

    result = tool.execute_retrieval_request(
        {"queries": [{
            "name": "before_transaction",
            "operation": "query",
            "table": "Transactions",
            "columns": ["Transaction_ID", "Customer_ID", "Timestamp"],
            "filters": [{"column": "Customer_ID", "operator": "=", "value": "C1"}],
            "limit": 50,
            "time_window": {
                "column": "Timestamp",
                "anchor": "transaction_timestamp",
                "hours_before": 24,
            },
        }]},
        tmp_path / "transaction_anchor_artifacts",
        allowed_tables=["Transactions"],
        allowed_columns={
            "Transactions": ["Transaction_ID", "Customer_ID", "Timestamp"]
        },
        evidence_cutoff="2026-05-01 10:22:00",
        case_time_anchor={
            "transaction_timestamp": "2026-05-01 10:19:00",
            "alert_timestamp": "2026-05-01 10:22:00",
        },
    )

    rows = result["evidence_results"]["before_transaction"]["rows"]
    assert [row["Transaction_ID"] for row in rows] == ["TX1", "TX2"]
    window = result["retrieval_execution_log"][0]["time_window_applied"]
    assert window["anchor"] == "transaction_timestamp"
    assert window["to"] == "2026-05-01 10:19:00.000000"
    assert window["alert_cutoff"] == "2026-05-01 10:22:00"


def test_database_lock_is_not_sent_back_as_a_model_repair(tmp_path, monkeypatch):
    db_path = tmp_path / "database_lock_fixture.db"
    _build_fixture_db(db_path)
    monkeypatch.setattr(tool, "OPERATIONAL_DB_PATH", db_path)

    def locked_query(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(tool, "query_evidence", locked_query)
    request = {"queries": [{
        "name": "recent_transactions",
        "operation": "query",
        "table": "Transactions",
        "columns": ["Transaction_ID", "Customer_ID", "Timestamp"],
        "filters": [{"column": "Customer_ID", "operator": "=", "value": "C1"}],
        "limit": 20,
    }]}
    with pytest.raises(tool.RetrievalInfrastructureError, match="database is locked"):
        tool.execute_retrieval_request(
            request, tmp_path / "database_lock_artifacts",
            allowed_tables=["Transactions"],
            allowed_columns={
                "Transactions": ["Transaction_ID", "Customer_ID", "Timestamp"]
            },
            evidence_cutoff="2026-05-01 10:22:00",
            case_time_anchor={
                "transaction_timestamp": "2026-05-01 10:19:00",
                "alert_timestamp": "2026-05-01 10:22:00",
            },
        )


def test_operational_schema_and_foreign_keys_are_cached_between_alerts(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "schema_cache_fixture.db"
    _build_fixture_db(db_path)
    monkeypatch.setattr(tool, "OPERATIONAL_DB_PATH", db_path)

    first = FraudAnalystAssistant(
        model_client=ScriptedModel([]), evidence_tool=tool,
        step_output_dir=tmp_path / "schema_cache_a",
    )
    second = FraudAnalystAssistant(
        model_client=ScriptedModel([]), evidence_tool=tool,
        step_output_dir=tmp_path / "schema_cache_b",
    )

    first_schemas = first._load_schemas()
    second_schemas = second._load_schemas()

    assert first.schema_cache_hit is False
    assert second.schema_cache_hit is True
    assert first.schema_table_count == second.schema_table_count == len(second_schemas)
    assert first_schemas["Transactions"]["foreign_keys"] == second_schemas["Transactions"]["foreign_keys"]


def test_structured_retrieval_rejects_list_order_by_and_unplanned_columns():
    allowed_columns = {
        "Transactions": ["Transaction_ID", "Customer_ID", "Timestamp"]
    }
    base = {
        "queries": [{
            "name": "recent",
            "operation": "query",
            "table": "Transactions",
            "columns": ["Transaction_ID", "Customer_ID", "Timestamp"],
            "filters": [],
            "order_by": ["Timestamp"],
            "limit": 50,
        }]
    }
    with pytest.raises(ValueError, match="order_by"):
        tool.validate_retrieval_request(
            base,
            allowed_tables=["Transactions"],
            allowed_columns=allowed_columns,
        )

    bad_column = {
        "queries": [{
            "name": "recent",
            "operation": "query",
            "table": "Transactions",
            "columns": ["Transaction_ID", "Customer_ID", "Timestamp"],
            "filters": [{
                "column": "Ground_Truth",
                "operator": "=",
                "value": "fraud",
            }],
            "limit": 50,
        }]
    }
    with pytest.raises(ValueError, match="not selected during Planning"):
        tool.validate_retrieval_request(
            bad_column,
            allowed_tables=["Transactions"],
            allowed_columns=allowed_columns,
        )


def test_faa_routes_retrieval_json_to_separate_model_and_keeps_qwen_for_reasoning(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "two_model_fixture.db"
    _build_fixture_db(db_path)
    monkeypatch.setattr(tool, "OPERATIONAL_DB_PATH", db_path)

    plan = {
        "selected_lead": "Review the customer's transaction activity in the 24 hours before the alert.",
        "reason": "Recent activity may establish the sequence around the alerted transaction.",
        "evidence_refs": ["TX2"],
        "tables_to_inspect": ["Transactions"],
        "columns_to_retrieve": {
            "Transactions": [
                "Transaction_ID", "Customer_ID", "Timestamp",
                "Transaction_Type", "Amount",
            ]
        },
        "expected_insight": "Retrieve the customer's recent transactions and timing.",
    }
    retrieval_spec = {
        "queries": [{
            "name": "recent_transactions",
            "operation": "query",
            "table": "Transactions",
            "columns": [
                "Transaction_ID", "Customer_ID", "Timestamp",
                "Transaction_Type", "Amount",
            ],
            "filters": [
                {"column": "Customer_ID", "operator": "=", "value": "C1"}
            ],
            "order_by": "Timestamp",
            "descending": False,
            "limit": 100,
            "time_window": {
                "column": "Timestamp",
                "anchor": "alert_timestamp",
                "hours_before": 24,
            },
        }]
    }
    analysis = {
        "integrated_assessment": "The two transactions occurred before the alert.",
        "new_findings": [{
            "finding": "TX1 cash-in preceded TX2 cash-out by 14 minutes.",
            "kind": "observation",
            "direction": "fraud_supporting",
            "evidence_refs": ["TX1", "TX2"],
        }],
        "decision_evidence_refs": ["TX1", "TX2"],
        "unresolved_questions": [],
        "investigation_decision": "stop",
        "decision_reason": "The requested transaction sequence has been retrieved.",
        "next_investigative_lead": None,
    }

    class ScriptedModel:
        def __init__(self, responses):
            self.responses = list(responses)
            self.prompts = []

        def generate(self, prompt, max_new_tokens=512):
            self.prompts.append(prompt)
            return self.responses.pop(0)

    qwen = ScriptedModel([json.dumps(plan), json.dumps(analysis)])
    retrieval_model = ScriptedModel([json.dumps(retrieval_spec)])

    faa = FraudAnalystAssistant(
        model_client=qwen,
        code_model_client=retrieval_model,
        step_output_dir=tmp_path / "artifacts",
    )
    result = faa.investigate("ALT-FIX", max_steps=1, faa_only=True)

    step = result["steps"][0]
    assert result["status"] == "completed_faa_only"
    assert len(qwen.prompts) == 2  # Planning and Analysis only.
    assert len(retrieval_model.prompts) == 1  # Retrieval specification only.
    assert step["generated_code"] == ""
    assert step["retrieval_request"]["queries"][0]["name"] == "recent_transactions"
    assert step["evidence_boundary"]["sql_level_enforced"] is True
    assert step["source_record_ids"] == ["TX1", "TX2"]



def test_beneficiary_receiver_alias_is_normalized_and_retrieved_end_to_end(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "beneficiary_receiver_alias.db"
    _build_fixture_db(db_path)
    monkeypatch.setattr(tool, "OPERATIONAL_DB_PATH", db_path)

    plan = {
        "selected_lead": (
            "Investigate Beneficiaries linked to Receiver_ID 'C2' and check status."
        ),
        "reason": "The receiver may be a saved internal beneficiary of the sender.",
        "evidence_refs": ["TX2"],
        "tables_to_inspect": ["Beneficiaries"],
        "columns_to_retrieve": {
            "Beneficiaries": ["Beneficiary_ID", "Beneficiary_status"]
        },
        "expected_insight": "Determine whether the receiver is a saved beneficiary and its status.",
    }
    retrieval_spec = {
        "queries": [{
            "name": "receiver_beneficiary",
            "operation": "query",
            "table": "Beneficiaries",
            "columns": ["Beneficiary_ID", "Beneficiary_status"],
            # Deliberately reproduce the model's invalid alias. The deterministic
            # normalizer must map it to Beneficiary_customer_ID before validation.
            "filters": [{
                "column": "Receiver_ID", "operator": "=", "value": "C2"
            }],
            "limit": 20,
        }]
    }
    analysis = {
        "integrated_assessment": "The receiver matches an active saved beneficiary.",
        "new_findings": [{
            "finding": "The receiver is recorded as an active beneficiary of the sender.",
            "kind": "observation",
            "direction": "neutral_unresolved",
            "evidence_refs": ["B1"],
        }],
        "decision_evidence_refs": ["B1"],
        "unresolved_questions": [],
        "investigation_decision": "stop",
        "decision_reason": "The beneficiary record answered the selected lead.",
        "next_investigative_lead": None,
    }

    class ScriptedModel:
        def __init__(self, responses):
            self.responses = list(responses)
            self.prompts = []

        def generate(self, prompt, max_new_tokens=512):
            self.prompts.append(prompt)
            return json.dumps(self.responses.pop(0))

    qwen = ScriptedModel([plan, analysis])
    retrieval_model = ScriptedModel([retrieval_spec])
    faa = FraudAnalystAssistant(
        model_client=qwen,
        code_model_client=retrieval_model,
        step_output_dir=tmp_path / "beneficiary_artifacts",
    )

    result = faa.investigate("ALT-FIX", max_steps=1, faa_only=True)
    step = result["steps"][0]
    retrieved = step["evidence"]["receiver_beneficiary"]["rows"]

    assert result["status"] == "completed_faa_only"
    assert [row["Beneficiary_ID"] for row in retrieved] == ["B1"]
    assert step["retrieval_request"]["queries"][0]["filters"][0]["column"] == (
        "Beneficiary_customer_ID"
    )
    assert any(
        "Mapped Beneficiaries.Receiver_ID" in note
        for note in step["retrieval_generation"]["normalization_notes"]
    )
