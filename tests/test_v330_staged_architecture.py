import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from app.agents.single_call_fraud_analyst_assistant import StagedFraudAnalystAssistant
from app.utils.evidence_ledger import EvidenceLedger, EvidenceLedgerIntegrityError
from app.utils.temporal_validator import validate_temporal_scope


class StageModel:
    def __init__(self, responses, model_id="test-qwen"):
        self.responses = list(responses)
        self.model_id = model_id
        self.call_metrics = []
        self.load_metrics = {"max_model_len": 8192}

    def count_prompt_tokens(self, prompt):
        return max(1, len(prompt) // 4)

    def generate_with_stage(self, stage, prompt, max_new_tokens=512):
        self.call_metrics.append({"stage": stage, "prompt_tokens": self.count_prompt_tokens(prompt)})
        return self.responses.pop(0)

    def generate(self, prompt, max_new_tokens=512):
        return self.generate_with_stage("unknown", prompt, max_new_tokens)


class StructuredTool:
    def __init__(self):
        self.alert = {
            "Alert_ID": "ALT-STAGED",
            "Customer_ID": "C-STAGED",
            "Transaction_ID": "TX-ALERT",
            "Alert_timestamp": "2026-01-01 10:00:00",
            "Alert_type": "test",
            "Criticality_score": 70,
            "Criticality_level": "high",
            "Alert_source": "test",
            "Alert_status": "open",
        }
        self.transaction = {
            "Transaction_ID": "TX-ALERT",
            "Customer_ID": "C-STAGED",
            "Session_ID": "S-ALERT",
            "Timestamp": "2026-01-01 09:55:00",
            "Transaction_Type": "payment",
            "Amount": 100,
        }
        self.executions = []

    def list_tables(self):
        return ["Fraud_Alerts", "Transactions"]

    def describe_table(self, table):
        fields = {
            "Fraud_Alerts": [
                "Alert_ID", "Customer_ID", "Transaction_ID", "Alert_timestamp",
                "Alert_type", "Criticality_score", "Criticality_level",
                "Alert_source", "Alert_status",
            ],
            "Transactions": [
                "Transaction_ID", "Customer_ID", "Session_ID", "Timestamp",
                "Transaction_Type", "Amount", "Currency", "Channel",
                "Transaction_status", "Sender_balance_before", "Sender_balance_after",
            ],
        }
        return {"table": table, "columns": [{"name": name} for name in fields[table]]}

    def query_evidence(self, table, columns, filters=None, limit=100, **kwargs):
        if table == "Fraud_Alerts":
            return {"rows": [self.alert]}
        if table == "Transactions":
            return {"rows": [self.transaction]}
        return {"rows": []}

    def validate_retrieval_request(self, request, *, allowed_tables, allowed_columns, case_time_anchor=None):
        from app.tools import code_execution_tool
        return code_execution_tool.validate_retrieval_request(
            request,
            allowed_tables=allowed_tables,
            allowed_columns=allowed_columns,
            case_time_anchor=case_time_anchor,
        )

    def execute_retrieval_request(
        self, request, output_dir, *, allowed_tables, allowed_columns,
        evidence_cutoff, case_time_anchor=None, query_cache=None,
    ):
        self.executions.append({
            "request": request,
            "allowed_tables": allowed_tables,
            "allowed_columns": allowed_columns,
            "evidence_cutoff": evidence_cutoff,
        })
        query = request["queries"][0]
        window = query["time_window"]
        end = datetime.fromisoformat("2026-01-01 10:00:00")
        start = end - timedelta(hours=float(window["hours_before"]))
        applied = {
            "column": window["column"],
            "anchor": window["anchor"],
            "hours_before": window["hours_before"],
            "offset_hours": window.get("offset_hours", 0),
            "from": start.isoformat(sep=" ", timespec="microseconds"),
            "to": end.isoformat(sep=" ", timespec="microseconds"),
            "lower_inclusive": True,
            "upper_inclusive": float(window.get("offset_hours", 0) or 0) == 0,
            "upper_operator": "<=" if float(window.get("offset_hours", 0) or 0) == 0 else "<",
            "alert_cutoff": evidence_cutoff,
        }
        row = {
            "Transaction_ID": "TX-HISTORY",
            "Customer_ID": "C-STAGED",
            "Session_ID": "S-HISTORY",
            "Timestamp": "2026-01-01 09:20:00",
            "Transaction_Type": "payment",
            "Amount": 75,
        }
        payload = {
            "table": "Transactions",
            "query_name": query["name"],
            "operation": "query",
            "rows": [row],
            "source_record_ids": ["TX-HISTORY"],
            "source_record_count": 1,
            "execution_status": "executed_with_rows",
            "time_window_applied": applied,
            "cache_hit": False,
        }
        log = {
            "query_name": query["name"],
            "table": "Transactions",
            "operation": "query",
            "status": "executed_with_rows",
            "returned_rows_or_groups": 1,
            "source_record_count": 1,
            "source_record_ids": ["TX-HISTORY"],
            "cache_hit": False,
            "time_window_applied": applied,
        }
        return {
            "evidence_results": {query["name"]: payload},
            "retrieval_request": request,
            "retrieval_execution_log": [log],
            "evidence_boundary": {"cutoff": evidence_cutoff, "rows_removed": 0},
            "stdout": "Executed one trusted read-only query.",
            "generated_code": "",
            "execution_seconds": 0.001,
            "query_cache_hits": 0,
            "query_cache_misses": 1,
        }


def _plan():
    return json.dumps({
        "selected_lead": "Review the customer's transaction history in the last 24 hours.",
        "reason": "Recent transactions provide a relevant customer baseline.",
        "evidence_refs": ["TX-ALERT"],
        "tables_to_inspect": ["Transactions"],
        "columns_to_retrieve": {"Transactions": ["Transaction_ID", "Customer_ID", "Timestamp"]},
        "expected_insight": "Establish the customer's recent transaction sequence.",
        "canonical_action_id": "transaction_history",
    })


def _analysis():
    return json.dumps({
        "integrated_assessment": "One prior transaction was retrieved within the defined pre-alert window.",
        "new_findings": [{
            "finding": "A prior transaction is recorded before the alert.",
            "kind": "observation",
            "direction": "neutral_unresolved",
            "evidence_refs": ["TX-HISTORY"],
        }],
        "decision_evidence_refs": ["TX-HISTORY"],
        "unresolved_questions": [],
        "limitations": [],
        "investigation_decision": "stop",
        "stop_reason": "SUFFICIENT_EVIDENCE",
        "decision_reason": "The selected source has been checked and no further lead is available in this test.",
        "next_investigative_lead": None,
    })


def _retrieval():
    return json.dumps({
        "queries": [{
            "name": "recent_transactions",
            "operation": "query",
            "table": "Transactions",
            "columns": ["Transaction_ID", "Customer_ID", "Timestamp"],
            "filters": [{"column": "Customer_ID", "operator": "=", "value": "C-STAGED"}],
            "limit": 20,
            "time_window": {
                "column": "Timestamp",
                "anchor": "alert_timestamp",
                "hours_before": 24,
                "offset_hours": 0,
            },
        }]
    })


def test_staged_runtime_uses_separate_qwen_calls_and_deepseek_json(tmp_path):
    qwen = StageModel([_plan(), _analysis()], "Qwen/Qwen3-14B-AWQ")
    deepseek = StageModel([_retrieval()], "deepseek-ai/deepseek-coder-6.7b-instruct")
    tool = StructuredTool()
    faa = StagedFraudAnalystAssistant(
        model_client=qwen,
        code_model_client=deepseek,
        evidence_tool=tool,
        step_output_dir=tmp_path,
    )
    result = faa.investigate("ALT-STAGED", max_steps=3, faa_only=True)

    assert result["status"] == "completed_faa_only"
    assert result["stop_reason"] == "STOP_SUFFICIENT_EVIDENCE"
    assert [item["stage"] for item in qwen.call_metrics] == ["FAA Planning", "FAA Analysis"]
    assert [item["stage"] for item in deepseek.call_metrics] == ["FAA Structured Evidence Retrieval"]
    assert result["steps"][0]["planning"]["action"]["action_id"] == "transaction_history"
    assert result["steps"][0]["temporal_validation"]["valid"] is True
    assert result["steps"][0]["source_record_ids"] == ["TX-HISTORY"]
    assert Path(result["evidence_ledger_path"]).exists()
    assert Path(result["diagnostic_trace_path"]).exists()
    assert result["evidence_ledger_record_count"] >= 2


def test_temporal_validator_rejects_non_comparable_velocity_baseline():
    request = {"queries": [
        {"name": "current", "operation": "query", "table": "Transactions",
         "columns": ["Transaction_ID", "Timestamp"], "time_window": {
             "column": "Timestamp", "anchor": "alert_timestamp", "hours_before": 24}},
        {"name": "baseline", "operation": "query", "table": "Transactions",
         "columns": ["Transaction_ID", "Timestamp"], "time_window": {
             "column": "Timestamp", "anchor": "alert_timestamp", "hours_before": 720,
             "offset_hours": 720}},
    ]}
    result = validate_temporal_scope(
        retrieval_request=request,
        evidence_results={},
        execution_log=[],
        selected_lead="Compare transaction velocity with a baseline window.",
        alert_timestamp="2026-01-01 10:00:00",
        case_time_anchor={"alert_timestamp": "2026-01-01 10:00:00"},
    )
    assert not result["valid"]
    assert any("identical durations" in issue for issue in result["issues"])


def test_temporal_validator_rejects_velocity_amount_only_aggregate():
    request = {"queries": [{
        "name": "amounts", "operation": "aggregate", "table": "Transactions",
        "group_by": [], "metrics": [{"function": "SUM", "column": "Amount", "alias": "total_amount"}],
        "time_window": {"column": "Timestamp", "anchor": "alert_timestamp", "hours_before": 24},
    }]}
    result = validate_temporal_scope(
        retrieval_request=request,
        evidence_results={},
        execution_log=[],
        selected_lead="Measure transaction velocity over the last 24 hours.",
        alert_timestamp="2026-01-01 10:00:00",
        case_time_anchor={"alert_timestamp": "2026-01-01 10:00:00"},
    )
    assert not result["valid"]
    assert any("COUNT" in issue for issue in result["issues"])
    assert any("unique Transaction_ID" in issue for issue in result["issues"])


def test_evidence_ledger_records_hash_chained_raw_and_derived_evidence(tmp_path):
    ledger = EvidenceLedger(tmp_path / "evidence_ledger.jsonl", tmp_path / "trace.jsonl")
    evidence = {
        "query": {
            "table": "Transactions",
            "query_name": "q1",
            "rows": [{"Transaction_ID": "TX1", "Timestamp": "2026-01-01 09:00:00", "Amount": 10}],
            "source_record_ids": ["TX1"],
            "execution_status": "executed_with_rows",
        }
    }
    raw = ledger.register_raw_records(
        evidence, step_number=1, alert_cutoff="2026-01-01 10:00:00",
        retrieval_request={"queries": [{"name": "q1", "table": "Transactions"}]},
        execution_log=[{"query_name": "q1", "status": "executed_with_rows"}],
    )
    assert raw and raw[0]["source_record_id"] == "TX1"
    facts = {
        "tables": {"Transactions": {"row_count": 1, "interval_count": 0,
                    "interval_minutes_summary": None, "amount_facts": {"sum": 10}}},
        "transaction_velocity": [{"source_record_ids": ["TX1"], "transaction_count": 1}],
    }
    derived = ledger.register_derived_facts(
        facts, step_number=1, source_records_by_table={"Transactions": ["TX1"]},
        alert_cutoff="2026-01-01 10:00:00",
    )
    assert len(derived) >= 2
    ledger.append_trace("analysis", decision="continue")

    # A fresh reader verifies the full chain. Tampering is detected.
    EvidenceLedger(tmp_path / "evidence_ledger.jsonl", tmp_path / "trace.jsonl")
    lines = (tmp_path / "evidence_ledger.jsonl").read_text().splitlines()
    entry = json.loads(lines[0])
    entry["source_record_id"] = "TX-TAMPERED"
    lines[0] = json.dumps(entry)
    (tmp_path / "evidence_ledger.jsonl").write_text("\n".join(lines) + "\n")
    with pytest.raises(EvidenceLedgerIntegrityError):
        EvidenceLedger(tmp_path / "evidence_ledger.jsonl", tmp_path / "trace.jsonl")


def test_velocity_metrics_count_transactions_not_amounts():
    from app.utils.fact_calculations import compute_deterministic_facts

    evidence = {
        "window": {
            "table": "Transactions",
            "query_name": "current_window",
            "rows": [
                {"Transaction_ID": "TX1", "Timestamp": "2026-01-01 09:00:00", "Amount": 5000},
                {"Transaction_ID": "TX2", "Timestamp": "2026-01-01 09:30:00", "Amount": 2},
            ],
            "source_record_ids": ["TX1", "TX2"],
            "execution_status": "executed_with_rows",
            "time_window_applied": {
                "from": "2026-01-01 00:00:00",
                "to": "2026-01-01 10:00:00",
                "anchor": "alert_timestamp",
                "hours_before": 10,
                "offset_hours": 0,
            },
        }
    }
    facts = compute_deterministic_facts([{"step_number": 1, "evidence": evidence}])
    metric = facts["transaction_velocity"][0]
    assert metric["transaction_count"] == 2
    assert metric["window_hours"] == 10
    assert metric["transactions_per_hour"] == 0.2
    assert metric["amount_total_separate_metric"] == 5002


def test_temporal_validator_rejects_wrong_customer_transaction_attribution():
    request = {"queries": [{
        "name": "customer_transactions",
        "operation": "query",
        "table": "Transactions",
        "columns": ["Transaction_ID", "Customer_ID", "Timestamp"],
    }]}
    evidence = {"customer_transactions": {"table": "Transactions", "rows": [{
        "Transaction_ID": "TX-OTHER", "Customer_ID": "C-OTHER", "Timestamp": "2026-01-01 09:00:00",
    }]}}
    result = validate_temporal_scope(
        retrieval_request=request,
        evidence_results=evidence,
        execution_log=[],
        selected_lead="Review the customer's transaction history.",
        alert_timestamp="2026-01-01 10:00:00",
        case_time_anchor={"alert_timestamp": "2026-01-01 10:00:00"},
        case_customer_id="C-STAGED",
        case_transaction_id="TX-ALERT",
        allow_cross_account=False,
    )
    assert not result["valid"]
    assert any("different customer" in issue for issue in result["issues"])


def test_retrieval_time_window_accepts_bounded_offset():
    from app.tools import code_execution_tool

    normalized = code_execution_tool.validate_retrieval_request(
        {"queries": [{
            "name": "prior_day",
            "operation": "query",
            "table": "Transactions",
            "columns": ["Transaction_ID", "Timestamp"],
            "filters": [],
            "limit": 20,
            "time_window": {
                "column": "Timestamp",
                "anchor": "alert_timestamp",
                "hours_before": 24,
                "offset_hours": 24,
            },
        }]},
        allowed_tables=["Transactions"],
        allowed_columns={"Transactions": ["Transaction_ID", "Timestamp"]},
        case_time_anchor={
            "alert_timestamp": "2026-01-01 10:00:00",
            "transaction_timestamp": "2026-01-01 09:55:00",
        },
    )
    assert normalized["queries"][0]["time_window"]["offset_hours"] == 24


def test_offset_windows_execute_as_adjacent_non_overlapping_sql_ranges(tmp_path, monkeypatch):
    import sqlite3
    from app.tools import code_execution_tool

    db_path = tmp_path / "offset_windows.db"
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "CREATE TABLE Transactions (Transaction_ID TEXT PRIMARY KEY, Customer_ID TEXT, Timestamp TEXT, Amount REAL)"
        )
        connection.executemany(
            "INSERT INTO Transactions VALUES (?, ?, ?, ?)",
            [
                ("TX-CURRENT", "C1", "2026-01-01 09:00:00", 100),
                ("TX-BOUNDARY", "C1", "2025-12-31 10:00:00", 150),
                ("TX-BASELINE", "C1", "2025-12-31 09:00:00", 200),
                ("TX-TOO-OLD", "C1", "2025-12-29 09:00:00", 300),
                ("TX-AFTER-ALERT", "C1", "2026-01-01 11:00:00", 400),
            ],
        )
    monkeypatch.setattr(code_execution_tool, "OPERATIONAL_DB_PATH", db_path)
    request = {"queries": [
        {"name": "current", "operation": "query", "table": "Transactions",
         "columns": ["Transaction_ID", "Customer_ID", "Timestamp"],
         "filters": [{"column": "Customer_ID", "operator": "=", "value": "C1"}],
         "limit": 20, "time_window": {"column": "Timestamp", "anchor": "alert_timestamp", "hours_before": 24}},
        {"name": "baseline", "operation": "query", "table": "Transactions",
         "columns": ["Transaction_ID", "Customer_ID", "Timestamp"],
         "filters": [{"column": "Customer_ID", "operator": "=", "value": "C1"}],
         "limit": 20, "time_window": {"column": "Timestamp", "anchor": "alert_timestamp", "hours_before": 24, "offset_hours": 24}},
    ]}
    result = code_execution_tool.execute_retrieval_request(
        request,
        tmp_path,
        allowed_tables=["Transactions"],
        allowed_columns={"Transactions": ["Transaction_ID", "Customer_ID", "Timestamp"]},
        evidence_cutoff="2026-01-01 10:00:00",
        case_time_anchor={"alert_timestamp": "2026-01-01 10:00:00", "transaction_timestamp": "2026-01-01 09:00:00"},
    )
    assert [row["Transaction_ID"] for row in result["evidence_results"]["current"]["rows"]] == ["TX-CURRENT", "TX-BOUNDARY"]
    assert [row["Transaction_ID"] for row in result["evidence_results"]["baseline"]["rows"]] == ["TX-BASELINE"]
    current_window = result["evidence_results"]["current"]["time_window_applied"]
    baseline_window = result["evidence_results"]["baseline"]["time_window_applied"]
    assert current_window["from"] == baseline_window["to"]
    assert baseline_window["offset_hours"] == 24
    assert current_window["upper_inclusive"] is True
    assert baseline_window["upper_inclusive"] is False


def test_temporal_validation_failure_repairs_through_deepseek_before_analysis(tmp_path):
    class BadFirstTool(StructuredTool):
        def __init__(self):
            super().__init__()
            self.attempt = 0

        def execute_retrieval_request(self, *args, **kwargs):
            self.attempt += 1
            result = super().execute_retrieval_request(*args, **kwargs)
            if self.attempt == 1:
                payload = result["evidence_results"]["recent_transactions"]
                payload["rows"][0]["Customer_ID"] = "C-WRONG"
            return result

    qwen = StageModel([_plan(), _analysis()], "Qwen/Qwen3-14B-AWQ")
    deepseek = StageModel([_retrieval(), _retrieval()], "deepseek-ai/deepseek-coder-6.7b-instruct")
    faa = StagedFraudAnalystAssistant(
        model_client=qwen,
        code_model_client=deepseek,
        evidence_tool=BadFirstTool(),
        step_output_dir=tmp_path,
    )
    result = faa.investigate("ALT-STAGED", max_steps=3, faa_only=True)
    attempts = result["steps"][0]["retrieval_candidate_attempts"]
    assert result["status"] == "completed_faa_only"
    assert len(deepseek.call_metrics) == 2
    assert attempts[0]["status"] == "temporal_validation_rejected"
    assert attempts[1]["status"] == "executed"
    assert attempts[1]["temporal_validation_status"] == "valid"


def test_verified_empty_velocity_query_is_not_mistaken_for_execution_failure():
    request = {"queries": [{
        "name": "empty_current_window",
        "operation": "query",
        "table": "Transactions",
        "columns": ["Transaction_ID", "Customer_ID", "Timestamp"],
        "filters": [],
        "time_window": {"column": "Timestamp", "anchor": "alert_timestamp", "hours_before": 24},
    }]}
    applied = {
        "column": "Timestamp", "anchor": "alert_timestamp", "hours_before": 24,
        "offset_hours": 0, "from": "2025-12-31 10:00:00", "to": "2026-01-01 10:00:00",
        "lower_inclusive": True, "upper_inclusive": True,
    }
    evidence = {"empty_current_window": {
        "table": "Transactions", "rows": [], "source_record_ids": [],
        "execution_status": "executed_empty", "time_window_applied": applied,
    }}
    result = validate_temporal_scope(
        retrieval_request=request,
        evidence_results=evidence,
        execution_log=[{"query_name": "empty_current_window", "status": "executed_empty"}],
        selected_lead="Measure transaction velocity over the last 24 hours.",
        alert_timestamp="2026-01-01 10:00:00",
        case_time_anchor={"alert_timestamp": "2026-01-01 10:00:00"},
        case_customer_id="C1",
    )
    assert result["valid"]
