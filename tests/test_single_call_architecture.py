import pytest
import json

from app.agents.single_call_fraud_analyst_assistant import (
    SingleCallFraudAnalystAssistant,
)
from app.agents.detective_agent import DetectiveAgent
from app.tools import code_execution_tool
from app.agents.fraud_analyst_assistant import (
    resolve_placeholder_filter_values,
    enforce_multi_account_transaction_scope,
    validate_multi_account_device_filters,
    _retrieval_request_exact_fingerprint,
)
from app.utils.evidence_references import extract_source_records
from app.utils.fact_calculations import compute_deterministic_facts
from app.utils.report_claim_verifier import (
    verify_report_claims,
    redact_unsupported_sentences,
)


class FakeStructuredTool:
    def __init__(self, *, empty=False, repair_once=False):
        self.empty = empty
        self.repair_once = repair_once
        self.execute_calls = 0

    def list_tables(self):
        return ["Fraud_Alerts", "Transactions"]

    def describe_table(self, table):
        cols = {
            "Fraud_Alerts": [
                "Alert_ID", "Customer_ID", "Transaction_ID", "Alert_timestamp",
                "Alert_type", "Criticality_score", "Criticality_level",
                "Alert_source", "Alert_status",
            ],
            "Transactions": [
                "Transaction_ID", "Customer_ID", "Session_ID", "Beneficiary_ID",
                "Agent_ID", "Receiver_ID", "Timestamp", "Transaction_Type",
                "Amount", "Currency", "Channel", "Transaction_status",
                "Sender_balance_before", "Sender_balance_after",
            ],
        }
        return {"table": table, "columns": [{"name": c} for c in cols[table]]}

    def query_evidence(self, table, columns, filters=None, limit=2, **kwargs):
        if table == "Fraud_Alerts":
            return {"rows": [{
                "Alert_ID": "ALT-TEST", "Customer_ID": "C-TEST",
                "Transaction_ID": "TX-TEST",
                "Alert_timestamp": "2026-01-01 10:00:00",
                "Alert_type": "test", "Criticality_score": 50,
                "Criticality_level": "medium", "Alert_source": "test",
                "Alert_status": "open",
            }]}
        return {"rows": [{
            "Transaction_ID": "TX-TEST", "Customer_ID": "C-TEST",
            "Session_ID": "S-TEST", "Beneficiary_ID": None, "Agent_ID": None,
            "Receiver_ID": None, "Timestamp": "2026-01-01 09:59:00",
            "Transaction_Type": "payment", "Amount": 100,
            "Currency": "PKR", "Channel": "mobile_app",
            "Transaction_status": "success", "Sender_balance_before": 200,
            "Sender_balance_after": 100,
        }]}

    def validate_retrieval_request(
        self, request, *, allowed_tables, allowed_columns, case_time_anchor=None
    ):
        # The test verifies orchestration. Production uses the real strict
        # schema/allowlist validator in code_execution_tool.
        assert set(query["table"] for query in request["queries"]) <= set(allowed_tables)
        for query in request["queries"]:
            assert set(query.get("columns", [])) <= set(allowed_columns[query["table"]])
        return request

    def execute_retrieval_request(
        self, request, output_dir, *, allowed_tables, allowed_columns,
        evidence_cutoff, case_time_anchor=None, query_cache=None,
    ):
        self.execute_calls += 1
        if self.repair_once:
            self.repair_once = False
            raise code_execution_tool.RecoverableRetrievalExecutionError(
                "Read-only query tx_history on Transactions could not execute: no such column"
            )
        results = {}
        log = []
        for query in request["queries"]:
            rows = [] if self.empty else [{
                "Transaction_ID": "TX-TEST", "Customer_ID": "C-TEST",
                "Timestamp": "2026-01-01 09:59:00", "Amount": 100,
                "Transaction_status": "success",
            }]
            status = "executed_empty" if not rows else "executed_with_rows"
            results[query["name"]] = {
                "table": query["table"], "rows": rows,
                "query_name": query["name"], "execution_status": status,
                "returned_records": len(rows),
                "source_record_ids": [] if not rows else ["TX-TEST"],
            }
            log.append({
                "query_name": query["name"], "table": query["table"],
                "operation": query["operation"], "status": status,
                "returned_rows_or_groups": len(rows),
                "source_record_count": len(rows),
                "source_record_ids": [] if not rows else ["TX-TEST"],
                "cache_hit": False, "time_window_applied": None,
            })
        return {
            "evidence_results": results,
            "retrieval_request": request,
            "retrieval_execution_log": log,
            "query_cache_hits": 0,
            "query_cache_misses": len(log),
            "stdout": "fake trusted read-only execution",
            "chart_path": None,
            "generated_code": "",
        }


class FakeMultiAccountTool(FakeStructuredTool):
    def list_tables(self):
        return ["Fraud_Alerts", "Transactions", "Network_Sessions"]

    def describe_table(self, table):
        columns = {
            "Fraud_Alerts": [
                "Alert_ID", "Customer_ID", "Transaction_ID", "Alert_timestamp",
                "Alert_type", "Criticality_score", "Criticality_level",
                "Alert_source", "Alert_status",
            ],
            "Transactions": [
                "Transaction_ID", "Customer_ID", "Session_ID", "Timestamp",
            ],
            "Network_Sessions": [
                "Session_ID", "Customer_ID", "Device_ID", "Session_start",
                "Session_end", "IP_address", "City",
            ],
        }[table]
        primary_key = {
            "Fraud_Alerts": "Alert_ID",
            "Transactions": "Transaction_ID",
            "Network_Sessions": "Session_ID",
        }[table]
        return {
            "table": table,
            "primary_key": [primary_key],
            "columns": [
                {"name": name, "primary_key": name == primary_key}
                for name in columns
            ],
        }

    def execute_retrieval_request(
        self, request, output_dir, *, allowed_tables, allowed_columns,
        evidence_cutoff, case_time_anchor=None, query_cache=None,
    ):
        query = request["queries"][0]
        assert query["table"] == "Network_Sessions"
        assert query["filters"] == [{
            "column": "Session_ID", "operator": "=", "value": "S-TEST"
        }]
        row = {
            "Session_ID": "S-TEST", "Customer_ID": "C-TEST",
            "Device_ID": "D-TEST", "Session_start": "2026-01-01 09:50:00",
            "Session_end": "2026-01-01 10:05:00",
            "IP_address": "192.0.2.10", "City": "Test City",
        }
        return {
            "evidence_results": {
                query["name"]: {
                    "table": "Network_Sessions",
                    "columns": query["columns"],
                    "rows": [row],
                    "source_record_ids": ["S-TEST"],
                    "source_record_count": 1,
                    "execution_status": "executed_with_rows",
                }
            },
            "retrieval_execution_log": [{
                "query_name": query["name"], "table": "Network_Sessions",
                "status": "executed_with_rows", "returned_rows_or_groups": 1,
                "source_record_count": 1, "source_record_ids": ["S-TEST"],
            }],
            "evidence_boundary": {"sql_level_enforced": True},
        }


class FakeModel:
    def __init__(self, responses, model_id="Qwen/Qwen3-14B-AWQ"):
        self.responses = list(responses)
        self.calls = []
        self.load_metrics = {"model_id": model_id, "backend": "fake"}
        self.call_metrics = []

    def generate(self, prompt, max_new_tokens=512):
        self.calls.append({"prompt": prompt, "max_new_tokens": max_new_tokens})
        return self.responses.pop(0)

    def generate_with_stage(self, stage, prompt, max_new_tokens=512):
        self.calls.append({
            "stage": stage, "prompt": prompt, "max_new_tokens": max_new_tokens
        })
        return self.responses.pop(0)


def test_multi_account_bootstrap_resolves_alert_session_device_as_verified_evidence(tmp_path):
    assistant = SingleCallFraudAnalystAssistant(
        model_client=FakeModel([]),
        code_model_client=FakeModel([], "deepseek-ai/deepseek-coder-6.7b-instruct"),
        evidence_tool=FakeMultiAccountTool(),
        step_output_dir=tmp_path,
    )
    assistant._retrieval_cache = {}
    schemas = {
        "Network_Sessions": {
            "primary_key": ["Session_ID"],
            "columns": [
                {"name": name, "primary_key": name == "Session_ID"}
                for name in [
                    "Session_ID", "Customer_ID", "Device_ID", "Session_start",
                    "Session_end", "IP_address", "City",
                ]
            ],
        }
    }
    case_context = {
        "alert": {"Alert_ID": "ALT-TEST", "Alert_timestamp": "2026-01-01 10:00:00"},
        "transaction": {
            "Transaction_ID": "TX-TEST", "Customer_ID": "C-TEST",
            "Session_ID": "S-TEST", "Timestamp": "2026-01-01 09:55:00",
        },
        "case_time_anchor": {
            "alert_timestamp": "2026-01-01 10:00:00",
            "transaction_timestamp": "2026-01-01 09:55:00",
        },
    }

    assistant._bootstrap_multi_account_device_context(
        case_context=case_context, schemas=schemas, alert_id="ALT-TEST"
    )

    assert case_context["relationship_resolution"]["status"] == "resolved"
    assert case_context["relationship_resolution"]["resolved_device_id"] == "D-TEST"
    records = extract_source_records(case_context)
    assert records["S-TEST"]["table"] == "Network_Sessions"
    assert case_context["resolved_relationships"]["alert_transaction_session"]["rows"][0]["Device_ID"] == "D-TEST"


def test_placeholder_device_filter_is_resolved_from_verified_case_session():
    case_context = {
        "resolved_relationships": {
            "alert_transaction_session": {
                "table": "Network_Sessions",
                "rows": [{
                    "Session_ID": "S001", "Device_ID": "D0003294",
                    "Customer_ID": "C001", "Session_start": "2026-10-02 02:19:39",
                }],
                "source_record_ids": ["S001"],
                "execution_status": "executed_with_rows",
            }
        }
    }
    request = {"queries": [{
        "name": "device_links", "operation": "query",
        "table": "Customer_Device", "columns": ["Customer_Device_ID", "Device_ID"],
        "filters": [{
            "column": "Device_ID", "operator": "=",
            "value": "Device_ID_from_case_context",
        }],
    }]}

    normalized, notes = resolve_placeholder_filter_values(
        request, case_context=case_context, previous_steps=[]
    )

    assert normalized["queries"][0]["filters"][0]["value"] == "D0003294"
    assert "D0003294" not in str(request)  # original request remains unchanged
    assert len(notes) == 1


def test_unresolvable_placeholder_is_rejected_before_sql():
    request = {"queries": [{
        "name": "device_sessions", "operation": "query",
        "table": "Network_Sessions", "columns": ["Session_ID", "Device_ID"],
        "filters": [{
            "column": "Device_ID", "operator": "=", "value": "known_device_id",
        }],
    }]}
    with pytest.raises(ValueError, match="Unresolved placeholder"):
        resolve_placeholder_filter_values(
            request, case_context={}, previous_steps=[]
        )


def test_multi_account_device_filter_rejects_plausible_but_unverified_device_id():
    request = {"queries": [{
        "name": "device_links", "operation": "query",
        "table": "Customer_Device", "columns": ["Customer_Device_ID", "Device_ID"],
        "filters": [{
            "column": "Device_ID", "operator": "=", "value": "D9999999",
        }],
    }]}
    case_context = {"resolved_relationships": {
        "alert_transaction_session": {
            "table": "Network_Sessions",
            "rows": [{"Session_ID": "S1", "Device_ID": "D0003294"}],
        }
    }}
    with pytest.raises(ValueError, match="not present in the alert case"):
        validate_multi_account_device_filters(
            request, case_context=case_context, previous_steps=[]
        )


def test_multi_account_customer_device_query_must_be_scoped_by_device_id():
    request = {"queries": [{
        "name": "device_links", "operation": "query",
        "table": "Customer_Device", "columns": ["Customer_Device_ID", "Customer_ID"],
        "filters": [{"column": "Customer_ID", "operator": "=", "value": "C1"}],
    }]}
    with pytest.raises(ValueError, match="must be filtered by the Device_ID"):
        validate_multi_account_device_filters(
            request, case_context={}, previous_steps=[]
        )


def test_multi_account_transactions_are_scoped_to_verified_device_sessions():
    request = {"queries": [{
        "name": "account_transactions", "operation": "query",
        "table": "Transactions",
        "columns": ["Transaction_ID", "Timestamp"],
        "filters": [{
            "column": "Timestamp", "operator": "<=",
            "value": "2026-10-02 03:49:39",
        }],
    }]}
    previous_steps = [{
        "evidence": {
            "sessions": {
                "table": "Network_Sessions",
                "rows": [
                    {"Session_ID": "S1", "Customer_ID": "C1", "Device_ID": "D1"},
                    {"Session_ID": "S2", "Customer_ID": "C2", "Device_ID": "D1"},
                ],
            },
            "links": {
                "table": "Customer_Device",
                "rows": [
                    {"Customer_Device_ID": "CD1", "Customer_ID": "C1", "Device_ID": "D1"},
                    {"Customer_Device_ID": "CD2", "Customer_ID": "C2", "Device_ID": "D1"},
                ],
            },
        }
    }]
    allowed = {"Transactions": [
        "Transaction_ID", "Timestamp", "Customer_ID", "Session_ID"
    ]}

    normalized, notes = enforce_multi_account_transaction_scope(
        request, allowed_columns=allowed, case_context={}, previous_steps=previous_steps
    )

    query = normalized["queries"][0]
    assert "Customer_ID" in query["columns"]
    assert "Session_ID" in query["columns"]
    assert {
        "column": "Session_ID", "operator": "IN", "value": ["S1", "S2"]
    } in query["filters"]
    assert any("Scoped Transactions" in note for note in notes)
    assert request["queries"][0]["filters"] == [{
        "column": "Timestamp", "operator": "<=", "value": "2026-10-02 03:49:39"
    }]


def test_multi_account_transactions_fall_back_to_all_linked_customer_ids():
    request = {"queries": [{
        "name": "account_transactions", "operation": "query",
        "table": "Transactions", "columns": ["Transaction_ID"], "filters": [],
    }]}
    previous_steps = [{"evidence": {"links": {
        "table": "Customer_Device",
        "rows": [
            {"Customer_Device_ID": "CD1", "Customer_ID": "C1"},
            {"Customer_Device_ID": "CD2", "Customer_ID": "C2"},
        ],
    }}}]
    normalized, _ = enforce_multi_account_transaction_scope(
        request,
        allowed_columns={"Transactions": ["Transaction_ID", "Customer_ID", "Session_ID"]},
        case_context={}, previous_steps=previous_steps,
    )
    assert normalized["queries"][0]["filters"] == [{
        "column": "Customer_ID", "operator": "IN", "value": ["C1", "C2"]
    }]


def test_exact_retrieval_fingerprint_includes_columns_but_ignores_query_name():
    first = {"queries": [{
        "name": "device_links", "operation": "query", "table": "Customer_Device",
        "columns": ["Customer_Device_ID", "Device_ID"],
        "filters": [{"column": "Device_ID", "operator": "=", "value": "D1"}],
    }]}
    renamed = json.loads(json.dumps(first))
    renamed["queries"][0]["name"] = "renamed_query"
    expanded = json.loads(json.dumps(first))
    expanded["queries"][0]["columns"].append("Customer_ID")

    assert _retrieval_request_exact_fingerprint(first) == _retrieval_request_exact_fingerprint(renamed)
    assert _retrieval_request_exact_fingerprint(first) != _retrieval_request_exact_fingerprint(expanded)


def _combined_retrieve():
    return json.dumps({
        "analysis": {
            "integrated_assessment": "The alert and linked transaction are available; authentication history remains unreviewed.",
            "new_findings": [],
            "decision_evidence_refs": ["TX-TEST"],
            "unresolved_questions": ["Is the linked transaction consistent with the customer's activity?"],
            "limitations": [],
            "investigation_decision": "continue",
            "decision_reason": "Reviewing the linked transaction can establish its recorded status and amount.",
            "next_investigative_lead": "Review the linked Transactions record.",
        },
        "next_action": {
            "action": "retrieve",
            "plan": {
                "selected_lead": "Review the linked Transactions record.",
                "reason": "Confirm the linked transaction facts.",
                "evidence_refs": ["TX-TEST"],
                "tables_to_inspect": ["Transactions"],
                "columns_to_retrieve": {
                    "Transactions": [
                        "Transaction_ID", "Customer_ID", "Timestamp",
                        "Amount", "Transaction_status"
                    ]
                },
                "expected_insight": "Confirm the transaction status and amount.",
            },
        },
    })


def _retrieval_request():
    return json.dumps({
        "queries": [{
            "name": "tx_history",
            "operation": "query",
            "table": "Transactions",
            "columns": [
                "Transaction_ID", "Customer_ID", "Timestamp",
                "Amount", "Transaction_status"
            ],
            "filters": [{
                "column": "Customer_ID", "operator": "=", "value": "C-TEST"
            }],
            "order_by": "Timestamp",
            "descending": False,
            "limit": 100,
        }]
    })


def _combined_stop():
    return json.dumps({
        "analysis": {
            "integrated_assessment": "The linked transaction was retrieved. No further source is expected to materially change this test assessment.",
            "new_findings": [{
                "finding": "The retrieved transaction row records a successful payment of PKR 100.",
                "kind": "observation",
                "direction": "neutral_unresolved",
                "evidence_refs": ["TX-TEST"],
            }],
            "decision_evidence_refs": ["TX-TEST"],
            "unresolved_questions": [],
            "limitations": [],
            "investigation_decision": "stop",
            "decision_reason": "No additional useful lead is available in this synthetic test.",
            "next_investigative_lead": None,
        },
        "next_action": {
            "action": "stop", "plan": None
        },
    })


@pytest.mark.parametrize("citation_state", ["missing", "empty"])
def test_uncited_finding_is_dropped_without_blocking_next_step(
    tmp_path, citation_state
):
    # The combined FAA call analyses already-retrieved evidence before
    # requesting the next retrieval. A missing/empty citation must not invent
    # a source ID or abort an otherwise valid STOP/CONTINUE workflow.
    stop = json.loads(_combined_stop())
    finding = stop["analysis"]["new_findings"][0]
    if citation_state == "missing":
        finding.pop("evidence_refs")
    else:
        finding["evidence_refs"] = []

    model = FakeModel([_combined_retrieve(), json.dumps(stop)])
    code_model = FakeModel(
        [_retrieval_request()],
        "deepseek-ai/deepseek-coder-6.7b-instruct",
    )
    faa = SingleCallFraudAnalystAssistant(
        model_client=model,
        code_model_client=code_model,
        evidence_tool=FakeStructuredTool(),
        step_output_dir=tmp_path,
    )

    result = faa.investigate("ALT-TEST", max_steps=3, faa_only=True)

    assert result["status"] == "completed_faa_only"
    final_analysis = result["steps"][1]["analysis"]
    assert final_analysis["new_findings"] == []
    assert any(
        "Omitted 1 finding" in item
        for item in final_analysis["limitations"]
    )
    assert "no source id was inferred" in " ".join(
        final_analysis["limitations"]
    ).lower()
    assert result["steps"][1]["analysis"]["decision_evidence_refs"] == ["TX-TEST"]
    assert "Cite only SOURCE RECORD IDs" in model.calls[0]["prompt"]
    assert "CITABLE SOURCE RECORD IDS BY TABLE" in model.calls[0]["prompt"]
    assert (
        result["steps"][1]["analysis"]["combined_step_generation"][
            "max_repair_attempts"
        ] == 2
    )


def test_faa_combined_validation_failure_is_not_mislabeled_as_retrieval_failure(
    tmp_path,
):
    invalid = json.loads(_combined_retrieve())
    invalid["analysis"]["new_findings"] = [{
        "finding": "An unsupported test statement.",
        "kind": "observation",
        "direction": "invalid_direction",
        "evidence_refs": ["TX-TEST"],
    }]
    invalid_json = json.dumps(invalid)
    model = FakeModel([invalid_json, invalid_json, invalid_json])
    code_model = FakeModel(
        [], "deepseek-ai/deepseek-coder-6.7b-instruct"
    )
    faa = SingleCallFraudAnalystAssistant(
        model_client=model,
        code_model_client=code_model,
        evidence_tool=FakeStructuredTool(),
        step_output_dir=tmp_path,
    )

    result = faa.investigate("ALT-TEST", max_steps=2, faa_only=True)

    assert result["status"] == "stopped_for_human_review"
    assert len(model.calls) == 3  # initial call + two bounded repairs
    assert code_model.calls == []  # failure happened before retrieval
    failure = result["steps"][0]["retrieval_failure"]
    assert failure["stage"] == "faa_combined_assessment_planning_validation"
    assert "before retrieval" in result["human_review_reason"]
    assert (
        result["steps"][0]["analysis"]["decision_source"]
        == "deterministic_faa_contract_failure"
    )


def test_uncited_finding_filter_does_not_hide_fabricated_nonempty_ids():
    analysis = {
        "new_findings": [{
            "finding": "The transaction is suspicious.",
            "kind": "interpretation",
            "direction": "fraud_supporting",
            "evidence_refs": ["TX-FABRICATED"],
        }],
        "limitations": [],
    }
    normalized, notes = SingleCallFraudAnalystAssistant._discard_uncited_findings(
        analysis
    )
    assert normalized["new_findings"][0]["evidence_refs"] == ["TX-FABRICATED"]
    assert notes == []


def test_combined_prompt_adaptively_compacts_history_before_context_overflow(tmp_path):
    class TokenCountingModel(FakeModel):
        def __init__(self, responses):
            super().__init__(responses)
            self.load_metrics["max_model_len"] = 8192

        def count_prompt_tokens(self, prompt):
            # A deterministic proxy that makes the large synthetic history
            # exceed the 8K model budget and verifies the compaction path.
            return len(prompt) // 4

    model = TokenCountingModel([_combined_stop()])
    assistant = SingleCallFraudAnalystAssistant(
        model_client=model,
        code_model_client=FakeModel([], "deepseek-ai/deepseek-coder-6.7b-instruct"),
        evidence_tool=FakeStructuredTool(),
        step_output_dir=tmp_path,
    )
    schemas = assistant._load_schemas()
    case_context = {
        "alert": {
            "Alert_ID": "ALT-TEST", "Customer_ID": "C-TEST",
            "Transaction_ID": "TX-TEST",
            "Alert_timestamp": "2026-01-01 10:00:00",
            "Alert_type": "test",
        },
        "transaction": {
            "Transaction_ID": "TX-TEST", "Customer_ID": "C-TEST",
            "Session_ID": "S-TEST", "Timestamp": "2026-01-01 09:59:00",
        },
        "case_time_anchor": {
            "alert_timestamp": "2026-01-01 10:00:00",
            "transaction_timestamp": "2026-01-01 09:59:00",
        },
    }
    previous_steps = []
    for step_number in range(1, 5):
        rows = [{
            "Transaction_ID": f"TX-{step_number}-{index}",
            "Customer_ID": "C-TEST",
            "Session_ID": "S-TEST",
            "Timestamp": f"2026-01-01 09:{index:02d}:00",
            "Amount": index + 1,
            "Transaction_Type": "payment",
            "Long_note": "evidence detail " * 35,
        } for index in range(20)]
        rows[0]["Transaction_ID"] = "TX-TEST"
        previous_steps.append({
            "step_number": step_number,
            "planning": {"selected_lead": f"Previously checked lead {step_number}"},
            "analysis": {
                "integrated_assessment": "Earlier evidence summary " * 15,
                "new_findings": [], "unresolved_questions": ["Open question"],
                "limitations": [], "investigation_decision": "continue",
                "next_investigative_lead": "Check another source",
            },
            "evidence": {
                f"tx_{step_number}": {
                    "table": "Transactions", "rows": rows,
                }
            },
            "source_record_ids": [row["Transaction_ID"] for row in rows],
        })

    combined, info = assistant._combined_step(
        case_context=case_context,
        schemas=schemas,
        previous_steps=previous_steps,
        step_number=5,
        playbook=__import__(
            "app.agents.investigation_playbooks", fromlist=["playbook_for_alert"]
        ).playbook_for_alert("test", schemas.keys()),
        output_dir=tmp_path / "step_5",
        execution_holder={"result": None, "seconds": 0.0},
    )

    compaction = info["prompt_compaction"]
    assert compaction["level"] >= 1
    assert compaction["input_tokens_after"] <= compaction["target_tokens"]
    assert combined["next_action"]["action"] == "stop"


def test_qwen_context_runtime_error_is_saved_as_human_review_not_notebook_crash(tmp_path):
    class ContextFailingModel(FakeModel):
        def generate_with_stage(self, stage, prompt, max_new_tokens=512):
            self.calls.append({"stage": stage, "prompt": prompt})
            raise RuntimeError(
                "Prompt uses 8463 tokens with a 8192-token context; compact the evidence/history."
            )

    model = ContextFailingModel([])
    faa = SingleCallFraudAnalystAssistant(
        model_client=model,
        code_model_client=FakeModel([], "deepseek-ai/deepseek-coder-6.7b-instruct"),
        evidence_tool=FakeStructuredTool(),
        step_output_dir=tmp_path,
    )

    result = faa.investigate("ALT-TEST", max_steps=3, faa_only=True)

    assert result["status"] == "stopped_for_human_review"
    assert result["steps"][0]["retrieval_failure"]["stage"] == "faa_context_window_compaction"
    assert "context budget" in result["human_review_reason"].lower()
    assert result["steps"][0]["source_record_ids"] == []


def test_single_call_architecture_uses_one_combined_call_per_step(tmp_path):
    model = FakeModel([_combined_retrieve(), _combined_stop()])
    code_model = FakeModel([_retrieval_request()], "deepseek-ai/deepseek-coder-6.7b-instruct")
    faa = SingleCallFraudAnalystAssistant(
        model_client=model,
        code_model_client=code_model,
        evidence_tool=FakeStructuredTool(),
        step_output_dir=tmp_path,
    )
    result = faa.investigate("ALT-TEST", max_steps=4, faa_only=True)

    assert result["status"] == "completed_faa_only"
    assert result["architecture"] == "dual_model_schema_registry_retrieval"
    assert len(result["steps"]) == 2
    assert len(model.calls) == 2
    assert len(code_model.calls) == 1
    assert result["steps"][0]["retrieval_execution_log"][0]["status"] == "executed_with_rows"
    assert result["steps"][0]["retrieval_candidate_attempts"][0]["status"] == "executed"
    attempt_log = (
        tmp_path / result["run_id"] / "ALT-TEST" / "step_1"
        / "retrieval_request_attempts.json"
    )
    assert attempt_log.is_file()
    assert json.loads(attempt_log.read_text())[0]["status"] == "executed"
    assert result["steps"][1]["analysis_input_source_record_ids"] == [
        "ALT-TEST", "TX-TEST"
    ]


@pytest.mark.parametrize("decision_refs_state", ["empty", "missing"])
def test_continue_before_retrieval_does_not_require_decision_citations(
    tmp_path, decision_refs_state
):
    # Regression for the live ALT0000002 run: the first FAA call is a
    # pre-retrieval assessment/planning action. It may have no decision refs,
    # but the plan must still cite a valid source ID and the coder must run.
    combined = json.loads(_combined_retrieve())
    if decision_refs_state == "empty":
        combined["analysis"]["decision_evidence_refs"] = []
    else:
        combined["analysis"].pop("decision_evidence_refs", None)
    model = FakeModel([json.dumps(combined), _combined_stop()])
    code_model = FakeModel(
        [_retrieval_request()],
        "deepseek-ai/deepseek-coder-6.7b-instruct",
    )
    tool = FakeStructuredTool()
    faa = SingleCallFraudAnalystAssistant(
        model_client=model,
        code_model_client=code_model,
        evidence_tool=tool,
        step_output_dir=tmp_path,
    )

    result = faa.investigate("ALT-TEST", max_steps=3, faa_only=True)

    assert result["status"] == "completed_faa_only"
    assert len(model.calls) == 2
    assert len(code_model.calls) == 1
    assert tool.execute_calls == 1
    assert result["steps"][0]["analysis"]["decision_evidence_refs"] == []
    assert result["steps"][0]["planning"]["evidence_refs"] == ["TX-TEST"]
    assert result["steps"][0]["retrieval_execution_log"][0]["status"] == "executed_with_rows"


def test_continue_still_requires_plan_source_citations():
    from app.agents.fraud_analyst_assistant import FraudAnalystAssistant

    plan = json.loads(_combined_retrieve())["next_action"]["plan"]
    plan["evidence_refs"] = []
    schemas = {
        "Transactions": {
            "columns": [
                {"name": name}
                for name in [
                    "Transaction_ID", "Customer_ID", "Session_ID",
                    "Beneficiary_ID", "Agent_ID", "Receiver_ID", "Timestamp",
                    "Transaction_Type", "Amount", "Currency", "Channel",
                    "Transaction_status", "Sender_balance_before",
                    "Sender_balance_after",
                ]
            ]
        }
    }

    with pytest.raises(ValueError, match="must cite at least one available evidence ID"):
        FraudAnalystAssistant._validate_plan(plan, schemas, ["TX-TEST"])


def test_stop_still_requires_decision_evidence_citations():
    analysis = json.loads(_combined_stop())["analysis"]
    analysis["decision_evidence_refs"] = []

    with pytest.raises(ValueError, match="must cite evidence for its decision"):
        from app.agents.fraud_analyst_assistant import FraudAnalystAssistant
        FraudAnalystAssistant._validate_analysis_result(
            analysis,
            ["TX-TEST"],
            require_decision_refs=True,
        )


def test_successful_empty_query_is_not_repaired_or_called_a_failure(tmp_path):
    model = FakeModel([_combined_retrieve(), _combined_stop()])
    code_model = FakeModel([_retrieval_request()], "deepseek-ai/deepseek-coder-6.7b-instruct")
    faa = SingleCallFraudAnalystAssistant(
        model_client=model,
        code_model_client=code_model,
        evidence_tool=FakeStructuredTool(empty=True),
        step_output_dir=tmp_path,
    )
    result = faa.investigate("ALT-TEST", max_steps=3, faa_only=True)

    assert result["status"] == "completed_faa_only"
    assert len(model.calls) == 2
    assert len(code_model.calls) == 1
    assert result["steps"][0]["retrieval_execution_log"][0]["status"] == "executed_empty"
    assert result["steps"][0]["retrieval_failure"] is None


def test_recoverable_query_error_uses_one_bounded_same_model_repair(tmp_path):
    model = FakeModel([_combined_retrieve(), _combined_stop()])
    code_model = FakeModel([
        _retrieval_request(),
        _retrieval_request(),
    ], "deepseek-ai/deepseek-coder-6.7b-instruct")
    tool = FakeStructuredTool(repair_once=True)
    faa = SingleCallFraudAnalystAssistant(
        model_client=model,
        code_model_client=code_model,
        evidence_tool=tool,
        step_output_dir=tmp_path,
    )
    result = faa.investigate("ALT-TEST", max_steps=3, faa_only=True)

    assert result["status"] == "completed_faa_only"
    assert len(model.calls) == 2
    assert len(code_model.calls) == 2
    assert result["steps"][0]["retrieval_generation"]["repair_attempts"] == 1
    assert tool.execute_calls == 2


def test_python_facts_and_report_claim_guard_catch_wrong_gap_and_amount():
    steps = [{
        "step_number": 1,
        "evidence": {
            "auth": {
                "table": "Authentication_Logs",
                "rows": [
                    {"Auth_event_ID": "A1", "Event_timestamp": "2026-05-01 07:04:30"},
                    {"Auth_event_ID": "A2", "Event_timestamp": "2026-05-01 07:13:30"},
                ],
            },
            "transactions": {
                "table": "Transactions",
                "rows": [
                    {"Transaction_ID": "T1", "Timestamp": "2026-05-01 07:00:00", "Amount": 44600},
                    {"Transaction_ID": "T2", "Timestamp": "2026-05-01 07:10:00", "Amount": 1200},
                ],
            },
            "sessions": {
                "table": "Network_Sessions",
                "rows": [
                    {"Session_ID": "S1", "Session_start": "2026-05-01 06:00:00"},
                    {"Session_ID": "S2", "Session_start": "2026-05-01 07:00:00"},
                ],
            },
        },
    }]
    facts = compute_deterministic_facts(steps)
    assert facts["tables"]["Authentication_Logs"]["intervals"][0]["minutes"] == 9.0
    assert facts["tables"]["Transactions"]["amount_facts"]["max"] == 44600
    assert facts["tables"]["Network_Sessions"]["intervals"][0]["minutes"] == 60.0

    issues = verify_report_claims(
        "The authentication events were one hour apart. "
        "The maximum transaction amount was PKR 49,000.",
        facts,
    )
    assert {item["kind"] for item in issues} == {
        "unsupported_time_gap", "unsupported_amount"
    }
    redacted, notes = redact_unsupported_sentences(
        "The authentication events were one hour apart. "
        "The maximum transaction amount was PKR 49,000. "
        "The case remains unresolved.",
        issues,
    )
    assert "one hour apart" not in redacted
    assert "49,000" not in redacted
    assert "The case remains unresolved." in redacted
    assert len(notes) == 2


def test_python_interval_facts_do_not_mix_different_customers():
    facts = compute_deterministic_facts([{
        "evidence": {
            "auth": {
                "table": "Authentication_Logs",
                "rows": [
                    {"Auth_event_ID": "A1", "Customer_ID": "C1",
                     "Event_timestamp": "2026-05-01 07:04:30"},
                    {"Auth_event_ID": "A2", "Customer_ID": "C2",
                     "Event_timestamp": "2026-05-01 07:13:30"},
                    {"Auth_event_ID": "A3", "Customer_ID": "C1",
                     "Event_timestamp": "2026-05-01 07:20:00"},
                ],
            }
        }
    }])
    auth_facts = facts["tables"]["Authentication_Logs"]
    assert auth_facts["interval_grouping_column"] == "Customer_ID"
    assert [item["minutes"] for item in auth_facts["intervals"]] == [15.5]


def test_detective_downgrades_decision_when_reasoning_has_unverified_numbers():
    facts = compute_deterministic_facts([{
        "evidence": {
            "auth": {
                "table": "Authentication_Logs",
                "rows": [
                    {"Auth_event_ID": "A1", "Event_timestamp": "2026-05-01 07:04:30"},
                    {"Auth_event_ID": "A2", "Event_timestamp": "2026-05-01 07:13:30"},
                ],
            }
        }
    }])
    response = json.dumps({
        "decision": "legitimate",
        "confidence": "high",
        "reasoning": "The authentication events were one hour apart, supporting normal activity.",
        "fraud_supporting_evidence": [],
        "legitimacy_supporting_evidence": [
            "STEP_01_EVIDENCE_01: independent activity evidence."
        ],
        "unresolved_questions": [],
        "limitations": [],
    })
    detective = DetectiveAgent(model_client=FakeModel([response]))
    result = detective.assess(
        "The authentication events occurred at 07:04:30 and 07:13:30.",
        report_confidence="high",
        deterministic_facts=facts,
    )
    assert result["decision"] == "inconclusive"
    assert result["needs_human_review"] is True
    assert result["numeric_claim_validation"]["passed"] is False


def test_single_call_refuses_to_fallback_to_faa_model_for_retrieval():
    model = FakeModel([_combined_retrieve()])
    faa = SingleCallFraudAnalystAssistant(
        model_client=model,
        code_model_client=None,
        evidence_tool=FakeStructuredTool(),
    )
    with pytest.raises(RuntimeError, match="dedicated retrieval/code model is required"):
        faa.investigate("ALT-TEST", max_steps=1)
    assert model.calls == []
