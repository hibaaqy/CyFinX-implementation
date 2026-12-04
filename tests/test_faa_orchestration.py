import json
import pytest

from app.agents.detective_agent import DetectiveAgent
from app.agents.fraud_analyst_assistant import FraudAnalystAssistant
from app.agents.report_generator import ReportGenerator


class FakeTool:
    def list_tables(self):
        return ["Fraud_Alerts", "Transactions"]

    def describe_table(self, table):
        columns = {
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
        return {"table": table, "columns": [{"name": c} for c in columns[table]]}

    def query_evidence(self, table, columns, filters=None, limit=100, **kwargs):
        if table == "Fraud_Alerts":
            return {"rows": [{
                "Alert_ID": "ALT-TEST", "Customer_ID": "C-TEST",
                "Transaction_ID": "TX-TEST", "Alert_timestamp": "2026-01-01",
                "Alert_type": "test", "Criticality_score": 50,
                "Criticality_level": "medium", "Alert_source": "test",
                "Alert_status": "open",
            }]}
        return {"rows": [{
            "Transaction_ID": "TX-TEST", "Customer_ID": "C-TEST",
            "Session_ID": "S-TEST", "Beneficiary_ID": None, "Agent_ID": None,
            "Receiver_ID": None, "Timestamp": "2026-01-01",
            "Transaction_Type": "payment", "Amount": 100, "Currency": "PKR",
            "Channel": "mobile_app", "Transaction_status": "success",
            "Sender_balance_before": 200, "Sender_balance_after": 100,
        }]}

    def execute_generated_code(
        self, code, output_dir, timeout_seconds=30, allowed_tables=None,
        allowed_columns=None,
    ):
        return {
            "evidence_results": {"test_query": [{"found": True}]},
            "stdout": "",
            "chart_path": None,
            "generated_code": code,
        }


class FakeGemma:
    def __init__(self):
        self.responses = [
            json.dumps({
                "selected_lead": "Inspect the linked transaction's status.",
                "reason": "Confirm the transaction record before examining more evidence.",
                "evidence_refs": ["TX-TEST"],
                "tables_to_inspect": ["Transactions"],
                "columns_to_retrieve": {"Transactions": ["Transaction_ID", "Transaction_status"]},
                "expected_insight": "Confirm the recorded transaction status.",
            }),
            "evidence_results = {\"transaction_check\": True}",
            json.dumps({
                "integrated_assessment": "The test evidence was retrieved.",
                "new_findings": [{
                    "finding": "The transaction record exists.",
                    "direction": "neutral_unresolved",
                    "evidence_refs": ["TX-TEST"],
                }],
                "decision_evidence_refs": ["TX-TEST"],
                "unresolved_questions": [],
                "investigation_decision": "stop",
                "decision_reason": "The test case has no further test lead.",
                "next_investigative_lead": None,
            }),
            "Unfiltered report: Step 1. Transaction record retrieved.",
            json.dumps({
                "executive_summary": "The transaction record was retrieved; no fraud conclusion is implied.",
                "confidence": "low",
                "selected_evidence_ids": ["STEP_01_EVIDENCE_01"],
                "fraud_supporting_evidence_ids": [],
                "legitimacy_supporting_evidence_ids": ["STEP_01_EVIDENCE_01"],
                "material_limitations": ["Mock evidence only; no real fraud assessment."],
                "unresolved_questions": ["No further case data was supplied."],
            }),
            json.dumps({
                "decision": "legitimate",
                "reasoning": "Mock decision for orchestration test only.",
                "fraud_supporting_evidence": [],
                "legitimacy_supporting_evidence": ["Transaction record exists."],
                "limitations": ["Mock output; no real assessment."],
            }),
        ]

    def generate(self, prompt, max_new_tokens=512):
        return self.responses.pop(0)



def test_complete_faa_cycle_runs_in_order(tmp_path):
    gemma = FakeGemma()
    rga = ReportGenerator(gemma)
    detective = DetectiveAgent(gemma)
    faa = FraudAnalystAssistant(
        gemma_client=gemma,
        report_generator=rga,
        detective_agent=detective,
        evidence_tool=FakeTool(),
        step_output_dir=tmp_path,
    )
    result = faa.investigate("ALT-TEST", max_steps=3)
    assert result["status"] == "completed"
    assert len(result["steps"]) == 1
    assert result["reports"]["final_report"].startswith("# Concise Final Investigation Report")
    assert "STEP_01_EVIDENCE_01" in result["reports"]["final_report"]
    assert result["steps"][0]["generated_code"] == 'evidence_results = {"transaction_check": True}'
    assert result["run_id"]
    assert result["detective_decision"]["decision"] == "inconclusive"
    # The mock's legitimacy entry cites no traceable ID -> abstain and review.
    assert result["needs_human_review"] is True
    assert result["detective_decision"]["human_review_reason"]


class FakeGemmaContinue:
    def __init__(self):
        self.responses = [
            json.dumps({
                "selected_lead": "Inspect transaction status.",
                "reason": "Verify the transaction record.",
                "evidence_refs": ["TX-TEST"],
                "tables_to_inspect": ["Transactions"],
                "columns_to_retrieve": {"Transactions": ["Transaction_ID", "Transaction_status"]},
                "expected_insight": "Confirm the status.",
            }),
            "evidence_results = {\"transaction_check\": True}",
            json.dumps({
                "integrated_assessment": "More evidence may be useful.",
                "new_findings": [],
                "decision_evidence_refs": ["TX-TEST"],
                "unresolved_questions": ["Who operated the device?"],
                "investigation_decision": "continue",
                "decision_reason": "A further lead may change the assessment.",
                "next_investigative_lead": "Review authentication history.",
            }),
        ]

    def generate(self, prompt, max_new_tokens=512):
        return self.responses.pop(0)


def test_safety_cap_pauses_without_rga_or_detective(tmp_path):
    gemma = FakeGemmaContinue()
    faa = FraudAnalystAssistant(
        gemma_client=gemma,
        report_generator=ReportGenerator(gemma),
        detective_agent=DetectiveAgent(gemma),
        evidence_tool=FakeTool(),
        step_output_dir=tmp_path,
    )
    result = faa.investigate("ALT-TEST", max_steps=1)
    assert result["status"] == "paused_max_steps"
    assert "reports" not in result
    assert "detective_decision" not in result


class PromptCaptureModel:
    def __init__(self, response):
        self.response = response
        self.prompts = []

    def generate(self, prompt, max_new_tokens=512):
        self.prompts.append(prompt)
        return self.response


def test_planning_prompt_receives_next_lead_handoff():
    model = PromptCaptureModel(json.dumps({
        "selected_lead": "Review authentication history for the customer.",
        "reason": "The previous analysis requested this lead.",
        "evidence_refs": ["ALT-TEST"],
        "tables_to_inspect": ["Transactions"],
        "columns_to_retrieve": {"Transactions": ["Transaction_ID"]},
        "expected_insight": "Identify the linked transaction.",
    }))
    faa = FraudAnalystAssistant(
        model_client=model,
        report_generator=object(),
        detective_agent=object(),
        evidence_tool=FakeTool(),
    )
    previous_steps = [{
        "analysis": {"next_investigative_lead": "Review authentication history."}
    }]
    plan = faa._planning_phase(
        {"alert": {"Alert_ID": "ALT-TEST"}},
        {"Transactions": {"columns": [{"name": "Transaction_ID"}]}},
        previous_steps,
        2,
    )
    assert "Review authentication history." in model.prompts[0]
    assert plan["requested_next_lead"] == "Review authentication history."


def test_planning_rejects_identifiers_not_present_in_case_evidence():
    from app.agents.fraud_analyst_assistant import FraudAnalystAssistant

    plan = {
        "selected_lead": "Inspect transaction velocity.",
        "reason": "A linked transaction is present.",
        "evidence_refs": ["TX-NOT-IN-SNAPSHOT"],
        "tables_to_inspect": ["Transactions"],
        "columns_to_retrieve": {"Transactions": ["Transaction_ID"]},
        "expected_insight": "Determine whether the activity is unusual.",
    }
    schemas = {
        "Transactions": {"columns": [{"name": "Transaction_ID"}]}
    }
    with pytest.raises(ValueError, match="absent from the supplied evidence"):
        FraudAnalystAssistant._validate_plan(
            plan, schemas, allowed_evidence_refs=["TX-VALID"]
        )


def test_analysis_rejects_unverifiable_evidence_references():
    from app.agents.fraud_analyst_assistant import FraudAnalystAssistant
    import pytest

    result = {
        "integrated_assessment": "A transaction was recorded.",
        "new_findings": [{
            "finding": "The transaction exists.",
            "direction": "neutral_unresolved",
            "evidence_refs": ["TX-FABRICATED"],
        }],
        "decision_evidence_refs": ["TX-VALID"],
        "unresolved_questions": [],
        "investigation_decision": "stop",
        "decision_reason": "No further material source is available.",
        "next_investigative_lead": None,
    }
    with pytest.raises(ValueError, match="absent from evidence"):
        FraudAnalystAssistant._validate_analysis_result(
            result, allowed_evidence_refs=["TX-VALID"]
        )


def test_chart_is_retained_when_vision_is_disabled(tmp_path):
    class FakeChartTool(FakeTool):
        def execute_generated_code(
            self, code, output_dir, timeout_seconds=30,
            allowed_tables=None, allowed_columns=None,
        ):
            return {
                "evidence_results": {"test_query": [{"Transaction_ID": "TX-TEST"}]},
                "stdout": "",
                "chart_path": str(tmp_path / "chart.png"),
                "generated_code": code,
            }

    model = FakeGemma()
    faa = FraudAnalystAssistant(
        model_client=model,
        report_generator=ReportGenerator(model),
        detective_agent=DetectiveAgent(model),
        evidence_tool=FakeChartTool(),
        function_calling_tool=None,
        step_output_dir=tmp_path,
    )
    result = faa.investigate("ALT-TEST", max_steps=1)
    step = result["steps"][0]
    assert result["status"] == "completed"
    assert step["chart_path"] == str(tmp_path / "chart.png")
    assert step["vision_agent_invoked"] is False
    assert "Vision Agent is disabled" in step["vision_skipped_reason"]


def test_json_schema_repair_receives_original_instructions():
    class RepairModel:
        def __init__(self):
            self.responses = [
                json.dumps({"valid": False}),
                json.dumps({"valid": True}),
            ]
            self.prompts = []
            self.budgets = []

        def generate(self, prompt, max_new_tokens=512):
            self.prompts.append(prompt)
            self.budgets.append(max_new_tokens)
            return self.responses.pop(0)

    model = RepairModel()
    faa = FraudAnalystAssistant(
        model_client=model,
        report_generator=object(),
        detective_agent=object(),
    )

    def validator(value):
        if value.get("valid") is not True:
            raise ValueError("valid must be true")

    result = faa._generate_json(
        "Return JSON with the field valid=true.",
        "Test phase",
        max_new_tokens=700,
        validator=validator,
    )
    assert result == {"valid": True}
    assert len(model.prompts) == 2
    assert "Return JSON with the field valid=true." in model.prompts[1]
    assert "valid must be true" in model.prompts[1]
    # v2: the repair uses the same budget as the original call; a smaller
    # repair budget truncated long Analysis JSON and caused failed repairs.
    assert model.budgets == [700, 700]


def test_information_gathering_repairs_empty_initial_code(tmp_path):
    class SequenceModel:
        def __init__(self):
            self.responses = ["", "evidence_results = {}"]
            self.stages = []

        def generate_with_stage(self, stage, prompt, max_new_tokens=512):
            self.stages.append(stage)
            return self.responses.pop(0)

    model = SequenceModel()
    faa = FraudAnalystAssistant(
        model_client=model,
        report_generator=object(),
        detective_agent=object(),
        step_output_dir=tmp_path,
    )
    plan = {
        "selected_lead": "Inspect the linked transaction record.",
        "tables_to_inspect": ["Transactions"],
        "columns_to_retrieve": {"Transactions": ["Transaction_ID"]},
    }
    schemas = {
        "Transactions": {
            "columns": [{"name": "Transaction_ID", "type": "TEXT"}],
            "foreign_keys": [],
        }
    }
    result = faa._information_gathering_phase(
        case_context={
            # v3: the alert timestamp is mandatory (post-alert boundary).
            "alert": {"Alert_ID": "ALT-TEST", "Alert_timestamp": "2026-01-01 00:00:00"},
            "transaction": {"Transaction_ID": "TX-TEST"},
        },
        schemas=schemas,
        previous_steps=[],
        plan=plan,
        step_number=1,
    )
    assert result["evidence_results"] == {}
    assert result["code_generation_attempts"] == 2
    assert model.stages == [
        "FAA Information-Gathering code",
        "FAA Information-Gathering code repair",
    ]


def test_compact_history_keeps_four_recent_steps_and_summarizes_older_steps():
    from app.agents.fraud_analyst_assistant import _compact_history

    previous_steps = []
    for number in range(1, 11):
        previous_steps.append({
            "step_number": number,
            "planning": {"selected_lead": f"Lead {number}"},
            "evidence": {
                "sessions": {
                    "table": "Network_Sessions",
                    "rows": [{"Session_ID": f"S-{number}"}],
                }
            },
            "source_record_ids": [f"S-{number}"],
            "analysis": {
                "integrated_assessment": f"Assessment {number}",
                "new_findings": [{"finding": f"Finding {number}", "kind": "observation"}],
                "unresolved_questions": [f"Question {number}"],
                "limitations": [f"Limitation {number}"],
                "investigation_decision": "continue",
                "next_investigative_lead": f"Next lead {number}",
            },
        })

    compacted = _compact_history(previous_steps)
    assert len(compacted) == 5  # one summary + four detailed recent steps
    assert compacted[0]["earlier_history_summary"]["earlier_steps_compacted"] == 6
    assert compacted[0]["earlier_history_summary"]["step_range"] == [1, 6]
    assert [item["step"] for item in compacted[1:]] == [7, 8, 9, 10]
    assert "Lead 1" in compacted[0]["earlier_history_summary"]["previously_attempted_leads"]


def test_repeated_identical_retrieval_without_new_records_triggers_guard(tmp_path):
    from app.agents.fraud_analyst_assistant import FraudAnalystAssistant

    request = {
        "queries": [{
            "name": "DeviceSessions",
            "operation": "query",
            "table": "Network_Sessions",
            "columns": ["Session_ID", "Device_ID"],
            "filters": [{"column": "Device_ID", "operator": "=", "value": "D0003294"}],
            "limit": 100,
        }]
    }

    class RepeatingFAA(FraudAnalystAssistant):
        def _load_case(self, alert_id):
            return (
                {"Alert_ID": alert_id, "Customer_ID": "C-TEST",
                 "Alert_timestamp": "2026-01-01 10:00:00", "Alert_type": "test"},
                {"Transaction_ID": "TX-TEST", "Customer_ID": "C-TEST",
                 "Timestamp": "2026-01-01 09:00:00"},
            )

        def _load_schemas(self):
            return {}

        def _planning_phase(self, *args, **kwargs):
            return {"selected_lead": "Query Network_Sessions for D0003294"}

        def _information_gathering_phase(self, *args, **kwargs):
            return {
                "evidence_results": {
                    "DeviceSessions": {
                        "table": "Network_Sessions",
                        "rows": [{"Session_ID": "S-REPEATED", "Device_ID": "D0003294"}],
                    }
                },
                "retrieval_request": request,
            }

        def _analysis_phase(self, **kwargs):
            return {
                "integrated_assessment": "The same session records were returned.",
                "new_findings": [],
                "decision_evidence_refs": ["S-REPEATED"],
                "unresolved_questions": ["KYC ownership remains unavailable."],
                "limitations": ["KYC ownership remains unavailable."],
                "investigation_decision": "continue",
                "decision_reason": "A new source may still help.",
                "next_investigative_lead": "Query Network_Sessions for D0003294",
            }

    faa = RepeatingFAA(
        model_client=object(),
        evidence_tool=FakeTool(),
        step_output_dir=tmp_path,
    )
    result = faa.investigate("ALT-TEST", max_steps=12, faa_only=True)

    assert result["status"] == "completed_faa_only"
    assert len(result["steps"]) == 4
    assert result["stop_reason"] == "deterministic_no_progress_guard"
    assert result["steps"][-1]["analysis"]["decision_source"] == "deterministic_no_progress_guard"
    assert result["steps"][-1]["no_progress_guard"]["triggered"] is True
    assert result["steps"][-1]["no_progress_guard"]["consecutive_identical_requests_without_new_records"] == 3
    assert any("no new source records or new field/value observations" in item
               for item in result["evidence_limitations"])
    assert result["needs_human_review"] is True
    assert "human reviewer" in result["human_review_reason"]
    assert "no fraud or legitimacy conclusion" in result["message"].lower()


def test_repeated_request_with_new_source_records_does_not_trigger_guard(tmp_path):
    from app.agents.fraud_analyst_assistant import FraudAnalystAssistant

    request = {
        "queries": [{
            "name": "DeviceSessions",
            "operation": "query",
            "table": "Network_Sessions",
            "columns": ["Session_ID", "Device_ID"],
            "filters": [{"column": "Device_ID", "operator": "=", "value": "D0003294"}],
            "limit": 100,
        }]
    }

    class NewRecordsFAA(FraudAnalystAssistant):
        def _load_case(self, alert_id):
            return (
                {"Alert_ID": alert_id, "Customer_ID": "C-TEST",
                 "Alert_timestamp": "2026-01-01 10:00:00", "Alert_type": "test"},
                {"Transaction_ID": "TX-TEST", "Customer_ID": "C-TEST",
                 "Timestamp": "2026-01-01 09:00:00"},
            )

        def _load_schemas(self):
            return {}

        def _planning_phase(self, *args, **kwargs):
            return {"selected_lead": "Query Network_Sessions for D0003294"}

        def _information_gathering_phase(self, *args, **kwargs):
            step_number = args[4]
            return {
                "evidence_results": {
                    "DeviceSessions": {
                        "table": "Network_Sessions",
                        "rows": [{"Session_ID": f"S-{step_number}", "Device_ID": "D0003294"}],
                    }
                },
                "retrieval_request": request,
            }

        def _analysis_phase(self, **kwargs):
            return {
                "integrated_assessment": "A new session record was returned.",
                "new_findings": [],
                "decision_evidence_refs": [],
                "unresolved_questions": ["More evidence may be useful."],
                "limitations": [],
                "investigation_decision": "continue",
                "decision_reason": "New records were retrieved.",
                "next_investigative_lead": "Query Network_Sessions for D0003294",
            }

    faa = NewRecordsFAA(
        model_client=object(),
        evidence_tool=FakeTool(),
        step_output_dir=tmp_path,
    )
    result = faa.investigate("ALT-TEST", max_steps=3, faa_only=True)
    assert result["status"] == "paused_max_steps"
    assert "stop_reason" not in result
    assert all("no_progress_guard" not in step for step in result["steps"])


def test_no_progress_guard_forces_human_review_even_if_detective_does_not():
    from app.agents.fraud_analyst_assistant import FraudAnalystAssistant

    result = {
        "stop_reason": "deterministic_no_progress_guard",
        "detective_decision": {
            "decision": "legitimate",
            "needs_human_review": False,
            "human_review_reason": "No review was initially requested.",
        },
    }
    FraudAnalystAssistant._apply_no_progress_human_review(result)
    assert result["needs_human_review"] is True
    assert result["detective_decision"]["needs_human_review"] is True
    assert "repeated equivalent retrievals" in result["human_review_reason"]


def test_semantic_retrieval_fingerprint_ignores_incidental_request_changes():
    from app.agents.fraud_analyst_assistant import _retrieval_request_fingerprint

    first = {
        "queries": [{
            "name": "sessions_for_device",
            "operation": "query",
            "table": "Network_Sessions",
            "columns": ["Session_ID", "Device_ID", "Customer_ID"],
            "filters": [
                {"column": "Device_ID", "operator": "=", "value": "D0003294"},
                {"column": "Session_start", "operator": "<=", "value": "2026-10-02 03:49:39"},
            ],
            "order_by": "Session_start",
            "descending": True,
            "limit": 100,
            "time_window": {
                "column": "Session_start", "anchor": "alert_timestamp", "hours_before": 24
            },
        }]
    }
    second = {
        "queries": [{
            "name": "city_values_for_customers",
            "operation": "query",
            "table": "Network_Sessions",
            "columns": ["City", "Customer_ID", "Session_ID"],
            "filters": list(reversed(first["queries"][0]["filters"])),
            "order_by": "Session_start",
            "descending": False,
            "limit": 50,
            "time_window": {
                "column": "Session_start", "anchor": "alert_timestamp", "hours_before": 24
            },
        }]
    }
    assert _retrieval_request_fingerprint(first) == _retrieval_request_fingerprint(second)


def test_semantic_no_progress_guard_stops_column_and_name_variations():
    from app.agents.fraud_analyst_assistant import _apply_no_progress_guard

    base_filter = [{"column": "Device_ID", "operator": "=", "value": "D0003294"}]
    steps = [{
        "source_record_ids": ["S-1"],
        "evidence": {"sessions": {"table": "Network_Sessions", "rows": [{
            "Session_ID": "S-1", "Device_ID": "D0003294", "Customer_ID": "C-1"
        }]}},
        "retrieval_request": {"queries": [{
            "name": "initial", "operation": "query", "table": "Network_Sessions",
            "columns": ["Session_ID", "Device_ID", "Customer_ID"],
            "filters": base_filter, "limit": 100,
        }]},
        "analysis": {"investigation_decision": "continue", "limitations": []},
    }]
    for number, columns in enumerate((
        ["Session_ID", "Device_ID"],
        ["Customer_ID", "Session_ID"],
        ["Device_ID", "Customer_ID", "Session_ID"],
    ), start=2):
        steps.append({
            "source_record_ids": ["S-1"],
            "evidence": {"sessions": {"table": "Network_Sessions", "rows": [{
                "Session_ID": "S-1", "Device_ID": "D0003294", "Customer_ID": "C-1"
            }]}},
            "retrieval_request": {"queries": [{
                "name": f"renamed_query_{number}", "operation": "query",
                "table": "Network_Sessions", "columns": columns,
                "filters": base_filter, "limit": 100 + number,
            }]},
            "analysis": {"investigation_decision": "continue", "limitations": []},
        })

    guard = _apply_no_progress_guard(steps)
    assert guard["triggered"] is True
    assert guard["consecutive_semantic_requests_without_new_evidence"] == 3


def test_new_fields_on_existing_source_records_count_as_progress():
    from app.agents.fraud_analyst_assistant import _apply_no_progress_guard

    request = {"queries": [{
        "name": "sessions", "operation": "query", "table": "Network_Sessions",
        "columns": ["Session_ID", "Device_ID", "Customer_ID", "City"],
        "filters": [{"column": "Device_ID", "operator": "=", "value": "D0003294"}],
        "limit": 100,
    }]}
    rows = [
        {"Session_ID": "S-1", "Device_ID": "D0003294", "Customer_ID": "C-1"},
        {"Session_ID": "S-1", "Device_ID": "D0003294", "Customer_ID": "C-1", "City": "Lahore"},
        {"Session_ID": "S-1", "Device_ID": "D0003294", "Customer_ID": "C-1", "City": "Lahore"},
        {"Session_ID": "S-1", "Device_ID": "D0003294", "Customer_ID": "C-1", "City": "Lahore"},
        {"Session_ID": "S-1", "Device_ID": "D0003294", "Customer_ID": "C-1", "City": "Lahore"},
    ]
    steps = []
    for row in rows:
        steps.append({
            "source_record_ids": ["S-1"],
            "evidence": {"sessions": {"table": "Network_Sessions", "rows": [row]}},
            "retrieval_request": request,
            "analysis": {"investigation_decision": "continue", "limitations": []},
        })
    assert _apply_no_progress_guard(steps[:3]) is None
    guard = _apply_no_progress_guard(steps)
    assert guard["triggered"] is True
    assert guard["consecutive_semantic_requests_without_new_evidence"] == 3


def test_explicit_analysis_table_handoff_overrides_stale_planning_table():
    schemas = {
        "Network_Sessions": {"columns": [{"name": name} for name in (
            "Session_ID", "Device_ID", "Customer_ID", "Session_start", "City", "IP_address"
        )]},
        "Customer_Device": {"columns": [{"name": name} for name in (
            "Customer_Device_ID", "Customer_ID", "Device_ID", "First_seen", "Last_seen", "Link_status"
        )]},
    }
    plan = {
        "selected_lead": "Continue examining Network_Sessions for D0003294.",
        "reason": "More session details may help.",
        "expected_insight": "Compare session locations.",
        "evidence_refs": ["ALT-TEST"],
        "tables_to_inspect": ["Network_Sessions"],
        "columns_to_retrieve": {"Network_Sessions": ["Session_ID", "Device_ID", "City"]},
    }
    handoff = (
        "Query Customer_Device to identify the primary account holder and "
        "verify ownership of Device_ID D0003294."
    )
    playbook = {"useful_columns": {"Customer_Device": ["First_seen", "Last_seen", "Link_status"]}}

    fixed = FraudAnalystAssistant._enforce_next_lead_handoff(
        plan, handoff, schemas, playbook
    )
    fixed, _ = FraudAnalystAssistant._normalize_plan(
        fixed, schemas, allowed_evidence_refs=["ALT-TEST"]
    )
    FraudAnalystAssistant._validate_plan(
        fixed, schemas, allowed_evidence_refs=["ALT-TEST"]
    )

    assert fixed["selected_lead"] == handoff
    assert fixed["tables_to_inspect"] == ["Customer_Device"]
    assert {"Customer_ID", "Device_ID", "First_seen", "Last_seen", "Link_status"}.issubset(
        set(fixed["columns_to_retrieve"]["Customer_Device"])
    )
    assert fixed["handoff_enforced"]["required_tables"] == ["Customer_Device"]


def test_planning_adds_every_table_explicitly_named_in_its_lead():
    schemas = {
        "Network_Sessions": {"columns": [{"name": name} for name in (
            "Session_ID", "Device_ID", "Customer_ID", "Session_start", "City", "IP_address"
        )]},
        "Customer_Device": {"columns": [{"name": name} for name in (
            "Customer_Device_ID", "Customer_ID", "Device_ID", "First_seen", "Last_seen", "Link_status"
        )]},
    }
    plan = {
        "selected_lead": (
            "Investigate Network_Sessions for D001234 using the linked "
            "Customer_Device rows for C002322."
        ),
        "reason": "Check device sharing.",
        "expected_insight": "Identify linked customers and sessions.",
        "evidence_refs": [],
        "tables_to_inspect": ["Network_Sessions"],
        "columns_to_retrieve": {
            "Network_Sessions": ["Session_ID", "Device_ID", "Customer_ID", "City"]
        },
    }
    fixed = FraudAnalystAssistant._enforce_lead_table_closure(
        plan, schemas,
        {"useful_columns": {"Customer_Device": ["First_seen", "Last_seen", "Link_status"]}},
    )
    fixed, _ = FraudAnalystAssistant._normalize_plan(fixed, schemas)
    FraudAnalystAssistant._validate_plan(fixed, schemas)

    assert fixed["tables_to_inspect"] == ["Network_Sessions", "Customer_Device"]
    assert {"Customer_Device_ID", "Customer_ID", "Device_ID", "First_seen"}.issubset(
        set(fixed["columns_to_retrieve"]["Customer_Device"])
    )
    assert fixed["lead_table_closure"]["added_tables"] == ["Customer_Device"]


def test_explicit_no_time_filter_removes_stale_time_windows_and_queries_all_lead_tables(tmp_path):
    from app.agents.fraud_analyst_assistant import _lead_requests_unbounded_history
    from app.tools import code_execution_tool

    lead = (
        "Query Network_Sessions and Customer_Device for Device_ID D001234 "
        "with no time filter to establish whether historical records exist."
    )
    assert _lead_requests_unbounded_history(lead)

    class CodeModel:
        def __init__(self):
            self.responses = [
                {"queries": [{
                    "name": "sessions", "operation": "query",
                    "table": "Network_Sessions",
                    "columns": ["Session_ID", "Device_ID", "Customer_ID", "Session_start"],
                    "filters": [
                        {"column": "Device_ID", "operator": "=", "value": "D001234"},
                        {"column": "Session_start", "operator": "<=", "value": "2026-10-02 03:49:39"},
                    ],
                    "limit": 100,
                    "time_window": {"column": "Session_start", "anchor": "alert_timestamp", "hours_before": 24},
                }]},
                {"queries": [
                    {
                        "name": "sessions", "operation": "query",
                        "table": "Network_Sessions",
                        "columns": ["Session_ID", "Device_ID", "Customer_ID", "Session_start"],
                        "filters": [
                            {"column": "Device_ID", "operator": "=", "value": "D001234"},
                            {"column": "Session_start", "operator": "<=", "value": "2026-10-02 03:49:39"},
                        ],
                        "limit": 100,
                        "time_window": {"column": "Session_start", "anchor": "alert_timestamp", "hours_before": 24},
                    },
                    {
                        "name": "device_links", "operation": "query",
                        "table": "Customer_Device",
                        "columns": ["Customer_Device_ID", "Customer_ID", "Device_ID", "First_seen", "Last_seen", "Link_status"],
                        "filters": [
                            {"column": "Device_ID", "operator": "=", "value": "D001234"},
                            {"column": "First_seen", "operator": "<=", "value": "2026-10-02 03:49:39"},
                        ],
                        "limit": 100,
                        "time_window": {"column": "First_seen", "anchor": "alert_timestamp", "hours_before": 24},
                    },
                ]},
            ]

        def generate(self, prompt, max_new_tokens=512):
            return json.dumps(self.responses.pop(0))

    class CaptureTool:
        def validate_retrieval_request(self, request, **kwargs):
            return code_execution_tool.validate_retrieval_request(request, **kwargs)

        def execute_retrieval_request(self, request, **kwargs):
            self.request = request
            self.kwargs = kwargs
            return {"evidence_results": {}, "stdout": "captured", "chart_path": None}

    schemas = {
        "Network_Sessions": {"columns": [{"name": name} for name in (
            "Session_ID", "Device_ID", "Customer_ID", "Session_start", "Session_end",
            "IP_address", "City", "Network_type", "ISP", "Latitude", "Longitude"
        )]},
        "Customer_Device": {"columns": [{"name": name} for name in (
            "Customer_Device_ID", "Customer_ID", "Device_ID", "First_seen", "Last_seen", "Link_status"
        )]},
    }
    plan = {
        "selected_lead": lead,
        "expected_insight": "Establish whether the device has any pre-alert history.",
        "tables_to_inspect": ["Network_Sessions", "Customer_Device"],
        "columns_to_retrieve": {
            "Network_Sessions": ["Session_ID", "Device_ID", "Customer_ID", "Session_start"],
            "Customer_Device": ["Customer_Device_ID", "Customer_ID", "Device_ID", "First_seen", "Last_seen", "Link_status"],
        },
    }
    case_context = {
        "alert": {"Alert_ID": "ALT0000002", "Alert_timestamp": "2026-10-02 03:49:39"},
        "transaction": {"Timestamp": "2026-10-02 03:40:00"},
        "case_time_anchor": {
            "alert_timestamp": "2026-10-02 03:49:39",
            "transaction_timestamp": "2026-10-02 03:40:00",
        },
    }
    tool = CaptureTool()
    faa = FraudAnalystAssistant(
        model_client=PromptCaptureModel("{}"),
        code_model_client=CodeModel(),
        evidence_tool=tool,
        step_output_dir=tmp_path,
    )
    result = faa._structured_information_gathering_phase(
        case_context, schemas, [], plan, 1
    )

    assert result["retrieval_generation"]["repaired"] is True
    assert {query["table"] for query in tool.request["queries"]} == {
        "Network_Sessions", "Customer_Device"
    }
    for query in tool.request["queries"]:
        assert "time_window" not in query
        time_column = "Session_start" if query["table"] == "Network_Sessions" else "First_seen"
        assert all(item["column"] != time_column for item in query["filters"])
        assert any(item["column"] == "Device_ID" for item in query["filters"])
    assert result["retrieval_normalization_notes"]


def test_explicit_time_scope_parser_uses_only_stated_durations_and_anchor():
    from app.agents.fraud_analyst_assistant import _extract_lead_time_scope

    assert _extract_lead_time_scope(
        "Inspect the previous 3 days of Network_Sessions before the transaction."
    ) == {
        "mode": "bounded",
        "hours_options": [72.0],
        "default_hours": 72.0,
        "anchor": "transaction_timestamp",
    }
    assert _extract_lead_time_scope(
        "Review recent authentication activity."
    ) is None
    assert _extract_lead_time_scope(
        "Check all available history with no time filter."
    ) == {"mode": "unbounded"}
