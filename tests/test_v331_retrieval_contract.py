"""v3.3.1 regression tests for the DeepSeek structured-retrieval contract.

Background (Kaggle run 96866219a3e4, ALT0000002): Planning selected
``cross_account_device`` correctly, but Information Gathering failed with
"Retrieval request must contain only a 'queries' array." Both repair attempts
returned the *planning action object* (action_id/description/objective/
parameters/registry_version) instead of a retrieval request.

Root cause: the retrieval stage passed its whole prompt as the repair
``output_contract``. ``generate_validated_json`` bounds the contract to 3500
characters (70% head + 30% tail), which removed the ``{"queries": [...]}``
shape (located in the middle of a ~18k character prompt) and kept the
CANONICAL ACTION JSON from the head. The repair prompt's "OUTPUT CONTRACT" thus
showed the planning action as the only complete JSON example, and a
deterministic (temperature 0) model copied it twice.

Every database used here is a tiny SYNTHETIC SQLite fixture built from
app/database/models.py; no operational customer rows are read.
"""

import json
import re
from datetime import datetime

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.agents.fraud_analyst_assistant import FraudAnalystAssistant
from app.agents.single_call_fraud_analyst_assistant import StagedFraudAnalystAssistant
from app.database import models
from app.tools import code_execution_tool as tool
from app.utils import model_output
from app.utils.evidence_ledger import EvidenceLedger
from app.utils.model_output import (
    JSONExtractionError,
    JSONGenerationValidationError,
    extract_json_object,
    generate_validated_json,
)


# ---------------------------------------------------------------------------
# Synthetic multi-account / shared-device fixture
# ---------------------------------------------------------------------------
ALERT_TS = "2026-05-01 10:22:00"

PLANNING_ACTION_ECHO = {
    "action_id": "cross_account_device",
    "description": "Investigate device reuse and linked activity across customer accounts.",
    "objective": "Whether the device is linked to multiple accounts.",
    "parameters": {
        "customer_id": "C1", "transaction_id": "TX2", "session_id": "S1",
        "device_id": "D1", "time_scope": None,
        "selected_tables": ["Customer_Device", "Network_Sessions", "Transactions"],
    },
    "registry_version": "1.0",
}


def _ts(text):
    return datetime.fromisoformat(text)


def build_shared_device_db(path):
    engine = create_engine(f"sqlite:///{path}")
    models.Base.metadata.create_all(engine)
    with Session(engine) as session:
        for cid, city in (("C1", "Lahore"), ("C2", "Karachi"), ("C3", "Multan"),
                          ("C4", "Quetta"), ("C9", "Sialkot")):
            session.add(models.Customers(
                Customer_ID=cid, Reg_Date=_ts("2025-01-01 00:00:00"),
                Acc_Status="active", City=city, Customer_segment="retail",
            ))
        for did in ("D1", "D2"):
            session.add(models.Devices(
                Device_ID=did, Device_type="phone", Device_OS="android",
                Device_model="M", Device_first_seen=_ts("2025-01-01 00:00:00"),
                Device_last_seen=_ts("2026-05-01 10:40:00"), Device_status="active",
            ))
        session.flush()
        links = [
            ("CD1", "C1", "D1", "2025-03-01 00:00:00"),   # alerted customer
            ("CD2", "C2", "D1", "2026-04-30 12:00:00"),   # linked before alert
            ("CD3", "C3", "D1", "2026-05-01 09:00:00"),   # linked before alert
            ("CD4", "C4", "D1", "2026-05-02 08:00:00"),   # AFTER the alert
            ("CD9", "C9", "D2", "2026-04-01 00:00:00"),   # unrelated device
        ]
        for link_id, cid, did, first_seen in links:
            session.add(models.CustomerDevice(
                Customer_Device_ID=link_id, Customer_ID=cid, Device_ID=did,
                First_seen=_ts(first_seen), Last_seen=_ts("2026-05-01 10:30:00"),
                Link_status="active",
            ))
        sessions = [
            ("S1", "C1", "D1", "2026-05-01 10:00:00"),   # alert session
            ("S2", "C2", "D1", "2026-05-01 09:30:00"),   # inside 24h
            ("S3", "C3", "D1", "2026-05-01 08:00:00"),   # inside 24h
            ("S4", "C2", "D1", "2026-04-20 08:00:00"),   # outside 24h
            ("S5", "C3", "D1", "2026-05-01 11:00:00"),   # AFTER the alert
            ("S9", "C9", "D2", "2026-05-01 09:00:00"),   # unrelated device
        ]
        for sid, cid, did, start in sessions:
            session.add(models.NetworkSessions(
                Session_ID=sid, Customer_ID=cid, Device_ID=did,
                Session_start=_ts(start), Session_end=_ts(start),
                IP_address="10.0.0.1", City="Lahore", Network_type="wifi",
            ))
        session.flush()
        transactions = [
            ("TX2", "C1", "S1", "2026-05-01 10:19:00"),   # alerted
            ("TX21", "C2", "S2", "2026-05-01 09:35:00"),
            ("TX31", "C3", "S3", "2026-05-01 08:10:00"),
            ("TX22", "C2", "S4", "2026-04-20 08:05:00"),
            ("TX35", "C3", "S5", "2026-05-01 11:05:00"),  # AFTER the alert
        ]
        for tid, cid, sid, when in transactions:
            session.add(models.Transactions(
                Transaction_ID=tid, Customer_ID=cid, Session_ID=sid,
                Receiver_ID="C9", Timestamp=_ts(when), Transaction_Type="transfer",
                Amount=1000, Currency="PKR", Channel="mobile_app",
                Transaction_status="success", Sender_balance_before=5000,
                Sender_balance_after=4000,
            ))
        session.flush()
        session.add(models.FraudAlerts(
            Alert_ID="ALT-MAD", Customer_ID="C1", Transaction_ID="TX2",
            Alert_timestamp=_ts(ALERT_TS), Alert_type="rapid_multi_account_device_use",
            Criticality_score=69, Criticality_level="medium",
            Alert_source="synthetic", Alert_status="open",
        ))
        session.commit()
    engine.dispose()


@pytest.fixture
def shared_device_db(tmp_path, monkeypatch):
    path = tmp_path / "shared_device.db"
    build_shared_device_db(path)
    monkeypatch.setattr(tool, "OPERATIONAL_DB_PATH", path)
    return path


# ---------------------------------------------------------------------------
# Scripted models
# ---------------------------------------------------------------------------
PLAN = {
    "selected_lead": (
        "Check whether the resolved Device_ID D1 is linked to multiple customer "
        "accounts in Customer_Device and whether Network_Sessions on D1 overlap "
        "in the 24h window before the alert."
    ),
    "reason": "Shared-device reuse across accounts may indicate account takeover or mule activity.",
    "evidence_refs": ["S1"],
    "tables_to_inspect": ["Customer_Device", "Network_Sessions"],
    "columns_to_retrieve": {
        "Customer_Device": ["Customer_Device_ID", "Customer_ID", "Device_ID",
                            "First_seen", "Last_seen", "Link_status"],
        "Network_Sessions": ["Session_ID", "Customer_ID", "Device_ID",
                             "Session_start", "IP_address", "City"],
    },
    "expected_insight": "Number of accounts linked to D1 and overlapping sessions.",
    "canonical_action_id": "cross_account_device",
}

VALID_REQUEST = {
    "queries": [
        {
            "name": "device_links",
            "operation": "query",
            "table": "Customer_Device",
            "columns": ["Customer_Device_ID", "Customer_ID", "Device_ID",
                        "First_seen", "Link_status"],
            "filters": [{"column": "Device_ID", "operator": "=", "value": "D1"}],
            "order_by": "First_seen",
            "descending": False,
            "limit": 100,
        },
        {
            "name": "device_sessions_24h",
            "operation": "query",
            "table": "Network_Sessions",
            "columns": ["Session_ID", "Customer_ID", "Device_ID", "Session_start",
                        "IP_address", "City"],
            "filters": [{"column": "Device_ID", "operator": "=", "value": "D1"}],
            "order_by": "Session_start",
            "descending": False,
            "limit": 100,
            "time_window": {"column": "Session_start", "anchor": "alert_timestamp",
                            "hours_before": 24},
        },
    ]
}

ANALYSIS = {
    "integrated_assessment": "Device D1 is linked to C1, C2 and C3 before the alert, with overlapping sessions.",
    "new_findings": [{
        "finding": "Three customer accounts are linked to device D1 before the alert.",
        "kind": "observation",
        "direction": "fraud_supporting",
        "evidence_refs": ["CD1", "CD2", "CD3"],
    }],
    "decision_evidence_refs": ["CD2", "S2"],
    "unresolved_questions": [],
    "investigation_decision": "stop",
    "decision_reason": "Linked-account evidence is sufficient for the report.",
    "next_investigative_lead": None,
}


class QwenStub:
    model_id = "test-qwen"

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []
        self.call_metrics = []
        self.load_metrics = {"max_model_len": 32768}

    def count_prompt_tokens(self, prompt):
        return max(1, len(prompt) // 4)

    def generate_with_stage(self, stage, prompt, max_new_tokens=512):
        self.prompts.append((stage, prompt))
        self.call_metrics.append({"stage": stage})
        return self.responses.pop(0)


class ContractFollowingCoder:
    """Deterministic stand-in for DeepSeek-Coder's observed behaviour.

    * The initial call returns ``initial`` (default: prose, no JSON), as in the
      failed Kaggle run.
    * A repair call copies the first complete JSON object shown in the repair
      prompt's OUTPUT CONTRACT section, which is what a temperature-0 model did
      when the contract section only contained the planning action. When the
      contract section exposes the retrieval schema, the model follows it and
      returns ``fixed`` (a valid retrieval request).
    """

    model_id = "test-deepseek"

    def __init__(self, initial="I will look at the device links for this case.",
                 fixed=None):
        self.initial = initial
        self.fixed = fixed or VALID_REQUEST
        self.prompts = []
        self.call_metrics = []

    @staticmethod
    def contract_section(prompt):
        match = re.search(
            r"OUTPUT CONTRACT:\n(.*?)(?:\n\n[A-Z][A-Z /()-]+:\n|\Z)",
            prompt, flags=re.S,
        )
        return match.group(1) if match else ""

    def generate_with_stage(self, stage, prompt, max_new_tokens=512):
        self.prompts.append((stage, prompt))
        self.call_metrics.append({"stage": stage})
        if "repair" not in stage:
            return self.initial
        section = self.contract_section(prompt)
        if '"queries"' in section:
            return json.dumps(self.fixed)
        start = section.find("{")
        if start < 0:
            return "no json"
        value, _ = json.JSONDecoder().raw_decode(section, start)
        return json.dumps(value)


class SequenceCoder:
    """Returns scripted responses in order and records every prompt."""

    model_id = "test-deepseek"

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []
        self.call_metrics = []

    def generate_with_stage(self, stage, prompt, max_new_tokens=512):
        self.prompts.append((stage, prompt))
        self.call_metrics.append({"stage": stage})
        return self.responses.pop(0)


def run_case(tmp_path, coder, qwen_responses=None, max_steps=1):
    qwen = QwenStub(qwen_responses or [json.dumps(PLAN), json.dumps(ANALYSIS)])
    faa = StagedFraudAnalystAssistant(
        model_client=qwen,
        code_model_client=coder,
        step_output_dir=tmp_path / "artifacts",
        run_id="regression",
    )
    result = faa.investigate("ALT-MAD", max_steps=max_steps, faa_only=True)
    return result, qwen, faa


# ---------------------------------------------------------------------------
# Root-cause reproduction (the Kaggle failure)
# ---------------------------------------------------------------------------
def test_repair_contract_exposes_queries_schema_and_recovers(tmp_path, shared_device_db):
    """The exact Kaggle failure pattern now recovers on the first repair."""
    coder = ContractFollowingCoder()
    result, _, _ = run_case(tmp_path, coder)

    step = result["steps"][0]
    assert step.get("retrieval_failure") is None, step.get("retrieval_failure")
    assert result["status"] == "completed_faa_only"
    attempts = step["retrieval_candidate_attempts"]
    assert attempts[0]["status"] == "rejected_unparseable"
    assert "No JSON object" in attempts[0]["error"]
    assert attempts[0]["raw_response_excerpt"].startswith("I will look")
    assert attempts[-1]["status"] == "executed"
    for stage, prompt in coder.prompts[1:]:
        section = coder.contract_section(prompt)
        assert '"queries"' in section
        assert '"action_id"' not in section
        assert "NOT a planning" in prompt or "not a planning" in prompt.lower()


def test_retrieval_contract_is_never_truncated_in_repair_prompt(tmp_path, shared_device_db):
    coder = SequenceCoder(["no json here", json.dumps(VALID_REQUEST)])
    run_case(tmp_path, coder)
    _, repair_prompt = coder.prompts[1]
    section = ContractFollowingCoder.contract_section(repair_prompt)
    assert "...[omitted]..." not in section
    assert '"queries"' in section and '"time_window"' in section


def test_original_prompt_does_not_expose_planning_action_as_copyable_json(
    tmp_path, shared_device_db
):
    coder = SequenceCoder([json.dumps(VALID_REQUEST)])
    run_case(tmp_path, coder)
    _, prompt = coder.prompts[0]
    assert '"action_id"' not in prompt
    assert "cross_account_device" in prompt   # action still given as context
    assert "D1" in prompt                     # resolved identifiers still given
    # The output contract is the last thing the model reads.
    assert prompt.rstrip().endswith('{"queries": [')  or 'Begin your answer with {"queries"' in prompt[-600:]


# ---------------------------------------------------------------------------
# 1-6 Retrieval schema
# ---------------------------------------------------------------------------
ALLOWED_TABLES = ["Customer_Device", "Network_Sessions"]
ALLOWED_COLUMNS = PLAN["columns_to_retrieve"]
ANCHOR = {"alert_timestamp": ALERT_TS, "transaction_timestamp": "2026-05-01 10:19:00"}


def validate(request):
    return tool.validate_retrieval_request(
        request, allowed_tables=ALLOWED_TABLES, allowed_columns=ALLOWED_COLUMNS,
        case_time_anchor=ANCHOR,
    )


def test_valid_queries_request_passes():
    clean = validate(json.loads(json.dumps(VALID_REQUEST)))
    assert [q["table"] for q in clean["queries"]] == ["Customer_Device", "Network_Sessions"]


def test_planning_action_object_is_rejected_with_diagnostic():
    with pytest.raises(ValueError) as error:
        validate(dict(PLANNING_ACTION_ECHO))
    message = str(error.value)
    assert "only a 'queries' array" in message
    assert "action_id" in message            # received keys are named
    assert "planning action" in message.lower()


def test_missing_queries_rejected():
    with pytest.raises(ValueError, match="queries"):
        validate({})
    with pytest.raises(ValueError, match="queries"):
        validate({"query": VALID_REQUEST["queries"]})


def test_unexpected_top_level_keys_rejected():
    request = json.loads(json.dumps(VALID_REQUEST))
    request["action_id"] = "cross_account_device"
    with pytest.raises(ValueError, match="only a 'queries' array"):
        validate(request)


def test_planning_action_wrapped_in_queries_is_rejected():
    with pytest.raises(ValueError):
        validate({"queries": [dict(PLANNING_ACTION_ECHO)]})


@pytest.mark.parametrize("query", [
    "SELECT * FROM Customer_Device",
    {"name": "x", "operation": "sql", "table": "Customer_Device",
     "columns": ["Customer_Device_ID"]},
    {"name": "x", "operation": "query", "table": "Customer_Device", "columns": []},
    {"name": "x", "operation": "query", "table": "Customer_Device",
     "columns": ["Customer_Device_ID"], "sql": "DROP TABLE Devices"},
])
def test_invalid_query_item_structure_rejected(query):
    with pytest.raises(ValueError):
        validate({"queries": [query]})


@pytest.mark.parametrize("query", [
    {"name": "x", "operation": "query", "table": "KYC_records",
     "columns": ["KYC_ID"]},
    {"name": "x", "operation": "query", "table": "Customer_Device",
     "columns": ["Customer_Device_ID", "Password"]},
    {"name": "x", "operation": "query", "table": "Customer_Device",
     "columns": ["Customer_Device_ID"],
     "filters": [{"column": "CNIC", "operator": "=", "value": "1"}]},
])
def test_unapproved_tables_and_columns_rejected(query):
    with pytest.raises(ValueError):
        validate({"queries": [query]})


# ---------------------------------------------------------------------------
# 7-16 Parsing and repair
# ---------------------------------------------------------------------------
def test_extracts_plain_json():
    assert extract_json_object('{"queries": []}') == {"queries": []}


def test_extracts_fenced_json():
    text = 'Here you go:\n```json\n{"queries": [{"name": "a"}]}\n```\nDone.'
    assert extract_json_object(text) == {"queries": [{"name": "a"}]}


def test_extracts_json_surrounded_by_text():
    text = 'Sure. The request is {"queries": [{"name": "a"}]} as requested.'
    assert extract_json_object(text) == {"queries": [{"name": "a"}]}


@pytest.mark.parametrize("text, truncated", [
    ("", False), ("   \n ", False), ("I cannot help with that.", False),
    ('{"queries": [{"name": "a", "table": "Customer_De', True),
])
def test_empty_non_json_and_truncated_outputs_raise_extraction_error(text, truncated):
    with pytest.raises(JSONExtractionError) as error:
        extract_json_object(text)
    assert error.value.truncated is truncated


class Recorder:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def generate(self, prompt, max_new_tokens=512):
        self.prompts.append(prompt)
        return self.responses.pop(0)


def _queries_only(value):
    if set(value) != {"queries"}:
        raise ValueError("Retrieval request must contain only a 'queries' array.")


def test_invalid_output_triggers_repair_with_actual_response_and_error():
    client = Recorder(["totally not json", '{"queries": [1]}'])
    result, info = generate_validated_json(
        client, "Stage", "PROMPT", max_new_tokens=100, validator=_queries_only,
        output_contract='{"queries": [...]}', max_repair_attempts=2,
    )
    assert result == {"queries": [1]}
    repair = client.prompts[1]
    assert "totally not json" in repair
    assert "No JSON object found" in repair
    assert info["attempt_log"][0]["phase"] == "parse"
    assert info["attempt_log"][1]["phase"] == "accepted"


def test_repair_never_returns_the_planning_object_itself():
    """The loop only accepts what the model produced, never a context object."""
    client = Recorder(["no json", json.dumps(PLANNING_ACTION_ECHO),
                       json.dumps(PLANNING_ACTION_ECHO)])
    with pytest.raises(JSONGenerationValidationError) as error:
        generate_validated_json(
            client, "Stage", "PROMPT", max_new_tokens=100, validator=_queries_only,
            output_contract='{"queries": [...]}', max_repair_attempts=2,
        )
    info = error.value.generation_info
    assert info["model_calls"] == 3
    assert [entry["phase"] for entry in info["attempt_log"]] == [
        "parse", "validate", "validate"]


def test_valid_second_repair_accepted():
    client = Recorder(["x", '{"wrong": 1}', '{"queries": [2]}'])
    result, info = generate_validated_json(
        client, "Stage", "PROMPT", max_new_tokens=100, validator=_queries_only,
        output_contract="C", max_repair_attempts=2,
    )
    assert result == {"queries": [2]}
    assert info["repair_attempts"] == 2


def test_two_failed_repairs_stop_with_precise_error():
    client = Recorder(["x", "y", "z"])
    with pytest.raises(JSONGenerationValidationError) as error:
        generate_validated_json(
            client, "Stage", "PROMPT", max_new_tokens=100, validator=_queries_only,
            output_contract="C", max_repair_attempts=2,
        )
    assert "No JSON object found" in str(error.value.last_error)
    assert error.value.generation_info["repair_attempts"] == 2


def test_repeated_identical_invalid_outputs_are_diagnosed():
    same = json.dumps(PLANNING_ACTION_ECHO)
    client = Recorder([same, same, same])
    with pytest.raises(JSONGenerationValidationError) as error:
        generate_validated_json(
            client, "Stage", "PROMPT", max_new_tokens=100, validator=_queries_only,
            output_contract="C", max_repair_attempts=2,
        )
    info = error.value.generation_info
    assert info["repeated_identical_responses"] == 2
    assert "IDENTICAL" in client.prompts[2]


def test_repair_prompt_never_truncates_explicit_contract():
    long_contract = "RULE " * 1200 + '{"queries": []}'
    client = Recorder(["x", '{"queries": [1]}'])
    generate_validated_json(
        client, "Stage", "PROMPT", max_new_tokens=100, validator=_queries_only,
        output_contract=long_contract, max_repair_attempts=1,
    )
    assert long_contract in client.prompts[1]


def test_end_to_end_two_failed_repairs_stop_for_human_review(tmp_path, shared_device_db):
    echo = json.dumps(PLANNING_ACTION_ECHO)
    coder = SequenceCoder(["no json", echo, echo])
    result, _, _ = run_case(tmp_path, coder)
    step = result["steps"][0]
    assert result["status"] == "stopped_for_human_review"
    assert result["case_disposition"] == "human_review"
    failure = step["retrieval_failure"]
    assert failure["status"] == "repair_budget_exhausted"
    assert failure["repair_attempts"] == 2
    assert "planning action" in failure["error"].lower()
    assert failure["error_class"] == "schema_validation"
    assert failure["repeated_identical_responses"] == 1
    assert step["retrieval_execution_log"] == []
    assert "information_gathering" in result["human_review_reason"].lower() or \
        "retrieval" in result["human_review_reason"].lower()


# ---------------------------------------------------------------------------
# 17-24 Pipeline integration
# ---------------------------------------------------------------------------
class SpyTool:
    """Wraps the real executor module and records which calls happen."""

    def __init__(self):
        self.validated = []
        self.executed = []

    def __getattr__(self, name):
        return getattr(tool, name)

    def validate_retrieval_request(self, request, **kwargs):
        self.validated.append(request)
        return tool.validate_retrieval_request(request, **kwargs)

    def execute_retrieval_request(self, request, output_dir, **kwargs):
        # The deterministic relationship bootstrap is a trusted, model-free
        # query; only model-derived retrieval requests are recorded here.
        names = {q.get("name") for q in request.get("queries", [])}
        if names != {"alert_transaction_session"}:
            self.executed.append(request)
        return tool.execute_retrieval_request(request, output_dir, **kwargs)


def _spy_case(tmp_path, coder):
    qwen = QwenStub([json.dumps(PLAN), json.dumps(ANALYSIS)])
    spy = SpyTool()
    faa = StagedFraudAnalystAssistant(
        model_client=qwen, code_model_client=coder, evidence_tool=spy,
        step_output_dir=tmp_path / "artifacts", run_id="spy",
    )
    return faa.investigate("ALT-MAD", max_steps=1, faa_only=True), spy


def test_canonical_action_reaches_retrieval_generator(tmp_path, shared_device_db):
    coder = SequenceCoder([json.dumps(VALID_REQUEST)])
    result, _, _ = run_case(tmp_path, coder)
    _, prompt = coder.prompts[0]
    assert "cross_account_device" in prompt
    assert PLAN["expected_insight"] in prompt
    assert result["steps"][0]["planning"]["action"]["action_id"] == "cross_account_device"


def test_generated_request_reaches_validator_and_executor(tmp_path, shared_device_db):
    result, spy = _spy_case(tmp_path, SequenceCoder([json.dumps(VALID_REQUEST)]))
    assert len(spy.validated) == 1 and set(spy.validated[0]) == {"queries"}
    assert len(spy.executed) == 1
    assert result["steps"][0]["retrieval_request"]["queries"][0]["table"] == "Customer_Device"


def test_invalid_requests_never_reach_sql_execution(tmp_path, shared_device_db):
    echo = json.dumps(PLANNING_ACTION_ECHO)
    result, spy = _spy_case(tmp_path, SequenceCoder(["no json", echo, echo]))
    assert spy.executed == []           # the trusted executor was never called
    assert result["steps"][0]["retrieval_execution_log"] == []
    assert result["steps"][0]["evidence"] == {}


def test_zero_row_success_is_distinguishable_from_failure(tmp_path, shared_device_db):
    zero = json.loads(json.dumps(VALID_REQUEST))
    zero["queries"][0]["filters"].append(
        {"column": "Link_status", "operator": "=", "value": "revoked"})
    result, _, _ = run_case(
        tmp_path, SequenceCoder([json.dumps(zero)]),
        qwen_responses=[json.dumps(PLAN), json.dumps({
            **ANALYSIS,
            "new_findings": [{
                "finding": "Sessions S2 and S3 of other accounts used device D1 within 24h.",
                "kind": "observation", "direction": "fraud_supporting",
                "evidence_refs": ["S2", "S3"],
            }],
            "decision_evidence_refs": ["S2"],
            "investigation_decision": "stop",
            "decision_reason": "No revoked links exist; session overlap is recorded.",
        })],
    )
    step = result["steps"][0]
    assert step.get("retrieval_failure") is None
    log = {entry["query_name"]: entry for entry in step["retrieval_execution_log"]}
    assert log["device_links"]["status"] == "executed_empty"
    assert log["device_links"]["returned_rows_or_groups"] == 0
    assert log["device_sessions_24h"]["status"] == "executed_with_rows"


def test_query_execution_error_never_becomes_empty_evidence(tmp_path, shared_device_db, monkeypatch):
    real_execute = tool.execute_retrieval_request

    def broken(request, *args, **kwargs):
        names = {q.get("name") for q in request.get("queries", [])}
        if names == {"alert_transaction_session"}:
            return real_execute(request, *args, **kwargs)   # trusted bootstrap
        raise tool.RetrievalInfrastructureError("database is locked")

    monkeypatch.setattr(tool, "execute_retrieval_request", broken)
    result, _, _ = run_case(tmp_path, SequenceCoder([json.dumps(VALID_REQUEST)]))
    step = result["steps"][0]
    assert result["status"] == "stopped_for_human_review"
    assert step["retrieval_failure"]["status"] == "retrieval_infrastructure_failure"
    assert step["evidence"] == {}
    assert step["analysis"]["decision_source"] == "deterministic_retrieval_failure_guard"


def test_evidence_ledger_records_successful_retrieval(tmp_path, shared_device_db):
    result, _, _ = run_case(tmp_path, SequenceCoder([json.dumps(VALID_REQUEST)]))
    ledger_path = result["evidence_ledger_path"]
    records = [json.loads(line) for line in open(ledger_path, encoding="utf-8")]
    ids = {r.get("source_record_id") for r in records if r["record_type"] == "raw_source_record"}
    assert {"CD1", "CD2", "CD3", "S1", "S2", "S3"} <= ids
    assert "CD4" not in ids and "S5" not in ids
    from pathlib import Path
    from app.utils.evidence_ledger import _read_chain
    sequence, _ = _read_chain(Path(ledger_path))      # raises on tampering
    assert sequence == len(records)


def test_failed_retrieval_attempts_are_traced(tmp_path, shared_device_db):
    echo = json.dumps(PLANNING_ACTION_ECHO)
    result, _, _ = run_case(tmp_path, SequenceCoder(["no json", echo, echo]))
    trace = [json.loads(line) for line in open(result["diagnostic_trace_path"], encoding="utf-8")]
    gathering = [e for e in trace if e["stage"] == "information_gathering_and_execution"][0]
    statuses = [a["status"] for a in gathering["candidate_attempts"]]
    assert statuses == ["rejected_unparseable", "rejected_before_execution",
                        "rejected_before_execution"]
    assert gathering["retrieval_generation"]["attempt_log"][0]["phase"] == "parse"
    stop = [e for e in trace if e["stage"] == "case_stop"][0]
    assert stop["stop_reason"] == "deterministic_retrieval_failure"


# ---------------------------------------------------------------------------
# 25-30 Cross-account device investigation on the synthetic fixture
# ---------------------------------------------------------------------------
@pytest.fixture
def device_result(tmp_path, shared_device_db):
    result, _, _ = run_case(tmp_path, SequenceCoder([json.dumps(VALID_REQUEST)]))
    assert result["steps"][0].get("retrieval_failure") is None
    return result


def _rows(result, table):
    rows = []
    for value in result["steps"][0]["evidence"].values():
        if isinstance(value, dict) and value.get("table") == table:
            rows.extend(value.get("rows", []))
    return rows


def test_cross_account_device_retrieves_device_associations(device_result):
    rows = _rows(device_result, "Customer_Device")
    assert {r["Customer_Device_ID"] for r in rows} == {"CD1", "CD2", "CD3"}
    assert all(r["Device_ID"] == "D1" for r in rows)


def test_multiple_customer_accounts_identified(device_result):
    customers = {r["Customer_ID"] for r in _rows(device_result, "Customer_Device")}
    assert customers == {"C1", "C2", "C3"}


def test_session_attribution_is_correct(device_result):
    sessions = {r["Session_ID"]: r["Customer_ID"]
                for r in _rows(device_result, "Network_Sessions")}
    assert sessions == {"S1": "C1", "S2": "C2", "S3": "C3"}
    resolution = device_result["case_context"]["relationship_resolution"]
    assert resolution["resolved_device_id"] == "D1"
    assert resolution["session_id"] == "S1"


def test_24_hour_window_applied(device_result):
    log = device_result["steps"][0]["retrieval_execution_log"]
    window = [e for e in log if e["table"] == "Network_Sessions"][0]["time_window_applied"]
    assert window["hours_before"] == 24
    assert window["from"].startswith("2026-04-30 10:22:00")
    assert "S4" not in {r["Session_ID"] for r in _rows(device_result, "Network_Sessions")}
    # Device links are relationship history: no behavioural lower bound.
    links = [e for e in log if e["table"] == "Customer_Device"][0]
    assert links["time_window_applied"] is None


def test_records_after_alert_cutoff_excluded(device_result):
    assert "CD4" not in {r["Customer_Device_ID"] for r in _rows(device_result, "Customer_Device")}
    assert "S5" not in {r["Session_ID"] for r in _rows(device_result, "Network_Sessions")}
    assert device_result["steps"][0]["temporal_validation"]["valid"] is True


def test_no_unapproved_join_introduced(device_result):
    request = device_result["steps"][0]["retrieval_request"]
    for query in request["queries"]:
        assert set(query) <= {
            "name", "operation", "table", "columns", "filters", "order_by",
            "descending", "limit", "time_window", "group_by", "metrics",
        }
        assert query["table"] in PLAN["tables_to_inspect"]
        assert "join" not in json.dumps(query).lower()


# ---------------------------------------------------------------------------
# DeepSeek client: system-role override, JSON prefill and token counting
# ---------------------------------------------------------------------------
class _FakeIds:
    def __init__(self, ids):
        self.ids = list(ids)

    @property
    def shape(self):
        return (1, len(self.ids))

    def __len__(self):
        return len(self.ids)

    def to(self, device):
        return self

    def __getitem__(self, key):
        _, columns = key
        return _FakeIds(self.ids[columns])


class _FakeTokenizer:
    chat_template = "{{ deepseek }}"
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self, continuation):
        self.continuation = continuation
        self.rendered = []
        self.messages = []

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        assert add_generation_prompt and not tokenize
        self.messages.append(messages)
        text = "<bos>"
        for message in messages:
            if message["role"] == "system":
                text += message["content"]
            else:
                text += "### Instruction:\n" + message["content"] + "\n"
        return text + "### Response:"

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        self.rendered.append((text, add_special_tokens))
        return {"input_ids": _FakeIds(range(len(text.split())))}

    def batch_decode(self, generated, **kwargs):
        return [self.continuation]


def _fake_client(monkeypatch, continuation):
    import contextlib
    import sys
    import types
    from types import SimpleNamespace
    from app.llm.code_model_client import CodeModelClient

    fake_torch = types.ModuleType("torch")
    fake_torch.inference_mode = contextlib.nullcontext
    fake_torch.cuda = SimpleNamespace(
        device=lambda index: contextlib.nullcontext(),
        empty_cache=lambda: None,
        memory_allocated=lambda index: 0,
        memory_reserved=lambda index: 0,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class FakeModel:
        config = SimpleNamespace(max_position_embeddings=16384)

        def eval(self):
            return self

        def get_input_embeddings(self):
            return SimpleNamespace(weight=SimpleNamespace(device=SimpleNamespace(type="cuda")))

        def generate(self, input_ids, **kwargs):
            return _FakeIds(input_ids.ids + [7, 8, 9])

    tokenizer = _FakeTokenizer(continuation)
    return CodeModelClient(FakeModel(), tokenizer, "deepseek-test", 1), tokenizer


def test_code_client_overrides_default_system_prompt(monkeypatch):
    client, tokenizer = _fake_client(monkeypatch, '{"queries": []}')
    client.generate_with_stage("S", "PROMPT")
    roles = [message["role"] for message in tokenizer.messages[-1]]
    assert roles == ["system", "user"]
    assert "JSON" in tokenizer.messages[-1][0]["content"]
    # The template already contains the BOS token; do not add a second one.
    assert tokenizer.rendered[-1][1] is False
    assert client.load_metrics["max_model_len"] == 16384


def test_code_client_prefill_is_rendered_and_returned(monkeypatch):
    client, tokenizer = _fake_client(monkeypatch, '{"name": "a"}]}')
    text = client.generate_with_stage("S", "PROMPT", response_prefix='{"queries": [')
    assert tokenizer.rendered[-1][0].endswith('### Response:\n{"queries": [')
    assert text == '{"queries": [{"name": "a"}]}'
    assert client.count_prompt_tokens("PROMPT") > 0


def test_prefill_is_passed_only_to_supporting_clients(monkeypatch):
    client, tokenizer = _fake_client(monkeypatch, '{"name": "a"}]}')
    result, _ = generate_validated_json(
        client, "Stage", "PROMPT", max_new_tokens=100,
        validator=_queries_only, response_prefix='{"queries": [',
    )
    assert result == {"queries": [{"name": "a"}]}
    plain = Recorder(['{"queries": [3]}'])          # no response_prefix support
    result, _ = generate_validated_json(
        plain, "Stage", "PROMPT", max_new_tokens=100,
        validator=_queries_only, response_prefix='{"queries": [',
    )
    assert result == {"queries": [3]}


def test_staged_faa_requests_queries_prefill(tmp_path, shared_device_db):
    class PrefixAwareCoder(SequenceCoder):
        def generate_with_stage(self, stage, prompt, max_new_tokens=512, response_prefix=None):
            self.prompts.append((stage, prompt))
            self.prefixes = getattr(self, "prefixes", []) + [response_prefix]
            body = self.responses.pop(0)
            assert body.startswith(response_prefix)
            return body

    coder = PrefixAwareCoder([json.dumps(VALID_REQUEST)])
    result, _, _ = run_case(tmp_path, coder)
    assert coder.prefixes == ['{"queries": [']
    assert result["steps"][0].get("retrieval_failure") is None


# ---------------------------------------------------------------------------
# Downstream: verified retrieval -> Analysis -> RGA -> Detective
# ---------------------------------------------------------------------------
def test_successful_retrieval_flows_through_rga_and_detective(tmp_path, shared_device_db):
    from app.agents.detective_agent import DetectiveAgent
    from app.agents.report_generator import ReportGenerator

    qwen = QwenStub([
        json.dumps(PLAN), json.dumps(ANALYSIS),
        "Unfiltered report: Step 1. Device D1 is linked to C1, C2 and C3 (CD1, CD2, CD3).",
        json.dumps({
            "executive_summary": "Device D1 is shared by three accounts before the alert.",
            "confidence": "medium",
            "selected_evidence_ids": ["STEP_01_EVIDENCE_01"],
            "fraud_supporting_evidence_ids": ["STEP_01_EVIDENCE_01"],
            "legitimacy_supporting_evidence_ids": [],
            "material_limitations": ["Synthetic fixture."],
            "unresolved_questions": [],
        }),
        json.dumps({
            "decision": "fraudulent", "confidence": "medium",
            "reasoning": "Device D1 is linked to three accounts before the alert.",
            "fraud_supporting_evidence": ["STEP_01_EVIDENCE_01: device D1 links C1, C2 and C3"],
            "legitimacy_supporting_evidence": [],
            "unresolved_questions": [], "limitations": ["Synthetic fixture"],
        }),
    ])
    faa = StagedFraudAnalystAssistant(
        model_client=qwen,
        code_model_client=SequenceCoder([json.dumps(VALID_REQUEST)]),
        report_generator=ReportGenerator(qwen),
        detective_agent=DetectiveAgent(qwen),
        step_output_dir=tmp_path / "artifacts", run_id="downstream",
    )
    result = faa.investigate("ALT-MAD", max_steps=2)
    assert result["status"] == "completed"
    assert [stage for stage, _ in qwen.prompts] == [
        "FAA Planning", "FAA Analysis", "RGA Stage 1 - unfiltered report",
        "RGA Stage 2 - evidence selection", "Detective Agent",
    ]
    report = result["reports"]["final_report"]
    assert "CD2" in report and "CD4" not in report and "S5" not in report
    assert result["detective_decision"]["decision"] == "fraudulent"
    # Detective prompt uses real line breaks around the Python facts block.
    detective_prompt = qwen.prompts[-1][1]
    assert chr(92) + "n" not in detective_prompt.split("FINAL RGA REPORT:")[0]
