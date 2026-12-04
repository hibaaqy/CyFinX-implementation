import json

import scripts.benchmark_qwen_framework as benchmark_module


class FakeModel:
    call_metrics = []
    load_metrics = {"model_id": "Qwen/Qwen3-14B-AWQ", "backend": "vLLM"}


class FakeCodeModel:
    call_metrics = []
    model_id = "deepseek-ai/deepseek-coder-6.7b-instruct"
    load_metrics = {"model_id": model_id, "backend": "fake", "gpu_index": 1}


def test_qwen_benchmark_passes_model_client_and_records_run_id(tmp_path, monkeypatch):
    calls = []

    def fake_run_investigation(**kwargs):
        calls.append(kwargs)
        return {
            "alert_id": kwargs["alert_id"],
            "run_id": "run-123",
            "status": "completed",
            "steps": [{"step_number": 1}],
            "detective_decision": {"decision": "legitimate"},
            "performance_metrics": {
                "model_call_count": 3,
                "successful_model_calls": 3,
                "failed_model_calls": 0,
            },
        }

    monkeypatch.setattr(
        benchmark_module, "run_investigation", fake_run_investigation
    )
    model = FakeModel()
    code_model = FakeCodeModel()
    result = benchmark_module.run_benchmark(
        alert_ids=["ALT-TEST"],
        max_steps=4,
        model_client=model,
        code_model_client=code_model,
        output_dir=tmp_path,
        resume=False,
    )

    assert calls[0]["model_client"] is model
    assert calls[0]["code_model_client"] is code_model
    assert calls[0]["max_steps"] == 4
    assert result["rows"][0]["run_id"] == "run-123"
    saved_info = json.loads((tmp_path / "benchmark_info.json").read_text())
    assert saved_info["model"] == "Qwen/Qwen3-14B-AWQ"


def test_regression_contract_checks_flag_post_alert_rows_and_bad_refs():
    """MOCKED result dict; verifies the live regression script's checks only."""
    from scripts.run_regression_alerts import contract_checks

    result = {
        "alert_family": "cashout_velocity",
        "case_context": {"alert": {"Alert_ID": "A1", "Transaction_ID": "TX1",
                                   "Alert_timestamp": "2026-05-01 10:00:00"}},
        "open_questions": ["Q1"],
        "steps": [{
            "retrieval_request_attempts": 2,
            "source_record_ids": ["TX1", "TX2", "AUTH1"],
            "source_records": {"AUTH1": {"table": "Authentication_Logs"}},
            "evidence": {"tx": {"table": "Transactions", "rows": [
                {"Transaction_ID": "TX2", "Timestamp": "2026-05-02 09:00:00"}]}},
            "analysis": {"new_findings": [
                {"direction": "fraud_supporting", "evidence_refs": ["C000111"]},
                {"direction": "legitimate_supporting", "evidence_refs": ["AUTH1"]},
            ]},
        }],
    }
    checks = contract_checks(result)
    assert checks["post_alert_evidence_rows"] == 1
    assert checks["non_source_refs_in_findings"] == 1
    assert checks["auth_only_legitimacy_findings"] == 1
    assert checks["steps_needing_code_repair"] == 1
