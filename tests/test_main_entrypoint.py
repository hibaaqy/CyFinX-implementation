from pathlib import Path

import app.main as main
from app.database import connection


class FakeModel:
    call_metrics = []
    load_metrics = {"model_id": "Qwen/Qwen3-14B-AWQ", "backend": "vLLM"}


class FakeCodeModel:
    call_metrics = []
    model_id = "deepseek-ai/deepseek-coder-6.7b-instruct"
    load_metrics = {
        "model_id": "deepseek-ai/deepseek-coder-6.7b-instruct",
        "backend": "transformers-bitsandbytes",
        "gpu_index": 1,
    }


class FakeFAA:
    received = None

    def __init__(self, **kwargs):
        type(self).received = kwargs

    def investigate(self, alert_id, max_steps):
        return {
            "alert_id": alert_id,
            "steps": [],
            "status": "paused_max_steps",
            "message": "Paused by test.",
        }


def test_run_investigation_accepts_model_client_and_creates_unique_run_dir(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "operational.db"
    db_path.write_bytes(b"test database placeholder")
    monkeypatch.setattr(connection, "OPERATIONAL_DB_PATH", db_path)
    monkeypatch.setattr(main, "ROOT", tmp_path)
    monkeypatch.setattr(main, "FraudAnalystAssistant", FakeFAA)
    monkeypatch.setattr(main, "summarize_model_calls", lambda calls: {})

    model = FakeModel()
    result = main.run_investigation(
        alert_id="ALT-TEST",
        max_steps=2,
        model_client=model,
        code_model_client=FakeCodeModel(),
    )

    assert result["model_id"] == "Qwen/Qwen3-14B-AWQ"
    assert result["code_model_id"] == "deepseek-ai/deepseek-coder-6.7b-instruct"
    assert result["model_backend"] == "vLLM"
    assert result["run_id"]
    assert FakeFAA.received["model_client"] is model
    assert isinstance(FakeFAA.received["code_model_client"], FakeCodeModel)
    assert FakeFAA.received["run_id"] == result["run_id"]
    assert FakeFAA.received["function_calling_tool"] is None
    assert result["vision_enabled"] is False
    assert Path(result["saved_result_path"]).is_file()
    assert result["run_id"] in Path(result["saved_result_path"]).parts


def test_run_investigation_rejects_both_client_names():
    try:
        main.run_investigation(
            alert_id="ALT-TEST",
            model_client=FakeModel(),
            gemma_client=FakeModel(),
        )
    except ValueError as error:
        assert "Pass model_client only" in str(error)
    else:
        raise AssertionError("Expected conflicting model client names to fail.")


def test_faa_only_mode_skips_rga_and_detective_construction(tmp_path, monkeypatch):
    db_path = tmp_path / "operational.db"
    db_path.write_bytes(b"test database placeholder")
    monkeypatch.setattr(connection, "OPERATIONAL_DB_PATH", db_path)
    monkeypatch.setattr(main, "ROOT", tmp_path)
    monkeypatch.setattr(main, "summarize_model_calls", lambda calls: {})

    class FAAOnly(FakeFAA):
        def investigate(self, alert_id, max_steps, faa_only=False):
            type(self).faa_only = faa_only
            return {"alert_id": alert_id, "steps": [],
                    "status": "completed_faa_only", "message": "ok"}

    monkeypatch.setattr(main, "FraudAnalystAssistant", FAAOnly)
    result = main.run_investigation(
        alert_id="ALT-TEST", model_client=FakeModel(),
        code_model_client=FakeCodeModel(), faa_only=True,
    )
    assert FAAOnly.faa_only is True
    assert FAAOnly.received["report_generator"] is None
    assert FAAOnly.received["detective_agent"] is None
    assert result["faa_only"] is True
    assert result["vision_enabled"] is False
    assert "quality_counters" in result["performance_metrics"]


def test_run_investigation_loads_qwen_and_deepseek_models_by_default(
    tmp_path, monkeypatch
):
    import sys
    import types

    db_path = tmp_path / "operational.db"
    db_path.write_bytes(b"test database placeholder")
    monkeypatch.setattr(connection, "OPERATIONAL_DB_PATH", db_path)
    monkeypatch.setattr(main, "ROOT", tmp_path)
    monkeypatch.setattr(main, "FraudAnalystAssistant", FakeFAA)
    monkeypatch.setattr(main, "summarize_model_calls", lambda calls: {})
    model = FakeModel()
    fake_module = types.ModuleType("app.llm.qwen3_vllm_client")
    fake_module.Qwen3VLLMClient = type(
        "FakeQwen3Loader",
        (),
        {"load": staticmethod(lambda: model)},
    )
    monkeypatch.setitem(sys.modules, "app.llm.qwen3_vllm_client", fake_module)
    code_model = FakeCodeModel()
    fake_code_module = types.ModuleType("app.llm.code_model_client")
    fake_code_module.CodeModelClient = type(
        "FakeCodeModelLoader",
        (),
        {"load": staticmethod(lambda: code_model)},
    )
    monkeypatch.setitem(sys.modules, "app.llm.code_model_client", fake_code_module)

    result = main.run_investigation(
        alert_id="ALT-TEST",
        max_steps=1,
    )

    assert FakeFAA.received["model_client"] is model
    assert FakeFAA.received["code_model_client"] is code_model
    assert result["model_id"] == "Qwen/Qwen3-14B-AWQ"
    assert result["code_model_id"] == "deepseek-ai/deepseek-coder-6.7b-instruct"
    assert result["architecture"] == "dual_model_live_schema_registry_retrieval"
