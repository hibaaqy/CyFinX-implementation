import sys
import types
from types import SimpleNamespace

import pytest

from app.llm.qwen3_vllm_client import Qwen3VLLMClient


class FakeCuda:
    def is_available(self):
        return True

    def device_count(self):
        return 1

    def get_device_properties(self, index):
        return SimpleNamespace(name="Fake Tesla T4", total_memory=16 * 1024**3)

    def get_device_capability(self, index):
        return (7, 5)

    def mem_get_info(self, index=None):
        return (12 * 1024**3, 16 * 1024**3)


class FakeLLM:
    last_kwargs = None
    fail_with = None

    def __init__(self, **kwargs):
        type(self).last_kwargs = kwargs
        if type(self).fail_with is not None:
            raise type(self).fail_with


class FakeTokenizer:
    @staticmethod
    def from_pretrained(model_id, **kwargs):
        return SimpleNamespace(model_id=model_id)


def install_fake_runtime(monkeypatch):
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = FakeCuda()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = FakeTokenizer

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = FakeLLM

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    FakeLLM.last_kwargs = None
    FakeLLM.fail_with = None


def test_loader_disables_v1_multiprocessing_by_default(monkeypatch):
    install_fake_runtime(monkeypatch)
    monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)
    monkeypatch.delenv("VLLM_LOGGING_LEVEL", raising=False)

    client = Qwen3VLLMClient.load(
        model_id="test/Qwen3-AWQ",
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        tensor_parallel_size=1,
    )

    assert client.load_metrics["vllm_multiprocessing"] == "0"
    assert FakeLLM.last_kwargs["max_model_len"] == 4096
    assert FakeLLM.last_kwargs["tensor_parallel_size"] == 1
    assert FakeLLM.last_kwargs["quantization"] == "awq"
    assert client.load_metrics["gpu_diagnostics"][0]["name"] == "Fake Tesla T4"


def test_loader_preserves_explicit_multiprocessing_override(monkeypatch):
    install_fake_runtime(monkeypatch)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")

    client = Qwen3VLLMClient.load(
        model_id="test/Qwen3-AWQ",
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        tensor_parallel_size=1,
    )

    assert client.load_metrics["vllm_multiprocessing"] == "1"


def test_loader_wraps_engine_failure_with_gpu_diagnostics(monkeypatch):
    install_fake_runtime(monkeypatch)
    monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)
    FakeLLM.fail_with = RuntimeError("synthetic CUDA out of memory")

    with pytest.raises(RuntimeError, match="could not initialize Qwen3-14B-AWQ") as exc:
        Qwen3VLLMClient.load(
            model_id="test/Qwen3-AWQ",
            max_model_len=4096,
            gpu_memory_utilization=0.88,
            tensor_parallel_size=1,
        )

    assert isinstance(exc.value.__cause__, RuntimeError)
    assert "synthetic CUDA out of memory" in str(exc.value.__cause__)
    assert "Fake Tesla T4" in str(exc.value)
    assert '"compute_capability": [\n        7,\n        5\n      ]' in str(exc.value)


def test_loader_installs_minimax_warmup_bypass_before_engine_init(monkeypatch):
    install_fake_runtime(monkeypatch)
    module_name = "vllm.model_executor.warmup.minimax_m3_msa_warmup"
    monkeypatch.delitem(sys.modules, module_name, raising=False)

    original_llm = FakeLLM

    class InspectingLLM:
        def __init__(self, **kwargs):
            stub = sys.modules.get(module_name)
            assert stub is not None
            assert callable(stub.minimax_m3_msa_warmup)
            assert stub.minimax_m3_msa_warmup(object()) is None
            original_llm.last_kwargs = kwargs

    fake_vllm = sys.modules["vllm"]
    fake_vllm.LLM = InspectingLLM

    client = Qwen3VLLMClient.load(
        model_id="test/Qwen3-AWQ",
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        tensor_parallel_size=1,
    )

    assert client.load_metrics["minimax_warmup_bypassed"] is True
    assert module_name in sys.modules
    monkeypatch.delitem(sys.modules, module_name, raising=False)


def test_count_prompt_tokens_uses_the_generation_chat_template():
    class CountingTokenizer:
        def apply_chat_template(
            self, messages, *, tokenize, add_generation_prompt, enable_thinking
        ):
            assert tokenize is False
            assert add_generation_prompt is True
            assert enable_thinking is False
            return "<chat>" + messages[0]["content"] + "<assistant>"

        def encode(self, rendered, add_special_tokens=False):
            assert add_special_tokens is False
            return rendered.split()

    client = Qwen3VLLMClient(engine=object(), tokenizer=CountingTokenizer())
    assert client.count_prompt_tokens("hello world") == 2
