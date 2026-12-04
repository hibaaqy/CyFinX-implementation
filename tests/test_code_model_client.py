from app.llm.code_model_client import (
    DEFAULT_CODE_MODEL_ID,
    ALTERNATIVE_CODE_MODEL_ID,
)


def test_deepseek_coder_is_the_default_retrieval_model():
    assert DEFAULT_CODE_MODEL_ID == "deepseek-ai/deepseek-coder-6.7b-instruct"
    assert ALTERNATIVE_CODE_MODEL_ID == "Qwen/Qwen2.5-Coder-7B-Instruct"


def test_code_model_load_is_pinned_to_second_gpu(monkeypatch):
    import sys
    import types
    from types import SimpleNamespace

    from app.llm.code_model_client import CodeModelClient

    captured = {}

    class FakeCuda:
        def is_available(self):
            return True

        def device_count(self):
            return 2

        def mem_get_info(self, index):
            assert index == 1
            return 12 * 1024**3, 16 * 1024**3

        def get_device_name(self, index):
            return f"Fake T4 {index}"

        def memory_allocated(self, index):
            return 2 * 1024**3

        def memory_reserved(self, index):
            return 3 * 1024**3

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = FakeCuda()
    fake_torch.float16 = "float16"

    class FakeTokenizer:
        pad_token_id = 0
        pad_token = None
        eos_token = "</s>"
        chat_template = None

        @staticmethod
        def from_pretrained(model_id, **kwargs):
            return FakeTokenizer()

    class FakeModel:
        generation_config = SimpleNamespace(use_cache=False)
        config = SimpleNamespace(use_cache=False)

        def eval(self):
            return self

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            captured.update(kwargs)
            return FakeModel()

    class FakeBitsAndBytesConfig:
        def __init__(self, **kwargs):
            captured["bnb_config_kwargs"] = kwargs

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModelForCausalLM = FakeAutoModel
    fake_transformers.AutoTokenizer = FakeTokenizer
    fake_transformers.BitsAndBytesConfig = FakeBitsAndBytesConfig

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setenv("CYFINX_CODE_MODEL_GPU_INDEX", "1")

    client = CodeModelClient.load(
        model_id=DEFAULT_CODE_MODEL_ID,
        gpu_index=1,
        min_free_memory_gib=6.0,
    )

    assert captured["device_map"] == {"": 1}
    assert client.gpu_index == 1
    assert client.load_metrics["gpu_index"] == 1
    assert client.load_metrics["gpu_name"] == "Fake T4 1"
    assert captured["bnb_config_kwargs"]["bnb_4bit_quant_type"] == "nf4"
