"""Language-model clients used by CyFinX (loaded lazily)."""

__all__ = [
    "Qwen3VLLMClient",
    "QwenClient",
    "CodeModelClient",
    "TransformersTextClient",
]


def __getattr__(name):
    if name == "Qwen3VLLMClient":
        from app.llm.qwen3_vllm_client import Qwen3VLLMClient
        return Qwen3VLLMClient
    if name == "TransformersTextClient":
        from app.llm.transformers_text_client import TransformersTextClient
        return TransformersTextClient
    if name == "QwenClient":
        from app.llm.qwen_client import QwenClient
        return QwenClient
    if name == "CodeModelClient":
        from app.llm.code_model_client import CodeModelClient
        return CodeModelClient
    raise AttributeError(name)
