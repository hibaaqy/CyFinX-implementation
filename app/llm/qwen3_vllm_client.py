"""Single-model Qwen3-14B-AWQ client backed by vLLM.

The application uses this one text model for the combined FAA step, RGA,
Detective and optional evidence-quality evaluation. Thinking is explicitly
disabled for predictable JSON generation and lower latency.
"""

import os
import json
import sys
import types
from time import perf_counter


DEFAULT_MODEL_ID = "Qwen/Qwen3-14B-AWQ"


def _install_non_minimax_warmup_bypass(model_id):
    """Skip vLLM's unrelated MiniMax-M3 CUTLASS warmup for non-MiniMax models.

    vLLM 0.34.0 imports a MiniMax-M3 CuTe/CUTLASS warmup module during generic
    kernel warmup. On Kaggle T4 environments this can fail with
    ``ModuleNotFoundError: cutlass`` even when the loaded checkpoint is Qwen.
    Qwen does not execute MiniMax-specific kernels, so the no-op is restricted
    to non-MiniMax checkpoints and can be disabled with an environment flag.
    """
    if "minimax" in str(model_id).lower():
        return False
    if os.getenv("CYFINX_SKIP_MINIMAX_WARMUP", "1").strip().lower() not in {
        "1", "true", "yes", "on"
    }:
        return False

    module_name = (
        "vllm.model_executor.warmup.minimax_m3_msa_warmup"
    )
    if module_name in sys.modules:
        return False

    stub = types.ModuleType(module_name)

    def skip_unrelated_minimax_warmup(*args, **kwargs):
        return None

    stub.minimax_m3_msa_warmup = skip_unrelated_minimax_warmup
    stub.__cyfinx_non_minimax_bypass__ = True
    sys.modules[module_name] = stub
    return True


def _gib(value):
    return round(float(value) / (1024 ** 3), 3)


def _gpu_diagnostics(torch):
    """Return best-effort per-GPU memory and capability diagnostics."""
    details = []
    try:
        count = torch.cuda.device_count()
    except Exception as error:
        return [{"diagnostic_error": f"{type(error).__name__}: {error}"}]

    for index in range(count):
        item = {"index": index}
        try:
            props = torch.cuda.get_device_properties(index)
            item["name"] = props.name
            item["total_memory_gib"] = _gib(props.total_memory)
        except Exception as error:
            item["properties_error"] = f"{type(error).__name__}: {error}"
        try:
            item["compute_capability"] = list(torch.cuda.get_device_capability(index))
        except Exception as error:
            item["capability_error"] = f"{type(error).__name__}: {error}"
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            item["free_memory_gib"] = _gib(free_bytes)
            item["visible_memory_gib"] = _gib(total_bytes)
        except Exception as error:
            item["memory_error"] = f"{type(error).__name__}: {error}"
        details.append(item)
    return details


class Qwen3VLLMClient:
    """Small vLLM adapter implementing CyFinX's text-generation interface."""

    def __init__(self, engine, tokenizer, sampling_defaults=None):
        self.engine = engine
        self.tokenizer = tokenizer
        self.sampling_defaults = dict(sampling_defaults or {})
        self.call_metrics = []
        self.load_metrics = {}

    @classmethod
    def load(
        cls,
        model_id=None,
        *,
        max_model_len=None,
        gpu_memory_utilization=None,
        tensor_parallel_size=None,
        max_num_seqs=1,
    ):
        """Load the official AWQ checkpoint with a bounded T4-friendly profile.

        Kaggle/Jupyter runs default to the in-process V1 engine. This avoids
        launching a child engine process after the notebook has queried CUDA,
        and it lets startup exceptions surface directly instead of being
        reduced to a generic engine-core handshake failure.
        """
        # Set before importing vLLM: its environment configuration is read
        # during module initialization. Respect an explicit caller override.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        os.environ.setdefault("VLLM_LOGGING_LEVEL", "INFO")
        os.environ.setdefault("VLLM_CONFIGURE_LOGGING", "1")
        try:
            import torch
            from transformers import AutoTokenizer
            from vllm import LLM
        except ImportError as error:
            raise RuntimeError(
                "Qwen3-14B-AWQ requires vLLM and Transformers. Install the "
                "project's requirements-vllm.txt in the active CUDA runtime."
            ) from error

        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for Qwen3-14B-AWQ.")

        model_id = model_id or os.getenv("CYFINX_MODEL_ID", DEFAULT_MODEL_ID)
        max_model_len = int(
            max_model_len or os.getenv("CYFINX_MAX_MODEL_LEN", "8192")
        )
        gpu_memory_utilization = float(
            gpu_memory_utilization
            or os.getenv("CYFINX_GPU_MEMORY_UTILIZATION", "0.88")
        )
        tensor_parallel_size = int(
            tensor_parallel_size
            or os.getenv("CYFINX_TENSOR_PARALLEL_SIZE", "1")
        )
        minimax_warmup_bypassed = _install_non_minimax_warmup_bypass(model_id)

        if max_model_len < 2048:
            raise ValueError("CYFINX_MAX_MODEL_LEN must be at least 2048.")
        if not 0.50 <= gpu_memory_utilization <= 0.95:
            raise ValueError(
                "CYFINX_GPU_MEMORY_UTILIZATION must be between 0.50 and 0.95."
            )
        if tensor_parallel_size < 1 or tensor_parallel_size > torch.cuda.device_count():
            raise ValueError(
                "CYFINX_TENSOR_PARALLEL_SIZE must be between 1 and the number "
                "of visible CUDA devices."
            )

        started = perf_counter()
        print(f"Loading tokenizer: {model_id}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=False,
        )

        print(
            "Loading Qwen3-14B-AWQ with vLLM "
            f"(max_model_len={max_model_len}, "
            f"GPU utilization={gpu_memory_utilization:.2f}, "
            f"tensor_parallel_size={tensor_parallel_size})...",
            flush=True,
        )
        try:
            engine = LLM(
                model=model_id,
                quantization="awq",
                dtype="half",
                trust_remote_code=False,
                gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=max_model_len,
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=max_model_len,
                tensor_parallel_size=tensor_parallel_size,
                enforce_eager=True,
                disable_custom_all_reduce=True,
            )
        except Exception as error:
            diagnostics = {
                "model_id": model_id,
                "vllm_multiprocessing": os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING"),
                "vllm_logging_level": os.environ.get("VLLM_LOGGING_LEVEL"),
                "max_model_len": max_model_len,
                "gpu_memory_utilization": gpu_memory_utilization,
                "tensor_parallel_size": tensor_parallel_size,
                "max_num_seqs": max_num_seqs,
                "gpus": _gpu_diagnostics(torch),
                "original_exception": f"{type(error).__name__}: {error}",
            }
            raise RuntimeError(
                "vLLM could not initialize Qwen3-14B-AWQ. The original startup "
                "exception is chained below; startup diagnostics follow:\n"
                + json.dumps(diagnostics, indent=2, ensure_ascii=False)
            ) from error

        client = cls(
            engine,
            tokenizer,
            sampling_defaults={
                "temperature": 0.0,
                "top_p": 1.0,
                "repetition_penalty": 1.0,
            },
        )
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        client.load_metrics = {
            "model_id": model_id,
            "backend": "vLLM",
            "quantization": "AWQ 4-bit",
            "model_load_seconds": round(perf_counter() - started, 3),
            "max_model_len": max_model_len,
            "max_num_seqs": max_num_seqs,
            "gpu_memory_utilization": gpu_memory_utilization,
            "tensor_parallel_size": tensor_parallel_size,
            "visible_gpu_count": torch.cuda.device_count(),
            "gpu_free_after_load_gib": _gib(free_bytes),
            "gpu_total_gib": _gib(total_bytes),
            "gpu_diagnostics": _gpu_diagnostics(torch),
            "vllm_multiprocessing": os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING"),
            "thinking_enabled": False,
            "minimax_warmup_bypassed": minimax_warmup_bypassed,
        }
        print(
            "Qwen3-14B-AWQ loaded in "
            f"{client.load_metrics['model_load_seconds']:.1f}s.",
            flush=True,
        )
        return client

    def close(self):
        """Release the vLLM engine before the next benchmark candidate loads."""
        engine = self.engine
        try:
            shutdown = getattr(engine, "shutdown", None)
            if callable(shutdown):
                shutdown()
        except Exception:
            pass
        self.engine = None
        self.tokenizer = None
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def count_prompt_tokens(self, prompt):
        """Count tokens using the exact chat template used for generation."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Model prompt must be a non-empty string.")
        if self.tokenizer is None:
            raise RuntimeError("Qwen tokenizer is unavailable; cannot count prompt tokens.")
        messages = [{"role": "user", "content": prompt.strip()}]
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return len(self.tokenizer.encode(rendered, add_special_tokens=False))

    def generate(self, prompt, max_new_tokens=1024):
        return self.generate_with_stage(
            stage="unspecified",
            prompt=prompt,
            max_new_tokens=max_new_tokens,
        )

    def generate_with_stage(self, stage, prompt, max_new_tokens=1024):
        from vllm import SamplingParams
        import torch

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Model prompt must be a non-empty string.")

        started = perf_counter()
        input_tokens = 0
        output_tokens = 0
        effective_max_tokens = int(max_new_tokens)
        status = "success"
        error_message = None
        free_after = None

        try:
            messages = [{"role": "user", "content": prompt.strip()}]
            # Qwen3 supports an explicit no-thinking chat-template switch.
            rendered = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            input_tokens = self.count_prompt_tokens(prompt)
            context_limit = int(self.load_metrics.get("max_model_len", 8192))
            available_tokens = context_limit - input_tokens - 16
            if available_tokens < 64:
                raise RuntimeError(
                    f"Prompt uses {input_tokens} tokens with a {context_limit}-token "
                    "context; compact the evidence/history before generation."
                )
            effective_max_tokens = min(int(max_new_tokens), available_tokens)
            sampling = SamplingParams(
                max_tokens=effective_max_tokens,
                temperature=0.0,
                top_p=1.0,
                repetition_penalty=1.0,
                skip_special_tokens=True,
            )
            outputs = self.engine.generate([rendered], sampling, use_tqdm=False)
            if not outputs or not outputs[0].outputs:
                raise RuntimeError("vLLM returned no completion.")
            completion = outputs[0].outputs[0]
            response = (completion.text or "").strip()
            output_tokens = len(completion.token_ids or [])
            free_bytes, _ = torch.cuda.mem_get_info()
            free_after = _gib(free_bytes)
            if not response:
                raise RuntimeError("Qwen3-14B-AWQ returned an empty response.")
            return response
        except Exception as error:
            status = "error"
            error_message = f"{type(error).__name__}: {error}"
            raise
        finally:
            elapsed = perf_counter() - started
            self.call_metrics.append({
                "call_number": len(self.call_metrics) + 1,
                "stage": stage,
                "status": status,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "max_new_tokens_requested": int(max_new_tokens),
                "max_new_tokens_effective": effective_max_tokens,
                "latency_seconds": round(elapsed, 3),
                "output_tokens_per_second": (
                    round(output_tokens / elapsed, 3) if elapsed > 0 else 0.0
                ),
                "gpu_free_after_call_gib": free_after,
                "error": error_message,
            })
