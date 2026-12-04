"""Dedicated 4-bit coding/retrieval JSON model for CyFinX.

The coding model never writes or executes Python/SQL. It emits only a bounded
JSON retrieval specification, which Python validates before parameterised,
read-only SQL is constructed by the trusted executor.
"""

import gc
import os
from time import perf_counter


# Dedicated retrieval-spec model. It produces JSON only; Python validates it
# and constructs all parameterised read-only SQL. Qwen2.5-Coder is retained as
# an explicit alternative through CYFINX_CODE_MODEL_ID.
DEFAULT_CODE_MODEL_ID = "deepseek-ai/deepseek-coder-6.7b-instruct"
ALTERNATIVE_CODE_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"


# DeepSeek-Coder's built-in chat template injects a default system prompt when
# none is supplied ("... you only answer questions related to computer science.
# For ... security and privacy issues, and other non-computer science questions,
# you will refuse to answer"). A fraud-investigation retrieval request can be
# read as such a question, so CyFinX always supplies its own narrow system role.
DEFAULT_RETRIEVAL_SYSTEM_PROMPT = (
    "You are a precise JSON generator inside the read-only database retrieval "
    "component of a software system. You translate an investigation request into "
    "a structured retrieval specification. Respond with exactly one JSON object "
    "and nothing else: no explanation, no Markdown, no SQL and no code."
)


def _gib(value):
    return round(float(value) / (1024 ** 3), 3)


class CodeModelClient:
    """Transformers NF4 client pinned to a GPU separate from vLLM/Qwen FAA."""

    def __init__(self, model, tokenizer, model_id, gpu_index):
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.gpu_index = int(gpu_index)
        self.model.eval()
        self.call_metrics = []
        self.system_prompt = os.getenv(
            "CYFINX_CODE_MODEL_SYSTEM_PROMPT", DEFAULT_RETRIEVAL_SYSTEM_PROMPT
        ).strip()
        context_limit = getattr(getattr(model, "config", None), "max_position_embeddings", None)
        self.load_metrics = {
            "model_id": model_id,
            "backend": "Transformers NF4",
            "gpu_index": self.gpu_index,
            "chat_template_available": bool(getattr(tokenizer, "chat_template", None)),
            "system_prompt_override": bool(self.system_prompt),
        }
        if isinstance(context_limit, int) and context_limit > 0:
            # Lets the shared JSON generator fit completion budgets to the
            # retrieval prompt instead of reporting prompt_tokens=None.
            self.load_metrics["max_model_len"] = context_limit

    @classmethod
    def load(
        cls,
        model_id=None,
        *,
        gpu_index=None,
        min_free_memory_gib=None,
    ):
        """Load a code-specialised 6.7B model on the otherwise idle second T4.

        Qwen3-14B-AWQ occupies GPU 0 in the standard Kaggle runbook. The
        dedicated DeepSeek-Coder 6.7B model is pinned to GPU 1 so it does not
        compete for the FAA engine's remaining VRAM. Set CYFINX_CODE_MODEL_ID
        to Qwen2.5-Coder-7B-Instruct or another compatible causal LM if desired.
        """
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for the retrieval code model.")

        model_id = model_id or os.getenv(
            "CYFINX_CODE_MODEL_ID", DEFAULT_CODE_MODEL_ID
        )
        if gpu_index is None:
            gpu_index = int(os.getenv("CYFINX_CODE_MODEL_GPU_INDEX", "1"))
        if min_free_memory_gib is None:
            min_free_memory_gib = float(
                os.getenv("CYFINX_CODE_MODEL_MIN_FREE_GIB", "6.0")
            )

        gpu_count = torch.cuda.device_count()
        if int(gpu_index) == 0 and gpu_count > 1 and os.getenv(
            "CYFINX_ALLOW_CODE_MODEL_ON_GPU0", "0"
        ).strip().lower() not in {"1", "true", "yes", "on"}:
            raise RuntimeError(
                "GPU 0 is reserved for the Qwen3 FAA engine. Use GPU 1 for "
                "the separate retrieval/code model, or explicitly set "
                "CYFINX_ALLOW_CODE_MODEL_ON_GPU0=1 for a deliberate override."
            )
        if not 0 <= int(gpu_index) < gpu_count:
            raise RuntimeError(
                f"Code model GPU index {gpu_index} is unavailable; "
                f"only {gpu_count} CUDA GPU(s) are visible. The default setup "
                "expects Qwen3 on GPU 0 and the code model on GPU 1."
            )
        free_bytes, total_bytes = torch.cuda.mem_get_info(int(gpu_index))
        free_gib = _gib(free_bytes)
        if free_gib < float(min_free_memory_gib):
            raise RuntimeError(
                f"GPU {gpu_index} has only {free_gib:.2f} GiB free; the "
                f"{model_id} 4-bit code model requires at least "
                f"{min_free_memory_gib:.2f} GiB free for a safe load. "
                "Check nvidia-smi or select a runtime with two T4 GPUs."
            )

        load_started = perf_counter()
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

        print(f"Loading retrieval/code tokenizer: {model_id}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=False,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        print(
            f"Loading 4-bit code model on cuda:{gpu_index} "
            f"(free VRAM before load: {free_gib:.2f} GiB)...",
            flush=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=False,
            quantization_config=quantization_config,
            device_map={"": int(gpu_index)},
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
            dtype=torch.float16,
        )
        model.eval()
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.use_cache = True
        if getattr(model, "config", None) is not None:
            model.config.use_cache = True

        client = cls(model, tokenizer, model_id, gpu_index)
        free_after, total_after = torch.cuda.mem_get_info(int(gpu_index))
        client.load_metrics.update({
            "model_load_seconds": round(perf_counter() - load_started, 3),
            "quantization": "4-bit NF4",
            "gpu_index": int(gpu_index),
            "gpu_name": torch.cuda.get_device_name(int(gpu_index)),
            "gpu_total_memory_gib": _gib(total_after),
            "gpu_free_before_load_gib": free_gib,
            "gpu_free_after_load_gib": _gib(free_after),
            "gpu_memory_allocated_after_load_gib": _gib(
                torch.cuda.memory_allocated(int(gpu_index))
            ),
            "gpu_memory_reserved_after_load_gib": _gib(
                torch.cuda.memory_reserved(int(gpu_index))
            ),
        })
        print(
            f"Code model loaded in {client.load_metrics['model_load_seconds']:.1f}s; "
            f"GPU {gpu_index} free VRAM: "
            f"{client.load_metrics['gpu_free_after_load_gib']:.2f} GiB.",
            flush=True,
        )
        return client

    def close(self):
        """Release the retrieval model and its GPU allocations."""
        self.model = None
        self.tokenizer = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                with torch.cuda.device(self.gpu_index):
                    torch.cuda.empty_cache()
        except Exception:
            pass

    def _render_prompt(self, prompt, response_prefix=None):
        """Render the chat prompt as text, with an optional assistant prefill."""
        if getattr(self.tokenizer, "chat_template", None):
            messages = []
            if self.system_prompt:
                # DeepSeek's template emits the system content without a newline.
                messages.append({"role": "system", "content": self.system_prompt + "\n"})
            messages.append({"role": "user", "content": prompt.strip()})
            rendered = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False,
            )
            special_tokens_included = True
        else:
            # DeepSeek-Coder 6.7B checkpoints may use the original
            # Instruction/Response format rather than a HF chat template.
            rendered = (
                (self.system_prompt + "\n" if self.system_prompt else "")
                + "### Instruction:\n" + prompt.strip() + "\n### Response:\n"
            )
            special_tokens_included = False
        if response_prefix:
            if not rendered.endswith(("\n", " ")):
                rendered += "\n"
            rendered += response_prefix
        return rendered, special_tokens_included

    def _tokenize(self, prompt, response_prefix=None):
        rendered, special_tokens_included = self._render_prompt(prompt, response_prefix)
        return self.tokenizer(
            rendered,
            return_tensors="pt",
            add_special_tokens=not special_tokens_included,
        )

    def count_prompt_tokens(self, prompt):
        rendered, special_tokens_included = self._render_prompt(prompt)
        encoded = self.tokenizer(
            rendered, add_special_tokens=not special_tokens_included,
        )
        return len(encoded["input_ids"])

    def generate(self, prompt, max_new_tokens=1200):
        return self.generate_with_stage(
            stage="unspecified",
            prompt=prompt,
            max_new_tokens=max_new_tokens,
        )

    def generate_with_stage(self, stage, prompt, max_new_tokens=1200,
                            response_prefix=None):
        """Generate deterministically; returns ``response_prefix + continuation``."""
        import torch

        started = perf_counter()
        input_tokens = 0
        output_tokens = 0
        status = "success"
        error_message = None
        allocated = None
        reserved = None
        inputs = output = generated = None
        try:
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Retrieval prompt must be a non-empty string.")
            input_device = self.model.get_input_embeddings().weight.device
            if input_device.type == "meta":
                raise RuntimeError("Retrieval model embeddings are on the meta device.")

            inputs = dict(self._tokenize(prompt, response_prefix))
            inputs = {key: value.to(input_device) for key, value in inputs.items()}
            input_tokens = int(inputs["input_ids"].shape[-1])

            with torch.inference_mode():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    num_beams=1,
                    use_cache=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

            generated = output[:, input_tokens:]
            output_tokens = int(generated.shape[-1])
            response = self.tokenizer.batch_decode(
                generated,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            if response_prefix:
                return (response_prefix + response).strip()
            return response.strip()
        except Exception as error:
            status = "error"
            error_message = f"{type(error).__name__}: {error}"
            raise
        finally:
            inputs = output = generated = None
            gc.collect()
            try:
                with torch.cuda.device(self.gpu_index):
                    torch.cuda.empty_cache()
                    allocated = _gib(torch.cuda.memory_allocated(self.gpu_index))
                    reserved = _gib(torch.cuda.memory_reserved(self.gpu_index))
            except Exception:
                pass
            elapsed = perf_counter() - started
            self.call_metrics.append({
                "call_number": len(self.call_metrics) + 1,
                "stage": stage,
                "status": status,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_seconds": round(elapsed, 3),
                "output_tokens_per_second": (
                    round(output_tokens / elapsed, 3) if elapsed > 0 else 0.0
                ),
                "gpu_index": self.gpu_index,
                "gpu_memory_allocated_after_call_gib": allocated,
                "gpu_memory_reserved_after_call_gib": reserved,
                "error": error_message,
            })
