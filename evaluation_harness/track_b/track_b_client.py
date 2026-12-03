"""Model client that lets ANY harness model run the project's FAA pipeline.

The FAA (app/agents/*) only needs an object with
``generate_with_stage(stage, prompt, max_new_tokens)`` plus optional telemetry
(``call_metrics``, ``load_metrics``) and an image method for the Vision Agent.
This client provides exactly that on top of the Track A generation code
(evaluation_runner.generate_response), so every model is loaded, tokenised,
prefilled and decoded the same way as in Track A, including the T4-safe
chunked-prefill fallback and the position-state fix.

Vision: Track B compares models on text-only investigation. The Vision Agent's
image call returns a fixed notice for EVERY model (including Gemma), so no model
gets a capability the others lack.
"""
from time import perf_counter

GIB = 1024 ** 3
MAX_RESPONSE_CHARS_KEPT = 6000

VISION_NOTICE = (
    "Chart interpretation is unavailable in this evaluation (text-only "
    "investigation). No image analysis was performed; rely on the retrieved "
    "database evidence."
)


class HarnessModelClient:
    def __init__(self, generate_fn, model_key, model_id, load_metrics=None):
        """generate_fn(prompt, max_new_tokens) -> dict with at least ``text``.

        Optional keys used for telemetry: latency_seconds, prompt_tokens,
        generated_tokens, peak_gpu_memory_bytes, prefill_mode_used.
        """
        self._generate = generate_fn
        self.model_key = model_key
        self.model_id = model_id
        self.call_metrics = []
        self.responses = []          # (call_number, stage, text) for forensics
        self.load_metrics = dict(load_metrics or {})
        self.load_metrics.setdefault("model_id", model_id)
        self.vision_notice_calls = 0

    # ------------------------------------------------------------------ load
    @classmethod
    def from_registry(cls, runner, model_key, config, args):
        """Load a registry model with the Track A loader and wrap it."""
        import torch

        started = perf_counter()
        model, processor = runner.load_model(
            config, args.quantization, args.dtype
        )
        load_metrics = {
            "model_id": config["model_id"],
            "model_load_seconds": round(perf_counter() - started, 3),
        }
        if torch.cuda.is_available():
            load_metrics["gpu_memory_allocated_after_load_gib"] = round(
                torch.cuda.memory_allocated() / GIB, 3
            )
        runner.seed_everything(args.seed, torch)

        def generate_fn(prompt, max_new_tokens):
            args.max_new_tokens = int(max_new_tokens)
            return runner.generate_response(model, processor, prompt, args)

        client = cls(generate_fn, model_key, config["model_id"], load_metrics)
        client._model, client._processor = model, processor
        return client

    def unload(self, runner):
        import torch
        self._model = self._processor = self._generate = None
        runner.release_gpu_memory(torch)

    # ------------------------------------------------------------ generation
    def generate_with_stage(self, stage, prompt, max_new_tokens=512):
        started = perf_counter()
        output = None
        status, error = "success", None
        try:
            output = self._generate(prompt, max_new_tokens)
            return str(output["text"]).strip()
        except Exception as exc:
            status = "error"
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            elapsed = perf_counter() - started
            output = output or {}
            generated = int(output.get("generated_tokens") or 0)
            peak = output.get("peak_gpu_memory_bytes")
            number = len(self.call_metrics) + 1
            self.call_metrics.append({
                "call_number": number,
                "stage": stage,
                "status": status,
                "input_tokens": int(output.get("prompt_tokens") or 0),
                "output_tokens": generated,
                "latency_seconds": round(elapsed, 3),
                "output_tokens_per_second": (
                    round(generated / elapsed, 3) if elapsed > 0 else 0.0
                ),
                "gpu_memory_allocated_after_call_gib": (
                    round(peak / GIB, 3) if peak else None
                ),
                "gpu_memory_reserved_after_call_gib": None,
                "error": error,
                "max_new_tokens": int(max_new_tokens),
                "truncated": bool(generated and generated >= int(max_new_tokens)),
                "prefill_mode": output.get("prefill_mode_used"),
            })
            if status == "success":
                self.responses.append(
                    (number, stage, str(output.get("text", ""))[:MAX_RESPONSE_CHARS_KEPT])
                )

    def generate(self, prompt, max_new_tokens=512):
        return self.generate_with_stage("unspecified", prompt, max_new_tokens)

    # ---------------------------------------------------------------- vision
    def generate_image_with_stage(self, stage, image_path, prompt, max_new_tokens=512):
        self.vision_notice_calls += 1
        return VISION_NOTICE

    def generate_with_image(self, image_path, prompt, max_new_tokens=512):
        return self.generate_image_with_stage(
            "Vision Agent", image_path, prompt, max_new_tokens
        )
