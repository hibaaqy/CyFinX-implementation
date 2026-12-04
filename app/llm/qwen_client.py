"""Qwen3.5 client compatible with the existing CyFinX FAA agents."""

from pathlib import Path
from time import perf_counter

import torch
from transformers import (
    AutoProcessor,
    AutoModelForMultimodalLM,
    BitsAndBytesConfig,
)
from PIL import Image


def _gib(value):
    return round(float(value) / (1024 ** 3), 3)


def _gpu_memory_allocated():
    if not torch.cuda.is_available():
        return None
    return _gib(sum(
        torch.cuda.memory_allocated(i)
        for i in range(torch.cuda.device_count())
    ))


def _gpu_memory_reserved():
    if not torch.cuda.is_available():
        return None
    return _gib(sum(
        torch.cuda.memory_reserved(i)
        for i in range(torch.cuda.device_count())
    ))


class QwenClient:

    def __init__(self, model, processor):
        self.model = model
        self.processor = processor
        self.model.eval()
        self.call_metrics = []
        self.load_metrics = {}

    @classmethod
    def load(cls, model_id="Qwen/Qwen3.5-4B"):
        """Load Qwen using the established CyFinX 4-bit configuration."""

        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required to load Qwen.")

        load_started = perf_counter()

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

        print("Loading Qwen processor...")
        processor = AutoProcessor.from_pretrained(
            model_id,
            trust_remote_code=False,
        )

        print("Loading Qwen 4-bit model...")
        model = AutoModelForMultimodalLM.from_pretrained(
            model_id,
            trust_remote_code=False,
            quantization_config=quantization_config,
            device_map="auto",
            attn_implementation="sdpa",
            dtype=torch.float16,
        )

        model.eval()
        # Keep autoregressive KV caching enabled; it materially reduces the
        # cost of generating multi-token investigation code and JSON.
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.use_cache = True

        client = cls(model, processor)

        client.load_metrics = {
            "model_id": model_id,
            "model_load_seconds": round(
                perf_counter() - load_started, 3
            ),
            "gpu_memory_allocated_after_load_gib": _gpu_memory_allocated(),
            "gpu_memory_reserved_after_load_gib": _gpu_memory_reserved(),
        }

        print(
            "Qwen loaded successfully in "
            f"{client.load_metrics['model_load_seconds']:.1f}s."
        )

        return client

    def _generate_messages(
        self, messages, max_new_tokens=512, stage="unspecified"
    ):
        started = perf_counter()
        input_tokens = 0
        output_tokens = 0
        status = "success"
        error_message = None
        allocated = None
        reserved = None

        inputs = None
        output = None
        generated_tokens = None
        try:
            input_device = self.model.get_input_embeddings().weight.device

            if input_device.type == "meta":
                raise RuntimeError(
                    "Qwen input embeddings are on the meta device."
                )

            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=False,
            ).to(input_device)

            input_tokens = int(inputs["input_ids"].shape[-1])

            with torch.inference_mode():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    use_cache=True,
                )

            generated_tokens = output[:, input_tokens:]
            output_tokens = int(generated_tokens.shape[-1])

            response = self.processor.batch_decode(
                generated_tokens,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()

            allocated = _gpu_memory_allocated()
            reserved = _gpu_memory_reserved()

            return response

        except Exception as error:
            status = "error"
            error_message = f"{type(error).__name__}: {error}"
            raise

        finally:
            # Release per-call prompt, output and KV-cache references before
            # the next FAA stage. Model weights remain resident.
            inputs = None
            output = None
            generated_tokens = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                allocated = _gpu_memory_allocated()
                reserved = _gpu_memory_reserved()
            elapsed = perf_counter() - started

            self.call_metrics.append({
                "call_number": len(self.call_metrics) + 1,
                "stage": stage,
                "status": status,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_seconds": round(elapsed, 3),
                "output_tokens_per_second": (
                    round(output_tokens / elapsed, 3)
                    if elapsed > 0 else 0.0
                ),
                "gpu_memory_allocated_after_call_gib": allocated,
                "gpu_memory_reserved_after_call_gib": reserved,
                "error": error_message,
            })

    def generate(self, prompt, max_new_tokens=512):
        return self.generate_with_stage(
            stage="unspecified",
            prompt=prompt,
            max_new_tokens=max_new_tokens,
        )

    def generate_with_stage(self, stage, prompt, max_new_tokens=512):
        messages = [{
            "role": "user",
            "content": prompt,
        }]

        return self._generate_messages(
            messages,
            max_new_tokens=max_new_tokens,
            stage=stage,
        )

    def generate_with_image(self, image_path, prompt, max_new_tokens=512):
        return self.generate_image_with_stage(
            stage="Vision Agent",
            image_path=image_path,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
        )

    def generate_image_with_stage(
        self, stage, image_path, prompt, max_new_tokens=512
    ):
        image_path = Path(image_path).expanduser().resolve()

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Chart image not found: {image_path}"
            )

        # Pass a decoded RGB image object to the multimodal processor rather
        # than relying on the processor to interpret a local filesystem path.
        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")

        messages = [{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image,
                },
                {
                    "type": "text",
                    "text": prompt,
                },
            ],
        }]

        return self._generate_messages(
            messages,
            max_new_tokens=max_new_tokens,
            stage=stage,
        )
