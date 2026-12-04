"""4-bit Transformers adapter for the Phi-4 comparison benchmark only."""

from time import perf_counter


class TransformersTextClient:
    def __init__(self, model, tokenizer, model_id):
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.call_metrics = []
        self.load_metrics = {"model_id": model_id, "backend": "Transformers NF4"}

    @classmethod
    def load(cls, model_id="microsoft/phi-4"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for the Phi-4 benchmark.")

        started = perf_counter()
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=False,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=False,
            quantization_config=quantization,
            device_map="auto",
            low_cpu_mem_usage=True,
            dtype=torch.float16,
        )
        model.eval()
        client = cls(model, tokenizer, model_id)
        client.load_metrics.update({
            "model_load_seconds": round(perf_counter() - started, 3),
            "quantization": "4-bit NF4",
        })
        return client

    def close(self):
        """Release Transformers weights before loading the next candidate."""
        self.model = None
        self.tokenizer = None
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def generate(self, prompt, max_new_tokens=1024):
        return self.generate_with_stage("unspecified", prompt, max_new_tokens)

    def generate_with_stage(self, stage, prompt, max_new_tokens=1024):
        import torch

        started = perf_counter()
        input_tokens = output_tokens = 0
        status, error_message = "success", None
        inputs = output = generated = None
        try:
            messages = [{"role": "user", "content": prompt}]
            if getattr(self.tokenizer, "chat_template", None):
                inputs = self.tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
            else:
                inputs = self.tokenizer(
                    prompt, return_tensors="pt"
                )
            device = self.model.get_input_embeddings().weight.device
            inputs = {key: value.to(device) for key, value in inputs.items()}
            input_tokens = int(inputs["input_ids"].shape[-1])
            with torch.inference_mode():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    use_cache=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            generated = output[:, input_tokens:]
            output_tokens = int(generated.shape[-1])
            return self.tokenizer.batch_decode(
                generated,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()
        except Exception as error:
            status = "error"
            error_message = f"{type(error).__name__}: {error}"
            raise
        finally:
            inputs = output = generated = None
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
                "error": error_message,
            })
