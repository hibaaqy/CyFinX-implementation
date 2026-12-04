# CyFinX v3.2.1 — Kaggle vLLM startup hardening

## What changed from v3.2.0

- Defaulted `VLLM_ENABLE_V1_MULTIPROCESSING=0` before vLLM import for notebook/library inference. This keeps the vLLM V1 scheduler in-process and avoids the child-process startup path that produced `Engine core initialization failed` in the Kaggle notebook.
- Enabled vLLM DEBUG logging in the Kaggle runbook before importing vLLM.
- Added per-GPU free/total memory and compute-capability diagnostics.
- Wrapped model-engine startup so the original exception is preserved as the chained cause and the runtime configuration/GPU snapshot is included.
- Added full traceback and `nvidia-smi` capture to the model-load notebook cell.
- Added unit coverage for the Qwen3 vLLM loader configuration.

## Scope and limitation

The supplied traceback only contains vLLM's engine-core wrapper and does not include the original child-process exception. This release removes the notebook multiprocessing path and improves diagnostic visibility. It does not claim a live T4 model load has been validated; that must be confirmed in Kaggle.

## Compatibility basis

The vLLM 0.34.0 troubleshooting documentation documents `VLLM_ENABLE_V1_MULTIPROCESSING=0` as the way to disable multiprocessing and keep the scheduler in the current process. vLLM's CUDA installation requirements include compute capability 7.5+, which includes T4, and its quantization matrix lists AWQ as supported on Turing GPUs.
