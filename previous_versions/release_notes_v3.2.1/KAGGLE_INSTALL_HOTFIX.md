# CyFinX v3.2.0 Kaggle installation hotfix

## Why this hotfix exists

The previous runbook imported Kaggle's preinstalled PyTorch 2.11 before installing vLLM. Installing vLLM 0.34.0 upgrades the runtime to its matching PyTorch 2.14.0 / CUDA 13.0 stack. The old imported PyTorch module then remained resident in the notebook kernel, producing an internal `torch._dynamo` error. After the user's session restart, the active environment showed the base PyTorch 2.11 installation and no vLLM distribution metadata.

## What changed

- The runbook checks GPU visibility with `nvidia-smi` without importing PyTorch.
- Project and vLLM dependencies install before the first PyTorch import.
- vLLM is pinned to `0.34.0` instead of the floating `>=0.10.2` requirement.
- A fresh subprocess verifies `torch`, CUDA and `vllm` imports before the notebook kernel imports them.
- The notebook verifies the expected PyTorch 2.14.0 / CUDA 13.0 and vLLM 0.34.0 stack.

## Kaggle usage

1. Restart the Kaggle session once.
2. Replace the previous CyFinX v3.2.0 source ZIP with this hotfix ZIP (do not attach both ZIPs unless `PROJECT_ZIP_OVERRIDE` is set to the hotfix ZIP path).
3. Open the included `notebooks/CyFinX_v3.2.0_Qwen3_14B_AWQ_Kaggle_Runbook.ipynb`.
4. Run from the first cell. Do not manually import `torch`, `transformers`, or `vllm` before the dependency-install cell.
5. After the install cell succeeds, do not restart the session. Continue the notebook in the same session.
6. Confirm that the verification output reports PyTorch 2.14.0, CUDA 13.0, CUDA available, and vLLM 0.34.0 before loading model weights.

The hotfix does not claim a live Kaggle T4 or operational-database test.
