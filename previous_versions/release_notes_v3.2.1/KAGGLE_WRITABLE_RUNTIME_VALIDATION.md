# CyFinX v3.2.1 — Writable-runtime hotfix validation

Date: 2026-11-30

## Verified locally

- Full pytest suite: **230 passed** (`python -m pytest -q -p no:cacheprovider --basetemp=/tmp/cyfinx_pytest_writable tests`).
- All Python source files compile successfully.
- All code cells in the updated Kaggle notebook parse successfully.
- ZIP integrity check passes; no corrupt archive members detected.
- The notebook now copies source files into `/kaggle/working/CyFinX_v3.2.0_runtime` before application imports and runs pytest from that writable location.
- Mutable runtime data is directed to `/kaggle/working/CyFinX_v3.2.0_runtime_data` through `CYFINX_DATA_DIR`.

## Not verified here

- The updated notebook has not yet been executed in the user's Kaggle session.
- The vLLM/PyTorch installation and Qwen3-14B-AWQ model load have not been revalidated on Kaggle T4.
- The user's operational SQLite database has not been used for a live investigation.

The previous read-only filesystem traceback occurred during pytest collection because `app.database.connection` attempted to create `data/database` beneath a project directory discovered directly under `/kaggle/input`. This hotfix relocates execution and mutable data to `/kaggle/working`.
