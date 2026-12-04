# CyFinX v3.2.1 — Kaggle writable-runtime hotfix

## Root cause

The v3.2.0 runbook could discover an extracted project under `/kaggle/input` and use it directly as `PROJECT_DIR`. That mount is read-only. During test collection, imports load `app.database.connection`, which unconditionally creates `ROOT/data/database`; with the project root under `/kaggle/input`, this raises `OSError: [Errno 30] Read-only file system`. The same read-only project root can also prevent pytest cache or temporary artifacts from being written.

## Changes

- The notebook always copies the selected source tree into `/kaggle/working/CyFinX_v3.2.0_runtime` and runs from that writable copy.
- `app/database/connection.py` now supports `CYFINX_DATA_DIR` as an external writable data root. The default remains `ROOT/data` for existing local deployments.
- The notebook sets `CYFINX_DATA_DIR` to `/kaggle/working/CyFinX_v3.2.0_runtime_data` before importing the application.
- Pytest uses an explicit writable `--basetemp` directory and disables the cache provider.
- The source dataset and operational database mounted under `/kaggle/input` are not modified.

## Usage

1. Attach this ZIP as the CyFinX source dataset.
2. Open `notebooks/CyFinX_v3.2.0_Qwen3_14B_AWQ_Kaggle_Runbook_Writable_Hotfix.ipynb`.
3. Restart the Kaggle session and run from the first cell.
4. Confirm that the printed `Writable runtime project` and `Runtime data directory` paths are under `/kaggle/working`.
5. Run the unit tests. If they now progress beyond collection but report assertion failures, those are genuine test failures and should be debugged separately.

This hotfix addresses the read-only filesystem error only. It does not claim live Kaggle inference validation.
