# CyFinX FAA v4.2 RC2

Current packaged FAA release: **4.2-rc2**. The original 3.3.3 foundation remains intact, including its VERSION.txt for compatibility. FAA_RELEASE.txt identifies the active release.

## Active files

- `app/agents/faa_v42_rc2.py`: exact investigation implementation from the frozen RC2 notebook. SHA-256: `9c2318c1d855d292db243cd42f56a6b81997dfbc983caeff346a6ce48ba5073a`.
- `app/utils/rc2_progress.py`: the existing direction mapping and CSV logger, with explicit standalone imports.
- `notebooks/CyFinX_FAA_v42_RC2_Packaged.ipynb`: imports the permanent modules; use this notebook for new sessions.
- `notebooks/CyFinX_FAA_v42_RC2_SelfContained_Backup.ipynb`: unchanged earlier clean notebook, for recovery with the original v3.3.3 source input.
- `live_app/`: the existing Windows web app and Kaggle bridge, with the latest report display.

The v3.3.3 agents, older notebooks and original CLI remain for compatibility. They do not automatically select RC2. Use the packaged notebook instead. No experimental binary reassessment, new prompts or additional model calls are added.

## Fresh Kaggle session

1. Preserve and download any existing progress.csv, llm_calls.csv and investigation results before ending your current session.
2. Upload this ZIP as a private Kaggle dataset (or upload its extracted project folder). Attach it and your existing `cyfinx-trackb-inputs` dataset to a fresh notebook. The operational SQLite database is intentionally separate; ground truth is not included in this release.
3. Import `notebooks/CyFinX_FAA_v42_RC2_Packaged.ipynb`, enable T4 x2 and Internet. Execute Sections 1 through 10 in order once. Section 9 checks the frozen source hash.
4. Use Section 11 to investigate one alert. Section 12 exports metrics and results. No extra Qwen call is introduced by the direction mapping.
5. For live demo, start `live_app/START_APP.bat` on Windows. In Section 13 set START_LIVE_DEMO=True and execute. Paste the private URL into the local app. Stop the bridge between investigations before executing other notebook cells. The temporary tunnel must be supported by Kaggle. Use synthetic data only.

Do not change the inputs or restart an active session during evaluation. The existing validated baseline is still available in the original archive and notebook. Rehearse the packaged notebook in a separate fresh session before relying on it for the demo.

## Version control

Extract the archive into a separate directory first. Commit the source files, notebook, frontend, bridge and release documentation to the team's repository via a review branch. Do not replace teammates' independent changes or commit database files, labels, model weights, logs, or connection tokens. ML Planner and PFIM are separate and not integrated in this FAA release.

## Verification scope

The original RC2 source is byte identical to the frozen notebook implementation. The packaged notebook changes only source selection, module loading and the optional live bridge. Current GPU execution has not been repeated here. The inherited 3.3.3 validation report is historical, not a certification of this release. The prior eight case RC2 directional result was 6/8, not an independently rerun result for this package.

## Packaging checks completed

- Source SHA-256 matched frozen RC2.
- Notebook format and all executable cells syntax validated.
- Permanent RC2 module and logger imported successfully.
- Direction mapping and telemetry CSV writes passed three fixture tests.
- Local frontend/backend bridge fixture passed authentication, alert discovery, one inference dispatch, duplicate prevention, progress logging, review and unsafe URL rejection.
- Frontend JavaScript syntax validated.
- No fresh Kaggle GPU run was performed.
## Previous implementations

Historical notebooks and release documentation are preserved
under previous_versions for development traceability.

The active FAA implementation is v4.2 RC2.
Use the packaged RC2 notebook and live_app for execution.

The FAA and ML Planner currently operate as standalone
modules. Their integration and persistent investigation
memory are planned for FYP 2.
