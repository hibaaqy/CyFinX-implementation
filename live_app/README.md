# CyFinX FAA | Live application

A local Python web application matching the original FYP console. The local app sends alert IDs to the active Kaggle notebook; the frozen RC2 implementation executes the actual investigation on its existing Qwen GPU session. No second Detective call, no new fraud scoring and no automatic closure. No saved cases are bundled or selected in live mode. The ML Planner and PFIM are separate modules and are not integrated here.

## 1. Windows: launch the app

Extract this entire ZIP. Double click `START_APP.bat`, or open PowerShell in the extracted folder and run `python app/web_server.py`. Python 3.10+ is recommended. No pip packages, Node, local GPU or database are needed. A private localhost URL opens in your browser automatically. If not, copy the printed URL including its # token. Default port 8766 (the ML console can continue using 8765). Use `python app/web_server.py --port 8767` if needed. Keep the terminal open.

## 2. Kaggle: connect the real backend

Use the already running `CyFinX_FAA_v42_RC2_Clean.ipynb`. Complete sections 1 through 10 if the kernel is fresh. Do not reload the model if it is already initialized. Wait for your current evaluation to finish. Internet must be enabled. Create a private Kaggle dataset containing only `kaggle/kaggle_bridge.py`, then attach that dataset to the existing notebook via Add Input. Copy `kaggle/START_KAGGLE_CELL.txt` into a new code cell and run it. The cell starts the HTTP bridge and an explicitly enabled temporary Cloudflare Quick Tunnel, using the loaded `model_client`. It prints a private HTTPS URL ending in a # token. Leave that cell running. Do not run a second case in another notebook cell while the bridge is running.

## 3. Run the demo

Paste the complete Kaggle connection URL into the local app's Kaggle connection field. Click Connect to Kaggle. When Connected appears, the dropdown is populated directly from the operational Fraud_Alerts table; no Ground Truth is fetched. Choose a supported alert and click Start investigation. The server dispatches the original `run_faa_v42` exactly once on the notebook thread. The app polls its saved artifacts, displaying the selected check, retrieved rows, evidence citations, FAA analysis and actual token usage. Historical profiling and the Detective run as in the original notebook. The final prediction simply maps the original `evidence_direction` to fraudulent or legitimate, with inconclusive for unavailable or undifferentiated direction or technical failure. The human review disposition remains unchanged. The progress ring reflects completed steps relative to the cap, not an estimated completion time. A run may take several minutes; do a live connection and inference rehearsal before the defense.

Inspect evidence using the links in the table. Review the final report, export JSON or Markdown, and record analyst review. The optional evaluation CSV import calculates metrics in the browser; it never sends labels to Kaggle. If you import a previous JSON manually, the app explicitly marks that mode as recorded, not live. Do not use replay as a claim of live inference.

## 4. Logs and stopping

Kaggle `/kaggle/working/cyfinx_faa_demo/runs/` stores the new actual RC2 runs; analyst reviews are written to `/kaggle/working/cyfinx_faa_demo/analyst_reviews.jsonl`. If the existing notebook's `record_progress` is available, the usual manual progress CSVs are also updated. Back up these directories before ending the Kaggle session. Stop the bridge cell after the case has finished to close its server and tunnel; Ctrl+C stops the local app. Restarting Kaggle loses the model and tunnel; reload sections 1 through 10 and obtain a new URL. Closing only the browser does not cancel the investigation. Reopening the app while the same bridge remains active can recover the active job.

## Troubleshooting

* Connection failed: verify Internet is enabled, the bridge cell remains running, and you copied the full URL including its # fragment. A new tunnel requires reconnecting. Kaggle or the tunnel provider may restrict the network. The tunnel log is under `/kaggle/working/cyfinx_faa_demo/tunnel.log`. This network path has not been tested on your Kaggle account. A live run requires network access; if unavailable, show the actual notebook run directly rather than claiming replay is live.
* Missing function or DB: run Sections 1 through 10 in order. The bridge requires `run_faa_v42`, `model_client`, and `DB_READONLY_URI`.
* The tunnel is temporary and intended only for synthetic FYP data. Do not share the full connection URL publicly, put it in a report, or use it with real financial data. Requests are authenticated; local service binds only to localhost. The tunnel service processes traffic and is not production infrastructure.

## Tests

The Python HTTP bridge and local app can be tested with `python tests/test_live_app.py` using a synthetic fixture in place of inference. These tests do not establish live Qwen accuracy or Kaggle network availability. Original RC2 source is not modified.
