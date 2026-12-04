# CyFinX HTML ML Investigation Console

This is a working replacement frontend for the existing Streamlit app, adapted from the proposal defense HTML. It uses the original trained models and operational evidence store. It does not retrain the models, start FAA, or simulate a fraud verdict. The original Streamlit interface remains available.

## Run on Windows

1. Extract the entire ZIP, including the `cyfinx_ml_planner` directory. Open a terminal inside that directory (where `requirements.txt` is located).
2. Install dependencies once:
   ```powershell
   python -m pip install -r requirements.txt
   ```
3. Launch the local server:
   ```powershell
   python app/web_server.py
   ```
4. Open `http://127.0.0.1:8765` in Chrome or Edge. Keep the terminal open; press Ctrl+C to stop it.

If the environment already runs the supplied Streamlit app, no new Python dependency is needed. The web server uses Python's standard library. The saved portable XGBoost model is the default; other algorithms use the original trusted joblib files. Those may emit scikit-learn version warnings if your installed version differs from the training environment. Use the existing working environment where possible. The app is designed for a local demonstration, not a public network deployment. No external network or paid API is required after dependencies are installed.

To use another port: `python app/web_server.py --port 8766` and open the corresponding local address.

## Defense walkthrough

* Keep Outcome driven v2 and XGBoost selected. Choose Held out test cases and CASE0000001.
* Start investigation. Click Run ML planner. The backend calls the actual `MLPlanner.recommend` method, extracts features, and applies the compliance mask. View scores and blocked actions.
* Execute selected action (the recommended action is selected by default). The existing `InvestigationSession` retrieves actual synthetic CSV records, updates its state, and returns the result. Repeat prediction and execution, or click Auto run to completion.
* On the tested case, the saved v2 XGBoost model ran four evidence queries and recommended report generation. The reference policy used seven. That is one local simulation, not an FAA runtime comparison.
* To demonstrate escalation, reset the case with failure action CHECK_AUTHENTICATION_LOGS and failure type Persistent. In testing, this case escalated to human review. Transient failure was retried and completed.
* Changing case, family, model or failure settings clears the browser session and requires a new investigation, avoiding accidental comparisons from a partially investigated state.
* At completion, download the investigation trace or unverified PFIM format JSON. No memory service is called and no analyst outcome is invented. Test and validation cases are flagged for exclusion from future memory.
* Model performance displays the original saved evaluation JSON, not new experiments. Correct simulated resolution includes mandatory escalation; it is not fraud classification accuracy or real FAA performance.

## Files added

* `app/web/index.html`: adapted proposal HTML/CSS and dynamic browser interface.
* `app/web_server.py`: local HTTP API and in-memory case sessions. Calls the existing ML, evidence and state modules. Validates actions server-side before executing them.
* `WEB_CONSOLE_README.md`: this guide.
* `scripts/check_web_console.py`: local backend smoke test.

No changes were made to the trained model artifacts or existing planner algorithms. The complete package retains original training code, data, reports and Streamlit app. The runtime evidence store does not load Ground_Truth.csv; training/evaluation files remain separate. Session traces are kept in memory until exported or server shutdown.

## Verification

API tests passed for all eight saved family/model combinations on CASE0000001, including sequential prediction, execution and terminal handoff. The server rejected premature report generation and handled transient/persistent failures. Browser interaction was checked using Chromium with an injected test transport forwarding requests to the actual local HTTP API, because normal browser navigation is blocked in the testing environment. The local browser URL itself still needs a final check on your Windows machine. The full original ML test suite was not rerun as part of this UI change. The browser's evaluation tab shows the existing reports without changing their metrics.
