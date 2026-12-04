# CyFinX ML Investigation Planner (FYP 1)

A supervised ML module that recommends the **next investigation action** for a flagged financial case,
using the evidence retrieved so far. It is a standalone module with no LLM or paid API required.

There are two planner families:

| Family | Trained to | Where |
|---|---|---|
| **v2 outcome-driven hybrid (recommended)** | reach a **correct conclusion in the fewest evidence queries**, never violating the compliance floor | `models/outcome/`, `reports/outcome/` |
| v1 rule imitation (baseline) | copy the documented rule policy `rule_policy_v1` | `models/`, `reports/` |

> v2 training labels come from an offline outcome oracle that uses resolved case outcomes (ground truth
> now, analyst-verified concluded cases from PFIM/RAG later). Outcomes are **never** planner inputs.
> Labels are provisional, not analyst-approved. See [REPORT.md](REPORT.md).

## 1. Install (Windows PowerShell, Python 3.11 or later; tested on 3.14)

```powershell
cd cyfinx_ml_planner
```

```powershell
python -m pip install -r requirements.txt
```

## 2. Run the complete pipeline (about 1–2 minutes)

```powershell
python run_pipeline.py
```

This runs the steps below in order (the outcome step takes several minutes; the leave-one-scenario-out
test saves after every family and resumes if interrupted). Each one can also be run on its own:

```powershell
python scripts/generate_trajectories.py
```

```powershell
python scripts/make_split.py
```

```powershell
python scripts/train_models.py --labels provisional
```

```powershell
python scripts/make_figures.py
```

```powershell
python scripts/train_outcome_planner.py
```

Leave-one-scenario-family-out test (about 20–40 minutes, resumable) and the novelty experiment:

```powershell
python scripts/loso_outcome.py
```

```powershell
python scripts/novelty_experiment.py
```

To train v2 from analyst-verified concluded cases (the PFIM/RAG export format) instead of ground truth:

```powershell
python scripts/train_outcome_planner.py --outcome-source concluded_cases --concluded-cases data/concluded_cases/concluded_cases.jsonl
```

`train_models.py` defaults to `--labels approved` and refuses to train while 0 approved labels exist.
Training on provisional labels must be requested explicitly.

## 3. Run the tests

```powershell
python -m pytest -q
```

This runs 63 tests, including the 7 original iteration-2 test scripts.

## 4. Launch the demo

```powershell
python -m streamlit run app/streamlit_app.py
```

In the sidebar, choose the planner family (v2 outcome-driven or v1 rule imitation), a model (the final
model is marked) and filter to **Held-out test cases**. You can also inject a transient or persistent
tool failure to demonstrate retry and escalation. Then use the buttons on the page:

- **Run ML Planner** shows the recommended action, the ranked alternatives, the masked actions and the
  recommendation source (trained model or safety fallback).
- **Execute selected action** retrieves real evidence and updates the state.
- **Auto-run to completion** lets the planner drive the whole investigation.

A compliance panel shows the mandatory evidence and escalation flags. When an investigation finishes,
the page compares its evidence-query count with the rule policy and can export a concluded-case record
in the PFIM/RAG format. The **Model performance** tab shows the measured results.

## 5. Project layout

```
planner/                    ML planner package
  actions.py                14-action catalogue (unchanged)
  state_schema.py           CaseState (+ query log, follow-up scopes, questions, flags)
  action_masking.py         eligibility mask, follow-up vs identical-repeat logic
  case_loader.py            alert-time intake state (never reads Ground_Truth)
  evidence_store.py         executes the 12 evidence actions on the CSVs, capped at case creation time
  investigation.py          execute action -> update state (shared by generator, eval, demo)
  reference_policy.py       documented evidence-dependent label policy (rule_policy_v1)
  trajectory_generator.py   trajectories + provenance; ALT0000003 FAA replay
  feature_extractor.py      74 legacy + 44 v2 features
  preprocessing.py          imputer/one-hot/scaler (fit on training data only)
  splitting.py              grouped, stratified case split
  ml_pipeline.py            models, masked ranking, metrics, baselines
  ml_planner.py             runtime planner (load bundle -> recommend)
  rollout.py                closed-loop evaluation (v1)
  compliance.py             mandatory evidence + mandatory escalation (config/compliance.json)
  outcome_oracle.py         evidence cache, evidence-only judge, exact min-cost outcome oracle (offline)
  outcome_training.py       cross-fitting, rollouts with failure injection, DAgger, outcome metrics
  outcomes.py               outcome sources: Ground_Truth / analyst-verified concluded cases (PFIM/RAG)
  fast_inference.py         numpy encoder (exactly equal to sklearn path, ~100x faster)
config/                     compliance.json, planner_objective.json (bank-tunable)
scripts/                    generate_trajectories, make_split, train_models, make_figures
app/streamlit_app.py        demo
data/raw/                   13 operational CSVs (runtime)
data/evaluation_only/       Ground_Truth.csv (offline evaluation and split stratification ONLY)
data/generated/             trajectories.json, decision_dataset.csv, label_provenance_review_sheet.csv,
                            dataset_summary.json, faa_observed_ALT0000003.json
data/splits/                split_manifest.json / .csv
models/                     4 model bundles, final_model.joblib, model_config.json,
                            label_mapping.json, feature_schema.json
reports/                    evaluation_report.json, model_comparison.md, tuning_results_validation.csv,
                            confusion matrices (csv + figures/), rollouts, FAA replay
tests/                      pytest suite + legacy_iteration2/ scripts
```

## 6. Using a saved model in code (no retraining)

```python
from planner.case_loader import IntakeIndex
from planner.evidence_store import EvidenceStore
from planner.investigation import InvestigationSession
from planner.ml_planner import MLPlanner

planner = MLPlanner.from_file("models/outcome/final_model.joblib")
session = InvestigationSession(EvidenceStore("data/raw"), IntakeIndex("data/raw").load("CASE0000001"))
rec = planner.recommend(session.state)        # ranked eligible action IDs + selection_type
session.execute(rec["recommended_action"])    # real evidence retrieval + state update
```

## 7. Human review of labels

Analysts can fill in `human_approved_action` in `data/generated/label_provenance_review_sheet.csv`.
Approved labels should then be written back with `review_status = "human_approved"`, so that they are
used by `train_models.py --labels approved`. That write-back step is not implemented yet and is planned
for FYP 2.

## 8. Integration with the FAA (Track B notebook v3)

The planner plugs into the project's FAA (`faa-implementation` branch) through `planner/faa_bridge.py`:

| `planner_mode` | Effect |
|---|---|
| `off` | original FAA |
| `advise` | the planner's top-3 actions are added to the FAA Planning prompt; the LLM still decides |
| `replace` | the planner chooses each step's action (plan built with valid tables/columns) and decides when to stop; the Planning LLM call is removed |
| `replace_retrieval` | as `replace`, and evidence is retrieved by the planner's evidence store; Planning and code-writing LLM calls are removed |

**Steps:**

1. Upload `cyfinx_ml_planner_runtime.zip` (in the project root folder; 12 MB: planner code, portable model, config, 13 operational CSVs, no ground truth) to `MyDrive/CyFinX/`.
2. Open `track_b_notebook/CyFinX_Track_B_v3_FAA_with_ML_Planner.ipynb` in Colab with a T4 GPU.
3. Run sections 1-7, then section 12 (set `PLANNER_EXPERIMENT_MODEL` and `PLANNER_MODES` in section 1). Section 12d prints the comparison by mode.

The portable model (`models/outcome/portable/`) is pickle-free (encoder JSON + XGBoost JSON), so it loads under any scikit-learn version; its predictions are identical to `final_model.joblib` (tested).

Using the bridge directly:

```python
from planner.faa_bridge import FAAPlannerBridge
bridge = FAAPlannerBridge(planner, EvidenceStore("data/raw"), IntakeIndex("data/raw"), mode="replace")
bridge.install(FraudAnalystAssistant)      # from app.agents.fraud_analyst_assistant
result = run_investigation(alert_id="ALT0000001", gemma_client=llm_client)
bridge.uninstall(FraudAnalystAssistant)
print(result["ml_planner"])                # planner decisions, terminal action, overrides
```

## HTML investigation console

For the browser UI adapted from the proposal design, run `python app/web_server.py` and open `http://127.0.0.1:8765`. See [WEB_CONSOLE_README.md](WEB_CONSOLE_README.md).
