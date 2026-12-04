# Qwen3.5-4B prompt alignment

The five prompt files under `prompts/reference/qwen3_5_4b/` are the prompt
examples supplied for this revision. They are preserved as reference material;
the live CyFinX prompts are embedded in the agent modules.

The live prompts adopt their main controls as follows:

| Supplied prompt | Applied in CyFinX |
|---|---|
| `initial_assessment.txt` | FAA Planning first assesses only the alert and linked-transaction evidence, separates suspicion from uncertainty, and does not use ground-truth labels. |
| `investigation_planning.txt` | FAA Planning selects one evidence-grounded lead and only schema-backed tables/columns. It cannot invent tools or future sources. |
| `evidence_analysis.txt` | FAA Analysis separates observations from interpretations and requires exact source-record IDs for each concrete finding. |
| `investigation_decision.txt` | FAA Analysis continues only when a specific additional source is likely to materially change the assessment; otherwise it stops. |
| `final_reporting.txt` | RGA Stage 2 emits a concise evidence-based conclusion, confidence, selected supporting evidence, limitations, and unresolved questions. |

## Evidence-reference contract

The live FAA prompts use the same reference discipline as the supplied prompts,
made table-aware in v2:
- cite the primary-key value of a retrieved row (a source record), not a
  foreign key or a Device/Session value used only as a filter;
- never cite `Case_ID`, `Customer_ID`, `Receiver_ID` or `Beneficiary_customer_ID`;
- do not use timestamps, amounts, or free-text as evidence references;
- cite only directly relevant records, normally one to five;
- preserve source evidence payloads verbatim in the evidence manifest.

RGA's internal `STEP_nn_EVIDENCE_nn` IDs identify evidence payloads for
selection and audit. The original record identifiers remain inside each
payload and are separately listed as `source_record_ids`.

## Runtime syntax contract

Information-Gathering code may use simple lambda expressions as callbacks to
approved functions/methods. The executor validates the lambda body and all
nested function calls against the same AST and call allowlists. Imports,
private/dunder access, dynamic evaluation, file access, and network access
remain prohibited. This is a project-level restriction layer, not a hardened
operating-system sandbox.


## Separate retrieval-model prompt

The standard Information-Gathering path no longer asks Qwen to write Python.
A separate DeepSeek-Coder Instruct client is prompted to return a strict JSON
retrieval specification containing only `query` and `aggregate` operations.
The application validates every table and column against the Planning
allowlist, validates filters/operators/limits and primary keys, and executes
the request through parameterised read-only SQLite functions. Alert-time
cutoffs are applied by the executor, not by the model. Qwen still owns the
investigative lead, evidence interpretation, continue/stop decision, report
and Detective stages.

The former restricted Python executor remains in the project for legacy
compatibility and tests, but the standard `run_investigation` entry point
supplies the separate retrieval client and therefore does not use generated
Python for database access.
