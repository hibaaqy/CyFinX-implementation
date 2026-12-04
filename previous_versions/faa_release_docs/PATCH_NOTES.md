# CyFinX v3.3.3 Patch Notes — ALT0000002 action-ID lead and Transactions.Device_ID filter

## Failure addressed

Kaggle v3.3.2 run `6bfdb3c06fa3` (ALT0000002, `rapid_multi_account_device_use`) stopped for human review at Information Gathering.

- `status=repair_budget_exhausted`
- Error: `Filter column was not selected during Planning: Transactions.Device_ID`
- The run printed `PLANNING LEAD: cross_account_device`.

## Root cause

1. **Qwen wrote the action ID as the lead.**
   - Planning returned `selected_lead = "cross_account_device"`, with Customer_Device, Network_Sessions and Transactions selected.
   - `_validate_plan` accepted any non-empty string, so DeepSeek received no real investigative instruction.
   - DeepSeek filtered every selected table by the known Device_ID.
2. **Transactions has no Device_ID column.**
   - The device is reached through `Transactions.Session_ID → Network_Sessions.Device_ID`.
   - The validator's message ("not selected during Planning") read as a permissions problem and did not say the column doesn't exist. DeepSeek therefore repeated the same request on both repairs.
   - The retrieval contract's multi-account guidance never said that Transactions has no Device_ID.

The failure was reproduced exactly on the synthetic shared-device fixture: the same lead and the same error on all three attempts.

## Changes

- **Planning validation** (`_validate_plan`)
  - A lead that is only an identifier or an action ID is rejected. Examples: `cross_account_device`, `Transactions.Device_ID`, `S00142467`.
  - The rejection goes back to Qwen as a normal Planning repair.
  - Short real leads ("Inspect transaction velocity.") are still accepted.
  - The Planning contract now describes `selected_lead` as a sentence naming what to retrieve, from which tables and for which identifiers.
- **Validator message** (`check_selected_column`)
  - When a column doesn't exist in the table at all, the message now adds that fact, names the tables where the column does exist, and lists the table's own allowed columns.
  - The original prefix is kept. Messages for real but unplanned columns are unchanged.
- **Retrieval contract:** the multi-account/device section now states that Transactions has no Device_ID and must be scoped by Session_ID or Customer_ID.
- **`repair_transactions_device_filter`** (new; multi-account/device alerts only)
  - Applies when a Transactions filter on Device_ID uses a **verified** device ID, from the alert-session resolution or prior verified evidence.
  - The invalid filter is removed. The existing `enforce_multi_account_transaction_scope` then scopes the query to known Session_ID or Customer_ID values from verified evidence.
  - An unverified Device_ID value is left for the validator to reject.
  - Transactions is never left unscoped: the scope function raises instead.
  - A normalisation note is recorded.
- **Tests:** `tests/test_v333_alt0000002_device_filter.py` has 15 tests.
  - 11 fail on v3.3.2. One reproduces the full Kaggle sequence and checks the new recovery path.
  - The other 4 guard behaviour that must not change: unverified device IDs, tables that do have Device_ID, short real leads and unplanned real columns.

## Note on step-1 scope

At step 1 the only verified session is the alerted one (from the bootstrap), so the repaired Transactions query covers that session.

The sessions and linked accounts found in step 1 are verified evidence for step 2. There, the existing scope rule uses all of them, so the linked accounts' transactions can be retrieved in a follow-up step. No unverified identifiers are used.

## Unchanged

- Model assignments and the two-GPU design.
- Two bounded repairs and the strict envelope validator.
- Read-only parameterised SQL.
- The schema registry and trusted-relationship policy.
- Temporal validation.
- The evidence ledger and trace hash chains.
- RGA, Detective and human-review safeguards.
- The ML planner is **not** part of this release.

---

# CyFinX v3.3.2 Patch Notes — ALT0000003 parser and temporal-validation fixes

## Failure addressed

Kaggle v3.3.1 run for **ALT0000003** (beneficiary-relationship lead) stopped for human review at Information Gathering. The v3.3.1 contract fix worked: every DeepSeek response began with `{"queries": [` and contained the intended queries. Three later defects caused the stop. Each one was a technical false failure, not an investigative finding.

## Root causes

1. **Parser returned a nested object (`app/utils/model_output.py`, `extract_json_object`).**
   - DeepSeek's first answer was a correct two-query request with one lexical defect, `"hours_before": 24,,`.
   - The outer decode failed, and the bounded lexical repair did not handle a duplicated comma.
   - The "later complete object" fallback then searched *inside* the failed outer object. It returned the first nested query (`{"name": "beneficiary_added", ...}`).
   - The envelope check correctly rejected that object ("the required 'queries' key is missing"), and the second query was silently lost.
2. **Temporal Validator false positives (`app/utils/temporal_validator.py`).** The model could never fix either of these, so both repairs were wasted.
   - The alerted-transaction attribution check compared `str(row.get("Customer_ID"))` even when the query had not selected `Customer_ID`. It then reported `None` as "a different Customer_ID".
   - `asks_baseline` triggered on any comparison word, including "versus". A beneficiary lead comparing added time *versus* transfer time therefore had to produce two equal-length baseline Transactions windows.
3. **Beneficiary record lookup inherited a 24-hour lower bound.** This is a quality issue. Looking up a specific `Beneficiary_ID` with a 24-hour `Beneficiary_added_time` window returns zero rows for any beneficiary added earlier. That reads as "not recently added" only by accident, and it hides the actual added time.

## Changes

- `extract_json_object`
  - Later candidates are searched only **after** the first object's balanced span. A nested value is never returned in place of the outer answer.
  - A duplicated separator (`,,` or `, ,`) outside string literals is collapsed. No value is invented, and commas inside strings are untouched.
  - Truncated JSON is still never auto-completed.
- `validate_temporal_scope`
  - A transaction row without `Customer_ID` is treated as *unverifiable*, not as *different*. A present, different `Customer_ID` is still rejected.
  - The baseline-window rules now apply when the lead is a velocity/frequency lead that asks for a comparison, or when the lead explicitly says "baseline" or "prior period". All other temporal rules (cutoff, window bounds, inclusivity, event-time columns, count-based velocity, completed-execution status) are unchanged.
- `fraud_analyst_assistant._normalise_beneficiary_record_time_scope` (new; it runs after the existing device time-scope policy)
  - Applies when a `Beneficiaries` query is filtered to explicit `Beneficiary_ID` value(s) with `=` or `IN`. It removes the lower `Beneficiary_added_time` restriction, mirroring the existing `Customer_Device` relationship policy.
  - The trusted SQL executor still enforces the alert timestamp as the upper cutoff, so no post-alert record can be returned.
  - Broad Beneficiaries scans and all behavioural Transactions windows are unchanged.
  - A normalisation note is recorded in the trace.
- `tests/test_v332_alt0000003_regressions.py`: 17 new tests. 9 of them fail on unmodified v3.3.1; one of those reproduces the exact Kaggle error message. The other 8 guard the safety rules that must not change: a present mismatching Customer_ID, a real velocity baseline, an explicit baseline, post-cutoff rows, broad Beneficiaries scans, post-alert beneficiaries, truncation and later-object recovery.

## Unchanged (by design)

- Model assignments and two-GPU design.
- Two bounded repairs.
- The strict retrieval envelope validator. Nothing is wrapped or converted, and no fallback query is invented.
- Read-only parameterised SQL.
- The schema registry and trusted-relationship policy.
- The evidence ledger and trace hash chains.
- RGA, Detective and every human-review safeguard.

---

# CyFinX v3.3.1 Patch Notes — DeepSeek retrieval-contract fix

## Failure addressed

Kaggle run `96866219a3e4` (ALT0000002, `rapid_multi_account_device_use`) stopped for human review at Information Gathering. The error was `Retrieval request must contain only a 'queries' array.` Planning (`cross_account_device`) and relationship bootstrap (S00142467 → D0003294) had succeeded. DeepSeek's first reply contained no JSON, and both repair replies were the **planning action object** (`action_id`, `description`, `objective`, `parameters`, `registry_version`).

## Root cause

`FraudAnalystAssistant._structured_information_gathering_phase` passed its **entire prompt** to `generate_validated_json` as `output_contract=prompt`. Planning, Analysis, RGA and Detective each pass a dedicated contract; retrieval was the only exception.

For repairs, `generate_validated_json` bounded that contract to 3,500 characters (`_bounded`, first 70% plus last 30%). The retrieval prompt is about 12–18k characters, and the `{"queries": [...]}` shape sits in its middle, after the case context, schemas and relationship registry, so it was always cut. The kept head started with `CANONICAL ACTION:` followed by the planning-action JSON. In a reproduction on the synthetic fixture, the shape started at character 8,074 of a 12,483-character prompt, and the repair prompt's "OUTPUT CONTRACT" contained no `"queries"` at all.

So each repair prompt's OUTPUT CONTRACT section showed the planning action as the only complete JSON object. The repair text also told the model to "keep every finding, question and limitation", which was written for Analysis. With deterministic decoding (`do_sample=False`), DeepSeek copied the planning action on both repairs: identical 284-token outputs.

**Contributing, not proven:** DeepSeek-Coder's built-in chat template adds a default system prompt when none is supplied. That prompt tells the model to refuse "security and privacy issues, and other non-computer science questions". CyFinX supplied no system message. The first reply (72 tokens, no JSON) is consistent with a refusal or prose, but raw responses were not recorded in v3.3.0, so this cannot be confirmed from the artifacts.

**Why tests missed it:** the scripted test clients answered the first call with valid JSON. No test exercised a retrieval repair against a realistically long prompt, or checked what the repair prompt's OUTPUT CONTRACT section contained.

## Changes

- `app/agents/fraud_analyst_assistant.py`
  - Retrieval has its own complete contract (`_retrieval_output_contract()`). It is used verbatim at the end of the initial prompt and as the repair `output_contract`, and says explicitly that the answer is a retrieval request, not a planning response.
  - The canonical action is shown as plain `key: value` planning-context lines, never as a copyable JSON object. The action ID, objective, known identifiers, time scope and selected tables are still provided.
  - The prompt ends with `Begin your answer with {"queries": [`.
  - Retrieval-specific repair instructions are used. The repair context is reordered so the action summary, lead tables, time anchor and allowlist come before the large schemas. Its bound is 6,000 characters.
  - The strict envelope check runs before any other normalisation, so an echoed planning object is reported as such.
  - Every model response, including unparseable ones, is recorded in `retrieval_candidate_attempts`: status `rejected_unparseable`, error class and a 1,500-character raw-response excerpt.
  - The failure record adds `error_class` and `repeated_identical_responses`.
  - The human-review reason now names the failing stage (Planning, Information Gathering, Evidence Execution, Temporal Validation, Analysis or bootstrap).
- `app/utils/model_output.py` (`generate_validated_json`)
  - An explicit `output_contract` is never truncated; only the legacy prompt fallback is bounded.
  - New optional parameters: `repair_instructions`, `repair_context_limit`, `response_recorder` and `response_prefix`.
  - `info["attempt_log"]` records the phase of every model call (`parse`, `normalize`, `validate`, `post_validate`, `accepted`) and an error class, so JSON-extraction errors are distinct from schema errors and from execution/acceptance errors.
  - Identical repeated responses are counted and flagged in the next repair prompt.
- `app/tools/code_execution_tool.py`: new `check_retrieval_request_envelope()`, used by `validate_retrieval_request()`. The accepted top-level contract is unchanged. Rejection messages now name the received keys and identify an echoed planning action. Nothing is wrapped or converted.
- `app/llm/code_model_client.py`
  - An explicit JSON-only system role replaces DeepSeek's default refusal prompt (override with `CYFINX_CODE_MODEL_SYSTEM_PROMPT`).
  - Optional assistant prefill `{"queries": [`, returned as prefix plus continuation.
  - `count_prompt_tokens()` and `max_model_len` let repair budgets be fitted and recorded instead of `null`.
  - The BOS token is no longer duplicated when the chat template is rendered as text.
- `app/agents/detective_agent.py`: the Detective prompt used the two-character sequence backslash-n instead of line breaks around the Python-facts block and the report. Real newlines are now used. This is prompt formatting only; validation is unchanged.
- `tests/test_v331_retrieval_contract.py`: 47 new tests on a synthetic shared-device SQLite fixture.

## Unchanged (by design)

Model assignments (Qwen3-14B-AWQ on GPU 0, DeepSeek-Coder-6.7B NF4 on GPU 1); two repair attempts; the strict validator; parameterised read-only SQL; the schema registry and trusted-relationship policy; temporal validation; the evidence ledger and trace hash chains; RGA; Detective; and every human-review safeguard. No ML planner or classifier was added. The action registry has no trusted per-action query templates, so no deterministic fallback query was invented.


---

# CyFinX v3.3.0 Patch Notes

## Release provenance

Reconstructed from the accessible v3.2.6 source archive, with the v3.2.7 runbook's documented schema-registry, DeepSeek and stage-diagnostic behaviour restored where applicable. The exact v3.2.7 source ZIP was present in project storage but its raw bytes were not accessible. This is not represented as an exact v3.2.7 source continuation; see `RELEASE_VALIDATION.md`.

## Staged FAA architecture

- Replaced the production combined Qwen assessment/planning call with separate Qwen Planning and Qwen Analysis calls.
- Added `StagedFraudAnalystAssistant`; retained `SingleCallFraudAnalystAssistant` as a legacy regression/comparison implementation.
- Production staged mode requires a dedicated DeepSeek retrieval client and does not fall back to Qwen for retrieval.
- Preserved the existing trusted schema registry, deterministic relationship bootstrap, JSON-only retrieval, Python validation, parameterised read-only SQL and bounded repair safeguards.
- Added a canonical investigative action registry with deterministic case-derived parameters and action validation.
- Added adaptive prompt compaction for separate Planning and Analysis stages. Complete evidence remains in the saved result; only prompt copies are compacted.
- Kept pre-retrieval FAA Planning validation failures distinct from retrieval/execution failures and Analysis-stage failures in step records and counters.
- Planning, retrieval and Analysis use up to two bounded repair attempts in production staged mode.

## Temporal validation and velocity correctness

- Added `TemporalValidator` as a second validation layer after trusted execution and before Qwen Analysis.
- Added optional `offset_hours` to validated time windows so same-duration historical baseline windows can be queried relative to the same alert/transaction anchor.
- Defined non-overlapping inclusivity: lower bounds are inclusive; the current offset-zero window has an inclusive upper cutoff, while shifted historical windows use an exclusive upper bound.
- Time-window SQL uses SQLite `julianday()` on both timestamp columns and bounds, avoiding lexicographic errors when stored rows have second precision but generated bounds include fractional seconds.
- Validates executed bounds against requested bounds, alert cutoffs, event timestamps, anchor consistency, baseline duration equality, non-overlap and customer/transaction attribution.
- Requires transaction velocity to use `Transactions.Timestamp` and primary-key-bearing `Transaction_ID` rows.
- Computes velocity as unique transaction count divided by exact window hours. Amount totals remain separate facts and cannot stand in for transaction frequency.
- Failed temporal validation stops before Analysis and requires human review.

## Evidence Ledger and diagnostics

- Added append-only, hash-chained `evidence_ledger.jsonl` for verified raw source records and Python-derived facts.
- Added append-only, hash-chained `investigation_trace.jsonl` for Planning, Information Gathering, Execution, temporal validation, Analysis, RGA, Detective and case-closure events.
- Raw ledger entries include table, primary key, source ID, record hash, event timestamp, alert cutoff, step, query name, query-spec hash and execution status.
- Derived facts include the calculation method and contributing raw source record IDs.
- Investigation results now include ledger/trace paths and record/event counts.

## RGA, Detective and stop behaviour

- Retained the two-stage RGA flow and deterministic report-claim verification.
- Retained Detective evidence-grounding and abstention. Added explicit `case_disposition`: `fraud`, `legitimate`, `inconclusive` or `human_review`.
- Added explicit stop codes for sufficient evidence, no further leads, max steps, context limit, technical failure and human review.
- Max-step and no-progress pauses do not run RGA/Detective; failed retrieval/temporal validation is never treated as a zero-row result or legitimacy evidence.

## Model/runtime policy

- Qwen remains `Qwen/Qwen3-14B-AWQ` for Planning, Analysis, RGA and Detective.
- DeepSeek remains `deepseek-ai/deepseek-coder-6.7b-instruct` for structured retrieval JSON only.
- No ML planner/classifier or additional learned model was added.
- Vision remains optional and disabled in the default text-only Kaggle runbook.

## Validation

- **279 local tests passed**.
- Python source compilation passed.
- New tests cover staged Qwen/DeepSeek call separation, temporal baseline validation, amount-vs-count velocity, transaction attribution, offset windows and hash-chain tamper detection.
- Live Kaggle inference and execution against the operational database remain unverified until the v3.3.0 notebook is run in Kaggle.
