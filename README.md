# CyFinX — Staged FAA Credit-Fraud Investigation System

**Current code release: v3.3.2** (ALT0000003 parser and temporal-validation fixes on top of the v3.3.1 DeepSeek retrieval-contract fix; see `PATCH_NOTES.md`). Use `notebooks/CyFinX_v3.3.2_Kaggle_Runbook.ipynb` with the source ZIP and the operational SQLite database attached as separate Kaggle inputs.

CyFinX implements the investigation workflow described in *FAA Framework: A Large Language Model-Based Approach for Credit Card Fraud Investigations* (Shuster et al., 2025). This release keeps the investigation LLM-driven while moving retrieval execution, temporal validation, evidence lineage, calculations and report verification into deterministic Python.

## v3.3.0 build provenance

This package was rebuilt from the accessible v3.2.6 source archive and updated using the v3.2.7 Kaggle runbook and its documented stage-diagnostic/schema-registry behaviour, together with the v3.3.0 changes below. The v3.2.7 ZIP itself was listed in project storage but its raw bytes were not accessible for direct extraction. Therefore this is a **reconstructed v3.3.0 release**, not a byte-for-byte continuation of the unavailable v3.2.7 archive. The release tests validate the packaged source; live Kaggle execution remains a separate validation step.

## Investigation architecture

<pre>
Alert Intake & Bootstrap
        |
        v
1. Planning — Qwen
   Canonical action + parameters + objective
        |
        v
2. Information Gathering — DeepSeek
   Structured retrieval JSON only (bounded repairs)
        |
        v
3. Evidence Execution — Python
   Validate -> parameterised read-only SQL -> provenance
        |
        v
4. Analysis — Qwen
   Evidence, contradictions, uncertainty, continue/stop
        |
        +---- CONTINUE -> Planning
        |
        v
5. RGA
   Unfiltered report -> evidence selection -> verified final report
        |
        v
6. Detective
   Fraud / Legitimate / Inconclusive / Human Review
        |
        v
7. Human Review & Case Closure
</pre>

Planning and Analysis are separate Qwen calls. DeepSeek does not generate SQL, Python or executable code. It returns a bounded JSON retrieval specification; the Python executor validates that specification against the live schema registry and constructs parameterised, read-only SQLite queries. The production staged assistant refuses to fall back to Qwen for retrieval generation.

No ML planner, classifier or additional learned model was introduced in this iteration. Qwen and DeepSeek remain the only model components in the FAA/retrieval loop. The Vision Agent remains an optional, disabled hook; text and structured evidence are authoritative in the current Kaggle runbook.

## Models and runtime

- **FAA Planning / Analysis / RGA / Detective:** `Qwen/Qwen3-14B-AWQ`, vLLM, GPU 0.
- **Information Gathering:** `deepseek-ai/deepseek-coder-6.7b-instruct`, Transformers/bitsandbytes NF4, GPU 1.
- **Runtime:** pinned vLLM 0.34.0 with the matching PyTorch 2.14.0 / CUDA 13.0 stack.
- **Context:** default 8,192 tokens; stage prompts compact adaptively before the context limit, preserving full evidence in the saved investigation.
- **Repairs:** up to two bounded JSON/schema repair attempts for Planning, DeepSeek retrieval and Analysis. Query execution remains Python-owned.

The runbook installs dependencies before importing PyTorch, verifies the stack in a fresh process, requires two visible NVIDIA GPUs and copies the project into `/kaggle/working`. `RELEASE_MANIFEST.sha256` provides per-file SHA-256 checksums for the packaged source and runbook. The operational DB is attached separately and opened read-only. Schema registry and investigation outputs are written to a separate writable runtime-data directory.

## 1. Alert intake and deterministic bootstrap

- Resolve the alert and its linked transaction uniquely.
- Verify that the alert and transaction customer IDs agree.
- Establish the alert timestamp as the evidence cutoff and the transaction timestamp as a separately named anchor.
- For multi-account/device alert families, resolve the alerted transaction's session to a device using trusted, read-only queries and verified source IDs before planning.
- Reject ambiguous relationships, unverified device/session identifiers and placeholders; unresolved attribution stops for human review.

## 2. Canonical Planning action registry

Qwen selects a single registered action, investigative lead, tables/columns, evidence references and expected objective. Python validates the action ID and derives parameters from the alert, transaction and verified relationships. The registry includes transaction history/velocity, authentication, device linkage, session activity, beneficiary relationships, complaint history, identity verification, agent/retailer activity and cross-account device investigation.

The live schema catalog remains authoritative. Planning may not grant itself new table or column permissions. Structural primary-key, timestamp and relationship columns are added deterministically; invalid columns are rejected and may receive a bounded repair.

## 3. DeepSeek Information Gathering and Python execution

DeepSeek receives the canonical action, selected lead, exact live schema, primary keys, relationships, known identifiers and allowed columns. It returns structured JSON only. Python then:

- validates operation, table, column, filter, grouping, metric, row-limit and time-window fields;
- rejects unsupported or unverified identifiers and duplicate semantic requests;
- constructs parameterised read-only SQL;
- verifies returned source IDs against live primary keys;
- records empty results distinctly from failed retrieval;
- retains the raw candidate, normalized request, repair attempts and execution log.

The operational database is never modified. No arbitrary LLM-generated SQL or Python is executed in staged production mode.

## 4. Temporal Validator and transaction attribution

The executor applies the alert timestamp as a mandatory upper cutoff. The independent Temporal Validator checks the declared and executed windows, anchors, offsets, visible event timestamps, customer attribution and baseline comparability. Time-window lower bounds are inclusive. The current alert-anchored window includes its upper cutoff (`<=`); shifted historical baseline windows are upper-exclusive (`<`) so adjacent windows cannot count a boundary transaction twice. SQL compares ISO timestamps with SQLite `julianday()` so second-only and fractional-second text formats do not silently drop an exact lower-bound record.

A `time_window` may use `alert_timestamp` or `transaction_timestamp`, a positive `hours_before` duration and an optional non-negative `offset_hours`. A baseline comparison must use the same anchor, identical window durations and non-overlapping windows. The executor derives the bounds; the model does not calculate timestamps itself.

For transaction velocity, the system counts unique `Transaction_ID` values in each exact window and reports transactions per hour. `Amount` totals are kept as a separate metric and are never treated as transaction frequency. A velocity request without primary-key-bearing transaction rows and an explicit time window is rejected for review.

Non-cross-account investigations reject transaction rows attributed to a different customer. Cross-account device investigations may inspect other customers only through the dedicated, verified device/session workflow. An alerted transaction ID attributed to a different customer is always rejected.

## 5. Evidence Ledger and audit trace

Every accepted raw source record is registered with its source table, primary-key field/value, record hash, event timestamp, alert cutoff, step, query name, query-spec hash and execution status. Python-derived facts record their method and contributing raw source IDs.

`evidence_ledger.jsonl` and `investigation_trace.jsonl` are append-only, hash-chained JSONL files. Each entry commits to the previous entry, making edits, truncation and reordering detectable. The ledger stores hashes and source references rather than duplicating full database rows. The trace records Planning, Information Gathering, Execution, temporal validation, Analysis, RGA, Detective and closure events. Pre-retrieval Planning validation failures, retrieval/temporal failures and Analysis-stage failures are reported separately in each step and in the performance counters.

## 6. Analysis, RGA and Detective

Analysis weighs fraud-supporting, legitimacy-supporting, contradictory and unresolved evidence. A `continue` decision may have an empty `decision_evidence_refs` list; the Planning request still cites valid source evidence, every finding cites its source records, and a `stop` decision requires citations. Missing evidence is never treated as evidence of legitimacy.

RGA preserves the two-stage flow: an unfiltered report is generated, evidence is selected, and a concise final report is verified against the evidence manifest and deterministic Python facts. Unsupported numeric, timestamp or source-ID claims are withheld or downgraded.

Detective abstains when support is missing, contradictory or unverifiable. The final `case_disposition` distinguishes `fraud`, `legitimate`, `inconclusive` and `human_review`. `needs_human_review` remains explicit even when a tentative Detective label is present.

## Stop reasons and safety behaviour

The workflow records explicit stop codes:

- `STOP_SUFFICIENT_EVIDENCE`
- `STOP_NO_FURTHER_LEADS`
- `STOP_MAX_STEPS`
- `STOP_CONTEXT_LIMIT`
- `STOP_TECHNICAL_FAILURE`
- `HUMAN_REVIEW`

A max-step pause does not trigger RGA or Detective. A planning, retrieval, temporal-validation, ledger or analysis failure is not converted into an empty result or a legitimacy conclusion. Repeated equivalent retrievals that add no new records/observations stop for human review.

## Reports, facts and audit outputs

Each run returns the investigation JSON, performance metrics, per-step retrieval logs, deterministic facts, evidence-ledger path, trace path and (when the workflow reaches RGA) the unfiltered and final reports. The Kaggle output bundle copies these files and excludes the operational database, Hugging Face cache, model weights and credentials.

## Validation

The packaged local suite contains **343 passing tests** (279 inherited + 47 v3.3.1 retrieval-contract regressions + 17 v3.3.2 ALT0000003 regressions) covering the inherited schema/retrieval safeguards and the v3.3.0 staged pipeline, temporal windows, transaction attribution, velocity counting, evidence-ledger integrity and audit trace. These local tests do not constitute a live Kaggle T4 inference run or a validation against the user's operational database. Run the v3.3.2 notebook against the intended DB and review the saved trace before relying on case outcomes.
