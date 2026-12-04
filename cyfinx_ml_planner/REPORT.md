# CyFinX ML Investigation Planner: Technical Report (FYP 1)

## Summary

The planner recommends the **next evidence action** for a flagged case. It never issues a fraud
verdict. Two versions were built:

| | v1 rule imitation (baseline) | **v2 outcome-driven hybrid (final)** |
|---|---|---|
| Trained to | copy a hand-written rule policy | reach a **correct conclusion in the fewest evidence queries** |
| Compliance floor | none | mandatory evidence and escalation rules (`config/compliance.json`) |
| Held-out test: correct resolution | 81–83% | **96.7%** |
| Held-out test: wrong conclusions | 5.6–6.7% | 3.3% (one case; see §6.3) |
| Evidence queries per case | 6.7–6.9 | **4.2**, a 39% reduction |
| Recommendation latency | ~24–35 ms | **2.0 ms** (XGBoost), 0.27 ms (LR) |
| Compliance violations | n/a | **0** |

> **Honesty notes.**
> - Training labels for v2 are generated offline from resolved case outcomes (`Ground_Truth.csv`, standing
>   in for a bank's resolved-case history). They are **provisional and not analyst-approved**.
> - "Correct conclusion" is measured with an offline, evidence-only judge that stands in for the FAA
>   decision stage, cross-checked with an independent model of a different family.
> - The dataset is synthetic, with 15 near-identical cases per scenario family. §7 shows what happens
>   on genuinely unseen patterns.

## 1. Scope and integration contract

At each decision point the planner receives the pre-action case state. It returns a ranked list of
**permitted** action IDs from the fixed 14-action catalogue (`planner/actions.py`), each with a score,
plus whether the recommendation came from the trained model or a safety fallback. It produces no SQL,
no fraud probability and no verdict.

The FAA uses the recommendation to formulate the concrete retrieval and writes the report. The planner
is a plain Python library (`MLPlanner.recommend(state)`). A web API is optional and not required.

## 2. Data and evidence retrieval

CyFinX V3 is the FAA's operational data source: 13 runtime CSV tables, 2,500 customers, 114,283
transactions, and 210 cases (135 fraud, 75 legitimate) across 14 scenario families of 15 cases each.

`planner/evidence_store.py` executes every evidence action against these records:

- **Capped at case creation time.** No record created after the case is ever returned; a test checks this.
- **Ground truth isolated.** `Ground_Truth.csv` lives in `data/evaluation_only/`. The store refuses to
  start if it appears among the runtime tables.
- **Scope recorded.** Requested and applied scope are stored separately. An empty bounded result is
  recorded as "no records in this window", never as proof that no history exists (lesson from FAA runs
  ALT0000002 and ALT0000003).
- **Repeats versus follow-ups.** An identical repeated query is refused. A wider-scope follow-up is
  allowed once, when an empty or unusual window justifies it.
- **Tool failures.** A failure is never treated as an empty result. A failed query gets **one retry**
  (re-validated request, following the handoff guidance on ALT0000007). After that it is unavailable.

The split is 150 train / 30 validation / 30 test cases, grouped by case and by shared customer or device,
and stratified so every scenario family appears in every partition (`data/splits/`).

## 3. Compliance floor (not learned; wraps every planner)

`planner/compliance.py`, configured in `config/compliance.json`:

1. **Mandatory evidence.** Report generation is blocked until the mandatory evidence groups for the
   case are complete. The groups depend on the intake type: for example, an access alert requires
   device and authentication history. They also depend on what the transaction reveals: a transfer to a
   beneficiary requires beneficiary history, and an agent cash-out requires biometric or retailer
   evidence.
2. **Mandatory escalation.** Report generation is blocked, and human review required, when any of the
   following is found:
   - contradictory biometric records;
   - a KYC identity mismatch;
   - multiple customer allegations against an agent;
   - a customer-reported cash discrepancy that the tables cannot verify;
   - mandatory evidence that stays unavailable after the retry.
3. **Complete escalation packets.** Discretionary human review also waits for the mandatory evidence,
   so analysts receive a complete case. Mandatory escalations and the 10-query budget allow immediate
   escalation.

## 4. How v2 learns correct, efficient investigations (offline only)

1. **Evidence-only judge** (`EvidenceJudge`). A logistic model that sees only retrieved evidence
   features: no alert type, no progress features, no outcome. It outputs P(fraud). It stands in for the
   FAA decision stage and is trained on training cases only.
2. **Exact outcome oracle** (`CaseOracle`). Evidence results are fixed per case and action, so all
   2^14 evidence subsets can be scored. A subset is a valid end point only if the compliance floor is met
   and one of these holds:
   - a mandatory escalation applies, so the case goes to human review (cost 0);
   - the judge is confident (≥ 0.9) **and correct**, so the case can go to report (cost 0);
   - otherwise, discretionary human review (cost 3, representing analyst time).

   A confident but wrong conclusion is never a valid end point. A superset-minimum dynamic programme
   gives the exact cost-to-go from any state. The label is the next step on a minimum-cost path, and all
   equally optimal steps are recorded as acceptable alternatives. Costs and the confidence threshold are
   configurable in `config/planner_objective.json`.
3. **Cross-fitting.** Labels for each training case come from a judge that never saw that case
   (5 folds).
4. **State coverage.** The 4,362 training states come from three sources:
   - oracle investigations with no failure, a transient failure and a persistent failure (1,883);
   - relabelled rule-policy states (1,909);
   - **DAgger**: the learned planners' own investigations, relabelled by the oracle (+464, then +106
     states, converging) (570).
5. **Outcomes are never planner inputs.** The runtime planner sees the same features as v1: intake,
   evidence and progress, with the decision index excluded. `planner/outcomes.py` makes the outcome
   source pluggable. Next iteration, analyst-verified concluded cases from PFIM/RAG can replace ground
   truth (`--outcome-source concluded_cases`). Unverified or held-out cases are ignored.

## 5. Models and selection

The four models (Logistic Regression, Random Forest, XGBoost, LightGBM) were trained on the same states
and tuned on validation oracle agreement.

**Selection** used *closed-loop validation investigations*: the lowest wrong-conclusion rate, then the
highest correct-resolution rate, then the fewest queries, then simplicity. **XGBoost** was selected
(300 trees, depth 4, learning rate 0.1). The test set was evaluated once, after models were refit on
train + validation.

## 6. Results on held-out test cases

Each of the 30 test cases was investigated end to end under three conditions: no failure, a transient
tool failure and a persistent tool failure. That gives 90 investigations per planner.

### 6.1 Closed-loop outcomes

| Planner | Correct resolution | Wrong conclusion | Discretionary escalation | Evidence queries | Compliance violations |
|---|---|---|---|---|---|
| **XGBoost (v2 final)** | **0.967** | 0.033 | 0.000 | **4.24** | 0 |
| Random Forest (v2) | 0.944 | 0.033 | 0.022 | 4.23 | 0 |
| Logistic Regression (v2) | 0.922 | 0.033 | 0.044 | 4.26 | 0 |
| LightGBM (v2) | 0.911 | 0.022 | 0.067 | 4.19 | 0 |
| Rule policy v1 | 0.811 | 0.056 | 0.133 | 6.92 | 0 |
| Imitation v1 (LR trained on rule labels) | 0.833 | 0.067 | 0.100 | 6.69 | 0 |
| Investigate everything | 0.956 | 0.011 | 0.033 | 9.03 | 0 |
| Privileged oracle (upper bound, not deployable) | 0.967 | 0.000 | 0.033 | 4.22 | 0 |

"Correct resolution" counts a correct report or a mandatory escalation. "Discretionary escalation" is
safe, but it costs analyst time.

**Reading the table:**
- v2 matches the privileged upper bound on correctness.
- It reaches investigate-everything accuracy with **53% fewer queries** (4.24 vs 9.03).
- It beats the rule policy by **15.6 points** with **39% fewer queries**.
- Its discretionary escalation rate is 0, against 13% for the rule policy, which saves analyst time.

| Condition | v2 XGBoost: correct / wrong / queries | Rule policy: correct / wrong / queries |
|---|---|---|
| No failure | 0.967 / 0.033 / 3.57 | 0.800 / 0.067 / 6.53 |
| Transient tool failure (retry succeeds) | 0.967 / 0.033 / 4.53 | 0.767 / 0.067 / 7.27 |
| Persistent tool failure | 0.967 / 0.033 / 4.63 | 0.867 / 0.033 / 6.97 |

Tool failures no longer automatically end in human review. A transient failure is retried and the
investigation continues. A persistent failure only forces escalation when the failed evidence was
mandatory.

### 6.2 Independent cross-check

The same investigations were re-scored with a gradient-boosting evaluator of a different model family.
v2 XGBoost scores **1.000 correct / 0.000 wrong**, the rule policy 0.867 / 0.000, and investigate
everything 0.967 / 0.000.

### 6.3 The wrong conclusion, explained

All of v2's wrong conclusions come from **one case**, CASE0000201 (a legitimate large cash-out), repeated
under the three failure conditions. The linear judge reads the amount spike as fraud with 0.98
confidence. The rule policy, after collecting 7 pieces of evidence, gets this case **and** CASE0000204
wrong for the same reason. The independent evaluator concludes correctly from the same evidence.

So this is a **decision-stage error, not a planner error**. On validation, both judges are confidently
wrong on about 0.45% of partial-evidence states. For deployment we recommend that the FAA decision
stage require agreement between two diverse models before concluding.

### 6.4 Latency

These figures are for one recommendation, end to end, measured on a laptop.

| Model | Feature extraction | Encode + model | Total (mean / p95) |
|---|---|---|---|
| Logistic Regression | 0.08 ms | 0.15 ms | 0.27 / 0.33 ms |
| **XGBoost (final)** | 0.14 ms | 1.78 ms | **2.0 / 2.8 ms** |
| LightGBM | 0.11 ms | 0.83 ms | 1.0 / 1.3 ms |
| Random Forest | 0.11 ms | 16.2 ms | 16.6 / 18.1 ms |

Almost all of v1's ~24–35 ms was pandas overhead in preprocessing. `planner/fast_inference.py`
reproduces the fitted sklearn preprocessing in numpy, and a test confirms the output is exactly equal on
all 3,004 states. The bigger time saving is **2.7 fewer FAA steps per case** compared with the rule
policy, since each FAA step involves LLM calls lasting seconds. Set `faa_seconds_per_step` in
`config/planner_objective.json` from FAA logs to convert this into time.

### 6.5 Secondary metric: agreement with oracle labels on test states

XGBoost: top-1 0.897, acceptable-action 0.972, top-3 0.972. Agreement is no longer the headline,
because the outcome metrics above are what matter.

## 7. Generalisation to unseen scenario families (leave-one-family-out)

For each family, the planner, its training labels and the evaluator were rebuilt **without any case of
that family**. Its 15 cases were then investigated end to end. Two views are reported:

- **Planner isolated:** the decision stage knows the family, but the planner has never seen it. This
  asks whether the planner still gathers the right evidence.
- **Full system:** the decision stage has never seen the family either. This is the realistic
  novel-pattern risk.

### Leave-one-scenario-family-out (xgboost) - decision stage knows the family, planner never saw it

| Held-out family | Model correct | Model wrong | Model queries | Rule correct | Rule wrong | Rule queries |
|---|---|---|---|---|---|---|
| ATO_NEW_DEVICE | 1.00 | 0.00 | 4.0 | 1.00 | 0.00 | 6.9 |
| BENIGN_BIOMETRIC_RETRY | 1.00 | 0.00 | 5.5 | 1.00 | 0.00 | 6.1 |
| BENIGN_LARGE_CASHOUT | 0.80 | 0.20 | 6.1 | 0.87 | 0.13 | 6.7 |
| BENIGN_MPIN_RETRIES | 1.00 | 0.00 | 4.0 | 1.00 | 0.00 | 5.1 |
| BENIGN_NEW_BENEFICIARY | 0.93 | 0.07 | 4.0 | 0.00 | 0.00 | 6.0 |
| BENIGN_NEW_DEVICE | 1.00 | 0.00 | 3.9 | 1.00 | 0.00 | 5.2 |
| BIO_CROSS_AGENT_VERIFICATION_MISMATCH | 1.00 | 0.00 | 1.0 | 1.00 | 0.00 | 4.0 |
| CC_STOLEN_CREDENTIAL_NEW_CONTEXT | 1.00 | 0.00 | 4.0 | 1.00 | 0.00 | 7.9 |
| DC_MULTI_ACCOUNT_SHARED_DEVICE | 1.00 | 0.00 | 6.7 | 1.00 | 0.00 | 7.0 |
| KYC_REACTIVATION_IDENTITY_MISMATCH | 1.00 | 0.00 | 5.0 | 1.00 | 0.00 | 6.0 |
| RF_MULTI_CUSTOMER_CASH_SHORTFALL | 1.00 | 0.00 | 2.0 | 1.00 | 0.00 | 5.9 |
| SCO_LARGE | 1.00 | 0.00 | 3.9 | 1.00 | 0.00 | 7.1 |
| SE_NEW_BENEFICIARY | 1.00 | 0.00 | 4.0 | 0.07 | 0.00 | 6.0 |
| UT_NEW_BENEFICIARY | 1.00 | 0.00 | 4.0 | 1.00 | 0.00 | 6.9 |
| **mean** | **0.98** | **0.02** | **4.2** | **0.85** | **0.01** | **6.2** |

### Leave-one-scenario-family-out (xgboost) - decision stage ALSO never saw the family (novel-pattern risk)

| Held-out family | Model correct | Model wrong | Model queries | Rule correct | Rule wrong | Rule queries |
|---|---|---|---|---|---|---|
| ATO_NEW_DEVICE | 1.00 | 0.00 | 4.0 | 0.53 | 0.47 | 6.9 |
| BENIGN_BIOMETRIC_RETRY | 0.13 | 0.87 | 5.5 | 0.07 | 0.93 | 6.1 |
| BENIGN_LARGE_CASHOUT | 0.00 | 1.00 | 6.1 | 0.00 | 1.00 | 6.7 |
| BENIGN_MPIN_RETRIES | 0.00 | 1.00 | 4.0 | 0.00 | 1.00 | 5.1 |
| BENIGN_NEW_BENEFICIARY | 0.00 | 1.00 | 4.0 | 0.00 | 0.00 | 6.0 |
| BENIGN_NEW_DEVICE | 0.00 | 1.00 | 3.9 | 0.00 | 1.00 | 5.2 |
| BIO_CROSS_AGENT_VERIFICATION_MISMATCH | 1.00 | 0.00 | 1.0 | 1.00 | 0.00 | 4.0 |
| CC_STOLEN_CREDENTIAL_NEW_CONTEXT | 0.27 | 0.73 | 4.0 | 0.27 | 0.73 | 7.9 |
| DC_MULTI_ACCOUNT_SHARED_DEVICE | 1.00 | 0.00 | 6.7 | 1.00 | 0.00 | 7.0 |
| KYC_REACTIVATION_IDENTITY_MISMATCH | 1.00 | 0.00 | 5.0 | 1.00 | 0.00 | 6.0 |
| RF_MULTI_CUSTOMER_CASH_SHORTFALL | 1.00 | 0.00 | 2.0 | 1.00 | 0.00 | 5.9 |
| SCO_LARGE | 0.00 | 1.00 | 3.9 | 0.00 | 1.00 | 7.1 |
| SE_NEW_BENEFICIARY | 1.00 | 0.00 | 4.0 | 0.07 | 0.00 | 6.0 |
| UT_NEW_BENEFICIARY | 1.00 | 0.00 | 4.0 | 1.00 | 0.00 | 6.9 |
| **mean** | **0.53** | **0.47** | **4.2** | **0.42** | **0.44** | **6.2** |

**What this shows:**

- **Planner isolated: 98% correct, 2% wrong, 4.2 queries, against 85% / 1% / 6.2 for the rule policy.** On
  families it has never seen, the planner still collects the evidence a knowledgeable decision stage
  needs, with 32% fewer queries. The planner's evidence-gathering skill generalises.
- **Full system: 53% correct, 47% wrong, against 42% / 44% for the rule policy.** When the decision stage
  has also never seen a pattern, benign look-alikes (retries, large cash-outs, new devices) are
  concluded as fraud, and one fraud family is concluded as legitimate. Every planner does this,
  including the rule policy, because the failure sits in the conclusion stage, not in evidence
  gathering.
- **Mandatory rules generalise perfectly.** Families with mandatory escalation signals (biometric
  contradiction, identity mismatch, cash discrepancy) are handled correctly even when unseen. The
  escalation-packet rule (§3) is what made the held-out KYC family go from 0% to 100%.
- **Deployment implication.** New fraud or benign patterns must reach the decision stage's memory
  through analyst-verified concluded cases (PFIM/RAG) before automated conclusions can be trusted on
  them. Until then they need human review.


**Novelty-detection experiment (negative result).** `scripts/novelty_experiment.py` tested whether a
distance-based "is this evidence unlike any resolved case?" guard could catch unseen families. It
flagged 0% of seen-family test cases (good), but on average only **7.6%** of unseen-family cases; only the
KYC family was caught. Benign families in CyFinX V3 are deliberately near-identical to their fraud
look-alikes in evidence space, so unusualness is not detectable. The guard was therefore **not**
deployed. The effective mitigation is a decision stage whose memory contains examples of each pattern,
which is exactly the role of the PFIM/RAG concluded-case memory, plus analyst review of new patterns.

## 8. v1 rule-imitation baseline (kept for comparison)

v1 learns `rule_policy_v1`, a documented, evidence-dependent question-driven policy
(`planner/reference_policy.py`). It reaches 95–97% agreement with those labels on test
(`reports/model_comparison.md`), but that only shows it can copy the rules. Measured on outcomes in §6,
the rules themselves resolve 81% of cases in 6.9 queries.

The v1 pipeline also produced the trajectory dataset (3,004 decisions with full label provenance), the
review sheet (`data/generated/label_provenance_review_sheet.csv`), the leakage checks and the replay of
FAA run ALT0000003. In that replay, steps 3–5 were refused as redundant identical queries.

## 9. Should a bank use this approach?

The approach is a hybrid of three parts:
1. outcome-based labels from resolved cases;
2. a compliance floor that cannot be bypassed;
3. analyst review of a sample of labels.

That is the structure a model-risk team would expect. The ingredients for it are in place:
- per-recommendation provenance (model version, feature schema, compliance version);
- an audit trail in each case's query log;
- safety fallbacks;
- a configurable compliance floor;
- a pluggable outcome source for analyst-verified concluded cases.

## 10. Limitations

- Labels are provisional, generated offline, and **not analyst-approved**.
- The data is synthetic with uniform scenario templates, so test accuracy on seen families is optimistic.
  §7 is the honest generalisation estimate.
- "Correct conclusion" depends on a stand-in judge, not the real FAA Detective. FYP 2 should
  re-evaluate with FAA end-to-end runs.
- Unseen look-alike patterns are concluded wrongly by any decision stage that has no examples of them
  (§7). Human review and the RAG memory are the mitigation.
- The action costs are uniform until FAA step timings are measured.
