# Outcome-driven (hybrid) ML Planner - results

Training-label outcome source: **ground_truth_csv** (offline only). Labels are provisional.

## Held-out TEST investigations (30 cases x {no failure, transient failure, persistent failure})

| Planner | Correct resolution | Wrong conclusion | Correct report | Mandatory escalation | Discretionary escalation | Mean evidence queries | Compliance violations |
|---|---|---|---|---|---|---|---|
| logistic_regression | 0.922 | 0.033 | 0.478 | 0.444 | 0.044 | 4.26 | 0 |
| random_forest | 0.944 | 0.033 | 0.500 | 0.444 | 0.022 | 4.23 | 0 |
| xgboost | 0.967 | 0.033 | 0.522 | 0.444 | 0.000 | 4.24 | 0 |
| lightgbm | 0.911 | 0.022 | 0.467 | 0.444 | 0.067 | 4.19 | 0 |
| baseline: rule_policy_v1 | 0.811 | 0.056 | 0.367 | 0.444 | 0.133 | 6.92 | 0 |
| baseline: imitation_v1 (LR on rule labels) | 0.833 | 0.067 | 0.389 | 0.444 | 0.100 | 6.69 | 0 |
| baseline: investigate_everything | 0.956 | 0.011 | 0.478 | 0.478 | 0.033 | 9.03 | 0 |
| upper bound: privileged oracle (not deployable) | 0.967 | 0.000 | 0.467 | 0.500 | 0.033 | 4.22 | 0 |

### No-failure investigations only

| Planner | Correct resolution | Wrong conclusion | Correct report | Mandatory escalation | Discretionary escalation | Mean evidence queries | Compliance violations |
|---|---|---|---|---|---|---|---|
| logistic_regression | 0.900 | 0.033 | 0.667 | 0.233 | 0.067 | 3.60 | 0 |
| random_forest | 0.933 | 0.033 | 0.700 | 0.233 | 0.033 | 3.53 | 0 |
| xgboost | 0.967 | 0.033 | 0.733 | 0.233 | 0.000 | 3.57 | 0 |
| lightgbm | 0.900 | 0.000 | 0.667 | 0.233 | 0.100 | 3.50 | 0 |
| baseline: rule_policy_v1 | 0.800 | 0.067 | 0.567 | 0.233 | 0.133 | 6.53 | 0 |
| baseline: imitation_v1 (LR on rule labels) | 0.800 | 0.067 | 0.567 | 0.233 | 0.133 | 6.40 | 0 |
| baseline: investigate_everything | 1.000 | 0.000 | 0.667 | 0.333 | 0.000 | 9.00 | 0 |
| upper bound: privileged oracle (not deployable) | 0.967 | 0.000 | 0.667 | 0.300 | 0.033 | 3.50 | 0 |

### Cross-check with independent evaluator (gradient boosting)

| Planner | Correct resolution | Wrong conclusion | Mean evidence queries |
|---|---|---|---|
| logistic_regression | 0.956 | 0.000 | 4.26 |
| random_forest | 0.978 | 0.000 | 4.23 |
| xgboost | 1.000 | 0.000 | 4.24 |
| lightgbm | 0.933 | 0.000 | 4.19 |
| baseline: rule_policy_v1 | 0.867 | 0.000 | 6.92 |
| baseline: imitation_v1 (LR on rule labels) | 0.900 | 0.000 | 6.69 |
| baseline: investigate_everything | 0.967 | 0.000 | 9.03 |
| upper bound: privileged oracle (not deployable) | 0.967 | 0.000 | 4.22 |

## Validation (model selection)

| Planner | Correct resolution | Wrong conclusion | Correct report | Mandatory escalation | Discretionary escalation | Mean evidence queries | Compliance violations |
|---|---|---|---|---|---|---|---|
| logistic_regression | 0.922 | 0.022 | 0.478 | 0.444 | 0.056 | 4.28 | 0 |
| random_forest | 0.911 | 0.022 | 0.467 | 0.444 | 0.067 | 4.16 | 0 |
| xgboost | 0.933 | 0.022 | 0.489 | 0.444 | 0.044 | 4.08 | 0 |
| lightgbm | 0.911 | 0.022 | 0.467 | 0.444 | 0.067 | 4.06 | 0 |
| rule_policy_v1 | 0.833 | 0.022 | 0.389 | 0.444 | 0.144 | 6.64 | 0 |

**Selected:** `xgboost`

## Latency (single recommendation, fast encoder)

| Model | Feature extraction ms | Encode+model ms | Full recommend ms (mean / p95) |
|---|---|---|---|
| logistic_regression | 0.084 | 0.146 | 0.272 / 0.334 |
| random_forest | 0.105 | 16.222 | 16.564 / 18.135 |
| xgboost | 0.14 | 1.779 | 2.024 / 2.791 |
| lightgbm | 0.108 | 0.829 | 1.007 / 1.25 |

## Agreement with oracle labels on test states (secondary metric)

| Model | Top-1 | Acceptable | Top-3 | Macro-F1 |
|---|---|---|---|---|
| logistic_regression | 0.803 | 0.900 | 0.959 | 0.703 |
| random_forest | 0.887 | 0.938 | 0.966 | 0.775 |
| xgboost | 0.897 | 0.972 | 0.972 | 0.802 |
| lightgbm | 0.869 | 0.947 | 0.972 | 0.766 |