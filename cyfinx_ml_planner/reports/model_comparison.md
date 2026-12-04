# CyFinX ML Planner - model comparison

**Label source:** PROVISIONAL rule-generated reference labels (rule_policy_v1) - NOT analyst approved

> Accuracy = agreement with generated reference policy labels, NOT verified investigation correctness.

## Validation (model selection)

| Model | Params | Top-1 | Top-3 | Acceptable | Macro-F1 | Raw invalid | Raw redundant | Train s | Latency ms |
|---|---|---|---|---|---|---|---|---|---|
| logistic_regression | `{"C": 1.0}` | 0.976 | 1.000 | 0.976 | 0.968 | 0.000 | 0.000 | 0.73 | 30.34 |
| random_forest | `{"n_estimators": 300, "max_depth": null, "min_samples_leaf": 1}` | 0.971 | 1.000 | 0.971 | 0.964 | 0.000 | 0.000 | 0.89 | 89.19 |
| xgboost | `{"n_estimators": 200, "max_depth": 3, "learning_rate": 0.1}` | 0.980 | 1.000 | 0.980 | 0.973 | 0.000 | 0.000 | 1.81 | 33.26 |
| lightgbm | `{"n_estimators": 300, "num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 10}` | 0.978 | 1.000 | 0.978 | 0.971 | 0.000 | 0.000 | 2.18 | 35.60 |
| *baseline: majority_class* | - | 0.381 | 0.637 | 0.438 | 0.169 | 0.518 | 0.518 | - | - |
| *baseline: catalogue_order_rule (iteration2 planner)* | - | 0.319 | 0.564 | 0.367 | 0.128 | 0.748 | 0.748 | - | - |
| *baseline: intake_x_step_lookup* | - | 0.785 | 0.978 | 0.836 | 0.760 | 0.026 | 0.026 | - | - |

**Selected model:** `logistic_regression` - highest validation macro-F1; models within 0.01 of the best are tie-broken by lower raw redundant-recommendation rate, then simplicity (LR < RF < LightGBM < XGBoost), then latency

## Test (held-out cases, evaluated once after selection; models refit on train+validation)

| Model | Top-1 | Top-3 | Acceptable | Macro-F1 | Raw invalid | Raw redundant | Train s | Latency ms |
|---|---|---|---|---|---|---|---|---|
| logistic_regression (final) | 0.950 | 0.994 | 0.960 | 0.953 | 0.004 | 0.004 | 0.83 | 30.75 |
| random_forest | 0.954 | 0.996 | 0.954 | 0.956 | 0.000 | 0.000 | 1.01 | 104.67 |
| xgboost | 0.973 | 0.998 | 0.973 | 0.975 | 0.000 | 0.000 | 2.36 | 40.28 |
| lightgbm | 0.968 | 0.998 | 0.971 | 0.965 | 0.004 | 0.004 | 2.48 | 38.19 |
| *baseline: majority_class* | 0.366 | 0.625 | 0.448 | 0.161 | 0.514 | 0.514 | - | - |
| *baseline: catalogue_order_rule (iteration2 planner)* | 0.303 | 0.558 | 0.377 | 0.117 | 0.754 | 0.754 | - | - |
| *baseline: intake_x_step_lookup* | 0.804 | 0.973 | 0.848 | 0.797 | 0.017 | 0.017 | - | - |

## Closed-loop rollouts on test cases

| Planner | Mean evidence steps | Critical omission rate | Terminal agreement | Ref. evidence recall | Exact path match | Fallbacks |
|---|---|---|---|---|---|---|
| reference_policy | 6.53 | 0.0 | 1.0 | 1.0 | 1.0 | 0 |
| logistic_regression | 6.4 | 0.0 | 1.0 | 0.9738 | 0.8 | 0 |
| random_forest | 6.27 | 0.0 | 1.0 | 0.9653 | 0.7667 | 0 |
| xgboost | 6.43 | 0.0 | 1.0 | 0.9917 | 0.8333 | 0 |
| lightgbm | 6.4 | 0.0 | 1.0 | 0.9875 | 0.8333 | 0 |
| intake_x_step_lookup | 6.23 | 0.0 | 0.8667 | 0.9246 | 0.5 | 0 |
| catalogue_order_rule | 11.43 | 0.0 | 0.6333 | 1.0 | 0.0 | 0 |

## Ablations (validation top-1 / macro-F1)

| Feature set | logistic_regression | random_forest | xgboost | lightgbm |
|---|---|---|---|---|
| full (-0) | 0.976 / 0.968 | 0.971 / 0.964 | 0.980 / 0.973 | 0.978 / 0.971 |
| no_intake (-7) | 0.874 / 0.879 | 0.865 / 0.867 | 0.936 / 0.881 | 0.872 / 0.874 |
| no_order (-44) | 0.976 / 0.968 | 0.971 / 0.964 | 0.980 / 0.973 | 0.974 / 0.966 |
| evidence_only (-51) | 0.870 / 0.871 | 0.865 / 0.867 | 0.936 / 0.881 | 0.856 / 0.858 |

## Top-1 by scenario family (test, final model)

- ATO_NEW_DEVICE: 0.941
- BENIGN_BIOMETRIC_RETRY: 0.849
- BENIGN_LARGE_CASHOUT: 1.000
- BENIGN_MPIN_RETRIES: 1.000
- BENIGN_NEW_BENEFICIARY: 1.000
- BENIGN_NEW_DEVICE: 1.000
- BIO_CROSS_AGENT_VERIFICATION_MISMATCH: 1.000
- CC_STOLEN_CREDENTIAL_NEW_CONTEXT: 0.907
- DC_MULTI_ACCOUNT_SHARED_DEVICE: 1.000
- KYC_REACTIVATION_IDENTITY_MISMATCH: 1.000
- RF_MULTI_CUSTOMER_CASH_SHORTFALL: 0.800
- SCO_LARGE: 0.886
- SE_NEW_BENEFICIARY: 1.000
- UT_NEW_BENEFICIARY: 0.971