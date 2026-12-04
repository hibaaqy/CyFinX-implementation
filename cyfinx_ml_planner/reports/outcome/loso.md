
## Leave-one-scenario-family-out (xgboost) - decision stage knows the family, planner never saw it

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

## Leave-one-scenario-family-out (xgboost) - decision stage ALSO never saw the family (novel-pattern risk)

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