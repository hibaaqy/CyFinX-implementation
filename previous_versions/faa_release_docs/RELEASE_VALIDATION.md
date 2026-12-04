# v3.3.3 validation addendum

| Check | Result |
|---|---|
| Full pytest suite (Python 3.14, Windows, synthetic fixtures only) | **358 passed, 0 failed** |
| v3.3.2 tests | 343 passed (unchanged) |
| New `tests/test_v333_alt0000002_device_filter.py` | 15 passed |
| New tests run against unmodified v3.3.2 source | 11 of 15 failed (they reproduce ALT0000002, including the exact `Transactions.Device_ID` error on all three attempts); 4 guard unchanged behaviour |
| Live Kaggle T4 run on the operational DB | **NOT performed** in the build environment; rerun ALT0000002 with the v3.3.3 notebook |

---

# v3.3.2 validation addendum

| Check | Result |
|---|---|
| Full pytest suite (Python 3.14, Windows, synthetic fixtures only) | **343 passed, 0 failed** |
| Inherited v3.3.0 tests + v3.3.1 tests | 326 passed (unchanged) |
| New `tests/test_v332_alt0000003_regressions.py` | 17 passed |
| New tests run against unmodified v3.3.1 source | 9 of 17 failed (they reproduce ALT0000003, including the exact `'queries' key is missing` error); 8 guard unchanged safety rules and pass on both |
| Live Kaggle T4 run on the operational DB | **NOT performed** in the build environment; rerun ALT0000003 with the v3.3.2 notebook |

Validation levels: (1) unit tests of the parser and temporal validator; (2) synthetic SQLite integration test of the Beneficiary_ID lookup through the real read-only executor; (3) live Kaggle end-to-end execution, which must still be done.

---

# v3.3.1 validation addendum

| Check | Result |
|---|---|
| Full pytest suite (Python 3.14, Windows, synthetic fixtures only) | **326 passed, 0 failed** |
| Inherited v3.3.0 tests | 279 passed (unchanged) |
| New `tests/test_v331_retrieval_contract.py` | 47 passed |
| New tests run against unmodified v3.3.0 source | 10 of the original 42 failed (they reproduce the defect); the rest guard existing invariants |
| Re-extracted release ZIP test suite | see the release summary that accompanies this ZIP |
| Live Kaggle T4 run on the operational DB | **NOT performed** (no GPU/operational DB in the build environment) |

Validation levels: (1) unit tests of the validator, parser and repair loop; (2) synthetic SQLite integration tests that drive the real staged FAA, real read-only executor, temporal validator, evidence ledger, RGA and Detective with scripted Qwen/DeepSeek clients; (3) live Kaggle end-to-end execution, which must still be done by running the v3.3.1 notebook.

---

# CyFinX v3.3.0 — Release Validation

## Release contents

- Reconstructed staged FAA application source and tests.
- Kaggle runbook: `notebooks/CyFinX_v3.3.0_Kaggle_Runbook.ipynb`.
- Per-file SHA-256 manifest: `RELEASE_MANIFEST.sha256`.
- Canonical action registry and separate Qwen Planning / Analysis stages.
- DeepSeek JSON-only retrieval, Python read-only execution and two bounded production repair attempts.
- Temporal Validator, offset-aware comparable windows and customer/transaction attribution checks.
- Transaction velocity based on unique transaction counts and exact window duration; Amount totals are separate.
- Append-only, hash-chained evidence ledger and investigation trace.
- RGA report verification, Detective abstention and explicit case dispositions/stop codes.

## Build provenance limitation

The v3.2.7 source ZIP was listed in project storage, but its raw bytes could not be materialized. The package was therefore rebuilt from the available v3.2.6 source archive and updated using the v3.2.7 runbook's documented behaviour and the v3.3.0 agreed design. It is explicitly a reconstructed release, not a byte-for-byte v3.2.7 continuation.

## Automated validation

| Check | Result |
|---|---:|
| Pytest suite | **279 passed** |
| Python source compilation | Passed |
| New staged Qwen / DeepSeek separation test | Passed |
| Temporal baseline duration / anchor checks | Passed |
| Transaction velocity count-vs-Amount regression | Passed |
| Verified empty velocity query handling | Passed |
| Customer / transaction attribution regression | Passed |
| Offset-aware retrieval-window validation | Passed |
| Adjacent non-overlapping SQL baseline execution and boundary de-duplication | Passed |
| Temporal-validation rejection and DeepSeek repair loop | Passed |
| Evidence ledger hash-chain and tamper detection | Passed |
| Notebook JSON parse | Passed |
| Notebook code-cell AST validation | Passed |
| ZIP integrity | Passed |
| Re-extracted ZIP test suite | **279 passed** |

Tests were run locally in the build environment. They do not constitute a live
Kaggle T4 inference run or validation against the user's operational database.

## Not yet verified

- Live Qwen3-14B-AWQ and DeepSeek-Coder inference in Kaggle.
- End-to-end investigation against the operational CyFinX database.
- Outcomes for `ALT0000002`, `ALT0000003` and `ALT0000007` under v3.3.0.
- Ten-alert benchmark and decision accuracy against an authorised evaluation key.

No operational database, customer rows, model weights, API credentials or
external service secrets are included in the source ZIP.
