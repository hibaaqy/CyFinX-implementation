"""EXPERIMENTAL - NOT wired into the runtime planner.

Result (scripts/novelty_experiment.py, reports/outcome/novelty_experiment.json):
distance-based novelty did NOT detect unseen scenario families, because in
CyFinX V3 benign families are deliberately near-identical to their fraud
look-alikes in evidence space.  Kept for reproducibility and for re-testing on
richer data; the effective mitigation is a decision stage whose memory
(PFIM/RAG concluded cases) contains examples of each pattern.

Novelty guard: is this evidence pattern like any RESOLVED case we know?

A planner (or the FAA decision stage) should not wrap up an investigation
with a report when the evidence pattern is unlike every resolved case in its
training memory - that is exactly when automated conclusions are least
reliable (see the leave-one-scenario-family-out results).  The guard:

* Reference memory: full-evidence rows of resolved training cases (the same
  role PFIM/RAG concluded cases will play next iteration).
* For a runtime state, compare ONLY the features of evidence actions that
  have actually been executed, in a standardised space, against every
  reference case; the score is the distance to the nearest one (RMS over
  the compared columns).
* Threshold: calibrated on training cases only (leave-one-related-group-out
  scores of random evidence subsets), at a high quantile times a margin.

No outcome label is used anywhere in this module: novelty is purely about
whether similar evidence has been seen, not about fraud.
"""
from __future__ import annotations

import numpy as np

from .actions import EVIDENCE_ACTIONS
from .feature_extractor import EXTENDED_EVIDENCE_FEATURES
from .outcome_oracle import (FOLLOWUP_ACTIONS, JUDGE_FEATURES, case_blocks, judge_row_from_state,
                             random_feasible_subset, subset_row)
from .preprocessing import build_preprocessor

LEGACY_FEATURE_ACTION = {
    "transaction_amount": "GET_TRANSACTION_DETAILS", "transaction_type": "GET_TRANSACTION_DETAILS",
    "transaction_channel": "GET_TRANSACTION_DETAILS", "transaction_status": "GET_TRANSACTION_DETAILS",
    "transaction_has_agent": "GET_TRANSACTION_DETAILS",
    "velocity_transaction_count": "CHECK_TRANSACTION_VELOCITY", "velocity_total_amount": "CHECK_TRANSACTION_VELOCITY",
    "device_count": "CHECK_DEVICE_HISTORY", "inactive_device_count": "CHECK_DEVICE_HISTORY",
    "new_device_detected": "CHECK_DEVICE_HISTORY",
    "failed_authentication_events": "CHECK_AUTHENTICATION_LOGS",
    "authentication_attempt_count": "CHECK_AUTHENTICATION_LOGS",
    "beneficiary_count": "CHECK_BENEFICIARY_HISTORY", "new_beneficiary_detected": "CHECK_BENEFICIARY_HISTORY",
    "kyc_status": "CHECK_KYC_RECORDS",
    "biometric_failed_attempts": "CHECK_BIOMETRIC_LOGS", "biometric_event_count": "CHECK_BIOMETRIC_LOGS",
    "network_session_count": "CHECK_NETWORK_SESSIONS", "distinct_ip_count": "CHECK_NETWORK_SESSIONS",
    "customer_complaint_count": "CHECK_CUSTOMER_COMPLAINTS",
    "fraud_alert_count": "CHECK_FRAUD_ALERTS", "maximum_alert_criticality": "CHECK_FRAUD_ALERTS",
    "retailer_status": "CHECK_RETAILER_ACTIVITY", "retailer_type": "CHECK_RETAILER_ACTIVITY",
    "customer_account_status": "CHECK_CUSTOMER_PROFILE", "customer_segment": "CHECK_CUSTOMER_PROFILE",
}
FEATURE_ACTION = dict(LEGACY_FEATURE_ACTION)
for _a, _m in EXTENDED_EVIDENCE_FEATURES.items():
    for _f in _m:
        FEATURE_ACTION[_f] = _a


class NoveltyDetector:
    def __init__(self, quantile: float = 0.99, margin: float = 1.5, seed: int = 42):
        self.quantile, self.margin, self.seed = quantile, margin, seed

    # ------------------------------------------------------------ fitting
    def fit(self, cache, case_ids, groups=None, n_calibration_subsets=20):
        rng = np.random.default_rng(self.seed)
        rows, owners = [], []
        sample_rows = []
        for cid in case_ids:
            base, blocks = case_blocks(cache[cid])
            full_default = [a for a in blocks if not a.endswith("+followup")]
            rows.append(subset_row(base, blocks, full_default))
            owners.append(cid)
            fus = [a + "+followup" for a in FOLLOWUP_ACTIONS if a + "+followup" in blocks]
            if fus:
                rows.append(subset_row(base, blocks, list(blocks)))
                owners.append(cid)
            for _ in range(3):
                sample_rows.append(subset_row(base, blocks, random_feasible_subset(rng, list(blocks))))
        self.pre, _ = build_preprocessor(rows + sample_rows)
        from .fast_inference import FastEncoder
        self.fast = FastEncoder(self.pre)
        self._column_actions()
        self.ref = self._encode(rows)
        self.ref_owner = np.array(owners)
        self.ref_group = np.array([(groups or {}).get(c, c) for c in owners])

        # calibration: leave-own-group-out nearest distance of training subsets
        scores = []
        for cid in case_ids:
            base, blocks = case_blocks(cache[cid])
            g = (groups or {}).get(cid, cid)
            for _ in range(n_calibration_subsets):
                s = random_feasible_subset(rng, list(blocks))
                acts = {a.replace("+followup", "") for a in s}
                if not acts:
                    continue
                sc = self._score_row(subset_row(base, blocks, s), acts, exclude_group=g)
                scores.append(sc)
        self.calibration_scores = np.array(scores)
        self.threshold = float(np.quantile(self.calibration_scores, self.quantile) * self.margin)
        return self

    def _column_actions(self):
        ct = self.pre
        (_, n_pipe, n_cols), (_, c_pipe, c_cols) = ct.transformers_[:2]
        imp = n_pipe.named_steps["imputer"]
        ind = list(imp.indicator_.features_) if imp.indicator_ is not None else []
        acts = [FEATURE_ACTION.get(c) for c in n_cols] + [FEATURE_ACTION.get(n_cols[i]) for i in ind]
        enc = c_pipe.named_steps["encoder"]
        for col, cats in zip(c_cols, enc.categories_):
            acts += [FEATURE_ACTION.get(col)] * len(cats)
        self.col_action = np.array([a or "" for a in acts])

    def _encode(self, rows):
        return self.fast.transform(rows)

    def _score_row(self, row, actions, exclude_group=None):
        cols = np.isin(self.col_action, list(actions))
        if not cols.any():
            return 0.0
        q = self._encode([row])[0][cols]
        ref = self.ref[:, cols]
        if exclude_group is not None:
            ref = ref[self.ref_group != exclude_group]
        d = np.sqrt(((ref - q) ** 2).mean(axis=1))
        return float(d.min())

    # ------------------------------------------------------------ runtime
    def score_state(self, state) -> float:
        acts = set(state.completed_actions) & set(EVIDENCE_ACTIONS)
        if not acts:
            return 0.0
        row = judge_row_from_state(state)
        row = {k: row.get(k) for k in JUDGE_FEATURES}
        return self._score_row(row, acts)

    def is_novel(self, state) -> tuple[bool, float]:
        s = self.score_state(state)
        return s > self.threshold, s
