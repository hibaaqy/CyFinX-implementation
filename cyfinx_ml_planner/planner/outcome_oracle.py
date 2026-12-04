"""Outcome-driven (hybrid) label generation.

OFFLINE ONLY.  Nothing in this module is used by the runtime planner.

Idea
----
The runtime planner should pick the action that leads the FAA to a CORRECT
conclusion with the FEWEST investigation steps, while never violating the
compliance floor (planner/compliance.py).  We cannot observe that directly,
so for TRAINING cases we compute it:

1. ``EvidenceJudge``: a stand-in for the FAA's final decision stage.  It
   sees ONLY retrieved evidence features (no alert type, no progress
   features) and outputs P(fraud).  It is trained on training cases with
   resolved outcomes (ground truth now; analyst-verified concluded cases
   from PFIM/RAG later - see planner/outcomes.py).
2. ``CaseOracle``: evidence results are deterministic per (case, action),
   so every subset of evidence actions can be evaluated.  A subset is a
   valid end point when the compliance floor is met and either
     * a mandatory escalation flag / unavailable mandatory evidence exists
       -> RECOMMEND_HUMAN_REVIEW (cost 0), or
     * the judge is confident AND correct -> RECOMMEND_REPORT_GENERATION
       (cost 0), or
     * otherwise -> RECOMMEND_HUMAN_REVIEW with an escalation cost
       (analyst time; configurable).
   A confident-but-WRONG conclusion is never a valid end point.
   Cost-to-go is computed exactly with a superset-minimum DP over all
   2^14 subsets, and the label at any state is the next step on a
   minimum-cost path.  All equally optimal next steps are recorded as
   acceptable alternatives.

Ground truth therefore shapes training LABELS only; it is never a feature
and never used for validation/test cases' labels or inputs.
"""
from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from .actions import EVIDENCE_ACTIONS
from .compliance import load_config as load_compliance
from .feature_extractor import EVIDENCE_DEFAULTS, EXTENDED_EVIDENCE_FEATURES, extract_features
from .preprocessing import build_preprocessor, transform_features
from .state_schema import CaseState
from . import reference_policy as policy

ROOT = Path(__file__).resolve().parents[1]
OBJECTIVE_PATH = ROOT / "config" / "planner_objective.json"

FOLLOWUP_ACTIONS = ["CHECK_AUTHENTICATION_LOGS", "CHECK_NETWORK_SESSIONS"]
PSEUDO = EVIDENCE_ACTIONS + [a + "+followup" for a in FOLLOWUP_ACTIONS]
N = len(PSEUDO)                      # 14
IDX = {a: i for i, a in enumerate(PSEUDO)}
FU_IDX = {a: IDX[a + "+followup"] for a in FOLLOWUP_ACTIONS}
TXN, RETAILER = IDX["GET_TRANSACTION_DETAILS"], IDX["CHECK_RETAILER_ACTIVITY"]

JUDGE_FEATURES = list(EVIDENCE_DEFAULTS) + [
    f for mapping in EXTENDED_EVIDENCE_FEATURES.values() for f in mapping
]

ALL_MASKS = np.arange(2 ** N, dtype=np.int64)
MEMBERSHIP = ((ALL_MASKS[:, None] >> np.arange(N)) & 1).astype(np.float64)   # (16384, 14)
POPCOUNT = MEMBERSHIP.sum(axis=1)


def load_objective() -> dict:
    return json.loads(OBJECTIVE_PATH.read_text())


# ---------------------------------------------------------------- evidence cache
def _strip(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "records"}


def followup_triggered(action: str, result: dict) -> bool:
    """Same trigger rules the reference/state machine uses (RAISE_RULES)."""
    sig = result.get("signals", {}) or {}
    for signal, q, _ in policy.RAISE_RULES.get(action, []):
        if policy.QUESTIONS[q][2] and sig.get(signal):
            return True
    return False


def build_evidence_cache(store, intake, case_ids) -> dict:
    cache = {}
    for cid in case_ids:
        init = intake.load(cid)
        st = copy.deepcopy(init)
        tx = store.execute(st, "GET_TRANSACTION_DETAILS")
        st.evidence["GET_TRANSACTION_DETAILS"] = tx
        st.completed_actions.append("GET_TRANSACTION_DETAILS")
        results = {"GET_TRANSACTION_DETAILS": _strip(tx)}
        for a in EVIDENCE_ACTIONS[1:]:
            results[a] = _strip(store.execute(st, a))
        followups = {}
        for a in FOLLOWUP_ACTIONS:
            if followup_triggered(a, results[a]):
                followups[a] = _strip(store.execute(st, a, store.followup_scope_for(a)))
        cache[cid] = {"initial_state": init.to_dict(), "results": results, "followups": followups}
    return cache


def save_cache(cache, path):
    with open(path, "wb") as fh:
        pickle.dump(cache, fh)


def load_cache(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


# ---------------------------------------------------------------- judge features
def judge_row_from_state(state) -> dict:
    f = extract_features(state)
    return {k: f.get(k) for k in JUDGE_FEATURES}


def _state_with(entry, actions: list[str], followups: list[str] = ()) -> CaseState:
    st = CaseState(**copy.deepcopy(entry["initial_state"]))
    for a in actions:
        st.evidence[a] = entry["results"][a]
        st.completed_actions.append(a)
    for a in followups:
        st.evidence[a] = entry["followups"][a]
    return st


def case_blocks(entry) -> tuple[dict, dict]:
    """Raw judge feature dict with no evidence, and per pseudo-action dicts."""
    base = judge_row_from_state(_state_with(entry, []))
    blocks = {}
    for a in EVIDENCE_ACTIONS:
        if entry["results"][a].get("execution_status") == "invalid_request":
            continue
        blocks[a] = judge_row_from_state(_state_with(entry, [a]))
    for a in FOLLOWUP_ACTIONS:
        if a in entry["followups"]:
            blocks[a + "+followup"] = judge_row_from_state(_state_with(entry, [a], [a]))
    return base, blocks


def subset_row(base, blocks, subset: list[str]) -> dict:
    row = dict(base)
    for a in subset:
        if a in FU_IDX:  # base action
            pass
        b = blocks.get(a)
        if b is None:
            continue
        for k, v in b.items():
            if v != base.get(k):
                row[k] = v
    # follow-up overrides its base action's values
    for a in FOLLOWUP_ACTIONS:
        fu = a + "+followup"
        if fu in subset and fu in blocks:
            for k, v in blocks[fu].items():
                if v != base.get(k):
                    row[k] = v
    return row


def random_feasible_subset(rng, available: list[str]) -> list[str]:
    k = int(rng.integers(0, len(available) + 1))
    chosen = list(rng.choice(available, size=k, replace=False)) if k else []
    if "CHECK_RETAILER_ACTIVITY" in chosen and "GET_TRANSACTION_DETAILS" not in chosen:
        chosen.append("GET_TRANSACTION_DETAILS")
    for a in FOLLOWUP_ACTIONS:
        if a + "+followup" in chosen and a not in chosen:
            chosen.append(a)
    return chosen


class EvidenceJudge:
    """Offline stand-in for the FAA decision stage (evidence-only)."""

    def __init__(self, C: float = 1.0, seed: int = 42):
        self.C, self.seed = C, seed
        self.pre = None
        self.model = None

    def fit_cases(self, cache, case_ids, outcome_of, n_subsets=80):
        rng = np.random.default_rng(self.seed)
        rows, y = [], []
        for cid in case_ids:
            label = outcome_of(cid)
            if label is None:
                continue
            base, blocks = case_blocks(cache[cid])
            avail = list(blocks)
            subsets = [[], [a for a in avail if not a.endswith("+followup")], avail]
            subsets += [random_feasible_subset(rng, avail) for _ in range(n_subsets)]
            for s in subsets:
                rows.append(subset_row(base, blocks, s))
                y.append(1 if label == "fraud" else 0)
        self.pre, df = build_preprocessor(rows)
        x = self.pre.transform(df)
        self.model = LogisticRegression(C=self.C, max_iter=5000, class_weight="balanced",
                                        random_state=self.seed).fit(x, y)
        self.n_training_rows = len(rows)
        return self

    def encode(self, rows):
        return transform_features(self.pre, rows)

    def proba_from_x(self, x):
        return self.model.predict_proba(x)[:, 1]

    def proba(self, rows):
        return self.proba_from_x(self.encode(rows))

    def proba_state(self, state) -> float:
        return float(self.proba([judge_row_from_state(state)])[0])


class IndependentEvaluator(EvidenceJudge):
    """Different model family (gradient boosting) used only to cross-check
    conclusions, reducing circularity of evaluating with the label judge."""

    def fit_cases(self, cache, case_ids, outcome_of, n_subsets=80):
        from sklearn.ensemble import HistGradientBoostingClassifier
        super().fit_cases(cache, case_ids, outcome_of, n_subsets)
        rng = np.random.default_rng(self.seed + 1)
        rows, y = [], []
        for cid in case_ids:
            label = outcome_of(cid)
            if label is None:
                continue
            base, blocks = case_blocks(cache[cid])
            avail = list(blocks)
            for s in [avail] + [random_feasible_subset(rng, avail) for _ in range(n_subsets)]:
                rows.append(subset_row(base, blocks, s))
                y.append(1 if label == "fraud" else 0)
        x = self.encode(rows)
        self.model = HistGradientBoostingClassifier(max_depth=4, random_state=self.seed).fit(x, y)
        return self


# ---------------------------------------------------------------- oracle
class CaseOracle:
    """Exact minimum-cost-to-correct-conclusion oracle for one case."""

    def __init__(self, entry, judge: EvidenceJudge, outcome: str, objective=None, compliance=None):
        self.entry = entry
        self.outcome = outcome
        self.obj = objective or load_objective()
        self.cfg = compliance or load_compliance()
        self.tau = self.obj["judge_confidence_threshold"]
        init = CaseState(**copy.deepcopy(entry["initial_state"]))
        self.intake_key = init.intake_data.get("alert_type") or init.intake_data.get("complaint_type")

        base, blocks = case_blocks(entry)
        self.available = np.zeros(N, dtype=bool)
        for a in blocks:
            self.available[IDX[a]] = True
        enc_base = judge.encode([base])[0]
        delta = np.zeros((N, enc_base.shape[0]))
        for a in EVIDENCE_ACTIONS:
            if a in blocks:
                delta[IDX[a]] = judge.encode([subset_row(base, blocks, [a])])[0] - enc_base
        for a in FOLLOWUP_ACTIONS:
            fu = a + "+followup"
            if fu in blocks:
                delta[IDX[fu]] = (judge.encode([subset_row(base, blocks, [a, fu])])[0]
                                  - judge.encode([subset_row(base, blocks, [a])])[0])
        x = enc_base[None, :] + MEMBERSHIP @ delta
        self.p_fraud = judge.proba_from_x(x)
        if outcome == "fraud":
            self.conf_correct = self.p_fraud >= self.tau
            self.p_truth = self.p_fraud
        else:
            self.conf_correct = self.p_fraud <= 1 - self.tau
            self.p_truth = 1 - self.p_fraud

        # escalation flags revealed by each action
        mand_flags = set(self.cfg["mandatory_escalation_flags"])
        self.flag_action = np.zeros(N, dtype=bool)
        for a in EVIDENCE_ACTIONS:
            sig = entry["results"][a].get("signals", {}) or {}
            for signal, flag in policy.REVIEW_FLAG_RULES.items():
                if sig.get(signal) and flag in mand_flags:
                    self.flag_action[IDX[a]] = True
        self.intake_flag = (
            init.intake_data.get("complaint_type") == "cash_disbursement_dispute"
            and "CUSTOMER_REPORTED_CASH_DISCREPANCY_UNVERIFIABLE" in mand_flags
        )

        # mandatory groups (transaction signals known from cached result)
        me = self.cfg["mandatory_evidence"]
        groups = list(me["always_if_transaction"]) + list(me["by_intake"].get(self.intake_key, []))
        sig = entry["results"]["GET_TRANSACTION_DETAILS"].get("signals", {}) or {}
        for s_name, gs in me["by_transaction_signal"].items():
            if sig.get(s_name):
                groups += gs
        self.group_masks = []
        for g in groups:
            m = 0
            for a in g:
                m |= 1 << IDX[a]
            if m not in self.group_masks:
                self.group_masks.append(m)

        cost_default = self.obj["action_cost"].get("default", 1.0)
        self.cost_vec = np.array([self.obj["action_cost"].get(a.replace("+followup", ""), cost_default)
                                  for a in PSEUDO])
        self.cost = MEMBERSHIP @ self.cost_vec
        self._values = {}

    def _has(self, i):
        return (ALL_MASKS >> i) & 1 == 1

    def values(self, excluded_mask: int = 0):
        """Return (T, supmin, term_kind) arrays for a set of exhausted actions."""
        if excluded_mask in self._values:
            return self._values[excluded_mask]
        unavailable = 0
        for i in range(N):
            if not self.available[i]:
                unavailable |= 1 << i
        bad = unavailable | excluded_mask
        feas = (ALL_MASKS & bad) == 0
        feas &= POPCOUNT <= self.obj["max_oracle_actions"]
        feas &= ~self._has(RETAILER) | self._has(TXN)
        for a, fu in FU_IDX.items():
            feas &= ~self._has(fu) | self._has(IDX[a])
        mand_sat = np.ones_like(feas)
        unsat_any = False
        for g in self.group_masks:
            if g & ~excluded_mask & ~unavailable == 0:
                unsat_any = True
                continue
            mand_sat &= (ALL_MASKS & g) != 0
        flag_mask = 0
        for i in range(N):
            if self.flag_action[i]:
                flag_mask |= 1 << i
        flag = ((ALL_MASKS & flag_mask) != 0) | self.intake_flag | unsat_any
        P = self.obj["escalation_without_flag_cost"]
        term = np.full(ALL_MASKS.shape, np.inf)
        kind = np.zeros(ALL_MASKS.shape, dtype=np.int8)      # 0 none, 1 escalate(flag), 2 report, 3 escalate(insufficient)
        ok = feas & mand_sat
        e1 = ok & flag
        e2 = ok & ~flag & self.conf_correct
        e3 = ok & ~flag & ~self.conf_correct
        term[e1], kind[e1] = 0.0, 1
        term[e2], kind[e2] = 0.0, 2
        term[e3], kind[e3] = P, 3
        T = self.cost + term
        sup = T.copy()
        for i in range(N):
            bit = 1 << i
            without = (ALL_MASKS & bit) == 0
            idx = ALL_MASKS[without]
            sup[idx] = np.minimum(sup[idx], sup[idx | bit])
        self._values[excluded_mask] = (T, sup, kind, term)
        return self._values[excluded_mask]

    # -------------------------------------------------------------- labels
    @staticmethod
    def state_masks(state):
        done = 0
        for a in state.completed_actions:
            done |= 1 << IDX[a]
        for a in state.followup_completed:
            done |= 1 << FU_IDX[a]
        excluded = 0
        for a in state.failed_actions:
            if a not in (state.retry_available or []):
                excluded |= 1 << IDX[a]
        return done, excluded

    def label(self, state, mask: dict) -> dict:
        D, excl = self.state_masks(state)
        T, sup, kind, term = self.values(excl)
        options = []
        if np.isfinite(term[D]):
            wf = "RECOMMEND_REPORT_GENERATION" if kind[D] == 2 else "RECOMMEND_HUMAN_REVIEW"
            if mask.get(wf):
                options.append((float(term[D]), wf, None))
        for a in EVIDENCE_ACTIONS:
            if not mask.get(a):
                continue
            if a in state.completed_actions and a in FU_IDX:
                i = FU_IDX[a]
            else:
                i = IDX[a]
            nxt = D | (1 << i)
            if nxt == D:
                continue
            q = float(self.cost_vec[i] + sup[nxt] - self.cost[nxt])
            options.append((q, a, nxt))
        if not options or not np.isfinite(min(o[0] for o in options)):
            return {"action": "RECOMMEND_HUMAN_REVIEW", "acceptable": ["RECOMMEND_HUMAN_REVIEW"],
                    "value": float("inf"), "kind": "no_path"}
        best = min(o[0] for o in options)
        acceptable = [o for o in options if o[0] <= best + 1e-9]
        terminal = [o for o in acceptable if o[2] is None]
        if terminal:
            chosen = terminal[0]
        else:
            chosen = max(acceptable, key=lambda o: (float(self.p_truth[o[2]]),
                                                    bool((o[2] & ~D) and self.flag_action[
                                                        int(np.log2((o[2] & ~D)))]),
                                                    -EVIDENCE_ACTIONS.index(o[1])))
        kinds = {1: "escalate_flag", 2: "report_confident_correct", 3: "escalate_insufficient"}
        return {
            "action": chosen[1],
            "acceptable": [o[1] for o in acceptable],
            "value": best,
            "kind": kinds.get(int(kind[D]), "continue") if chosen[2] is None else "continue",
            "p_fraud_now": float(self.p_fraud[D]),
        }

    def optimal_cost_from_start(self) -> float:
        T, sup, kind, term = self.values(0)
        return float(sup[0])
