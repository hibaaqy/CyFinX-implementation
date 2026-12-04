"""Training/evaluation helpers for the outcome-driven (hybrid) planner."""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
from sklearn.model_selection import GroupKFold

from . import ml_pipeline as mp
from . import reference_policy as policy
from .actions import EVIDENCE_ACTIONS, WORKFLOW_ACTIONS
from .compliance import compliance_status, policy_mask
from .feature_extractor import extract_features
from .investigation import InvestigationSession
from .ml_planner import MLPlanner
from .outcome_oracle import CaseOracle, EvidenceJudge
from .state_schema import CaseState

MAX_STEPS = 16


# --------------------------------------------------------------- oracles
def cross_fitted_oracles(cache, case_ids, outcome_of, groups, n_folds=5, seed=42):
    """Oracle per case whose judge never saw that case (cross-fitting)."""
    case_ids = [c for c in case_ids if outcome_of(c) is not None]
    g = [groups.get(c, c) for c in case_ids]
    n_folds = min(n_folds, len(set(g)))
    oracles = {}
    for tr_idx, te_idx in GroupKFold(n_splits=n_folds).split(case_ids, groups=g):
        judge = EvidenceJudge(seed=seed).fit_cases(cache, [case_ids[i] for i in tr_idx], outcome_of)
        for i in te_idx:
            c = case_ids[i]
            oracles[c] = CaseOracle(cache[c], judge, outcome_of(c))
    return oracles


def oracles_with_judge(cache, case_ids, judge, outcome_of):
    return {c: CaseOracle(cache[c], judge, outcome_of(c)) for c in case_ids if outcome_of(c) is not None}


# --------------------------------------------------------------- rollouts
def initial_state(cache, cid):
    return CaseState(**copy.deepcopy(cache[cid]["initial_state"]))


def run_rollout(store, state, choose, failure_plan=None, collect=False):
    """choose(state, mask) -> (action, selection_type).  Returns dict."""
    session = InvestigationSession(store, state, failure_plan=failure_plan)
    visited, path, fallbacks, latency = [], [], 0, []
    terminal = None
    for _ in range(MAX_STEPS):
        mask = policy_mask(state)
        if collect:
            visited.append(copy.deepcopy(state))
        action, sel, lat = choose(state, mask)
        if lat is not None:
            latency.append(lat)
        if sel == "safety_fallback":
            fallbacks += 1
        if action is None or not mask.get(action):
            from .compliance import first_outstanding_mandatory_action
            action = first_outstanding_mandatory_action(state, mask) or "RECOMMEND_HUMAN_REVIEW"
        path.append(action)
        session.execute(action)
        if action in WORKFLOW_ACTIONS:
            terminal = action
            break
    return {"state": state, "path": path, "terminal": terminal, "visited": visited,
            "fallbacks": fallbacks, "latency_ms": latency,
            "evidence_queries": len(state.query_log),
            "retries": sum(1 for q in state.query_log if q.get("is_retry"))}


def oracle_chooser(oracle):
    def choose(state, mask):
        return oracle.label(state, mask)["action"], "oracle", None
    return choose


def planner_chooser(planner: MLPlanner):
    def choose(state, mask):
        rec = planner.recommend(state)
        return rec["recommended_action"], rec["selection_type"], rec.get("latency_ms")
    return choose


def rule_chooser():
    def choose(state, mask):
        return policy.select_action(state, mask)["action"], "rule", None
    return choose


def all_evidence_chooser():
    """Collect every evidence action (up to one query before the budget),
    then report if compliance allows, else escalate."""
    from .compliance import load_config
    budget = load_config()["max_evidence_queries"]

    def choose(state, mask):
        if len(state.query_log) >= budget - 1:
            ok = mask.get("RECOMMEND_REPORT_GENERATION")
            return ("RECOMMEND_REPORT_GENERATION" if ok else "RECOMMEND_HUMAN_REVIEW"), "all_evidence", None
        for a in EVIDENCE_ACTIONS:
            if mask.get(a):
                return a, "all_evidence", None
        if mask.get("RECOMMEND_REPORT_GENERATION"):
            return "RECOMMEND_REPORT_GENERATION", "all_evidence", None
        return "RECOMMEND_HUMAN_REVIEW", "all_evidence", None
    return choose


def failure_plans(oracle_path: list[str]) -> list[tuple[str, dict]]:
    """No failure, plus a transient and a persistent failure of the 2nd
    evidence action the oracle would take (often mandatory evidence)."""
    ev = [a for a in oracle_path if a not in WORKFLOW_ACTIONS]
    plans = [("no_failure", {})]
    if len(ev) >= 2:
        plans += [("transient_failure", {ev[1]: "transient"}), ("persistent_failure", {ev[1]: "persistent"})]
    return plans


# --------------------------------------------------------------- examples
def state_key(cid, state):
    f = extract_features(state)
    return cid + ":" + hashlib.sha1(json.dumps(f, sort_keys=True, default=str).encode()).hexdigest()[:16]


def make_example(cid, state, label, source):
    return {
        "case_id": cid,
        "trajectory_id": f"{cid}::{source}",
        "variant": source,
        "state": state,
        "features": extract_features(state),
        "action": label["action"],
        "alternatives": [a for a in label["acceptable"] if a != label["action"]],
        "label_kind": label.get("kind"),
        "review_status": "provisional_outcome_oracle",
    }


class ExamplePool:
    def __init__(self):
        self.items, self.keys = [], set()

    def add(self, cid, state, oracle, source):
        k = state_key(cid, state)
        if k in self.keys:
            return False
        if state.status in ("completed", "awaiting_human_review"):
            return False
        lab = oracle.label(state, policy_mask(state))
        self.items.append(make_example(cid, state, lab, source))
        self.keys.add(k)
        return True


def collect_oracle_states(store, cache, oracles, pool, plans_of=None):
    paths = {}
    for cid, o in oracles.items():
        base = run_rollout(store, initial_state(cache, cid), oracle_chooser(o), collect=True)
        paths[cid] = base["path"]
        for s in base["visited"]:
            pool.add(cid, s, o, "oracle:no_failure")
        for name, plan in failure_plans(base["path"])[1:]:
            r = run_rollout(store, initial_state(cache, cid), oracle_chooser(o), plan, collect=True)
            for s in r["visited"]:
                pool.add(cid, s, o, f"oracle:{name}")
    return paths


def collect_rule_states(trajectories, oracles, pool):
    for traj in trajectories:
        cid = traj["case_id"]
        if cid not in oracles:
            continue
        for step in traj["steps"]:
            pool.add(cid, CaseState(**copy.deepcopy(step["state_before_action"])), oracles[cid],
                     f"rule:{traj['variant']}")


def collect_dagger_states(store, cache, oracles, planner, pool, paths):
    added = 0
    for cid, o in oracles.items():
        for name, plan in failure_plans(paths[cid]):
            r = run_rollout(store, initial_state(cache, cid), planner_chooser(planner), plan, collect=True)
            for s in r["visited"]:
                added += pool.add(cid, s, o, f"dagger:{name}")
    return added


# --------------------------------------------------------------- outcome metrics
def judge_outcome(rollout, evaluator, outcome, tau):
    st = rollout["state"]
    comp = compliance_status(st)
    p = evaluator.proba_state(st)
    concl = "fraud" if p >= 0.5 else "legitimate"
    rec = {"terminal": rollout["terminal"], "p_fraud": round(p, 4), "evidence_queries": rollout["evidence_queries"],
           "retries": rollout["retries"], "path": rollout["path"], "fallbacks": rollout["fallbacks"]}
    if rollout["terminal"] == "RECOMMEND_REPORT_GENERATION":
        rec["kind"] = "report_correct" if concl == outcome else "report_wrong"
        rec["supported"] = max(p, 1 - p) >= tau
        rec["compliance_violation"] = not comp["report_allowed"]
    else:
        rec["kind"] = "escalate_mandatory" if comp["must_escalate"] else "escalate_discretionary"
        rec["supported"] = None
        rec["compliance_violation"] = False
    return rec


def summarize_outcomes(records, faa_seconds_per_step=None):
    n = len(records)
    if not n:
        return {}
    k = [r["kind"] for r in records]
    steps = np.array([r["evidence_queries"] for r in records], dtype=float)
    out = {
        "n_investigations": n,
        "correct_resolution_rate": round((k.count("report_correct") + k.count("escalate_mandatory")) / n, 4),
        "report_correct_rate": round(k.count("report_correct") / n, 4),
        "wrong_conclusion_rate": round(k.count("report_wrong") / n, 4),
        "mandatory_escalation_rate": round(k.count("escalate_mandatory") / n, 4),
        "discretionary_escalation_rate": round(k.count("escalate_discretionary") / n, 4),
        "unsupported_report_rate": round(sum(1 for r in records if r["supported"] is False) / n, 4),
        "compliance_violations": int(sum(r["compliance_violation"] for r in records)),
        "mean_evidence_queries": round(float(steps.mean()), 3),
        "median_evidence_queries": float(np.median(steps)),
        "mean_retries": round(float(np.mean([r["retries"] for r in records])), 3),
        "safety_fallbacks": int(sum(r["fallbacks"] for r in records)),
    }
    if faa_seconds_per_step:
        out["estimated_faa_seconds_per_case"] = round(float(steps.mean()) * faa_seconds_per_step, 1)
    return out


def evaluate_chooser(store, cache, case_ids, make_chooser, plans_of, evaluator, outcome_of, tau,
                     scenario_of=None, independent=None):
    """Closed-loop evaluation under each failure plan."""
    per_plan, rows = {}, []
    for cid in case_ids:
        for name, plan in plans_of[cid]:
            r = run_rollout(store, initial_state(cache, cid), make_chooser(cid), plan)
            rec = judge_outcome(r, evaluator, outcome_of(cid), tau)
            if independent is not None:
                rec["independent"] = judge_outcome(r, independent, outcome_of(cid), tau)
            rec.update({"case_id": cid, "failure_plan": name,
                        "scenario": scenario_of.get(cid) if scenario_of else None,
                        "latency_ms_mean": float(np.mean(r["latency_ms"])) if r["latency_ms"] else None})
            rows.append(rec)
            per_plan.setdefault(name, []).append(rec)
    summary = {"all": summarize_outcomes(rows)}
    summary.update({k: summarize_outcomes(v) for k, v in per_plan.items()})
    if scenario_of:
        by = {}
        for r in rows:
            if r["failure_plan"] == "no_failure":
                by.setdefault(r["scenario"], []).append(r)
        summary["no_failure_by_scenario"] = {
            s: {kk: v[kk] for kk in ("correct_resolution_rate", "wrong_conclusion_rate",
                                     "mean_evidence_queries")}
            for s, v in ((s, summarize_outcomes(rs)) for s, rs in sorted(by.items()))}
    return summary, rows


def train_family(name, params, pool_items, seed=42):
    b = mp.fit_bundle(name, params, pool_items, seed=seed)
    return mp.attach_fast_encoder(b)
