"""Closed-loop evaluation: let a planner drive a whole investigation on a
held-out case using real evidence retrieval, then measure the path."""
from __future__ import annotations

import copy

from .actions import WORKFLOW_ACTIONS
from .investigation import InvestigationSession
from . import reference_policy as policy

MAX_ROLLOUT_STEPS = 14


def rollout(store, initial_state, choose_fn):
    """choose_fn(state) -> (action, selection_type)."""
    state = copy.deepcopy(initial_state)
    session = InvestigationSession(store, state)
    path, fallbacks = [], 0
    terminal = None
    for _ in range(MAX_ROLLOUT_STEPS):
        action, sel = choose_fn(state)
        if sel == "safety_fallback":
            fallbacks += 1
        if action is None:
            break
        path.append(action)
        session.execute(action)
        if action in WORKFLOW_ACTIONS:
            terminal = action
            break
    executed = set(state.completed_actions)
    critical = policy.critical_evidence_checklist(initial_state_with_questions(initial_state))
    return {
        "path": path,
        "terminal_action": terminal,
        "evidence_steps": sum(1 for a in path if a not in WORKFLOW_ACTIONS),
        "critical_required": sorted(critical),
        "critical_missing": sorted(critical - executed),
        "fallbacks": fallbacks,
        "records_observed": len(state.evidence_record_refs),
        "zero_record_queries": sum(1 for q in state.query_log if q["returned_record_count"] == 0),
        "redundant_executions": 0,  # the executor refuses identical repeats
    }


def initial_state_with_questions(state):
    return state


def reference_choose(state):
    from .action_masking import get_action_mask
    return policy.select_action(state, get_action_mask(state))["action"], "reference"


def summarize_rollouts(results, reference_results):
    import numpy as np
    n = len(results)
    ref_by_case = {r["case_id"]: r for r in reference_results}
    agree_terminal, ref_recall, same_path = [], [], []
    for r in results:
        ref = ref_by_case[r["case_id"]]
        agree_terminal.append(r["terminal_action"] == ref["terminal_action"])
        ref_ev = {a for a in ref["path"] if a not in WORKFLOW_ACTIONS}
        got = {a for a in r["path"] if a not in WORKFLOW_ACTIONS}
        ref_recall.append(len(ref_ev & got) / len(ref_ev) if ref_ev else 1.0)
        same_path.append(r["path"] == ref["path"])
    req = sum(len(r["critical_required"]) for r in results)
    miss = sum(len(r["critical_missing"]) for r in results)
    return {
        "cases": n,
        "completed_with_workflow_action": int(sum(r["terminal_action"] is not None for r in results)),
        "mean_evidence_steps": round(float(np.mean([r["evidence_steps"] for r in results])), 2),
        "critical_evidence_omission_rate": round(miss / req, 4) if req else 0.0,
        "cases_with_any_critical_omission": int(sum(bool(r["critical_missing"]) for r in results)),
        "terminal_action_agreement_with_reference": round(float(np.mean(agree_terminal)), 4),
        "reference_evidence_recall": round(float(np.mean(ref_recall)), 4),
        "exact_path_match_with_reference": round(float(np.mean(same_path)), 4),
        "safety_fallbacks": int(sum(r["fallbacks"] for r in results)),
        "terminal_actions": {a: int(sum(r["terminal_action"] == a for r in results))
                             for a in WORKFLOW_ACTIONS + [None]},
    }
