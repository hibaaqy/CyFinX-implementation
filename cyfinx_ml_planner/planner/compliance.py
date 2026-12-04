"""Compliance floor: mandatory evidence and mandatory escalation.

These rules are NOT learned.  They wrap every planner (rule, ML, oracle):
* RECOMMEND_REPORT_GENERATION is masked until every mandatory evidence
  group for this case has been satisfied (one action in the group done).
* If a mandatory escalation flag has been raised, report generation stays
  masked: the case must go to human review.
* If a mandatory group can no longer be satisfied (all its actions failed
  after the one permitted retry), the case must go to human review.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .action_masking import get_action_mask

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "compliance.json"


@lru_cache(maxsize=4)
def load_config(path: str | None = None) -> dict:
    return json.loads(Path(path or CONFIG_PATH).read_text())


def _intake_key(state):
    return state.intake_data.get("alert_type") or state.intake_data.get("complaint_type")


def txn_signals(state) -> dict:
    tx = state.evidence.get("GET_TRANSACTION_DETAILS")
    return (tx.get("signals") or {}) if isinstance(tx, dict) else {}


def mandatory_groups(state, config=None) -> list[list[str]]:
    """Mandatory evidence groups known at this point (grows as transaction
    details reveal beneficiary / agent involvement)."""
    cfg = (config or load_config())["mandatory_evidence"]
    groups = []
    if state.transaction_id:
        groups += cfg["always_if_transaction"]
    groups += cfg["by_intake"].get(_intake_key(state), [])
    sig = txn_signals(state)
    for signal, gs in cfg["by_transaction_signal"].items():
        if sig.get(signal):
            groups += gs
    out = []
    for g in groups:
        if g not in out:
            out.append(list(g))
    return out


def _exhausted(state, action) -> bool:
    return action in state.failed_actions and action not in (state.retry_available or [])


def compliance_status(state, config=None) -> dict:
    cfg = config or load_config()
    groups = mandatory_groups(state, cfg)
    done = set(state.completed_actions)
    outstanding, unsatisfiable = [], []
    for g in groups:
        if done & set(g):
            continue
        if all(_exhausted(state, a) for a in g):
            unsatisfiable.append(g)
        else:
            outstanding.append(g)
    flags = [f for f in state.review_flags if f in set(cfg["mandatory_escalation_flags"])]
    return {
        "mandatory_groups": groups,
        "outstanding_groups": outstanding,
        "unsatisfiable_groups": unsatisfiable,
        "escalation_flags": flags,
        "report_allowed": not outstanding and not unsatisfiable and not flags,
        "must_escalate": bool(flags or unsatisfiable),
    }


def policy_mask(state, available_tools=None, config=None) -> dict:
    """Eligibility mask AND compliance floor."""
    cfg = config or load_config()
    mask = dict(get_action_mask(state, available_tools))
    st = compliance_status(state, cfg)
    if not st["report_allowed"]:
        mask["RECOMMEND_REPORT_GENERATION"] = False
    over_budget = len(getattr(state, "query_log", []) or []) >= cfg["max_evidence_queries"]
    if over_budget:
        for a in list(mask):
            if a != "RECOMMEND_HUMAN_REVIEW":
                mask[a] = False
    elif (cfg.get("require_mandatory_evidence_before_discretionary_escalation")
          and mask.get("RECOMMEND_HUMAN_REVIEW") and not st["must_escalate"] and st["outstanding_groups"]):
        # Escalation packet must contain the mandatory evidence - unless none
        # of the outstanding mandatory actions can currently be executed.
        pending = {a for g in st["outstanding_groups"] for a in g}
        if any(mask.get(a) for a in pending):
            mask["RECOMMEND_HUMAN_REVIEW"] = False
    return mask


def first_outstanding_mandatory_action(state, mask) -> str | None:
    st = compliance_status(state)
    for g in st["outstanding_groups"]:
        for a in g:
            if mask.get(a):
                return a
    return None
