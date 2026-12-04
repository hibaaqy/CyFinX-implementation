"""Documented, evidence-dependent REFERENCE POLICY (rule_policy_v1).

This policy produces *provisional* next-action proposals used as training
labels.  It is NOT an analyst-approved gold standard.  It never reads
Ground_Truth.csv, scenario identifiers or case outcomes: every decision is
derived from the intake record and evidence already retrieved.

Mechanism (mirrors the FAA "investigative lead" loop):

1. The intake (alert type / complaint type) opens a small set of
   investigative QUESTIONS, each with a priority (1 = most urgent).
2. At each decision point the policy selects the highest-priority open
   question that some *eligible* action can answer (ties broken by a fixed
   question order) and proposes that action.  Other eligible actions that
   answer questions of the same priority are recorded as acceptable
   alternatives.
3. When evidence is retrieved, signals in that evidence resolve the question
   and may open NEW questions (e.g. a newly linked device opens an
   authentication-sequence question).  This is what makes trajectories
   evidence-dependent rather than a fixed sequence.
4. An empty bounded result (zero rows in a 24h/72h window) opens a follow-up
   question that is answered by the SAME action with a wider scope.  An
   identical repeated query is never proposed (no-progress).
5. Stopping: when no answerable question remains (or the step budget is
   reached) the policy proposes RECOMMEND_REPORT_GENERATION if evidence is
   coherent, otherwise RECOMMEND_HUMAN_REVIEW (contradictions, identity
   mismatch, customer-reported facts that the tables cannot verify, missing
   critical evidence, or mixed evidence about an allegation).
"""
from __future__ import annotations

from .actions import EVIDENCE_ACTIONS

POLICY_VERSION = "rule_policy_v1"
MAX_EVIDENCE_STEPS = 8

# question -> (description, candidate actions in preference order, follow-up?)
QUESTIONS = {
    "Q_TXN_FACTS": ("What happened in the flagged transaction?", ["GET_TRANSACTION_DETAILS"], False),
    "Q_DEVICE_LEGITIMACY": ("Is the device an established device of this customer?", ["CHECK_DEVICE_HISTORY"], False),
    "Q_AUTH_SEQUENCE": ("Was the authentication / credential sequence normal?", ["CHECK_AUTHENTICATION_LOGS"], False),
    "Q_IDENTITY": ("Is the customer's identity record consistent?", ["CHECK_KYC_RECORDS"], False),
    "Q_SHARED_ACCESS": ("Which other accounts share this device or network?", ["CHECK_NETWORK_SESSIONS", "CHECK_FRAUD_ALERTS"], False),
    "Q_BIOMETRIC": ("Was biometric verification consistent for the cash transaction?", ["CHECK_BIOMETRIC_LOGS"], False),
    "Q_RETAILER": ("Is the agent / retailer showing abnormal activity?", ["CHECK_RETAILER_ACTIVITY"], False),
    "Q_BENEFICIARY": ("Is the recipient established, newly added or shared?", ["CHECK_BENEFICIARY_HISTORY"], False),
    "Q_ACCESS_CONTEXT": ("Was the session location / IP consistent?", ["CHECK_NETWORK_SESSIONS"], False),
    "Q_AMOUNT_PATTERN": ("Is the amount / frequency unusual for this customer?", ["CHECK_TRANSACTION_VELOCITY"], False),
    "Q_ACCOUNT_STATE": ("Is the account state consistent (dormancy, segment)?", ["CHECK_CUSTOMER_PROFILE"], False),
    "Q_RELATED_COMPLAINTS": ("Are there related complaints (this or other customers)?", ["CHECK_CUSTOMER_COMPLAINTS"], False),
    "Q_PRIOR_SIGNALS": ("Are there related prior alerts?", ["CHECK_FRAUD_ALERTS"], False),
    "Q_AUTH_BASELINE": ("Bounded auth window was empty: is there older auth history?", ["CHECK_AUTHENTICATION_LOGS"], True),
    "Q_SESSION_BASELINE": ("Is the session pattern part of the customer's 30-day history?", ["CHECK_NETWORK_SESSIONS"], True),
}
QUESTION_ORDER = list(QUESTIONS)

INITIAL_QUESTIONS = {
    "new_device_activity": [("Q_DEVICE_LEGITIMACY", 1), ("Q_TXN_FACTS", 2)],
    "rapid_multi_account_device_use": [("Q_DEVICE_LEGITIMACY", 1), ("Q_TXN_FACTS", 2)],
    "unusual_account_access_activity": [("Q_AUTH_SEQUENCE", 1), ("Q_TXN_FACTS", 2)],
    "credential_recovery_activity": [("Q_AUTH_SEQUENCE", 1), ("Q_TXN_FACTS", 2)],
    "unusual_authenticated_transaction": [("Q_TXN_FACTS", 1), ("Q_AUTH_SEQUENCE", 2)],
    "unusual_cashout_velocity": [("Q_TXN_FACTS", 1), ("Q_AMOUNT_PATTERN", 1)],
    "unusual_cashout_amount": [("Q_TXN_FACTS", 1), ("Q_AMOUNT_PATTERN", 2)],
    "identity_reverification_required": [("Q_IDENTITY", 1), ("Q_TXN_FACTS", 2)],
    "disputed_transfer": [("Q_TXN_FACTS", 1), ("Q_AUTH_SEQUENCE", 2)],
    "disputed_cash_withdrawal": [("Q_TXN_FACTS", 1), ("Q_BIOMETRIC", 2)],
    "cash_disbursement_dispute": [("Q_TXN_FACTS", 1), ("Q_RETAILER", 2)],
}

# action -> [(signal, question opened, priority)]
RAISE_RULES = {
    "GET_TRANSACTION_DETAILS": [
        ("has_beneficiary", "Q_BENEFICIARY", 2),
        ("agent_channel", "Q_BIOMETRIC", 2),
        ("agent_channel", "Q_RETAILER", 3),
        ("has_session", "Q_DEVICE_LEGITIMACY", 3),
        ("has_session", "Q_AUTH_SEQUENCE", 3),
        ("ALWAYS", "Q_AMOUNT_PATTERN", 3),
    ],
    "CHECK_DEVICE_HISTORY": [
        ("txn_device_new", "Q_AUTH_SEQUENCE", 1),
        ("new_device", "Q_ACCESS_CONTEXT", 2),
        ("shared_device", "Q_SHARED_ACCESS", 1),
        ("shared_device", "Q_PRIOR_SIGNALS", 2),
        ("no_device_links", "Q_ACCESS_CONTEXT", 2),
    ],
    "CHECK_AUTHENTICATION_LOGS": [
        ("credential_reset", "Q_DEVICE_LEGITIMACY", 1),
        ("lockout", "Q_DEVICE_LEGITIMACY", 1),
        ("device_binding", "Q_DEVICE_LEGITIMACY", 1),
        ("device_binding", "Q_ACCESS_CONTEXT", 2),
        ("reactivation", "Q_IDENTITY", 1),
        ("reactivation", "Q_ACCOUNT_STATE", 2),
        ("failed_auth", "Q_ACCESS_CONTEXT", 2),
        ("empty_window", "Q_AUTH_BASELINE", 2),
    ],
    "CHECK_NETWORK_SESSIONS": [
        ("off_city", "Q_AUTH_SEQUENCE", 1),
        ("off_city", "Q_SESSION_BASELINE", 3),
        ("shared_ip", "Q_PRIOR_SIGNALS", 2),
        ("shared_ip", "Q_BENEFICIARY", 2),
        ("empty_window", "Q_SESSION_BASELINE", 2),
    ],
    "CHECK_BENEFICIARY_HISTORY": [
        ("txn_beneficiary_fresh", "Q_AUTH_SEQUENCE", 1),
        ("txn_beneficiary_fresh", "Q_AMOUNT_PATTERN", 2),
        ("shared_beneficiary", "Q_PRIOR_SIGNALS", 3),
    ],
    "CHECK_TRANSACTION_VELOCITY": [
        ("cash_in_then_out_same_agent", "Q_RETAILER", 1),
        ("cash_in_then_out_same_agent", "Q_BIOMETRIC", 2),
        ("amount_spike", "Q_ACCOUNT_STATE", 2),
        ("dormant_before", "Q_ACCOUNT_STATE", 1),
        ("dormant_before", "Q_IDENTITY", 1),
        ("burst_24h", "Q_PRIOR_SIGNALS", 2),
    ],
    "CHECK_BIOMETRIC_LOGS": [
        ("multi_agent_verification", "Q_RETAILER", 1),
        ("multi_agent_verification", "Q_RELATED_COMPLAINTS", 2),
        ("biometric_failures", "Q_RETAILER", 2),
    ],
    "CHECK_RETAILER_ACTIVITY": [
        ("cashout_cluster", "Q_RELATED_COMPLAINTS", 1),
        ("agent_inactive", "Q_RELATED_COMPLAINTS", 2),
    ],
    "CHECK_KYC_RECORDS": [
        ("kyc_rejected", "Q_ACCOUNT_STATE", 2),
        ("identity_inconsistent", "Q_AUTH_SEQUENCE", 2),
    ],
    "CHECK_CUSTOMER_PROFILE": [
        ("low_activity_segment", "Q_AMOUNT_PATTERN", 2),
        ("account_not_active", "Q_IDENTITY", 2),
    ],
    "CHECK_FRAUD_ALERTS": [("prior_alerts", "Q_RELATED_COMPLAINTS", 3)],
    "CHECK_CUSTOMER_COMPLAINTS": [],
}

# signal -> review flag (evidence a human must adjudicate)
REVIEW_FLAG_RULES = {
    "multi_agent_verification": "CONTRADICTORY_BIOMETRIC_AUDIT_TRAIL",
    "identity_inconsistent": "IDENTITY_MISMATCH_REQUIRES_VERIFICATION",
    "kyc_rejected": "IDENTITY_MISMATCH_REQUIRES_VERIFICATION",
    "other_customers_same_agent": "MULTIPLE_CUSTOMER_ALLEGATIONS_AGAINST_AGENT",
}
BLOCKING_FLAGS = {
    "CONTRADICTORY_BIOMETRIC_AUDIT_TRAIL",
    "IDENTITY_MISMATCH_REQUIRES_VERIFICATION",
    "MULTIPLE_CUSTOMER_ALLEGATIONS_AGAINST_AGENT",
}
# Signals counted as independent anomalies corroborating an allegation.
CORROBORATING_SIGNALS = {
    ("CHECK_DEVICE_HISTORY", "txn_device_new"),
    ("CHECK_AUTHENTICATION_LOGS", "failed_auth"),
    ("CHECK_AUTHENTICATION_LOGS", "credential_reset"),
    ("CHECK_AUTHENTICATION_LOGS", "device_binding"),
    ("CHECK_NETWORK_SESSIONS", "off_city"),
    ("CHECK_BIOMETRIC_LOGS", "multi_agent_verification"),
    ("CHECK_TRANSACTION_VELOCITY", "amount_spike"),
    ("CHECK_BENEFICIARY_HISTORY", "txn_beneficiary_fresh"),
}
ALLEGATION_COMPLAINTS = {"disputed_transfer", "disputed_cash_withdrawal"}


# ----------------------------------------------------------------- helpers
def _intake_key(state) -> str | None:
    return state.intake_data.get("alert_type") or state.intake_data.get("complaint_type")


def _question_answered(state, q: str) -> bool:
    """A non-follow-up question is answered once any candidate succeeded."""
    _, actions, followup = QUESTIONS[q]
    if followup:
        return actions[0] in state.followup_completed
    return any(a in state.completed_actions for a in actions)


def open_question(state, q: str, priority: int) -> None:
    if q in state.resolved_questions and not QUESTIONS[q][2]:
        return
    if _question_answered(state, q):
        if q not in state.resolved_questions:
            state.resolved_questions.append(q)
        return
    if QUESTIONS[q][2]:
        action = QUESTIONS[q][1][0]
        if action in state.followup_completed:
            return
        if action not in state.followup_available:
            state.followup_available.append(action)
    if q in state.open_questions:
        state.question_priority[q] = min(state.question_priority.get(q, priority), priority)
    else:
        state.open_questions.append(q)
        state.question_priority[q] = priority


def initialise_questions(state) -> None:
    for q, p in INITIAL_QUESTIONS.get(_intake_key(state), [("Q_TXN_FACTS", 1)]):
        open_question(state, q, p)
    if state.transaction_id:
        open_question(state, "Q_TXN_FACTS", 2)
    if state.intake_data.get("complaint_type") == "cash_disbursement_dispute":
        _flag(state, "CUSTOMER_REPORTED_CASH_DISCREPANCY_UNVERIFIABLE")


def _flag(state, flag: str) -> None:
    if flag not in state.review_flags:
        state.review_flags.append(flag)


def apply_evidence(state, action: str, result: dict, success: bool) -> None:
    """Update open/resolved questions, findings and review flags after an
    action.  Uses only the just-retrieved result and existing state."""
    # Resolve questions this action answers.
    for q in list(state.open_questions):
        _, actions, followup = QUESTIONS[q]
        if action not in actions:
            continue
        if success and (not followup or action in state.followup_completed):
            state.open_questions.remove(q)
            state.question_priority.pop(q, None)
            if q not in state.resolved_questions:
                state.resolved_questions.append(q)
    if not success:
        # Questions whose every candidate has failed/completed are now
        # unanswerable -> missing critical evidence.
        for q in list(state.open_questions):
            _, actions, _ = QUESTIONS[q]
            if action in actions and action not in state.retry_available and all(
                a in state.failed_actions or a in state.completed_actions for a in actions
            ):
                _flag(state, "EVIDENCE_UNAVAILABLE")
        return

    signals = result.get("signals", {}) or {}
    for finding in result.get("findings", []) or []:
        state.findings.append(f"[{action}] {finding}")
    for signal, q, prio in RAISE_RULES.get(action, []):
        if signal == "ALWAYS" or signals.get(signal):
            open_question(state, q, prio)
    for signal, flag in REVIEW_FLAG_RULES.items():
        if signals.get(signal):
            _flag(state, flag)


def corroboration_count(state) -> int:
    n = 0
    for action, signal in CORROBORATING_SIGNALS:
        ev = state.evidence.get(action)
        if isinstance(ev, dict) and (ev.get("signals") or {}).get(signal):
            n += 1
    return n


# ---------------------------------------------------------------- decision
def select_action(state, mask: dict[str, bool]) -> dict:
    """Return the proposed next action with provenance."""
    candidates = []
    for q in state.open_questions:
        _, actions, _ = QUESTIONS[q]
        for a in actions:
            if mask.get(a):
                candidates.append((state.question_priority.get(q, 3), QUESTION_ORDER.index(q), q, a))
                break
    candidates.sort()
    steps_taken = len(state.query_log)
    blocking = [f for f in state.review_flags if f in BLOCKING_FLAGS]

    stop_reason = None
    if steps_taken >= MAX_EVIDENCE_STEPS:
        stop_reason = "step_budget_reached"
    elif not candidates:
        stop_reason = "no_answerable_question"
    elif blocking and candidates[0][0] >= 3:
        stop_reason = "blocking_review_flag_with_only_low_priority_questions"

    if stop_reason is None:
        prio, _, q, action = candidates[0]
        alternatives = []
        for p2, _, q2, a2 in candidates[1:]:
            if p2 == prio and a2 != action and a2 not in alternatives:
                alternatives.append(a2)
        return {
            "action": action,
            "question": q,
            "question_text": QUESTIONS[q][0],
            "priority": prio,
            "alternatives": alternatives,
            "rationale": f"Highest-priority open question {q} (p{prio}): {QUESTIONS[q][0]}",
            "is_followup": QUESTIONS[q][2],
        }

    # ----- stopping decision
    reasons = list(state.review_flags)
    unanswerable = [q for q in state.open_questions if state.question_priority.get(q, 3) <= 2]
    if stop_reason == "step_budget_reached" and unanswerable:
        reasons.append("OPEN_QUESTIONS_AT_STEP_BUDGET")
    if unanswerable and stop_reason == "no_answerable_question":
        reasons.append("UNANSWERABLE_QUESTIONS")
    if state.intake_data.get("complaint_type") in ALLEGATION_COMPLAINTS:
        if corroboration_count(state) == 1:
            reasons.append("MIXED_EVIDENCE_ON_ALLEGATION")
    if not state.completed_actions:
        reasons.append("NO_EVIDENCE_RETRIEVED")

    if not mask.get("RECOMMEND_HUMAN_REVIEW", True) and not mask.get("RECOMMEND_REPORT_GENERATION", True):
        # Compliance requires mandatory evidence before any stop.
        from .compliance import first_outstanding_mandatory_action
        a = first_outstanding_mandatory_action(state, mask)
        if a:
            return {"action": a, "question": None, "question_text": "Mandatory evidence (compliance floor)",
                    "priority": 0, "alternatives": [], "is_followup": False,
                    "rationale": "Compliance: mandatory evidence must be collected before stopping"}
    if reasons and mask.get("RECOMMEND_HUMAN_REVIEW", True):
        return {"action": "RECOMMEND_HUMAN_REVIEW", "question": None, "question_text": None,
                "priority": None, "alternatives": [], "is_followup": False,
                "rationale": f"Stop ({stop_reason}); human review needed: {', '.join(sorted(set(reasons)))}",
                "stop_reasons": sorted(set(reasons))}
    if not mask.get("RECOMMEND_REPORT_GENERATION", True):
        return {"action": "RECOMMEND_HUMAN_REVIEW", "question": None, "question_text": None,
                "priority": None, "alternatives": [], "is_followup": False,
                "rationale": f"Stop ({stop_reason}); report not permitted by compliance - human review",
                "stop_reasons": ["COMPLIANCE_BLOCKS_REPORT"]}
    return {"action": "RECOMMEND_REPORT_GENERATION", "question": None, "question_text": None,
            "priority": None, "alternatives": [], "is_followup": False,
            "rationale": f"Stop ({stop_reason}); evidence coherent and sufficient for a report",
            "stop_reasons": []}


def critical_evidence_checklist(state) -> set[str]:
    """Independent sanity checklist (NOT used for labels) of evidence an
    investigation of this intake should normally include; used to measure
    critical-evidence omission in closed-loop evaluation."""
    need = {"GET_TRANSACTION_DETAILS"} if state.transaction_id else set()
    key = _intake_key(state)
    if key in {"new_device_activity", "rapid_multi_account_device_use", "unusual_account_access_activity",
               "credential_recovery_activity", "unusual_authenticated_transaction", "disputed_transfer"}:
        need |= {"CHECK_DEVICE_HISTORY", "CHECK_AUTHENTICATION_LOGS"}
    if key == "identity_reverification_required":
        need |= {"CHECK_KYC_RECORDS"}
    if key in {"disputed_cash_withdrawal", "cash_disbursement_dispute",
               "unusual_cashout_velocity", "unusual_cashout_amount"}:
        need |= {"CHECK_RETAILER_ACTIVITY"}
    if key in {"disputed_cash_withdrawal"}:
        need |= {"CHECK_BIOMETRIC_LOGS"}
    if key in {"disputed_transfer", "unusual_authenticated_transaction"}:
        need |= {"CHECK_BENEFICIARY_HISTORY"}
    return need
