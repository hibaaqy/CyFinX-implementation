"""Generate evidence-based reference investigation trajectories.

For each case:  initial alert-time state -> eligible actions -> reference
policy proposal -> execute against operational records -> update state ->
repeat until a workflow action (report / human review).

Every decision record keeps full label provenance.  Labels are PROVISIONAL
rule-generated proposals (review_status = "provisional_rule_generated");
nothing is marked analyst-approved.
"""
from __future__ import annotations

import copy

from .action_masking import get_action_mask, get_mask_reasons
from .actions import WORKFLOW_ACTIONS
from .investigation import InvestigationSession
from . import reference_policy as policy

REVIEW_STATUS_PROVISIONAL = "provisional_rule_generated"
REVIEW_STATUS_OBSERVED = "observed_faa_unreviewed"
REVIEW_STATUS_APPROVED = "human_approved"

METHOD_MAIN = f"{policy.POLICY_VERSION}"
METHOD_FAILURE = f"{policy.POLICY_VERSION}+simulated_tool_failure"
MAX_TOTAL_STEPS = 12


def compact_state(state) -> dict:
    """Serializable pre-action state; evidence payloads keep summaries and
    record ids but drop raw record rows (features use explicit summaries)."""
    d = state.to_dict()
    ev = {}
    for action, payload in d["evidence"].items():
        if isinstance(payload, dict):
            ev[action] = {k: v for k, v in payload.items() if k != "records"}
        else:
            ev[action] = payload
    d["evidence"] = ev
    return d


def _supporting_evidence(state, decision) -> list[str]:
    """Findings already in the state that support the proposal."""
    if decision["action"] in WORKFLOW_ACTIONS:
        return list(state.findings[-6:]) + [f"flag:{f}" for f in state.review_flags]
    return [f"intake:{state.intake_data.get('alert_type') or state.intake_data.get('complaint_type')}"] + \
        list(state.findings[-3:])


def run_trajectory(store, initial_state, variant: str = "main", fail_at_evidence_step: int | None = None):
    """Run the reference policy on one case. Returns list of decision records."""
    state = copy.deepcopy(initial_state)
    session = InvestigationSession(store, state)
    records = []
    evidence_steps = 0
    trajectory_id = f"{state.case_id}::{variant}"

    for decision_step in range(MAX_TOTAL_STEPS):
        mask = get_action_mask(state)
        eligible = [a for a, ok in mask.items() if ok]
        decision = policy.select_action(state, mask)
        action = decision["action"]
        if not mask.get(action):
            raise RuntimeError(f"Policy proposed ineligible action {action} in {trajectory_id}")

        pre_state = compact_state(state)
        simulate = None
        if action not in WORKFLOW_ACTIONS and fail_at_evidence_step is not None \
                and evidence_steps == fail_at_evidence_step:
            simulate = "schema_validation_error"

        result = session.execute(action, simulate_failure=simulate)
        if action not in WORKFLOW_ACTIONS:
            evidence_steps += 1

        records.append({
            "trajectory_id": trajectory_id,
            "case_id": state.case_id,
            "variant": variant,
            "decision_step": decision_step,
            "state_before_action": pre_state,
            "eligible_actions": eligible,
            "masked_action_reasons": get_mask_reasons(copy.deepcopy(_state_from(pre_state))),
            "observed_faa_action": None,
            "proposed_action": action,
            "action_taken": action,  # legacy trajectory_loader field
            "alternative_acceptable_actions": decision.get("alternatives", []),
            "question": decision.get("question"),
            "question_text": decision.get("question_text"),
            "question_priority": decision.get("priority"),
            "is_followup_query": decision.get("is_followup", False),
            "rationale": decision.get("rationale"),
            "stop_reasons": decision.get("stop_reasons"),
            "supporting_evidence": _supporting_evidence(_state_from(pre_state), decision),
            "source_record_refs": list(pre_state["evidence_record_refs"])[-30:],
            "label_generation_method": METHOD_FAILURE if fail_at_evidence_step is not None else METHOD_MAIN,
            "review_status": REVIEW_STATUS_PROVISIONAL,
            "human_approved_action": None,
            # Post-action annotations: evaluation only, NEVER model input.
            "post_action": {
                "execution_status": result.get("execution_status"),
                "returned_record_count": result.get("returned_record_count"),
                "new_record_count": len(result.get("new_record_ids", []) or []),
                "simulated_failure": simulate,
            },
        })
        if action in WORKFLOW_ACTIONS:
            break
    return records


def _state_from(d):
    from .state_schema import CaseState
    return CaseState(**copy.deepcopy(d))


def generate_case(store, initial_state, include_failure_variant: bool = True):
    main = run_trajectory(store, initial_state, "main")
    out = [main]
    n_evidence = sum(1 for r in main if r["proposed_action"] not in WORKFLOW_ACTIONS)
    if include_failure_variant and n_evidence >= 3:
        # Second evidence action fails (schema/validation error, cf. FAA ALT0000007).
        out.append(run_trajectory(store, initial_state, "tool_failure", fail_at_evidence_step=1))
    return out


# ----------------------------------------------------------------------
# Observed FAA run ALT0000003 (v3.1.5, run 2a7a591e6118) replay.
# Observed actions are post-hoc mappings from the handoff document; they are
# stored separately and are NOT training labels.
FAA_ALT0000003 = {
    "alert_id": "ALT0000003",
    "run_id": "2a7a591e6118",
    "faa_version": "3.1.5",
    "final_detective_decision": "inconclusive; low confidence; human review required",
    "steps": [
        {"observed_action": "CHECK_DEVICE_HISTORY",
         "observed_lead": "Check whether the device in session S00142471 has an earlier First_seen / device history.",
         "observed_tables": ["Network_Sessions", "Customer_Device"], "observed_rows": 0,
         "observed_scope": "24h before 2026-10-02 07:18:30 (scope defect: Customer_Device.First_seen bounded)",
         "observed_decision": "CONTINUE"},
        {"observed_action": "CHECK_AUTHENTICATION_LOGS",
         "observed_lead": "Inspect Authentication_Logs for the session linked to TX000114005.",
         "observed_tables": ["Authentication_Logs", "Network_Sessions"],
         "observed_record_ids": ["AUTH00155857", "AUTH00155858", "S00142471"],
         "observed_scope": "24h", "observed_decision": "CONTINUE"},
        {"observed_action": "CHECK_DEVICE_HISTORY",
         "observed_lead": "Query Network_Sessions for all sessions on D0003295 across the account lifecycle.",
         "observed_tables": ["Network_Sessions"], "observed_record_ids": ["S00142471", "S00142470"],
         "observed_scope": "requested all-lifecycle; applied 24h (scope mismatch)",
         "observed_decision": "CONTINUE"},
        {"observed_action": "CHECK_DEVICE_HISTORY",
         "observed_lead": "Repeat of step 3 lead.", "observed_tables": ["Network_Sessions"],
         "observed_record_ids": ["S00142471", "S00142470"], "observed_scope": "24h",
         "observed_decision": "CONTINUE", "annotation": "redundant / no new source ids"},
        {"observed_action": "CHECK_DEVICE_HISTORY",
         "observed_lead": "Repeat of step 3 lead; analysis then emitted STOP.",
         "observed_tables": ["Network_Sessions"], "observed_record_ids": ["S00142471", "S00142470"],
         "observed_scope": "24h", "observed_decision": "STOP",
         "annotation": "redundant; STOP not an approved optimal stop"},
    ],
}


def replay_faa_alt0000003(store, initial_state):
    """Replay the observed FAA action sequence through the CyFinX executor
    and record, for each observed pre-action state, what the reference
    policy proposes and whether the FAA action was redundant here."""
    state = copy.deepcopy(initial_state)
    session = InvestigationSession(store, state)
    rows = []
    for i, step in enumerate(FAA_ALT0000003["steps"]):
        mask = get_action_mask(state)
        decision = policy.select_action(state, mask)
        observed = step["observed_action"]
        redundant = not mask.get(observed, False)
        rows.append({
            "trajectory_id": f"{state.case_id}::faa_observed_{FAA_ALT0000003['run_id']}",
            "case_id": state.case_id,
            "alert_id": FAA_ALT0000003["alert_id"],
            "decision_step": i,
            "state_before_action": compact_state(state),
            "eligible_actions": [a for a, ok in mask.items() if ok],
            "observed_faa_action": observed,
            "observed_faa_details": step,
            "observed_action_redundant_in_cyfinx_executor": redundant,
            "reference_policy_proposal": decision["action"],
            "reference_policy_rationale": decision["rationale"],
            "label_generation_method": "observed_faa_v3.1.5_post_hoc_mapping",
            "review_status": REVIEW_STATUS_OBSERVED,
            "human_approved_action": None,
        })
        if not redundant:
            session.execute(observed)
    return rows
