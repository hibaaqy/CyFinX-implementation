"""Investigation session: executes actions and updates the case state.

Shared by the trajectory generator, closed-loop evaluation and the
Streamlit demo so that exactly the same state-update code is used for
training data, evaluation and runtime inference.
"""
from __future__ import annotations

import copy

from .action_masking import get_action_mask, is_redundant
from .actions import EVIDENCE_ACTIONS, WORKFLOW_ACTIONS
from . import reference_policy as policy


class InvestigationSession:
    def __init__(self, store, state, available_tools=None, failure_plan=None):
        self.store = store
        self.state = state
        self.available_tools = available_tools
        # {action: "transient" | "persistent"}: simulated tool failures.
        # transient = first attempt fails, retry succeeds; persistent = both fail.
        self.failure_plan = dict(failure_plan or {})
        if not state.open_questions and not state.resolved_questions and not state.query_log:
            policy.initialise_questions(state)

    # ------------------------------------------------------------------
    def mask(self):
        return get_action_mask(self.state, self.available_tools)

    def snapshot(self):
        return copy.deepcopy(self.state)

    def execute(self, action: str, simulate_failure: str | None = None) -> dict:
        """Execute an evidence or workflow action and update the state.

        simulate_failure: if given (e.g. "schema_validation_error"), the
        evidence action is recorded as failed without retrieving records
        (used for the documented tool-failure trajectory variant, modelled
        on FAA run ALT0000007).
        """
        state = self.state
        if action in WORKFLOW_ACTIONS:
            if not self.mask().get(action):
                raise ValueError(f"Workflow action not permitted now: {action}")
            state.status = (
                "awaiting_human_review" if action == "RECOMMEND_HUMAN_REVIEW" else "completed"
            )
            return {"action": action, "execution_status": "workflow", "status": state.status}

        if action not in EVIDENCE_ACTIONS:
            raise ValueError(f"Unknown action {action}")
        if is_redundant(state, action):
            raise ValueError(f"Redundant identical query refused: {action}")
        if not self.mask().get(action):
            raise ValueError(f"Action not eligible: {action}")

        is_retry = action in state.failed_actions and action in state.retry_available
        is_followup = action in state.completed_actions
        scope = self.store.followup_scope_for(action) if is_followup else "default"
        plan = self.failure_plan.get(action)
        if simulate_failure is None and plan and not is_followup:
            if plan == "persistent" or (plan == "transient" and not is_retry):
                simulate_failure = "schema_validation_error"

        if simulate_failure:
            result = {"action": action, "execution_status": simulate_failure,
                      "requested_scope": scope, "applied_scope": None,
                      "returned_record_count": 0, "source_record_ids": [], "records": [],
                      "signals": {}, "findings": []}
            success = False
        else:
            result = self.store.execute(state, action, scope)
            success = result.get("execution_status") in ("success", "no_records")

        ids = result.get("source_record_ids", []) or []
        known = set(state.evidence_record_refs)
        new_ids = [i for i in ids if i not in known]
        state.update_after_action(action, result, success=success, scope=scope)
        if not success and not is_retry and not is_followup and action not in state.retry_available:
            state.retry_available.append(action)   # one retry with re-validated request
        state.evidence_record_refs.extend(new_ids)
        state.query_log.append({
            "step": state.step_count,
            "action": action,
            "scope": scope,
            "is_followup": is_followup,
            "is_retry": is_retry,
            "execution_status": result.get("execution_status"),
            "returned_record_count": result.get("returned_record_count", 0),
            "new_record_count": len(new_ids),
            "source_record_ids": ids[:200],
        })
        policy.apply_evidence(state, action, result, success)
        result["new_record_ids"] = new_ids
        return result
