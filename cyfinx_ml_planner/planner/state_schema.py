from dataclasses import dataclass, field
from typing import Any

from .actions import EVIDENCE_ACTIONS


# Evidence actions that support ONE legitimate follow-up query with a
# different (wider) scope.  A follow-up is only eligible when the first
# query's result raised a question that the wider scope can answer, e.g.
# a bounded 24h window that returned zero rows (ALT0000002 / ALT0000003
# lesson: an empty bounded result does not prove absence of history).
FOLLOWUP_CAPABLE_ACTIONS = (
    "CHECK_AUTHENTICATION_LOGS",
    "CHECK_NETWORK_SESSIONS",
)


@dataclass
class CaseState:
    case_id: str
    case_source: str

    # Identifiers available at case creation
    customer_id: str | None = None
    transaction_id: str | None = None

    # Only information supplied by the initial alert/complaint
    intake_data: dict[str, Any] = field(default_factory=dict)

    # Evidence discovered during investigation (latest payload per action)
    evidence: dict[str, Any] = field(default_factory=dict)

    completed_actions: list[str] = field(default_factory=list)
    failed_actions: list[str] = field(default_factory=list)

    step_count: int = 0
    status: str = "new"

    # ---- Extensions (all optional, backward compatible) ----
    # Every executed query: action, scope, status, record ids, novelty.
    query_log: list[dict[str, Any]] = field(default_factory=list)
    # Source record identifiers already observed (for novelty checks).
    evidence_record_refs: list[str] = field(default_factory=list)
    # Investigative questions (codes) that are open / resolved.
    open_questions: list[str] = field(default_factory=list)
    resolved_questions: list[str] = field(default_factory=list)
    # Short factual findings derived from retrieved evidence.
    findings: list[str] = field(default_factory=list)
    # Flags meaning "evidence cannot settle this without a human".
    review_flags: list[str] = field(default_factory=list)
    # Priority (1 = most urgent) of each open investigative question.
    question_priority: dict[str, int] = field(default_factory=dict)
    # Actions for which a wider-scope follow-up is currently justified.
    followup_available: list[str] = field(default_factory=list)
    # Actions for which the follow-up has already been executed.
    followup_completed: list[str] = field(default_factory=list)
    # Failed actions that may be retried ONCE (replan with verified
    # schema, per FAA handoff guidance on ALT0000007).
    retry_available: list[str] = field(default_factory=list)
    retried_actions: list[str] = field(default_factory=list)

    def available_actions(self) -> list[str]:
        """Evidence actions that have not already been attempted."""
        attempted = set(self.completed_actions + self.failed_actions)
        return [a for a in EVIDENCE_ACTIONS if a not in attempted]

    def scopes_queried(self, action: str) -> set[str]:
        return {
            q.get("scope", "default")
            for q in self.query_log
            if q.get("action") == action
        }

    def is_followup_eligible(self, action: str) -> bool:
        return (
            action in self.followup_available
            and action not in self.followup_completed
        )

    def update_after_action(
        self,
        action: str,
        evidence_result: dict[str, Any],
        success: bool = True,
        scope: str = "default",
    ) -> None:
        """Update state after an evidence action is executed.

        A repeated action is only accepted as a legitimate follow-up:
        it must be follow-up eligible and use a scope that was not
        queried before.  Identical repeated queries raise ValueError.
        """
        if action not in EVIDENCE_ACTIONS:
            raise ValueError(f"Unknown evidence action: {action}")

        already = action in self.completed_actions or action in self.failed_actions
        is_followup = False
        is_retry = False
        if already and action in self.failed_actions and action in self.retry_available:
            is_retry = True
        elif already:
            if not self.is_followup_eligible(action):
                raise ValueError(f"Action already attempted: {action}")
            if scope in self.scopes_queried(action) or scope == "default":
                raise ValueError(
                    f"Identical repeated query for {action} (scope={scope})"
                )
            is_followup = True

        if is_retry:
            self.retry_available.remove(action)
            self.retried_actions.append(action)
            if success:
                self.failed_actions.remove(action)
                self.completed_actions.append(action)
                self.evidence[action] = evidence_result
        elif success:
            if not is_followup:
                self.completed_actions.append(action)
            self.evidence[action] = evidence_result
        elif not is_followup:
            self.failed_actions.append(action)

        if is_followup:
            self.followup_completed.append(action)
            if action in self.followup_available:
                self.followup_available.remove(action)

        self.step_count += 1
        self.status = "investigating"

    def to_dict(self) -> dict[str, Any]:
        """Convert the state to a serializable dictionary."""
        from dataclasses import asdict
        return asdict(self)
