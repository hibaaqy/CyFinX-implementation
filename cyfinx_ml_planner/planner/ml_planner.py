"""Runtime ML Investigation Planner.

Loads a saved model bundle (model + fitted preprocessor + feature schema +
label mapping) and recommends the next action for a case state.  Output
follows the contract proposed in the FAA handoff (section 6.2): a ranked
list of permitted action IDs, never SQL and never a fraud verdict.
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib

from .action_masking import get_mask_reasons
from .compliance import compliance_status, policy_mask
from .actions import ALL_ACTIONS, WORKFLOW_ACTIONS
from .feature_extractor import extract_features
from .ml_pipeline import ID_TO_ACTION, predict_full_proba

# Safety limits (not learned): prevent endless investigations.
MAX_EVIDENCE_QUERIES = 10
MIN_TOP_SCORE = 1e-4


def load_bundle(path):
    """Load only trusted model files produced by scripts/train_models.py."""
    return joblib.load(path)


class MLPlanner:
    def __init__(self, bundle: dict, model_version: str | None = None):
        self.bundle = bundle
        self.model_name = bundle["model_name"]
        self.model_version = model_version or bundle.get("model_version", self.model_name)

    @classmethod
    def from_file(cls, path):
        b = load_bundle(path)
        return cls(b, b.get("model_version", Path(path).stem))

    def recommend(self, state, available_tools=None) -> dict:
        t0 = time.perf_counter()
        # Eligibility AND compliance floor (mandatory evidence / escalation).
        mask = policy_mask(state, available_tools)
        reasons = get_mask_reasons(state, available_tools)
        comp = compliance_status(state)
        if not mask.get("RECOMMEND_REPORT_GENERATION") and "RECOMMEND_REPORT_GENERATION" not in reasons:
            reasons["RECOMMEND_REPORT_GENERATION"] = (
                "Compliance: " + ("mandatory escalation flag " + ", ".join(comp["escalation_flags"])
                                  if comp["escalation_flags"] else
                                  "mandatory evidence outstanding/unavailable " +
                                  str(comp["outstanding_groups"] + comp["unsatisfiable_groups"]))
            )
        eligible = [a for a, ok in mask.items() if ok]
        base = {
            "case_id": state.case_id,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "feature_schema_version": self.bundle.get("feature_schema_version"),
            "eligible_actions": eligible,
            "masked_actions": reasons,
            "compliance": comp,
        }
        if not eligible:
            return {**base, "recommended_action": None, "selection_type": "no_valid_action",
                    "ranked_actions": [], "stop_recommendation": True,
                    "reason": "Case not active or no permitted action", "latency_ms": 0.0}

        proba = predict_full_proba(self.bundle, [extract_features(state)])[0]
        ranked = sorted(
            ({"action_id": ID_TO_ACTION[i], "score": float(proba[i]),
              "eligible": bool(mask.get(ID_TO_ACTION[i]))} for i in range(len(ALL_ACTIONS))),
            key=lambda r: -r["score"],
        )
        ranked_eligible = [r for r in ranked if r["eligible"]]
        raw_top = ranked[0]["action_id"]
        latency = (time.perf_counter() - t0) * 1000

        # ---- safety fallbacks (rule-based, clearly labelled)
        n_queries = len(getattr(state, "query_log", []) or [])
        fallback_reason = None
        if n_queries >= MAX_EVIDENCE_QUERIES:
            fallback_reason = f"Evidence query budget ({MAX_EVIDENCE_QUERIES}) reached"
        elif not ranked_eligible or ranked_eligible[0]["score"] < MIN_TOP_SCORE:
            fallback_reason = "No eligible action received a meaningful model score"
        if fallback_reason:
            action = "RECOMMEND_HUMAN_REVIEW" if mask.get("RECOMMEND_HUMAN_REVIEW") else eligible[0]
            return {**base, "recommended_action": action, "selection_type": "safety_fallback",
                    "reason": fallback_reason, "ranked_actions": ranked_eligible[:5],
                    "raw_model_top_action": raw_top, "raw_top_was_masked": not mask.get(raw_top),
                    "stop_recommendation": True, "latency_ms": round(latency, 3)}

        action = ranked_eligible[0]["action_id"]
        return {**base, "recommended_action": action, "selection_type": "model",
                "model_score": ranked_eligible[0]["score"],
                "ranked_actions": ranked_eligible,
                "raw_model_top_action": raw_top, "raw_top_was_masked": not mask.get(raw_top),
                "stop_recommendation": action in WORKFLOW_ACTIONS,
                "latency_ms": round(latency, 3)}
