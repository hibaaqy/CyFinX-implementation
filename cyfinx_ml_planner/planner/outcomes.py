"""Resolved-outcome sources for OFFLINE label generation.

In a bank, the planner learns from historically RESOLVED cases (confirmed
fraud, chargebacks, analyst closures).  In this project:

* ``GroundTruthOutcomes``  - Ground_Truth.csv (synthetic resolved outcomes).
  Evaluation-only file; used for training-case labels and offline metrics.
* ``ConcludedCaseOutcomes`` - JSONL export of concluded cases, the format the
  PFIM / RAG memory (next iteration) will store.  Only records marked
  ``analyst_verified: true`` and not ``exclude_from_memory`` are used, so
  unreviewed or held-out test cases never leak into training.

Outcomes are NEVER runtime planner features.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

VALID = {"fraud", "legitimate"}


class OutcomeSource:
    name = "abstract"

    def outcome(self, case_id: str) -> str | None:  # "fraud" | "legitimate" | None
        raise NotImplementedError

    def __call__(self, case_id: str):
        return self.outcome(case_id)


class GroundTruthOutcomes(OutcomeSource):
    name = "ground_truth_csv"

    def __init__(self, path):
        with open(path, encoding="utf-8-sig", newline="") as fh:
            self._map = {
                r["Case_ID"]: ("fraud" if r["is_fraud"].strip().lower() == "yes" else "legitimate")
                for r in csv.DictReader(fh)
            }

    def outcome(self, case_id):
        return self._map.get(case_id)


class ConcludedCaseOutcomes(OutcomeSource):
    name = "concluded_cases_jsonl"

    def __init__(self, path):
        self._map = {}
        p = Path(path)
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if not rec.get("analyst_verified") or rec.get("exclude_from_memory"):
                    continue
                if rec.get("final_outcome") in VALID:
                    self._map[rec["case_id"]] = rec["final_outcome"]

    def outcome(self, case_id):
        return self._map.get(case_id)


def concluded_case_record(state, terminal_action, planner_meta, final_outcome=None,
                          analyst_verified=False, exclude_from_memory=False) -> dict:
    """PFIM/RAG-ready record of a finished investigation.

    final_outcome is filled in by the analyst / FAA Detective, never by the
    planner.  Held-out evaluation cases must set exclude_from_memory=True.
    """
    return {
        "schema": "cyfinx_concluded_case_v1",
        "case_id": state.case_id,
        "intake": state.intake_data,
        "trajectory": [
            {k: q.get(k) for k in ("step", "action", "scope", "is_followup", "is_retry",
                                   "execution_status", "returned_record_count", "new_record_count")}
            for q in state.query_log
        ],
        "evidence_record_refs": list(state.evidence_record_refs),
        "findings": list(state.findings),
        "review_flags": list(state.review_flags),
        "terminal_action": terminal_action,
        "planner": planner_meta,
        "final_outcome": final_outcome,
        "analyst_verified": bool(analyst_verified),
        "exclude_from_memory": bool(exclude_from_memory),
        "concluded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
