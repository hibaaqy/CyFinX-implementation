"""Final evidence-grounded fraud assessment agent in the FAA workflow."""

import json

from app.utils.evidence_provenance import item_support
from app.utils.fact_calculations import compact_deterministic_facts
from app.utils.report_claim_verifier import (
    verify_report_claims,
    redact_unsupported_sentences,
)
from app.utils.model_output import generate_validated_json

_CONFIDENCE_ORDER = ("low", "medium", "high")


class DetectiveAgent:
    REQUIRED_FIELDS = {
        "decision",
        "reasoning",
        "fraud_supporting_evidence",
        "legitimacy_supporting_evidence",
        "limitations",
    }
    OPTIONAL_FIELDS = {"confidence", "unresolved_questions"}
    # Backward-compatible name used by earlier integrations.
    EXPECTED_FIELDS = REQUIRED_FIELDS

    MAX_TOKENS = 650

    def __init__(self, model_client=None, *, gemma_client=None):
        if model_client is not None and gemma_client is not None:
            raise ValueError("Pass model_client only; gemma_client is a legacy alias.")
        self.model_client = model_client if model_client is not None else gemma_client
        if self.model_client is None:
            raise ValueError("A model_client is required.")
        self.gemma = self.model_client

    def assess(self, final_rga_report, report_confidence=None,
               evidence_provenance=None, deterministic_facts=None):
        """Return a supported decision or abstain when evidence is insufficient.

        ``evidence_provenance`` (from ReportGenerator.generate_reports) lets the
        support for each listed evidence entry be checked structurally by the
        IDs it cites, rather than by its wording.
        """
        if not isinstance(final_rga_report, str) or not final_rga_report.strip():
            raise ValueError("A non-empty final RGA report is required.")

        contract = """
You are the Detective Agent in the FAA fraud-investigation framework.

Decide whether the investigated transaction is fraudulent, legitimate, or
inconclusive, based ONLY on the final report from the Report-Generating Agent
(RGA).

Rules:
- Weigh fraud-supporting and legitimacy-supporting evidence fairly; keep
  contradictory evidence and unresolved questions in view.
- Distinguish observed evidence from interpretation. Do not invent facts.
- Successful MPIN/OTP/biometric authentication does NOT by itself establish
  legitimacy or identify who operated the account. Missing records are not
  proof of fraud or legitimacy.
- The FAA stopping its investigation means no further useful evidence was
  available; it is not a finding that the case is legitimate.
- Your confidence must not exceed the report's evidence confidence.
- Return "inconclusive" when neither direction has verifiable supporting
  evidence, when the only apparent legitimacy support is authentication or
  the alert/transaction itself, or when the report says material evidence is
  missing. Do NOT choose "legitimate" merely because fraud is unproven.
- An inconclusive decision requires human review; it is not a third finding
  about the transaction's intent.
- In evidence lists cite the STEP evidence IDs or source record IDs from the
  report (1-5 per item); never cite Case_ID, Customer_ID or Receiver_ID.

Return ONLY one JSON object with exactly these fields:
{
  "decision": "fraudulent, legitimate, or inconclusive",
  "confidence": "low, medium, or high",
  "reasoning": "Concise explanation grounded in the report (<=90 words)",
  "fraud_supporting_evidence": ["ID: concise description"],
  "legitimacy_supporting_evidence": ["ID: concise description"],
  "unresolved_questions": ["Open question that could change the decision"],
  "limitations": ["Evidence limitation"]
}
Use an empty list when nothing applies.
""".strip()
        confidence_note = (
            f"REPORT EVIDENCE CONFIDENCE: {report_confidence}\n\n"
            if report_confidence else ""
        )
        facts_note = (
            "PYTHON-COMPUTED FACTS (authoritative; do not recalculate):\n"
            + json.dumps(
                compact_deterministic_facts(deterministic_facts or {}),
                ensure_ascii=False,
                separators=(",", ":"),
                default=str,
            )
            + "\n\n"
        )
        prompt = (
            f"{contract}\n\n{confidence_note}{facts_note}"
            f"FINAL RGA REPORT:\n{final_rga_report}"
        )

        result, info = generate_validated_json(
            self.model_client,
            "Detective Agent",
            prompt,
            max_new_tokens=self.MAX_TOKENS,
            normalizer=self._normalize_result,
            validator=self._validate_result,
            output_contract=contract,
            # A repair needs the evidence to choose from; a bounded copy of the
            # report is passed, including its explicit limitations.
            repair_context="FINAL RGA REPORT:\n" + final_rga_report,
        )
        validated = self._validate_result(result)
        numeric_issues = verify_report_claims(
            validated.get("reasoning", ""),
            deterministic_facts or {},
        )
        numeric_notes = []
        if numeric_issues:
            validated["reasoning"], numeric_notes = redact_unsupported_sentences(
                validated["reasoning"], numeric_issues
            )
            validated["decision"] = "inconclusive"
            validated["confidence"] = "low"
            validated.setdefault("limitations", []).append(
                "The Detective generated a numerical claim that could not be "
                "verified against Python-computed evidence facts."
            )
            validated.setdefault("unresolved_questions", []).append(
                "Can the unsupported numerical claim be reconciled with the source rows?"
            )

        calibrated = self._calibrate(
            validated, report_confidence, info, provenance=evidence_provenance
        )
        calibrated["numeric_claim_validation"] = {
            "passed": not bool(numeric_issues),
            "issues": numeric_issues,
            "notes": numeric_notes,
        }
        if numeric_issues:
            calibrated["needs_human_review"] = True
            calibrated["human_review_reason"] = (
                "Detective reasoning contained an unsupported numeric claim; "
                "the decision was downgraded to inconclusive."
            )
        return calibrated

    @staticmethod
    def _normalize_result(result):
        notes = []
        if not isinstance(result, dict):
            return result, notes
        for key in ("decision", "confidence"):
            if isinstance(result.get(key), str):
                result[key] = result[key].strip().lower()
        for key in ("fraud_supporting_evidence", "legitimacy_supporting_evidence",
                    "limitations", "unresolved_questions"):
            if key in result and result[key] is None:
                result[key] = []
            elif isinstance(result.get(key), str):
                result[key] = [result[key]] if result[key].strip() else []
        return result, notes

    @classmethod
    def _validate_result(cls, result):
        if not isinstance(result, dict):
            raise ValueError("Detective Agent must return a JSON object.")

        actual_fields = set(result.keys())
        missing = cls.REQUIRED_FIELDS - actual_fields
        extra = actual_fields - cls.REQUIRED_FIELDS - cls.OPTIONAL_FIELDS
        if missing or extra:
            raise ValueError(
                f"Invalid Detective Agent output fields. "
                f"Missing: {sorted(missing)}; extra: {sorted(extra)}"
            )

        decision = result["decision"]
        if not isinstance(decision, str):
            raise ValueError("Detective Agent decision must be a string.")
        decision = decision.strip().lower()
        if decision not in {"fraudulent", "legitimate", "inconclusive"}:
            raise ValueError(
                f"Invalid Detective Agent decision: {result['decision']!r}"
            )

        reasoning = result["reasoning"]
        if not isinstance(reasoning, str) or not reasoning.strip():
            raise ValueError(
                "Detective Agent must provide non-empty reasoning."
            )

        confidence = result.get("confidence")
        if confidence is not None:
            if not isinstance(confidence, str) or confidence.strip().lower() not in _CONFIDENCE_ORDER:
                raise ValueError("Detective Agent confidence must be low, medium, or high.")
            confidence = confidence.strip().lower()

        validated = {
            "decision": decision,
            "reasoning": reasoning.strip(),
        }
        if confidence is not None:
            validated["confidence"] = confidence

        for key in (
            "fraud_supporting_evidence",
            "legitimacy_supporting_evidence",
            "limitations",
            "unresolved_questions",
        ):
            if key not in result:
                if key in cls.OPTIONAL_FIELDS:
                    validated[key] = []
                    continue
            value = result[key]
            if not isinstance(value, list):
                raise ValueError(
                    f"Detective Agent field {key!r} must be a list."
                )
            if not all(isinstance(item, str) and item.strip() for item in value):
                raise ValueError(
                    f"Every item in {key!r} must be a non-empty string."
                )
            validated[key] = [item.strip() for item in value]

        return validated

    @staticmethod
    def _calibrate(result, report_confidence, info=None, provenance=None):
        """Abstain from unsupported classifications and bound confidence.

        A fraud/legitimate classification is retained only when its cited
        evidence is present and structurally appropriate. Otherwise the
        Detective returns "inconclusive" and requires human review.
        """
        warnings = []
        reasons = []
        proposed = result.get("confidence") or "low"
        cap = "high"

        def lower(level, why):
            nonlocal cap
            if _CONFIDENCE_ORDER.index(level) < _CONFIDENCE_ORDER.index(cap):
                cap = level
            reasons.append(why)

        report_level = str(report_confidence or "").strip().lower()
        if report_level in _CONFIDENCE_ORDER:
            lower(report_level, f"report evidence confidence is {report_level}")

        proposed_decision = result["decision"]
        decision = proposed_decision
        chosen = (
            result["legitimacy_supporting_evidence"] if decision == "legitimate"
            else result["fraud_supporting_evidence"] if decision == "fraudulent"
            else []
        )
        support = []
        if not chosen:
            if decision != "inconclusive":
                warnings.append(
                    f"Decision '{decision}' has no supporting evidence; the "
                    "classification was changed to inconclusive."
                )
            else:
                warnings.append(
                    "Neither fraud nor legitimacy has verifiable supporting evidence."
                )
            decision = "inconclusive"
            lower("low", "no evidence supports a directional decision")
        elif provenance:
            require_identity = bool(provenance.get("requires_identity_provenance"))
            support = [
                item_support(
                    item, provenance,
                    require_identity=require_identity and decision == "legitimate",
                )
                for item in chosen
            ]
            if not any(entry["verifiable"] for entry in support):
                warnings.append(
                    "None of the evidence listed for the decision cites an ID "
                    "present in the report's evidence; classification changed "
                    "to inconclusive."
                )
                decision = "inconclusive"
                lower("low", "supporting evidence is not traceable to report IDs")
            elif decision == "legitimate" and not any(
                entry["independent"] for entry in support
            ):
                warnings.append(
                    "Legitimacy is supported only by authentication/biometric "
                    "records and/or the alert's own records; these do not "
                    "establish who operated the account; classification changed "
                    "to inconclusive."
                )
                decision = "inconclusive"
                lower("low", "no independent provenance for legitimacy")
            elif decision == "legitimate" and not any(
                entry["supports_legitimacy"] for entry in support
            ):
                warnings.append(
                    "Identity legitimacy is asserted without a KYC_records source; "
                    "authentication success is not identity re-verification; "
                    "classification changed to inconclusive."
                )
                decision = "inconclusive"
                lower("low", "identity legitimacy lacks KYC provenance")
        if result.get("unresolved_questions"):
            lower("medium", "unresolved questions remain")

        final = _CONFIDENCE_ORDER[min(
            _CONFIDENCE_ORDER.index(proposed), _CONFIDENCE_ORDER.index(cap)
        )]
        result["proposed_decision"] = proposed_decision
        result["decision"] = decision
        result["confidence"] = final
        result["confidence_calibration"] = {
            "proposed": proposed,
            "cap": cap,
            "final": final,
            "capped": final != proposed,
            "reasons": reasons,
        }
        result["decision_warnings"] = warnings
        if support:
            result["evidence_support"] = support
        result["needs_human_review"] = final == "low" or decision == "inconclusive"
        if result["needs_human_review"]:
            why = warnings[0] if warnings else (
                "; ".join(reasons) if reasons else
                "the Detective reported low confidence in the available evidence"
            )
            result["human_review_reason"] = (
                f"Human review required for '{decision}' assessment: {why}"
            )
        else:
            result["human_review_reason"] = None
        if info is not None:
            result["json_generation"] = info
        return result
