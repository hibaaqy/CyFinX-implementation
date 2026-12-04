"""Optional FAA report-evidence quality evaluation from the paper's experiment."""

import json

from app.utils.model_output import extract_json_object, generate_with_stage


LIKERT_VALUES = {
    "strongly disagree",
    "disagree",
    "neither agree nor disagree",
    "agree",
    "strongly agree",
}


class EvidenceQualityEvaluator:
    """Rate every evidence-register item on the paper's four Likert aspects.

    This optional evaluation is not used as the FAA continue/stop rule and
    does not produce a fraud probability.
    """

    def __init__(self, model_client=None, *, gemma_client=None):
        if model_client is not None and gemma_client is not None:
            raise ValueError("Pass model_client only; gemma_client is a legacy alias.")
        self.model_client = model_client if model_client is not None else gemma_client
        if self.model_client is None:
            raise ValueError("A model_client is required.")
        self.gemma = self.model_client

    def evaluate(self, unfiltered_report, evidence_manifest=None):
        if not isinstance(unfiltered_report, str) or not unfiltered_report.strip():
            raise ValueError("A non-empty unfiltered RGA report is required.")

        manifest = list(evidence_manifest or [])
        expected_ids = [item["evidence_id"] for item in manifest]
        if len(expected_ids) != len(set(expected_ids)):
            raise ValueError("Evidence manifest contains duplicate evidence IDs.")

        if manifest:
            item_schema = '''{
      "evidence_id": "STEP_01_EVIDENCE_01",
      "evidence": "Exact evidence payload or a concise exact description",
      "impact_on_fraud_suspicion_level": "agree",
      "relevant_to_investigation_case": "strongly agree",
      "providing_new_knowledge": "agree",
      "logical_alignment": "neither agree nor disagree"
    }'''
            manifest_context = json.dumps(
                manifest, indent=2, ensure_ascii=False, default=str
            )
            completeness_rule = (
                "Return exactly one rating object for every evidence_id in the manifest, "
                "with no missing, duplicate, or unknown IDs."
            )
        else:
            item_schema = '''{
      "evidence": "Exact evidence point from the report",
      "impact_on_fraud_suspicion_level": "agree",
      "relevant_to_investigation_case": "strongly agree",
      "providing_new_knowledge": "agree",
      "logical_alignment": "neither agree nor disagree"
    }'''
            manifest_context = "No separate evidence manifest was supplied."
            completeness_rule = "Rate every distinct evidence point in the unfiltered report."

        prompt = f"""
You are evaluating the evidence quality in an FAA investigation report.

For EVERY evidence point in EVERY investigation step, provide a rating on
these four aspects using exactly one of the following Likert values:
strongly disagree, disagree, neither agree nor disagree, agree,
strongly agree.

ASPECTS:
1. impact_on_fraud_suspicion_level: Does this evidence point alter the level
   of fraud suspicion? Both fraud-supporting and legitimacy-supporting
   directions should be scored positively when they alter suspicion.
2. relevant_to_investigation_case: Is the point relevant to this case?
3. providing_new_knowledge: Does the point provide new knowledge or confirm
   previously unsupported knowledge about the case?
4. logical_alignment: Does the point logically align with the rest of the report?

Evaluate each aspect independently. Rate all evidence points, regardless of
whether they support fraud or legitimacy. Do not invent evidence or omit a point.
{completeness_rule}

Return ONLY valid JSON in this structure:
{{
  "report_evaluation": [
    {item_schema}
  ]
}}

EVIDENCE MANIFEST:
{manifest_context}

UNFILTERED INVESTIGATION REPORT:
{unfiltered_report}
""".strip()

        raw = generate_with_stage(
            self.model_client,
            "Evidence Quality Evaluation",
            prompt,
            max_new_tokens=2200,
        )
        try:
            result = self._validate_result(extract_json_object(raw), expected_ids)
        except ValueError as first_error:
            repair_prompt = f"""
Your previous evidence-quality evaluation failed validation.
Correct it and return ONLY valid JSON. Do not add commentary.

VALIDATION ERROR:
{first_error}

EXPECTED EVIDENCE IDS:
{json.dumps(expected_ids, ensure_ascii=False)}

PREVIOUS RESPONSE:
{raw}
""".strip()
            repaired = generate_with_stage(
                self.model_client,
                "Evidence Quality Evaluation JSON repair",
                repair_prompt,
                max_new_tokens=2200,
            )
            result = self._validate_result(
                extract_json_object(repaired), expected_ids
            )
        return result

    @staticmethod
    def _validate_result(result, expected_ids=None):
        if not isinstance(result, dict) or set(result) != {"report_evaluation"}:
            raise ValueError("Evaluator must return only the report_evaluation field.")
        evaluations = result.get("report_evaluation")
        if not isinstance(evaluations, list):
            raise ValueError("report_evaluation must be a list.")

        expected_ids = list(expected_ids or [])
        found_ids = []
        for item in evaluations:
            if not isinstance(item, dict):
                raise ValueError("Every report_evaluation item must be an object.")
            required = {
                "evidence",
                "impact_on_fraud_suspicion_level",
                "relevant_to_investigation_case",
                "providing_new_knowledge",
                "logical_alignment",
            }
            if expected_ids:
                required.add("evidence_id")
            if set(item) != required:
                raise ValueError(
                    "Evidence evaluation item has incorrect fields; expected "
                    f"{sorted(required)}."
                )
            if not isinstance(item["evidence"], str) or not item["evidence"].strip():
                raise ValueError("Each evaluated evidence point must have text.")
            if expected_ids:
                evidence_id = item["evidence_id"]
                if not isinstance(evidence_id, str):
                    raise ValueError("Each evaluation must include a string evidence_id.")
                found_ids.append(evidence_id)
            for key in (
                "impact_on_fraud_suspicion_level",
                "relevant_to_investigation_case",
                "providing_new_knowledge",
                "logical_alignment",
            ):
                value = item[key]
                if not isinstance(value, str) or value.strip().lower() not in LIKERT_VALUES:
                    raise ValueError(f"Invalid Likert value for {key}: {value!r}")
                item[key] = value.strip().lower()

        if expected_ids:
            if len(found_ids) != len(set(found_ids)):
                raise ValueError("Evaluation contains duplicate evidence IDs.")
            missing = set(expected_ids) - set(found_ids)
            extra = set(found_ids) - set(expected_ids)
            if missing or extra:
                raise ValueError(
                    f"Evidence evaluation is incomplete. Missing: {sorted(missing)}; "
                    f"unknown: {sorted(extra)}"
                )
        return {"report_evaluation": evaluations}
