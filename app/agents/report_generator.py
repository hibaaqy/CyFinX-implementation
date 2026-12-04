"""Two-stage Report-Generating Agent (RGA) with traceable evidence selection."""

import json
import re

from app.utils.evidence_references import extract_record_identifiers
from app.utils.evidence_provenance import build_provenance_index
from app.utils.evidence_summary import summarize_for_prompt
from app.utils.model_output import generate_validated_json, generate_with_stage
from app.utils.evidence_boundary import BOUNDARY_COLUMNS as TIME_COLUMNS
from app.utils.fact_calculations import (
    compute_deterministic_facts,
    compact_deterministic_facts,
)
from app.utils.report_claim_verifier import (
    verify_report_claims,
    redact_unsupported_sentences,
)

_CONFIDENCE_ORDER = ("low", "medium", "high")
_MANIFEST_PROMPT_ITEMS = 10
_MANIFEST_PROMPT_STRING = 200
_CASE_IDENTIFIER = re.compile(
    r"\b(?:ALT|TX|C|D|S|AUTH|BIO|CD|KYC|CMP|CASE|AG|BEN)\d{3,}\b",
    flags=re.IGNORECASE,
)


def _identifier_tokens(value):
    """Extract identifier-shaped tokens from structured case/evidence data."""
    text = json.dumps(value, ensure_ascii=False, default=str)
    return {token.upper() for token in _CASE_IDENTIFIER.findall(text)}


def _contains_all_time_claim(text):
    return bool(re.search(
        r"\b(?:all\s+time|all\s+history|entire\s+history|ever\s+existed|"
        r"across\s+all\s+time(?:\s+windows)?)\b",
        str(text or ""),
        flags=re.IGNORECASE,
    ))


def _bound_payload(value, max_items=_MANIFEST_PROMPT_ITEMS,
                   max_string=_MANIFEST_PROMPT_STRING):
    """Prompt copy of a payload: long row sets become full-data summaries
    plus representative rows (the verbatim payload is kept in the manifest)."""
    summary, _ = summarize_for_prompt(
        value, max_rows=max_items, representative=6,
        max_scalars=max_items, max_string=max_string,
    )
    return summary


def _lower_confidence(left, right):
    return _CONFIDENCE_ORDER[min(
        _CONFIDENCE_ORDER.index(left), _CONFIDENCE_ORDER.index(right)
    )]


def collect_faa_findings(investigation_steps):
    """Flatten FAA Analysis findings with their step number (deterministic)."""
    findings = []
    for step in investigation_steps:
        for item in step.get("analysis", {}).get("new_findings", []) or []:
            if isinstance(item, dict) and item.get("finding"):
                findings.append({
                    "step_number": step.get("step_number"),
                    "finding": item.get("finding"),
                    "kind": item.get("kind", "unlabelled"),
                    "direction": item.get("direction", "neutral_unresolved"),
                    "evidence_refs": list(item.get("evidence_refs", []) or []),
                    "interpretation_caution": item.get("interpretation_caution"),
                })
    return findings


def collect_open_questions(investigation_steps):
    """Final-step unresolved questions first, then still-unlisted earlier ones."""
    ordered = []
    for step in reversed(investigation_steps):
        for question in step.get("analysis", {}).get("unresolved_questions", []) or []:
            if isinstance(question, str) and question.strip() and question not in ordered:
                ordered.append(question.strip())
    return ordered


def collect_limitations(investigation_steps):
    ordered = []
    for step in investigation_steps:
        for item in step.get("analysis", {}).get("limitations", []) or []:
            if isinstance(item, str) and item.strip() and item not in ordered:
                ordered.append(item.strip())
    return ordered


def calibrate_confidence(proposed, investigation_steps, rga_limitations=(),
                         rga_questions=()):
    """Cap the RGA's proposed confidence by what the evidence can support.

    Caps (never raises confidence):
    * no fraud- or legitimacy-supporting finding -> at most low;
    * findings in both directions (contradictory evidence) -> at most medium;
    * any open question or material limitation -> at most medium.
    """
    proposed = str(proposed or "low").strip().lower()
    if proposed not in _CONFIDENCE_ORDER:
        proposed = "low"
    findings = collect_faa_findings(investigation_steps)
    directions = {item["direction"] for item in findings}
    has_fraud = "fraud_supporting" in directions
    has_legit = "legitimate_supporting" in directions
    open_questions = collect_open_questions(investigation_steps) + list(rga_questions)
    limitations = collect_limitations(investigation_steps) + list(rga_limitations)

    cap, reasons = "high", []
    if not (has_fraud or has_legit):
        cap = "low"
        reasons.append("no directional (fraud- or legitimacy-supporting) finding")
    else:
        if has_fraud and has_legit:
            cap = _lower_confidence(cap, "medium")
            reasons.append("findings point in both directions")
        if open_questions:
            cap = _lower_confidence(cap, "medium")
            reasons.append(f"{len(open_questions)} unresolved question(s) remain")
        if limitations:
            cap = _lower_confidence(cap, "medium")
            reasons.append(f"{len(limitations)} evidence limitation(s) recorded")
    final = _lower_confidence(proposed, cap)
    return final, {
        "proposed": proposed,
        "cap": cap,
        "final": final,
        "capped": final != proposed,
        "reasons": reasons,
    }


class ReportGenerator:
    def __init__(self, model_client=None, *, gemma_client=None):
        if model_client is not None and gemma_client is not None:
            raise ValueError("Pass model_client only; gemma_client is a legacy alias.")
        self.model_client = model_client if model_client is not None else gemma_client
        if self.model_client is None:
            raise ValueError("A model_client is required.")
        self.gemma = self.model_client  # Backward-compatible attribute alias.
        self.last_selection = None

    @staticmethod
    def build_evidence_manifest(investigation_steps):
        """Give every collected evidence payload a stable, auditable ID.

        One manifest entry represents each top-level result returned by an
        evidence query/analysis block. The payload is preserved without
        rewriting so the concise report can quote the source evidence exactly.
        """
        manifest = []
        for step_index, step in enumerate(investigation_steps, start=1):
            evidence = step.get("evidence", {})
            if not isinstance(evidence, dict):
                evidence = {"evidence_payload": evidence}
            for evidence_index, (key, payload) in enumerate(evidence.items(), start=1):
                manifest.append({
                    "evidence_id": f"STEP_{step_index:02d}_EVIDENCE_{evidence_index:02d}",
                    "step_number": step.get("step_number", step_index),
                    "evidence_key": str(key),
                    "source_record_ids": extract_record_identifiers(payload, max_items=20),
                    "payload": payload,
                })
        return manifest

    def generate_unfiltered_report(
        self, alert, transaction, investigation_steps, evidence_manifest=None
    ):
        """Stage 1: narrate every step and append a deterministic evidence register."""
        if evidence_manifest is None:
            evidence_manifest = self.build_evidence_manifest(investigation_steps)
        step_summaries = []
        for step in investigation_steps:
            planning = step.get("planning", {})
            analysis = step.get("analysis", {})
            step_summaries.append({
                "step_number": step.get("step_number"),
                "analysis_input_source_record_ids": step.get(
                    "analysis_input_source_record_ids", []
                ),
                "analysis_input_scope": step.get("analysis_input_scope"),
                "retrieval_execution_log": step.get("retrieval_execution_log", []),
                "retrieval_request": step.get("retrieval_request"),
                "planning": {
                    "selected_lead": planning.get("selected_lead"),
                    "reason": planning.get("reason"),
                    "evidence_refs": planning.get("evidence_refs", []),
                },
                "analysis": {
                    "integrated_assessment": analysis.get("integrated_assessment"),
                    "new_findings": [
                        {
                            "finding": item.get("finding"),
                            "kind": item.get("kind"),
                            "direction": item.get("direction"),
                            "evidence_refs": item.get("evidence_refs", []),
                        }
                        for item in analysis.get("new_findings", []) or []
                        if isinstance(item, dict)
                    ],
                    "unresolved_questions": analysis.get("unresolved_questions", []),
                    "limitations": analysis.get("limitations", []),
                    "investigation_decision": analysis.get("investigation_decision"),
                    "decision_reason": analysis.get("decision_reason"),
                },
            })
        # The verbatim register is appended below; the model receives a
        # bounded copy so the same payloads are not paid for twice in full.
        deterministic_facts = compute_deterministic_facts(investigation_steps)
        context = {
            "alert": alert,
            "transaction": transaction,
            "investigation_steps": step_summaries,
            "python_computed_facts": compact_deterministic_facts(deterministic_facts),
            "evidence_manifest": [
                {
                    "evidence_id": item["evidence_id"],
                    "step_number": item["step_number"],
                    "evidence_key": item["evidence_key"],
                    "source_record_ids": item.get("source_record_ids", []),
                    "payload": _bound_payload(item["payload"]),
                }
                for item in evidence_manifest
            ],
        }
        prompt = f"""
You are the Report-Generating Agent (RGA) in the FAA framework.

TASK: Produce the unfiltered, step-by-step investigation report from the
supplied case-time evidence. Preserve the order of investigation steps.

IMPORTANT v3.2.0 STEP ORDER: each step's combined FAA assessment is generated
BEFORE that step's attached retrieval request executes. Therefore
analysis_input_source_record_ids identifies exactly what the FAA could see
when it wrote that step's findings. The evidence payload attached to the same
step was retrieved AFTER that assessment and becomes available to the NEXT
step. Do not attribute newly retrieved rows to the same step's analysis.
If an attached retrieval was not subsequently analysed, state that it was
retrieved but not assessed by a later FAA step.

For each step use this structure:
- **Step N:** lead
  - **Observations:** facts directly shown by retrieved rows [source IDs]
  - **Interpretations:** inferences, labelled as such [source IDs]
  - **Unresolved / limitations:** open questions and missing data

Use exact source record IDs (source_record_ids / finding evidence_refs) only.
Cite 1-5 IDs that directly support a statement. Never cite Case_ID,
Customer_ID, Receiver_ID or Beneficiary_customer_ID, timestamps, amounts or
field names. Do not invent records, relationships, queries or conclusions.
Keep contradictory findings visible; do not resolve them by omission. Never
drop an unresolved question or limitation. Successful MPIN/OTP/biometric
authentication is not by itself proof of legitimacy. An FAA "stop" means no
further useful evidence was available, not that the case is resolved. Do not
make the Detective Agent's final fraudulent/legitimate decision.
Treat the retrieval execution log as authoritative: say a query returned no
records only when its status is `executed_empty` or `reused_cached_empty`.
A failed or absent query is a retrieval limitation, not a zero-row result.

The application appends the complete evidence manifest verbatim after your
narrative. Do not recreate, omit or modify that register. Keep the narrative
concise and factual. Do not calculate numeric amounts, counts or time gaps
yourself; use only the Python-computed facts supplied in the investigation data.
If a fact is not present there, state that it is not established.

INVESTIGATION DATA:
{json.dumps(context, ensure_ascii=False, separators=(",", ":"), default=str)}
""".strip()
        narrative = generate_with_stage(
            self.model_client,
            "RGA Stage 1 - unfiltered report",
            prompt,
            max_new_tokens=1100,
        ).strip()
        if not narrative:
            raise ValueError("RGA Stage 1 returned an empty report.")

        claim_issues = verify_report_claims(
            narrative, deterministic_facts
        )
        narrative, claim_notes = redact_unsupported_sentences(
            narrative, claim_issues
        )
        if claim_notes:
            narrative += (
                "\n\n## Automated Numerical Claim Verification\n\n"
                + "\n".join(f"- {note}" for note in claim_notes)
            )

        register = json.dumps(
            evidence_manifest, indent=2, ensure_ascii=False, default=str
        )
        return (
            narrative
            + "\n\n## Complete Evidence Register\n\n"
            + "```json\n"
            + register
            + "\n```"
        )

    def generate_final_report(self, unfiltered_report, evidence_manifest,
                              investigation_steps=None, provenance=None,
                              case_context=None):
        """Stage 2: select evidence IDs; the application inserts source payloads."""
        valid_ids = [item["evidence_id"] for item in evidence_manifest]
        # Stage 1 appends the manifest for human audit. Stage 2 receives the
        # narrative and manifest separately, avoiding sending the same payload
        # twice to Qwen.
        unfiltered_narrative = unfiltered_report.split(
            "\n\n## Complete Evidence Register", 1
        )[0]
        compact_manifest = [
            {
                "evidence_id": item["evidence_id"],
                "step_number": item["step_number"],
                "evidence_key": item["evidence_key"],
                "source_record_ids": item.get("source_record_ids", []),
                "payload": _bound_payload(item["payload"]),
            }
            for item in evidence_manifest
        ]
        open_questions = collect_open_questions(investigation_steps or [])
        limitations = collect_limitations(investigation_steps or [])
        contract = """
You are the Report-Generating Agent (RGA) in the FAA framework.

TASK: Produce a concise structured final investigation report. Summarize what
the case-time evidence supports, how confident that assessment is, which
evidence matters, what limitations remain and what is unresolved. This is an
evidence assessment, NOT the Detective Agent's fraudulent/legitimate decision.

Rules:
- Distinguish observations from interpretations; never present an allegation
  or hypothesis as fact. Keep contradictory evidence visible.
- Successful MPIN/OTP/biometric authentication alone is not legitimacy
  evidence; missing data is not fraud evidence.
- Keep every FAA unresolved question and limitation unless the evidence
  clearly resolves it.
- Confidence: "high" only when the evidence is consistent and nothing
  material is unresolved; "medium" when material questions/limitations or
  contradictions remain; "low" when the evidence is inconclusive.
- Select only evidence IDs from VALID EVIDENCE IDS (1-6 material items).
  Every directional ID must also be in selected_evidence_ids.
- Preserve every case/source identifier exactly as supplied. Never shorten,
  reformat, or invent Device_ID, Customer_ID, Transaction_ID or Alert_ID values.
- Do not claim a device/table has no records across all history when the
  evidence payload shows a bounded time_window_applied.
- A zero-row claim is permitted only for a query whose execution_status is
  `executed_empty` or `reused_cached_empty`; missing/failed operations are not
  evidence that the table contains no matching records.
- Do not calculate numeric amounts, maxima, totals, counts or time gaps
  yourself. Use only the Python-computed facts supplied below. If a requested
  number is absent from those facts, state that it is not established.

Return ONLY valid JSON with exactly these fields:
{
  "executive_summary": "Concise evidence-grounded conclusion (<=90 words)",
  "confidence": "low, medium, or high",
  "selected_evidence_ids": ["STEP_01_EVIDENCE_01"],
  "fraud_supporting_evidence_ids": [],
  "legitimacy_supporting_evidence_ids": [],
  "material_limitations": ["Evidence-grounded limitation"],
  "unresolved_questions": ["Specific unresolved question"]
}
""".strip()
        deterministic_facts = compute_deterministic_facts(
            investigation_steps or []
        )
        prompt = f"""
{contract}

PYTHON-COMPUTED FACTS (authoritative; do not recalculate):
{json.dumps(compact_deterministic_facts(deterministic_facts), ensure_ascii=False, separators=(",", ":"), default=str)}

VALID EVIDENCE IDS:
{json.dumps(valid_ids, ensure_ascii=False, separators=(",", ":"))}

FAA OPEN QUESTIONS: {json.dumps(open_questions, ensure_ascii=False)}
FAA LIMITATIONS: {json.dumps(limitations, ensure_ascii=False)}
AUTHORITATIVE CASE IDENTIFIERS: {json.dumps(case_context or {}, ensure_ascii=False, default=str)}

UNFILTERED INVESTIGATION NARRATIVE:
{unfiltered_narrative}

EVIDENCE MANIFEST (source payloads are authoritative; long lists shortened):
{json.dumps(compact_manifest, ensure_ascii=False, separators=(",", ":"), default=str)}
""".strip()

        selection, info = generate_validated_json(
            self.model_client,
            "RGA Stage 2 - evidence selection",
            prompt,
            max_new_tokens=700,
            normalizer=lambda value: self._normalize_selection(
                value, valid_ids, provenance=provenance,
                evidence_manifest=evidence_manifest,
            ),
            validator=lambda value: self._validate_selection(value, valid_ids),
            output_contract=contract,
            repair_context="VALID EVIDENCE IDS: " + json.dumps(valid_ids),
        )
        selection = self._validate_selection(selection, valid_ids)

        selection = self._guard_executive_summary(
            selection,
            evidence_manifest,
            investigation_steps or [],
            case_context or {},
        )
        numeric_issues = verify_report_claims(
            selection.get("executive_summary", ""),
            deterministic_facts,
        )
        if numeric_issues:
            selection["executive_summary"] = (
                "The generated executive summary contained a numerical amount "
                "or time-gap claim that could not be reconciled with the "
                "Python-computed facts. The unsupported claim has been withheld. "
                "The retrieved evidence, limitations and unresolved questions "
                "remain available in the detailed report. This summary does not "
                "establish a fraud or legitimacy conclusion."
            )
            selection.setdefault("report_validation_notes", []).extend(
                f"Withheld unsupported {issue['kind']} claim: {issue['claim']}."
                for issue in numeric_issues
            )
            selection["confidence"] = "low"

        # Deterministically carry FAA questions/limitations forward so the
        # final report cannot silently drop them.
        selection["faa_open_questions"] = [
            q for q in open_questions if q not in selection["unresolved_questions"]
        ]
        selection["faa_limitations"] = [
            item for item in limitations if item not in selection["material_limitations"]
        ]
        final_confidence, calibration = calibrate_confidence(
            selection["confidence"],
            investigation_steps or [],
            rga_limitations=selection["material_limitations"],
            rga_questions=selection["unresolved_questions"],
        )
        selection["confidence"] = final_confidence
        selection["confidence_calibration"] = calibration
        selection["json_generation"] = info
        self.last_selection = selection
        return self._render_final_report(
            selection, evidence_manifest,
            faa_findings=collect_faa_findings(investigation_steps or []),
        )

    @staticmethod
    def _guard_executive_summary(selection, evidence_manifest,
                                 investigation_steps, case_context):
        """Prevent unsupported identifiers and all-history claims in the summary."""
        summary = selection.get("executive_summary", "")
        source_context = {
            "case": case_context,
            "evidence_manifest": [
                {
                    "evidence_id": item.get("evidence_id"),
                    "payload": item.get("payload"),
                }
                for item in evidence_manifest
            ],
        }
        known_ids = _identifier_tokens(source_context)
        lead_ids = _identifier_tokens([
            (step.get("planning") or {}).get("selected_lead")
            for step in investigation_steps
        ])
        summary_ids = _identifier_tokens(summary)
        unknown_ids = summary_ids - known_ids
        notes = []

        def iter_query_payloads(value):
            if isinstance(value, dict):
                if isinstance(value.get("table"), str) and (
                    isinstance(value.get("rows"), list)
                    or isinstance(value.get("results"), list)
                ):
                    yield value
                else:
                    for child in value.values():
                        yield from iter_query_payloads(child)
            elif isinstance(value, list):
                for child in value:
                    yield from iter_query_payloads(child)

        bounded_empty = []
        unbounded_empty_keys = set()
        unbounded_nonempty_keys = set()
        for step in investigation_steps:
            request = step.get("retrieval_request") or {}
            queries = request.get("queries", []) if isinstance(request, dict) else []
            query_by_name = {
                query.get("name"): query for query in queries
                if isinstance(query, dict) and query.get("name")
            }
            for payload in iter_query_payloads(step.get("evidence", {})):
                table = payload.get("table", "the queried table")
                query = query_by_name.get(payload.get("query_name"), {})
                time_column = TIME_COLUMNS.get(table)
                filters = query.get("filters", []) if isinstance(query, dict) else []
                explicit_time_filter = bool(time_column and any(
                    isinstance(item, dict) and item.get("column") == time_column
                    for item in filters
                ))
                restricted = bool(
                    payload.get("time_window_applied")
                    or (isinstance(query, dict) and query.get("time_window"))
                    or explicit_time_filter
                )
                device_id = None
                if isinstance(filters, list):
                    for item in filters:
                        if isinstance(item, dict) and item.get("column") == "Device_ID":
                            device_id = str(item.get("value"))
                            break
                scope_key = (table, device_id)
                rows = payload.get("rows")
                is_empty = (
                    payload.get("returned_records") == 0
                    or (isinstance(rows, list) and not rows)
                )
                if restricted and is_empty:
                    bounded_empty.append((table, payload.get("time_window_applied") or {} , scope_key))
                elif not restricted:
                    if is_empty:
                        unbounded_empty_keys.add(scope_key)
                    else:
                        unbounded_nonempty_keys.add(scope_key)

        unresolved_bounded_empty = [
            (table, window, key) for table, window, key in bounded_empty
            if key not in unbounded_empty_keys
        ]
        summary_tables = {
            str((item.get("payload") or {}).get("table"))
            for item in evidence_manifest
            if isinstance(item.get("payload"), dict)
            and (item.get("payload") or {}).get("table")
            and re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(str((item.get('payload') or {}).get('table')))}(?![A-Za-z0-9_])",
                summary,
                flags=re.IGNORECASE,
            )
        }
        if summary_tables:
            unresolved_bounded_empty = [
                item for item in unresolved_bounded_empty if item[0] in summary_tables
            ]
            relevant_unbounded_nonempty = {
                key for key in unbounded_nonempty_keys if key[0] in summary_tables
            }
        else:
            relevant_unbounded_nonempty = unbounded_nonempty_keys
        overclaims_history = bool(
            _contains_all_time_claim(summary)
            and (unresolved_bounded_empty or relevant_unbounded_nonempty)
        )
        if unknown_ids or overclaims_history:
            tables = sorted({str(table) for table, _, _ in unresolved_bounded_empty})
            if not tables and relevant_unbounded_nonempty:
                tables = sorted({str(table) for table, _ in relevant_unbounded_nonempty})
            table_text = ", ".join(tables) if tables else "the queried source tables"
            device_ids = sorted({
                value for value in known_ids
                if re.fullmatch(r"D\d{3,}", value)
            })
            lead_device_ids = sorted({
                value for value in lead_ids
                if re.fullmatch(r"D\d{3,}", value)
            })
            if len(device_ids) == 1:
                device_text = f" for Device_ID {device_ids[0]}"
            elif not device_ids and len(lead_device_ids) == 1:
                device_text = (
                    f" for the lead-referenced Device_ID {lead_device_ids[0]} "
                    "(not independently verified by a retrieved device-link row)"
                )
            else:
                device_text = ""
            if unresolved_bounded_empty:
                windows = [window for _, window, _ in unresolved_bounded_empty]
                hours = sorted({
                    window.get("hours_before") for window in windows
                    if isinstance(window.get("hours_before"), (int, float))
                })
                if len(hours) == 1:
                    scope_text = f"the recorded {hours[0]:g}-hour pre-alert window"
                else:
                    scope_text = "the recorded pre-alert time window(s)"
                summary = (
                    f"The {table_text} query{device_text} returned no matching "
                    f"records within {scope_text}. Because the empty result is "
                    "time-bounded, this investigation does not establish whether "
                    "older matching records exist. Device sharing and IP "
                    "convergence therefore remain unresolved. The available "
                    "evidence does not support a fraud or legitimacy conclusion."
                )
            elif relevant_unbounded_nonempty and overclaims_history:
                summary = (
                    f"The {table_text} query returned matching records, so the "
                    "claim that no records exist across all history is not "
                    "supported by the retrieved evidence. The case remains "
                    "unresolved and requires review of the returned records."
                )
            else:
                summary = (
                    f"The investigation contains an identifier or factual claim "
                    f"that could not be verified against the case evidence for "
                    f"{table_text}{device_text}. The claim has been withheld. "
                    "The case remains unresolved and requires human review."
                )
            notes.append(
                "Replaced the model-generated executive summary because it "
                "contained an unverified identifier or an unsupported all-history claim."
            )
            selection["confidence"] = "low"

        selection["executive_summary"] = summary
        if notes:
            selection["report_validation_notes"] = notes
        return selection

    @staticmethod
    def _normalize_selection(selection, valid_ids, provenance=None,
                             evidence_manifest=None):
        """Deterministic clean-up that never adds model-unsupported content.

        With ``provenance``, an evidence item may stay in
        legitimacy_supporting_evidence_ids only if it contains an independent
        source record (not only authentication events and/or the alert's own
        records), and, for identity-reverification alerts, a KYC record. Other
        items stay selected but lose the legitimacy label.
        """
        notes = []
        if not isinstance(selection, dict):
            return selection, notes
        required = {
            "executive_summary", "confidence", "selected_evidence_ids",
            "fraud_supporting_evidence_ids", "legitimacy_supporting_evidence_ids",
            "material_limitations", "unresolved_questions",
        }
        extra = set(selection) - required
        for key in extra:
            selection.pop(key)
        if extra:
            notes.append(f"Removed unexpected fields: {sorted(extra)}")
        for key in ("material_limitations", "unresolved_questions"):
            if selection.get(key) is None:
                selection[key] = []
            elif isinstance(selection.get(key), str):
                selection[key] = [selection[key]] if selection[key].strip() else []
        if isinstance(selection.get("confidence"), str):
            selection["confidence"] = selection["confidence"].strip().lower()
        valid = set(valid_ids)
        empty_evidence_ids = set()
        for item in evidence_manifest or []:
            payload = item.get("payload") or {}
            if not isinstance(payload, dict):
                continue
            rows = payload.get("rows")
            if (
                payload.get("returned_records") == 0
                or (isinstance(rows, list) and not rows)
            ):
                empty_evidence_ids.add(item.get("evidence_id"))
        for key in (
            "selected_evidence_ids", "fraud_supporting_evidence_ids",
            "legitimacy_supporting_evidence_ids",
        ):
            values = selection.get(key)
            if values is None:
                selection[key] = values = []
            if isinstance(values, list):
                deduped = list(dict.fromkeys(
                    v.strip() for v in values if isinstance(v, str) and v.strip()
                ))
                unknown = [v for v in deduped if v not in valid]
                known = [v for v in deduped if v in valid]
                if unknown and (known or key != "selected_evidence_ids"):
                    notes.append(f"{key}: dropped unknown IDs {unknown}")
                    deduped = known
                selection[key] = deduped
        for key in ("fraud_supporting_evidence_ids", "legitimacy_supporting_evidence_ids"):
            directional_empty = [
                value for value in selection.get(key, [])
                if value in empty_evidence_ids
            ]
            if directional_empty:
                selection[key] = [
                    value for value in selection[key]
                    if value not in empty_evidence_ids
                ]
                notes.append(
                    f"Removed directional labels from empty query evidence: "
                    f"{directional_empty}"
                )
        if provenance and isinstance(selection.get("legitimacy_supporting_evidence_ids"), list):
            index = provenance.get("index", {})
            need_identity = provenance.get("requires_identity_provenance", False)
            kept, unlabelled = [], []
            for evidence_id in selection["legitimacy_supporting_evidence_ids"]:
                entry = index.get(evidence_id, {})
                independent = "independent" in entry.get("categories", [])
                identity_ok = (not need_identity) or "KYC_records" in entry.get("tables", [])
                (kept if independent and identity_ok else unlabelled).append(evidence_id)
            if unlabelled:
                selection["legitimacy_supporting_evidence_ids"] = kept
                selected_now = selection.get("selected_evidence_ids")
                if isinstance(selected_now, list):
                    for evidence_id in unlabelled:
                        if evidence_id not in selected_now:
                            selected_now.append(evidence_id)
                notes.append(
                    "legitimacy label removed (no independent/KYC provenance): "
                    f"{unlabelled}"
                )
        selected = selection.get("selected_evidence_ids")
        if isinstance(selected, list):
            for key in ("fraud_supporting_evidence_ids", "legitimacy_supporting_evidence_ids"):
                for value in selection.get(key) or []:
                    if value in valid and value not in selected:
                        selected.append(value)
                        notes.append(f"Added directional ID {value} to selected_evidence_ids")
        return selection, notes

    @staticmethod
    def _validate_selection(selection, valid_ids):
        required = {
            "executive_summary",
            "confidence",
            "selected_evidence_ids",
            "fraud_supporting_evidence_ids",
            "legitimacy_supporting_evidence_ids",
            "material_limitations",
            "unresolved_questions",
        }
        if not isinstance(selection, dict) or set(selection) != required:
            raise ValueError(
                "RGA Stage 2 must return exactly: " + ", ".join(sorted(required))
            )
        summary = selection["executive_summary"]
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("RGA executive_summary must be a non-empty string.")
        confidence = selection["confidence"]
        if not isinstance(confidence, str) or confidence.strip().lower() not in {
            "low", "medium", "high"
        }:
            raise ValueError("RGA confidence must be low, medium, or high.")

        for field in (
            "selected_evidence_ids",
            "fraud_supporting_evidence_ids",
            "legitimacy_supporting_evidence_ids",
        ):
            values = selection[field]
            if not isinstance(values, list) or not all(
                isinstance(value, str) for value in values
            ):
                raise ValueError(f"{field} must be a list of evidence IDs.")
            if len(values) != len(set(values)):
                raise ValueError(f"{field} must not contain duplicate IDs.")
            unknown = set(values) - set(valid_ids)
            if unknown:
                raise ValueError(f"{field} contains unknown IDs: {sorted(unknown)}")

        selected = set(selection["selected_evidence_ids"])
        for field in (
            "fraud_supporting_evidence_ids",
            "legitimacy_supporting_evidence_ids",
        ):
            if not set(selection[field]).issubset(selected):
                raise ValueError(f"{field} must be a subset of selected_evidence_ids.")

        if valid_ids and not selected:
            raise ValueError("RGA must select at least one evidence ID when evidence exists.")

        limitations = selection["material_limitations"]
        if not isinstance(limitations, list) or not all(
            isinstance(value, str) and value.strip() for value in limitations
        ):
            raise ValueError("material_limitations must be a list of non-empty strings.")
        unresolved = selection["unresolved_questions"]
        if not isinstance(unresolved, list) or not all(
            isinstance(value, str) and value.strip() for value in unresolved
        ):
            raise ValueError("unresolved_questions must be a list of non-empty strings.")

        return {
            **selection,
            "executive_summary": summary.strip(),
            "confidence": confidence.strip().lower(),
            "material_limitations": [value.strip() for value in limitations],
            "unresolved_questions": [value.strip() for value in unresolved],
        }

    @staticmethod
    def _render_final_report(selection, evidence_manifest, faa_findings=None):
        by_id = {item["evidence_id"]: item for item in evidence_manifest}
        selected = selection["selected_evidence_ids"]
        fraud_ids = set(selection["fraud_supporting_evidence_ids"])
        legitimate_ids = set(selection["legitimacy_supporting_evidence_ids"])
        faa_findings = faa_findings or []
        calibration = selection.get("confidence_calibration") or {}

        confidence_line = f"**Evidence confidence:** {selection['confidence'].title()}"
        if calibration.get("capped"):
            confidence_line += (
                f" (RGA proposed {calibration['proposed'].title()}; capped because "
                + "; ".join(calibration.get("reasons", [])) + ")"
            )
        lines = [
            "# Concise Final Investigation Report",
            "",
            "## Executive Summary",
            selection["executive_summary"],
            "",
            confidence_line,
            "",
        ]

        if faa_findings:
            lines.append("## FAA Findings by Direction")
            lines.append(
                "Each finding is labelled as a direct observation or an "
                "interpretation and cites the source record IDs it rests on."
            )
            labels = (
                ("fraud_supporting", "Fraud-supporting"),
                ("legitimate_supporting", "Legitimacy-supporting"),
                ("neutral_unresolved", "Neutral / unresolved"),
            )
            for direction, title in labels:
                items = [f for f in faa_findings if f["direction"] == direction]
                if not items:
                    continue
                lines.extend(["", f"### {title}"])
                for item in items:
                    refs = ", ".join(item["evidence_refs"]) or "no source ID"
                    lines.append(
                        f"- [{item['kind']}] (step {item['step_number']}) "
                        f"{item['finding']} — source IDs: {refs}"
                    )
                    if item.get("interpretation_caution"):
                        lines.append(f"  - Caution: {item['interpretation_caution']}")
            directions = {f["direction"] for f in faa_findings}
            if {"fraud_supporting", "legitimate_supporting"} <= directions:
                lines.extend([
                    "",
                    "### Contradictory Evidence",
                    "Findings point in both directions; neither set has been "
                    "discarded. The conclusion must weigh both.",
                ])
            lines.append("")

        lines.append("## Selected Evidence (source payloads preserved verbatim)")
        if not selected:
            lines.append("No evidence payloads were returned by the Information-Gathering phase.")

        for evidence_id in selected:
            item = by_id[evidence_id]
            if evidence_id in fraud_ids:
                direction = "Fraud-supporting (RGA classification)"
            elif evidence_id in legitimate_ids:
                direction = "Legitimacy-supporting (RGA classification)"
            else:
                direction = "Selected; direction not classified by RGA"
            lines.extend([
                f"### {evidence_id} — {direction}",
                f"Source key: `{item['evidence_key']}` | Step: {item['step_number']}",
                "Source record IDs: " + (
                    ", ".join(item.get("source_record_ids", []))
                    if item.get("source_record_ids") else "Not present in this payload"
                ),
                "```json",
                json.dumps(item["payload"], indent=2, ensure_ascii=False, default=str),
                "```",
                "",
            ])

        lines.extend(["## Material Limitations"])
        limitations = list(selection["material_limitations"])
        faa_limitations = selection.get("faa_limitations", [])
        if limitations or faa_limitations:
            lines.extend(f"- {item}" for item in limitations)
            lines.extend(f"- {item} (recorded by FAA Analysis)" for item in faa_limitations)
        else:
            lines.append("No additional limitations were identified.")
        lines.extend(["", "## Unresolved Questions"])
        questions = list(selection["unresolved_questions"])
        faa_questions = selection.get("faa_open_questions", [])
        if questions or faa_questions:
            lines.extend(f"- {item}" for item in questions)
            lines.extend(f"- {item} (carried forward from FAA Analysis)" for item in faa_questions)
        else:
            lines.append("No unresolved questions were identified.")
        lines.extend([
            "",
            "## Evidence Traceability Note",
            "Evidence payloads above are copied from the Information-Gathering outputs. "
            "The executive summary, finding labels and directional labels are model-generated "
            "interpretations; the source payloads take precedence if a narrative statement "
            "conflicts with them. The FAA stopping the investigation means no further useful "
            "evidence was expected, not that the case was found legitimate.",
        ])
        return "\n".join(lines)

    def generate_reports(self, alert, transaction, investigation_steps):
        deterministic_facts = compute_deterministic_facts(investigation_steps)
        evidence_manifest = self.build_evidence_manifest(investigation_steps)
        unfiltered = self.generate_unfiltered_report(
            alert,
            transaction,
            investigation_steps,
            evidence_manifest=evidence_manifest,
        )
        self.last_selection = None
        provenance = build_provenance_index(
            evidence_manifest, alert=alert, transaction=transaction
        )
        final_report = self.generate_final_report(
            unfiltered, evidence_manifest, investigation_steps=investigation_steps,
            provenance=provenance,
            case_context={"alert": alert, "transaction": transaction},
        )
        selection = self.last_selection or {}
        return {
            "unfiltered_report": unfiltered,
            "final_report": final_report,
            "evidence_manifest": evidence_manifest,
            "confidence": selection.get("confidence"),
            "confidence_calibration": selection.get("confidence_calibration"),
            "open_questions": collect_open_questions(investigation_steps),
            "limitations": collect_limitations(investigation_steps),
            "rga_json_generation": selection.get("json_generation"),
            "report_validation_notes": selection.get("report_validation_notes", []),
            "evidence_provenance": provenance,
            "deterministic_facts": deterministic_facts,
        }
