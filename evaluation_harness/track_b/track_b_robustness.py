
"""Optional, model-agnostic robustness layer for Track B (OFF = original FAA).

Added after the first Ministral 3 8B pilot, where all 5 cases ended in errors
that were caused by output FORMAT, not by investigative reasoning:

  * code cut off at the 1,800-token limit (the model wrote 12+ queries)
  * "repaired" code preceded by an English sentence ("Here's the corrected
    Python code ...") so the FAA's parser saw prose, not Python
  * `from datetime import datetime` although `datetime` is pre-loaded in the
    sandbox (the validator rejects every import)
  * a Planning column that does not exist (Devices.Location_data) - the FAA
    raises immediately; there is no repair path for schema errors
  * Analysis said "continue" without giving the next lead - same, no repair

Fixes (applied identically to every model; recorded in run metadata):

  R1  CODE OUTPUT NORMALISATION: take the Python inside the first ``` fence
      even when prose surrounds it; drop leading prose lines; remove imports
      of modules the sandbox already provides (datetime/date/timedelta, math,
      statistics, json).
  R2  CODE LENGTH GUIDANCE: append an output-limit instruction to the
      Information-Gathering prompts (<= 6 evidence calls, <= 60 lines, code
      only) so code finishes inside the token budget.
  R3  VALIDATION-AWARE REPAIR: if a Planning JSON fails schema validation, or
      an Analysis JSON says "continue" without a lead / has an invalid
      decision, the model gets ONE repair call that states the exact error
      (and, for Planning, the exact allowed columns). This is the
      "replan with the verified schema" behaviour recommended in the FAA
      handoff for ALT0000007.

None of this touches evidence, queries, the firewall or the decision logic.
"""
from __future__ import annotations

import json
import re

PRELOADED_IMPORT_RE = re.compile(
    r"^\s*(?:from\s+datetime\s+import\s+(?:datetime|date|timedelta)"
    r"(?:\s*,\s*(?:datetime|date|timedelta))*"
    r"|import\s+(?:math|statistics|json)(?:\s*,\s*(?:math|statistics|json))*)\s*(?:#.*)?$"
)
FENCE_RE = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", re.IGNORECASE | re.DOTALL)
CODE_START_RE = re.compile(r"^\s*(?:evidence_results\b|#|[A-Za-z_][A-Za-z0-9_]*\s*(?:=|\[|\())")

CODE_GUIDANCE = (
    "\n\nOUTPUT LIMITS (strict): use at most 6 query_evidence/aggregate_evidence calls, "
    "keep the code under 60 lines, and output ONLY the Python code - no explanation "
    "before or after it and no Markdown fences. Do not write import statements: "
    "datetime, date, timedelta, math, statistics, json, pd and plt are already available."
)


def extract_code(text: str) -> str:
    if not isinstance(text, str):
        return text
    m = FENCE_RE.search(text)
    if m:
        return m.group(1).strip("\n")
    lines = text.splitlines()
    for i, line in enumerate(lines):          # drop leading prose
        if CODE_START_RE.match(line):
            return "\n".join(lines[i:]).strip("\n")
    return text


def strip_preloaded_imports(code: str):
    kept, removed = [], 0
    for line in code.splitlines():
        if PRELOADED_IMPORT_RE.match(line):
            removed += 1
            # keep indentation-valid code: replace with `pass` if it was the only
            # statement of an indented block
            indent = line[: len(line) - len(line.lstrip())]
            kept.append(f"{indent}pass  # removed import of a pre-loaded module")
        else:
            kept.append(line)
    return "\n".join(kept), removed


def normalize_code_response(text: str):
    """Return (normalised_code, list_of_actions)."""
    actions = []
    code = extract_code(text)
    if code != text:
        actions.append("extracted_code_from_prose_or_fence")
    code, removed = strip_preloaded_imports(code)
    if removed:
        actions.append("removed_preloaded_imports")
    return code, actions


class RobustClient:
    """Wraps a model client; normalises Information-Gathering code output."""

    def __init__(self, inner, code_guidance=True, normalize_code=True):
        self._inner = inner
        self.code_guidance = code_guidance
        self.normalize_code = normalize_code
        self.events = []

    def generate_with_stage(self, stage, prompt, max_new_tokens=512):
        is_code = "information-gathering" in (stage or "").lower()
        if is_code and self.code_guidance:
            prompt = prompt + CODE_GUIDANCE
            self.events.append({"stage": stage, "action": "code_guidance_appended"})
        text = self._inner.generate_with_stage(stage, prompt, max_new_tokens)
        if is_code and self.normalize_code:
            text, actions = normalize_code_response(text)
            for a in actions:
                self.events.append({"stage": stage, "action": a})
        return text

    def generate(self, prompt, max_new_tokens=512):
        return self.generate_with_stage("unspecified", prompt, max_new_tokens)

    def generate_image_with_stage(self, stage, image_path, prompt, max_new_tokens=512):
        return self._inner.generate_image_with_stage(stage, image_path, prompt, max_new_tokens)

    def generate_with_image(self, image_path, prompt, max_new_tokens=512):
        return self._inner.generate_with_image(image_path, prompt, max_new_tokens)

    def __getattr__(self, name):
        return getattr(self._inner, name)


# ---------------------------------------------------------------- FAA repairs
_ORIGINALS = {}


def _compact_schema(schemas, tables=None):
    tables = tables or list(schemas)
    return {t: [c["name"] for c in schemas[t].get("columns", [])] for t in tables if t in schemas}


def install_faa_repairs(faa_class, events_sink=None):
    """Patch FraudAnalystAssistant with one validation-aware repair for
    Planning and Analysis.  Returns an uninstall function."""
    if _ORIGINALS:
        uninstall_faa_repairs(faa_class)
    _ORIGINALS["_load_schemas"] = faa_class._load_schemas
    _ORIGINALS["_generate_json"] = faa_class._generate_json
    orig_load, orig_gen = _ORIGINALS["_load_schemas"], _ORIGINALS["_generate_json"]

    def log(action, detail=""):
        if events_sink is not None:
            events_sink.append({"stage": "faa_repair", "action": action, "detail": str(detail)[:300]})

    def _load_schemas(self):
        schemas = orig_load(self)
        self._track_b_schemas = schemas
        return schemas

    def _generate_json(self, prompt, phase_name):
        result = orig_gen(self, prompt, phase_name)
        if phase_name == "FAA Planning":
            schemas = getattr(self, "_track_b_schemas", None)
            if schemas:
                try:
                    faa_class._validate_plan(result, schemas)
                except ValueError as error:
                    log("planning_validation_repair", error)
                    named = [t for t in (result.get("tables_to_inspect") or []) if t in schemas]
                    repair = (
                        "Your FAA Planning JSON was rejected by schema validation.\n"
                        f"VALIDATION ERROR: {error}\n\n"
                        "Return the corrected Planning JSON with the SAME fields and the SAME "
                        "investigative intent. Use ONLY table names and column names from the list "
                        "below (exact spelling). Every table in tables_to_inspect must have an entry "
                        "in columns_to_retrieve.\n\n"
                        f"ALLOWED TABLES AND COLUMNS:\n{json.dumps(_compact_schema(schemas), indent=1)}\n\n"
                        f"COLUMNS OF THE TABLES YOU SELECTED:\n"
                        f"{json.dumps(_compact_schema(schemas, named), indent=1)}\n\n"
                        f"YOUR REJECTED PLAN:\n{json.dumps(result, indent=1, default=str)}\n\n"
                        "Return ONLY the JSON object."
                    )
                    result = orig_gen(self, repair, "FAA Planning validation repair")
        elif phase_name == "FAA Analysis":
            decision = result.get("investigation_decision")
            lead = result.get("next_investigative_lead")
            problem = None
            if decision not in {"continue", "stop"}:
                problem = f"investigation_decision must be exactly 'continue' or 'stop' (got {decision!r})"
            elif decision == "continue" and (not isinstance(lead, str) or not lead.strip()):
                problem = ("investigation_decision is 'continue' but next_investigative_lead is missing; "
                           "it must be ONE specific lead as a single string")
            if problem:
                log("analysis_validation_repair", problem)
                repair = (
                    "Your FAA Analysis JSON was rejected by validation.\n"
                    f"VALIDATION ERROR: {problem}\n\n"
                    "Return the corrected JSON with the same fields. Keep your assessment and "
                    "findings unchanged. If you continue, next_investigative_lead must be one "
                    "specific lead (a string). If no further lead is worth pursuing, set "
                    "investigation_decision to 'stop' and next_investigative_lead to null.\n\n"
                    f"YOUR REJECTED JSON:\n{json.dumps(result, indent=1, default=str)}\n\n"
                    "Return ONLY the JSON object."
                )
                result = orig_gen(self, repair, "FAA Analysis validation repair")
        return result

    faa_class._load_schemas = _load_schemas
    faa_class._generate_json = _generate_json
    return lambda: uninstall_faa_repairs(faa_class)


def uninstall_faa_repairs(faa_class):
    for name, fn in list(_ORIGINALS.items()):
        setattr(faa_class, name, fn)
    _ORIGINALS.clear()
