"""Parsers and model-call adapters shared by CyFinX LLM agents."""

import json
import re


_THINK_BLOCK = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_FENCED_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.IGNORECASE | re.DOTALL)
_TRAILING_COMMA = re.compile(r",(\s*[}\]])")
_PY_LITERALS = {"None": "null", "True": "true", "False": "false"}


class JSONExtractionError(ValueError):
    """Raised when no valid JSON object can be recovered from model output."""

    def __init__(self, message, *, truncated=False):
        super().__init__(message)
        self.truncated = truncated


class JSONGenerationValidationError(ValueError):
    """Raised when a model exhausts its bounded JSON repair budget.

    ``generation_info`` is deliberately metadata-only: it contains attempt
    counts and validation errors, not prompts, raw responses, or case data.
    """

    def __init__(self, message, *, generation_info=None, last_error=None):
        super().__init__(message)
        self.generation_info = dict(generation_info or {})
        self.last_error = last_error


def _strip_wrappers(text):
    cleaned = _THINK_BLOCK.sub("", text).strip()
    # Some chat templates leave an unterminated opening think tag.
    if cleaned.lower().startswith("<think>") and "</think>" not in cleaned.lower():
        cleaned = cleaned[len("<think>"):].strip()
    fenced = _FENCED_BLOCK.findall(cleaned)
    for block in fenced:
        if "{" in block:
            return block.strip()
    return re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE).strip()


def _replace_outside_strings(text):
    """Apply bounded lexical repairs only outside JSON string literals."""
    output = []
    index = 0
    in_string = False
    escaped = False
    while index < len(text):
        char = text[index]
        if in_string:
            output.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            output.append(char)
            index += 1
            continue
        if char == ",":
            # Collapse a duplicated separator (",," or ", ,") outside strings;
            # observed from DeepSeek as ``"hours_before": 24,,``. No value is
            # invented: only the redundant comma is removed.
            output.append(char)
            index += 1
            lookahead = index
            while lookahead < len(text) and text[lookahead].isspace():
                lookahead += 1
            while lookahead < len(text) and text[lookahead] == ",":
                index = lookahead + 1
                lookahead = index
                while lookahead < len(text) and text[lookahead].isspace():
                    lookahead += 1
            continue
        replaced = False
        for literal, json_literal in _PY_LITERALS.items():
            end = index + len(literal)
            if (
                text.startswith(literal, index)
                and (index == 0 or not (text[index - 1].isalnum() or text[index - 1] == "_"))
                and (end >= len(text) or not (text[end].isalnum() or text[end] == "_"))
            ):
                output.append(json_literal)
                index = end
                replaced = True
                break
        if not replaced:
            output.append(char)
            index += 1
    repaired = "".join(output)
    previous = None
    while previous != repaired:
        previous = repaired
        repaired = _TRAILING_COMMA.sub(r"\1", repaired)
    return repaired


def _is_balanced(text):
    depth = 0
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
    return depth <= 0 and not in_string


def _balanced_object_end(text, start):
    """Index just after the object opened at ``start``, or None if unbalanced."""
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
            if depth == 0:
                return index + 1
    return None


def _decode_at(text, position):
    try:
        value, _ = json.JSONDecoder().raw_decode(text, position)
    except json.JSONDecodeError as error:
        return None, error
    return (value if isinstance(value, dict) else None), None


def extract_json_object(text):
    """Recover the first JSON object from a model response.

    Recovery is bounded and lexical only: wrapper/thinking removal, fenced
    block selection, first-complete-object decoding, Python literal
    normalisation, duplicate/trailing-comma removal outside strings. Truncated JSON is
    never auto-completed, because that could fabricate or cut findings; it is
    reported with ``truncated=True`` so the caller can request a concise repair.
    """
    if not isinstance(text, str) or not text.strip():
        raise JSONExtractionError("The model returned an empty response.")

    cleaned = _strip_wrappers(text.strip())
    start = cleaned.find("{")
    if start < 0:
        raise JSONExtractionError("No JSON object found in model response.")

    # 1) the first object as written; 2) the same object after lexical repair;
    # 3) any later complete object (e.g. after an illustrative fragment).
    value, first_error = _decode_at(cleaned, start)
    if value is not None:
        return value
    candidate = cleaned[start:]
    value, _ = _decode_at(_replace_outside_strings(candidate), 0)
    if value is not None:
        return value
    # A later candidate must start after the first object's balanced span.
    # Searching inside that span would return a nested value (for example the
    # first element of "queries") and silently discard the rest of the answer.
    first_end = _balanced_object_end(cleaned, start)
    position = cleaned.find("{", first_end) if first_end is not None else -1
    while position >= 0:
        value, _ = _decode_at(cleaned, position)
        if value is not None:
            return value
        position = cleaned.find("{", position + 1)

    truncated = not _is_balanced(candidate)
    message = f"Model returned invalid JSON: {first_error}"
    if truncated:
        message += (
            " The JSON object appears truncated (unbalanced brackets or an "
            "unterminated string), probably at the token limit."
        )
    raise JSONExtractionError(message, truncated=truncated)


def extract_python_code(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The model returned no Python code.")

    cleaned = text.strip()
    match = re.fullmatch(
        r"```(?:python|py)?\s*(.*?)\s*```",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        cleaned = match.group(1).strip()
    elif cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[-1].strip() == "```":
            cleaned = "\n".join(lines[1:-1]).strip()
    return cleaned


def _accepts_keyword(callable_obj, name):
    import inspect
    try:
        parameters = inspect.signature(callable_obj).parameters
    except (TypeError, ValueError):
        return False
    return name in parameters or any(
        item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters.values()
    )


def generate_with_stage(client, stage, prompt, max_new_tokens=512,
                        response_prefix=None):
    """Call a text model and label the call when telemetry is supported.

    Lightweight fake clients used by unit tests need only implement
    ``generate(prompt, max_new_tokens=...)``; the production Qwen client also
    records the supplied stage name and token/latency/GPU metrics.

    ``response_prefix`` is an optional assistant-turn prefill (for example
    ``{"queries": [``) used only when the client explicitly supports it. A
    supporting client returns ``response_prefix + continuation`` so the parser
    always sees the complete answer. Unsupported clients are called unchanged.
    """
    tracked = getattr(client, "generate_with_stage", None)
    if callable(tracked):
        if response_prefix and _accepts_keyword(tracked, "response_prefix"):
            return tracked(
                stage=stage, prompt=prompt, max_new_tokens=max_new_tokens,
                response_prefix=response_prefix,
            )
        return tracked(stage=stage, prompt=prompt, max_new_tokens=max_new_tokens)
    return client.generate(prompt, max_new_tokens=max_new_tokens)


def generate_image_with_stage(
    client, stage, image_path, prompt, max_new_tokens=512
):
    """Call a multimodal model with an explicit telemetry stage label."""
    tracked = getattr(client, "generate_image_with_stage", None)
    if callable(tracked):
        return tracked(
            stage=stage,
            image_path=image_path,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
        )
    return client.generate_with_image(
        image_path, prompt, max_new_tokens=max_new_tokens
    )


def _bounded(text, limit):
    text = str(text)
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    return text[:head] + "\n...[omitted]...\n" + text[-(limit - head):]


def _fit_generation_budget(
    client, prompt, requested_tokens, *, min_output_tokens=256, safety_margin=128
):
    """Fit a completion budget to the exact prompt and model context window.

    Qwen's vLLM adapter can cap output tokens, but the orchestration layer must
    do the same calculation before both initial and repair calls. Otherwise a
    valid prompt can be rejected by an unnecessarily large fixed output
    reservation, or a repair prompt can overflow after the initial call fit.
    """
    counter = getattr(client, "count_prompt_tokens", None)
    metrics = getattr(client, "load_metrics", {}) or {}
    context_limit = metrics.get("max_model_len")
    if not callable(counter) or not context_limit:
        return int(requested_tokens), {
            "prompt_tokens": None,
            "context_limit": int(context_limit) if context_limit else None,
            "effective_max_new_tokens": int(requested_tokens),
            "safety_margin": int(safety_margin),
        }

    prompt_tokens = int(counter(prompt))
    context_limit = int(context_limit)
    available = context_limit - prompt_tokens - int(safety_margin)
    if available < int(min_output_tokens):
        raise RuntimeError(
            "Prompt cannot fit the minimum safe completion budget: "
            f"{prompt_tokens} input tokens + {min_output_tokens} minimum output "
            f"tokens + {safety_margin} safety tokens exceeds the "
            f"{context_limit}-token context. Compact the prompt."
        )
    effective = min(int(requested_tokens), available)
    return effective, {
        "prompt_tokens": prompt_tokens,
        "context_limit": context_limit,
        "effective_max_new_tokens": effective,
        "safety_margin": int(safety_margin),
    }


_DEFAULT_REPAIR_INSTRUCTIONS = (
    "Keep every finding, question and limitation from the previous response "
    "that is valid; change only what the validation/execution error identifies. "
    "Do not add facts, records, identifiers, tables, columns or permissions "
    "that are not in the output contract or repair context."
)


def _error_class(phase, error):
    if phase == "parse":
        return "truncated_output" if getattr(error, "truncated", False) else "json_extraction"
    if phase in ("normalize", "validate"):
        return "schema_validation"
    if phase == "post_validate":
        return "acceptance_check"
    return None


def generate_validated_json(
    client,
    stage,
    prompt,
    *,
    max_new_tokens,
    validator=None,
    normalizer=None,
    output_contract=None,
    repair_context=None,
    concise_hint=None,
    max_repair_attempts=1,
    post_validator=None,
    min_output_tokens=256,
    repair_min_output_tokens=None,
    context_safety_margin=128,
    repair_instructions=None,
    repair_context_limit=2500,
    response_recorder=None,
    response_prefix=None,
):
    """Generate a JSON object with deterministic normalisation and bounded repair.

    Returns ``(result, info)``. ``info`` records whether lexical/semantic
    normalisation or a model repair was needed, for per-stage telemetry.

    * ``normalizer(value) -> (value, notes)`` performs deterministic,
      evidence-preserving clean-up (e.g. dropping a citation that is not a
      retrieved source record). It must never invent content.
    * ``validator(value)`` enforces the semantic contract and is never relaxed.
    * Repair calls receive the output contract, precise validation/execution
      errors, the previous response and compact repair context (such as the
      citable IDs), not the full investigation context again. Each repair
      prompt is re-counted and receives an output budget fitted to its own
      remaining context, with a separate minimum completion reserve.
    * An explicit ``output_contract`` is always reproduced in full. Only the
      legacy fallback (no contract supplied, so the whole prompt is used) is
      bounded. v3.3.1: bounding the retrieval prompt silently removed its
      ``{"queries": [...]}`` schema and left the planning-action JSON as the
      only example, which the retrieval model then copied.
    * ``post_validator`` may perform a trusted acceptance check after parsing,
      normalisation and semantic validation. The structured retrieval path
      uses it to execute the parameterised read-only request; a recoverable
      query-construction/execution error is therefore sent back to the model
      through the same bounded repair loop.
    * ``info["attempt_log"]`` records, per model call, the phase that failed
      (``parse``, ``normalize``, ``validate``, ``post_validate``) or
      ``accepted``, with an error class, so JSON-extraction failures are never
      confused with schema-validation or execution failures.
    * ``response_recorder(call_number, stage, raw)`` is an optional hook for
      stage-specific audit artifacts; it never influences acceptance.
    """
    if (
        isinstance(max_repair_attempts, bool)
        or not isinstance(max_repair_attempts, int)
        or not 0 <= max_repair_attempts <= 3
    ):
        raise ValueError("max_repair_attempts must be an integer from 0 to 3.")

    info = {
        "model_calls": 1,
        "repaired": False,
        "repair_attempts": 0,
        "max_repair_attempts": max_repair_attempts,
        "normalization_notes": [],
        "validation_errors": [],
        "generation_budgets": [],
        "attempt_log": [],
        "repeated_identical_responses": 0,
    }
    repair_min_output_tokens = (
        int(repair_min_output_tokens)
        if repair_min_output_tokens is not None
        else max(256, int(min_output_tokens) // 2)
    )
    phase_holder = {"phase": None}

    def attempt(raw):
        phase_holder["phase"] = "parse"
        parsed = extract_json_object(raw)
        notes = []
        if normalizer is not None:
            phase_holder["phase"] = "normalize"
            parsed, notes = normalizer(parsed)
        if validator is not None:
            phase_holder["phase"] = "validate"
            validator(parsed)
        if post_validator is not None:
            phase_holder["phase"] = "post_validate"
            post_validator(parsed)
        return parsed, notes

    def call_model(call_stage, call_prompt, tokens):
        raw_value = generate_with_stage(
            client, call_stage, call_prompt, max_new_tokens=tokens,
            response_prefix=response_prefix,
        )
        if response_recorder is not None:
            try:
                response_recorder(len(info["attempt_log"]) + 1, call_stage, raw_value)
            except Exception:
                # Audit hooks are best-effort and never change acceptance.
                pass
        return raw_value

    effective_tokens, budget_info = _fit_generation_budget(
        client,
        prompt,
        max_new_tokens,
        min_output_tokens=min_output_tokens,
        safety_margin=context_safety_margin,
    )
    info["generation_budgets"].append({"stage": stage, **budget_info})
    current_stage = stage
    raw = call_model(stage, prompt, effective_tokens)
    seen_responses = []
    last_error = None
    for repair_number in range(max_repair_attempts + 1):
        normalized_raw = raw.strip() if isinstance(raw, str) else repr(raw)
        repeated = normalized_raw in seen_responses
        if repeated:
            info["repeated_identical_responses"] += 1
        seen_responses.append(normalized_raw)
        try:
            result, notes = attempt(raw)
            info["normalization_notes"] = notes
            info["last_validation_error"] = None
            info["attempt_log"].append({
                "call": len(info["attempt_log"]) + 1,
                "stage": current_stage,
                "phase": "accepted",
                "error_class": None,
                "error": None,
                "identical_to_earlier_response": repeated,
            })
            return result, info
        except ValueError as error:
            last_error = error
            info["validation_errors"].append(str(error)[:700])
            info["last_validation_error"] = str(error)[:700]
            info["attempt_log"].append({
                "call": len(info["attempt_log"]) + 1,
                "stage": current_stage,
                "phase": phase_holder["phase"],
                "error_class": _error_class(phase_holder["phase"], error),
                "error": str(error)[:700],
                "identical_to_earlier_response": repeated,
            })
            if repair_number >= max_repair_attempts:
                break

        truncated = bool(getattr(last_error, "truncated", False))
        if output_contract is not None:
            contract_text = str(output_contract)
        else:
            contract_text = _bounded(prompt, 3500)
        sections = [
            f"Your previous response for {stage} did not pass validation or the trusted acceptance check.",
            f"This is repair attempt {repair_number + 1} of {max_repair_attempts}.",
            "Return ONLY one corrected JSON object, with no Markdown or commentary.",
            repair_instructions or _DEFAULT_REPAIR_INSTRUCTIONS,
        ]
        if repeated or (len(seen_responses) > 1 and seen_responses[-1] == seen_responses[-2]):
            sections.append(
                "WARNING: your previous response was IDENTICAL to an earlier rejected "
                "response. Repeating it will fail again. Follow the OUTPUT CONTRACT "
                "below exactly and correct the reported error."
            )
        if truncated:
            sections.append(
                "The previous response was cut off at the output limit. Write the "
                "same content more concisely: "
                + (concise_hint or "shorten free-text fields; keep identifiers exact.")
            )
        sections.extend([
            "OUTPUT CONTRACT:\n" + contract_text,
            "LATEST VALIDATION / EXECUTION ERROR:\n" + _bounded(last_error, 900),
        ])
        if len(info["validation_errors"]) > 1:
            earlier = info["validation_errors"][:-1]
            sections.append(
                "EARLIER REPAIR ERRORS (do not repeat these mistakes):\n"
                + _bounded(json.dumps(earlier, ensure_ascii=False), 1200)
            )
        if repair_context:
            sections.append(
                "REPAIR CONTEXT:\n" + _bounded(repair_context, int(repair_context_limit))
            )
        previous = raw if isinstance(raw, str) and raw.strip() else "(empty response)"
        sections.append("PREVIOUS RESPONSE:\n" + _bounded(previous, 5000))
        repair_prompt = "\n\n".join(sections)

        repair_stage = (
            f"{stage} JSON/schema repair"
            if repair_number == 0
            else f"{stage} JSON/schema repair {repair_number + 1}"
        )
        repair_tokens, repair_budget_info = _fit_generation_budget(
            client,
            repair_prompt,
            max_new_tokens,
            min_output_tokens=repair_min_output_tokens,
            safety_margin=context_safety_margin,
        )
        info["generation_budgets"].append({
            "stage": repair_stage, **repair_budget_info
        })
        current_stage = repair_stage
        raw = call_model(repair_stage, repair_prompt, repair_tokens)
        info["model_calls"] += 1
        info["repair_attempts"] += 1
        info["repaired"] = True

    if info["attempt_log"]:
        info["last_error_class"] = info["attempt_log"][-1]["error_class"]
    raise JSONGenerationValidationError(
        f"{stage} failed validation/acceptance after {info['model_calls']} model call(s) "
        f"and {info['repair_attempts']} repair attempt(s): {last_error}",
        generation_info=info,
        last_error=last_error,
    ) from last_error
