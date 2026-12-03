
"""Per-stage thinking control for Track B (Qwen3, Gemma 4, ...).

Chat templates that support reasoning accept `enable_thinking`.  The Track A
generator reads it from the shared generation-args object on every call, so this
wrapper switches it ON only for the FAA stages listed in `thinking_stages`
(exact stage names, e.g. "FAA Planning", "FAA Analysis") and OFF for everything
else - JSON/validation repairs, code generation, the RGA report and the Detective.

For thinking calls it also:
  * adds `extra_tokens` to the stage's max_new_tokens (reasoning comes first);
  * optionally switches to sampling (e.g. Qwen's recommended temperature 0.6,
    top_p 0.95; greedy decoding can make Qwen3 thinking loop);
  * removes the reasoning before the FAA parses the answer:
      - known tag pairs (<think>...</think>, <thinking>...</thinking>) are cut;
      - otherwise, because Planning/Analysis answers are JSON, the LAST valid JSON
        object in the reply is kept (format-agnostic: works whatever markers a
        model uses, as long as the final answer is a JSON object).
    The FAA's JSON extractor would otherwise pick up braces inside the reasoning.

Every thinking call is logged as an event (reasoning length, how it was split).
"""
from __future__ import annotations

import json

THINK_TAGS = [("<think>", "</think>"), ("<thinking>", "</thinking>")]


def last_json_object(text: str):
    """Return (json_text, start_index) of the last parseable TOP-LEVEL {...}, or (None, -1).

    After a parseable object is found the scan continues AFTER it, so objects
    nested inside an answer (e.g. columns_to_retrieve) are never returned on their own.
    """
    best = (None, -1)
    i = 0
    n = len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        end = None
        depth, in_str, esc = 0, False, False
        for j in range(i, n):
            ch = text[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[i:j + 1]
                    try:
                        if isinstance(json.loads(candidate), dict):
                            best, end = (candidate, i), j
                    except ValueError:
                        pass
                    break
        i = end + 1 if end is not None else i + 1
    return best


def split_thinking(text: str, expect_json: bool = False):
    """Return (answer, info).  Handles closed, missing and truncated reasoning."""
    if not isinstance(text, str):
        return text, {"had_thinking": False}
    lead = text.lstrip()
    for open_tag, close_tag in THINK_TAGS:
        # Reasoning is emitted at the START of a reply; a tag mentioned later
        # (e.g. inside a JSON string) is content, not reasoning.
        if not (lead.startswith(open_tag) or lead.startswith(close_tag)):
            continue
        if close_tag in text:
            head, _, answer = text.rpartition(close_tag)
            reasoning = head.split(open_tag, 1)[-1]
            return answer.strip(), {"had_thinking": True, "closed": True, "method": "tags",
                                    "thinking_chars": len(reasoning)}
        if open_tag in text:                    # budget ran out while still thinking
            reasoning = text.split(open_tag, 1)[1]
            return "", {"had_thinking": True, "closed": False, "method": "tags",
                        "thinking_chars": len(reasoning)}
    if expect_json:
        obj, start = last_json_object(text)
        if obj is not None:
            prefix = text[:start].strip()
            return obj, {"had_thinking": len(prefix) > 40, "closed": True, "method": "last_json",
                         "thinking_chars": len(prefix)}
        return text.strip(), {"had_thinking": True, "closed": False, "method": "no_json_found",
                              "thinking_chars": len(text)}
    return text.strip(), {"had_thinking": False}


class StageThinkingClient:
    def __init__(self, inner, gen_args, thinking_stages=(), extra_tokens=2500,
                 thinking_sampling=True, temperature=0.6, top_p=0.95, events=None):
        self._inner = inner
        self.gen_args = gen_args
        self.thinking_stages = set(thinking_stages)
        self.extra_tokens = int(extra_tokens)
        self.thinking_sampling = thinking_sampling
        self.temperature, self.top_p = temperature, top_p
        self.events = events if events is not None else []

    def _uses_thinking(self, stage):
        return stage in self.thinking_stages

    def generate_with_stage(self, stage, prompt, max_new_tokens=512):
        think = self._uses_thinking(stage)
        saved = (self.gen_args.enable_thinking, self.gen_args.temperature, self.gen_args.top_p)
        self.gen_args.enable_thinking = think
        budget = int(max_new_tokens) + (self.extra_tokens if think else 0)
        if think and self.thinking_sampling:
            self.gen_args.temperature, self.gen_args.top_p = self.temperature, self.top_p
        try:
            text = self._inner.generate_with_stage(stage, prompt, budget)
        finally:
            self.gen_args.enable_thinking, self.gen_args.temperature, self.gen_args.top_p = saved
        answer, info = split_thinking(text, expect_json=think)
        if think:
            action = "thinking_call" if info.get("closed") else "thinking_truncated"
            self.events.append({"stage": stage, "action": action, "method": info.get("method"),
                                "thinking_chars": info.get("thinking_chars", 0), "budget": budget})
        elif info.get("had_thinking"):
            self.events.append({"stage": stage, "action": "unexpected_thinking_removed"})
        return answer

    def generate(self, prompt, max_new_tokens=512):
        return self.generate_with_stage("unspecified", prompt, max_new_tokens)

    def generate_image_with_stage(self, stage, image_path, prompt, max_new_tokens=512):
        return self._inner.generate_image_with_stage(stage, image_path, prompt, max_new_tokens)

    def generate_with_image(self, image_path, prompt, max_new_tokens=512):
        return self._inner.generate_with_image(image_path, prompt, max_new_tokens)

    def __getattr__(self, name):
        return getattr(self._inner, name)
