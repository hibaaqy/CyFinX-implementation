import pytest

from app.utils.model_output import extract_json_object, extract_python_code


def test_extract_json_from_fenced_response():
    assert extract_json_object('```json\n{"decision":"legitimate"}\n```') == {
        "decision": "legitimate"
    }


def test_extract_python_from_fenced_response():
    assert extract_python_code("```python\nevidence_results = {}\n```") == "evidence_results = {}"


def test_invalid_json_raises():
    with pytest.raises(ValueError):
        extract_json_object("No JSON here")


# v2 bounded JSON recovery tests (pure parsing; no model).
import pytest as _pytest

from app.utils.model_output import (
    JSONExtractionError,
    JSONGenerationValidationError,
    extract_json_object as _extract,
    generate_validated_json,
)


def test_strips_think_block_and_fence():
    assert _extract('<think>\n</think>\n```json\n{"a": 1}\n```') == {"a": 1}


def test_repairs_python_literals_and_trailing_commas_outside_strings():
    value = _extract('{"a": None, "b": [True, False,], "c": "None, True",}')
    assert value == {"a": None, "b": [True, False], "c": "None, True"}


def test_prefers_first_object_after_lexical_repair():
    assert _extract('{"x": True} and later {"y": 1}') == {"x": True}


def test_truncated_json_is_reported_not_auto_completed():
    with _pytest.raises(JSONExtractionError) as info:
        _extract('{"findings": [{"finding": "cut')
    assert info.value.truncated is True


def test_generate_validated_json_uses_normalizer_before_repair():
    class Model:
        def __init__(self):
            self.calls = 0

        def generate(self, prompt, max_new_tokens=512):
            self.calls += 1
            return '{"decision": "STOP"}'

    def normalizer(value):
        value["decision"] = value["decision"].lower()
        return value, ["lowercased"]

    def validator(value):
        if value["decision"] != "stop":
            raise ValueError("bad decision")

    model = Model()
    result, info = generate_validated_json(
        model, "Test", "prompt", max_new_tokens=100,
        normalizer=normalizer, validator=validator,
    )
    assert result == {"decision": "stop"}
    assert model.calls == 1 and info["normalization_notes"] == ["lowercased"]


def test_generate_validated_json_allows_two_bounded_repair_attempts():
    class Model:
        def __init__(self):
            self.responses = ['{"value": 0}', '{"value": 1}', '{"value": 2}']
            self.stages = []

        def generate_with_stage(self, stage, prompt, max_new_tokens=512):
            self.stages.append(stage)
            return self.responses.pop(0)

    model = Model()

    def validator(value):
        if value.get("value") != 2:
            raise ValueError("value must equal 2")

    result, info = generate_validated_json(
        model, "Two repair test", "prompt", max_new_tokens=80,
        validator=validator, max_repair_attempts=2,
    )
    assert result == {"value": 2}
    assert info["model_calls"] == 3
    assert info["repair_attempts"] == 2
    assert info["repaired"] is True
    assert model.stages == [
        "Two repair test",
        "Two repair test JSON/schema repair",
        "Two repair test JSON/schema repair 2",
    ]


def test_post_validator_execution_error_uses_same_repair_budget():
    class Model:
        def __init__(self):
            self.responses = ['{"query": "bad"}', '{"query": "good"}']
            self.prompts = []

        def generate(self, prompt, max_new_tokens=512):
            self.prompts.append(prompt)
            return self.responses.pop(0)

    accepted = []
    model = Model()

    def post_validator(value):
        if value["query"] != "good":
            raise ValueError("read-only query could not execute: no such column")
        accepted.append(value["query"])

    result, info = generate_validated_json(
        model, "Retrieval", "prompt", max_new_tokens=90,
        post_validator=post_validator, max_repair_attempts=2,
    )
    assert result == {"query": "good"}
    assert accepted == ["good"]
    assert info["repair_attempts"] == 1
    assert "no such column" in model.prompts[1]


def test_two_failed_repairs_raise_metadata_rich_validation_error():
    class Model:
        def __init__(self):
            self.responses = ['{"value": 0}', '{"value": 1}', '{"value": 2}']

        def generate(self, prompt, max_new_tokens=512):
            return self.responses.pop(0)

    def validator(value):
        raise ValueError("still invalid")

    with pytest.raises(JSONGenerationValidationError) as caught:
        generate_validated_json(
            Model(), "Exhaustion", "prompt", max_new_tokens=80, validator=validator,
            max_repair_attempts=2,
        )
    assert caught.value.generation_info["model_calls"] == 3
    assert caught.value.generation_info["repair_attempts"] == 2
    assert caught.value.generation_info["last_validation_error"] == "still invalid"


def test_generate_validated_json_dynamically_reserves_tokens_for_long_prompt():
    class TokenAwareModel:
        load_metrics = {"max_model_len": 8192}

        def __init__(self):
            self.calls = []

        def count_prompt_tokens(self, prompt):
            return 6916

        def generate_with_stage(self, stage, prompt, max_new_tokens=512):
            self.calls.append({"stage": stage, "max_new_tokens": max_new_tokens})
            return '{"ok": true}'

    model = TokenAwareModel()
    result, info = generate_validated_json(
        model,
        "Long FAA prompt",
        "large prompt",
        max_new_tokens=2600,
        validator=lambda value: None,
        min_output_tokens=1024,
        context_safety_margin=128,
    )

    assert result == {"ok": True}
    assert model.calls[0]["max_new_tokens"] == 1148
    assert info["generation_budgets"][0]["prompt_tokens"] == 6916
    assert info["generation_budgets"][0]["effective_max_new_tokens"] == 1148


def test_generate_validated_json_rebudgets_repair_prompt_separately():
    class TokenAwareModel:
        load_metrics = {"max_model_len": 8192}

        def __init__(self):
            self.calls = []

        def count_prompt_tokens(self, prompt):
            return 7000 if "repair attempt" not in prompt else 7500

        def generate_with_stage(self, stage, prompt, max_new_tokens=512):
            self.calls.append({"stage": stage, "max_new_tokens": max_new_tokens})
            if len(self.calls) == 1:
                return '{"ok": false}'
            return '{"ok": true}'

    model = TokenAwareModel()

    def validator(value):
        if value.get("ok") is not True:
            raise ValueError("ok must be true")

    result, info = generate_validated_json(
        model,
        "Repair budget test",
        "initial prompt",
        max_new_tokens=2600,
        validator=validator,
        output_contract='{"ok": true}',
        max_repair_attempts=1,
        min_output_tokens=1024,
        repair_min_output_tokens=512,
        context_safety_margin=128,
    )

    assert result == {"ok": True}
    assert model.calls[0]["max_new_tokens"] == 1064
    assert model.calls[1]["max_new_tokens"] == 564
    assert info["generation_budgets"][1]["prompt_tokens"] == 7500


def test_generate_validated_json_rejects_prompt_without_minimum_completion_room():
    class TokenAwareModel:
        load_metrics = {"max_model_len": 8192}

        def count_prompt_tokens(self, prompt):
            return 8100

        def generate_with_stage(self, stage, prompt, max_new_tokens=512):
            raise AssertionError("Generation must not start")

    with pytest.raises(RuntimeError, match="minimum safe completion budget"):
        generate_validated_json(
            TokenAwareModel(),
            "Oversized prompt",
            "prompt",
            max_new_tokens=1200,
            min_output_tokens=512,
            context_safety_margin=128,
        )
