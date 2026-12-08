import json

import pytest
from pydantic import BaseModel, TypeAdapter

from ragas.metrics.result import MetricResult


class EvaluationRecord(BaseModel):
    score: MetricResult


@pytest.mark.parametrize(
    "value",
    [
        0.75,
        0,
        False,
        None,
        "pass",
        ["first", "second"],
        {"category": "supported"},
        {"value": 0.5, "reason": "part of the raw value"},
    ],
)
@pytest.mark.parametrize("reason", [None, "Three of four claims were supported."])
def test_metric_result_pydantic_json_round_trip_preserves_value_and_reason(
    value, reason
):
    record = EvaluationRecord(score=MetricResult(value=value, reason=reason))

    restored = EvaluationRecord.model_validate_json(record.model_dump_json())

    assert restored.score.value == value
    assert type(restored.score.value) is type(value)
    assert restored.score.reason == reason


def test_metric_result_type_adapter_json_round_trip():
    adapter = TypeAdapter(MetricResult)
    result = MetricResult(value=0.75, reason="Three of four claims were supported.")

    restored = adapter.validate_json(adapter.dump_json(result))

    assert restored.value == result.value
    assert restored.reason == result.reason


@pytest.mark.parametrize(
    "value",
    [
        0.75,
        "pass",
        ["first", "second"],
        {"category": "supported"},
        {"value": 0.5},
        {"value": 0.5, "reason": "raw", "category": "supported"},
        {"value": 0.5, "reason": 123},
    ],
)
def test_metric_result_raw_json_values_are_still_wrapped(value):
    result = TypeAdapter(MetricResult).validate_json(json.dumps(value))

    assert result.value == value
    assert result.reason is None


def test_metric_result_python_envelope_shaped_dict_is_still_a_raw_value():
    value = {"value": 0.5, "reason": "raw dictionary"}

    result = TypeAdapter(MetricResult).validate_python(value)

    assert result.value is value
    assert result.reason is None


def test_metric_result_python_instance_is_preserved():
    result = MetricResult(value=0.75, reason="Original reason.")
    record = EvaluationRecord(score=result)

    assert record.score is result
    assert record.model_dump()["score"] is result
