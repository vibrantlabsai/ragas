import json
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    ContextPrecision,
    ContextPrecisionWithoutReference,
    ContextPrecisionWithReference,
    ContextRecall,
    ContextUtilization,
)
from ragas.metrics.collections.context_precision.util import ContextPrecisionOutput
from ragas.metrics.collections.context_recall.util import ContextRecallClassification


@pytest.mark.parametrize(
    "model, field, extra",
    [
        (ContextRecallClassification, "attributed", {"statement": "A"}),
        (ContextPrecisionOutput, "verdict", {}),
    ],
    ids=["recall", "precision"],
)
class TestBinaryJudgment:
    @pytest.mark.parametrize(
        "value", [-1, 2, "-1", "2"], ids=["below", "above", "below-str", "above-str"]
    )
    @pytest.mark.parametrize("as_json", [False, True], ids=["python", "json"])
    def test_rejects_out_of_range(self, model, field, extra, value, as_json):
        payload = {"reason": "Example", **extra, field: value}
        with pytest.raises(ValidationError) as exc:
            if as_json:
                model.model_validate_json(json.dumps(payload))
            else:
                model.model_validate(payload)
        assert exc.value.errors()[0]["loc"] == (field,)

    @pytest.mark.parametrize("value", ["0", "1", False, True, 0.0, 1.0])
    def test_preserves_integer_coercion(self, model, field, extra, value):
        result = model.model_validate({"reason": "Example", **extra, field: value})
        judgment = getattr(result, field)
        assert type(judgment) is int
        assert judgment == int(value)

    def test_schema_bounds(self, model, field, extra):
        schema = model.model_json_schema()["properties"][field]
        assert (schema["minimum"], schema["maximum"]) == (0, 1)


def judge(*payloads):
    """Validate each offline reply with the response model requested by the metric."""
    responses = iter(payloads)

    def validate(prompt, response_model):
        return response_model.model_validate(next(responses))

    llm = Mock(spec=InstructorBaseRagasLLM)
    llm.agenerate.side_effect = validate
    return llm


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "values, expected", [([0, 0], 0), ([1, 1], 1), ([1, 0], 0.5), ([1, 2], None)]
)
async def test_context_recall_ascore(values, expected):
    classifications = [
        {"statement": str(i), "reason": "Example", "attributed": value}
        for i, value in enumerate(values)
    ]
    metric = ContextRecall(llm=judge({"classifications": classifications}))
    score = metric.ascore(user_input="Q", reference="A", retrieved_contexts=["Context"])
    if expected is None:
        with pytest.raises(ValidationError) as exc:
            await score
        assert exc.value.errors()[0]["loc"] == ("classifications", 1, "attributed")
    else:
        assert (await score).value == pytest.approx(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metric_cls, answer_key, verdicts, expected",
    [
        (ContextPrecisionWithReference, "reference", [1, 0], 1),
        (ContextPrecisionWithReference, "reference", [0, 1], 0.5),
        (ContextPrecisionWithoutReference, "response", [1, 0], 1),
        (ContextPrecisionWithoutReference, "response", [0, 1], 0.5),
        (ContextPrecision, "reference", [0, 0], 0),
        (ContextUtilization, "response", [1, 1], 1),
        (ContextPrecision, "reference", [-1, 1], None),
        (ContextUtilization, "response", [-1, 1], None),
        (ContextPrecisionWithReference, "reference", [1, -1], None),
        (ContextPrecisionWithoutReference, "response", [1, -1], None),
    ],
)
async def test_context_precision_ascore(metric_cls, answer_key, verdicts, expected):
    llm = judge(*({"reason": "Example", "verdict": v} for v in verdicts))
    score = metric_cls(llm=llm).ascore(
        user_input="Q", retrieved_contexts=["A", "B"], **{answer_key: "Answer"}
    )
    if expected is None:
        with pytest.raises(ValidationError) as exc:
            await score
        assert exc.value.errors()[0]["loc"] == ("verdict",)
    else:
        assert (await score).value == pytest.approx(expected)
