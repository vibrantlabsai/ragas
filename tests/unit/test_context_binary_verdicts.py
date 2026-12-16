"""Regression tests for binary judgment validation in Context Recall and Context Precision."""

import json
import typing as t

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
from ragas.metrics.collections.context_recall.util import (
    ContextRecallClassification,
    ContextRecallOutput,
)


class _OfflineJudge(InstructorBaseRagasLLM):
    def __init__(self, payloads: list[dict[str, t.Any]]) -> None:
        self._payloads = iter(payloads)

    def generate(self, prompt: str, response_model: t.Type[t.Any]) -> t.Any:
        return response_model.model_validate(next(self._payloads))

    async def agenerate(self, prompt: str, response_model: t.Type[t.Any]) -> t.Any:
        return self.generate(prompt, response_model)


@pytest.mark.parametrize("attributed", [-1, 2, "-1", "2", 0.5, None, "yes"])
def test_context_recall_classification_rejects_non_binary_attributed(attributed):
    payload = {
        "classifications": [
            {
                "statement": "Paris is the capital of France.",
                "reason": "Synthetic judge response.",
                "attributed": attributed,
            }
        ]
    }
    with pytest.raises(ValidationError) as exc_info:
        ContextRecallOutput.model_validate(payload)
    assert exc_info.value.errors()[0]["loc"] == ("classifications", 0, "attributed")

    with pytest.raises(ValidationError) as json_exc_info:
        ContextRecallOutput.model_validate_json(json.dumps(payload))
    assert json_exc_info.value.errors()[0]["loc"] == (
        "classifications",
        0,
        "attributed",
    )


@pytest.mark.parametrize("verdict", [-1, 2, "-1", "2", 0.5, None, "yes"])
def test_context_precision_output_rejects_non_binary_verdict(verdict):
    payload = {"reason": "Synthetic judge response.", "verdict": verdict}
    with pytest.raises(ValidationError) as exc_info:
        ContextPrecisionOutput.model_validate(payload)
    assert exc_info.value.errors()[0]["loc"] == ("verdict",)

    with pytest.raises(ValidationError) as json_exc_info:
        ContextPrecisionOutput.model_validate_json(json.dumps(payload))
    assert json_exc_info.value.errors()[0]["loc"] == ("verdict",)


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [(0, 0), (1, 1), ("0", 0), ("1", 1), (False, 0), (True, 1), (0.0, 0), (1.0, 1)],
)
def test_binary_fields_preserve_valid_coercion(raw_value, expected):
    recall_item = ContextRecallClassification.model_validate(
        {
            "statement": "Example",
            "reason": "Example",
            "attributed": raw_value,
        }
    )
    assert recall_item.attributed == expected

    precision_item = ContextPrecisionOutput.model_validate(
        {
            "reason": "Example",
            "verdict": raw_value,
        }
    )
    assert precision_item.verdict == expected


def test_json_schemas_advertise_binary_bounds():
    attributed_schema = ContextRecallClassification.model_json_schema()["properties"][
        "attributed"
    ]
    assert attributed_schema["minimum"] == 0
    assert attributed_schema["maximum"] == 1

    verdict_schema = ContextPrecisionOutput.model_json_schema()["properties"]["verdict"]
    assert verdict_schema["minimum"] == 0
    assert verdict_schema["maximum"] == 1


@pytest.mark.asyncio
async def test_context_recall_ascore_rejects_invalid_and_scores_valid():
    invalid_metric = ContextRecall(
        llm=_OfflineJudge(
            [
                {
                    "classifications": [
                        {
                            "statement": "Example",
                            "reason": "Example",
                            "attributed": 2,
                        }
                    ]
                }
            ]
        )
    )
    with pytest.raises(ValidationError):
        await invalid_metric.ascore(
            user_input="Question",
            retrieved_contexts=["Context"],
            reference="Answer",
        )

    valid_metric = ContextRecall(
        llm=_OfflineJudge(
            [
                {
                    "classifications": [
                        {"statement": "S1", "reason": "Found", "attributed": 1},
                        {"statement": "S2", "reason": "Missing", "attributed": 0},
                    ]
                }
            ]
        )
    )
    result = await valid_metric.ascore(
        user_input="Question",
        retrieved_contexts=["Context"],
        reference="Answer",
    )
    assert result.value == pytest.approx(0.5)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metric_cls", "answer_key"),
    [
        (ContextPrecisionWithReference, "reference"),
        (ContextPrecisionWithoutReference, "response"),
        (ContextPrecision, "reference"),
        (ContextUtilization, "response"),
    ],
)
async def test_context_precision_ascore_rejects_invalid_and_scores_valid(
    metric_cls, answer_key
):
    invalid_metric = metric_cls(
        llm=_OfflineJudge(
            [
                {"reason": "Example", "verdict": -1},
                {"reason": "Example", "verdict": 1},
            ]
        )
    )
    with pytest.raises(ValidationError):
        await invalid_metric.ascore(
            user_input="Question",
            retrieved_contexts=["Context A", "Context B"],
            **{answer_key: "Answer"},
        )

    valid_metric = metric_cls(
        llm=_OfflineJudge(
            [
                {"reason": "Useful", "verdict": 1},
                {"reason": "Not useful", "verdict": 0},
            ]
        )
    )
    result = await valid_metric.ascore(
        user_input="Question",
        retrieved_contexts=["Context A", "Context B"],
        **{answer_key: "Answer"},
    )
    assert result.value == pytest.approx(1.0, rel=1e-6)
