import math

import pandas as pd
import pytest

from ragas import Dataset
from ragas.backends.inmemory import InMemoryBackend
from ragas.metrics import DiscreteMetric, NumericMetric
from ragas.metrics.result import MetricResult


@pytest.mark.parametrize(
    ("labels", "predictions", "agreement", "correlation"),
    [
        ([None, "pass", "fail"], ["pass", "fail", None], 0.0, 0.0),
        (["pass", "fail"], ["pass", "fail"], 1.0, 1.0),
        ([None, "pass"], ["pass", None], math.nan, math.nan),
    ],
)
def test_validate_alignment_compares_only_values_from_the_same_row(
    monkeypatch, labels, predictions, agreement, correlation
):
    pytest.importorskip("sklearn")
    dataset = Dataset(
        "alignment",
        backend=InMemoryBackend(),
        data=[
            {"response": f"response {i}", "quality": label}
            for i, label in enumerate(labels)
        ],
    )
    dataset.save()
    metric = DiscreteMetric(name="quality", prompt="Assess {response}")
    scripted_scores = {
        f"response {i}": MetricResult(prediction)
        for i, prediction in enumerate(predictions)
    }
    monkeypatch.setattr(
        metric, "score", lambda *, llm, response: scripted_scores[response]
    )

    result = metric.validate_alignment(llm=None, test_dataset=dataset)

    reported = result["df"]["quality_pred"].astype(object)
    assert reported.where(reported.notna(), None).tolist() == predictions
    if math.isnan(agreement):
        assert math.isnan(result["agreement_rate"])
        assert math.isnan(result["correlation"])
    else:
        assert result["agreement_rate"] == agreement
        assert result["correlation"] == correlation


@pytest.mark.parametrize("from_pandas", [False, True])
def test_validate_numeric_alignment_with_one_paired_row(monkeypatch, from_pandas):
    pytest.importorskip("scipy")
    data = [
        {"response": "first", "quality": 0.25},
        {"response": "paired", "quality": 0.75},
        {"response": "last", "quality": None},
    ]
    backend = InMemoryBackend()
    if from_pandas:
        dataset = Dataset.from_pandas(pd.DataFrame(data), "numeric-alignment", backend)
    else:
        dataset = Dataset("numeric-alignment", backend=backend, data=data)
    dataset.save()
    metric = NumericMetric(name="quality", prompt="Assess {response}")
    scripted_scores = {
        "first": math.nan if from_pandas else None,
        "paired": 0.75,
        "last": 0.5,
    }
    monkeypatch.setattr(
        metric,
        "score",
        lambda *, llm, response: MetricResult(scripted_scores[response]),
    )

    result = metric.validate_alignment(llm=None, test_dataset=dataset)

    assert result["agreement_rate"] == 1.0
    assert math.isnan(result["correlation"])
    assert len(result["df"]) == 3
