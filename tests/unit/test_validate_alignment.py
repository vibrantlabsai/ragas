import math

import pytest

from ragas import Dataset
from ragas.backends.inmemory import InMemoryBackend
from ragas.metrics import DiscreteMetric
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
