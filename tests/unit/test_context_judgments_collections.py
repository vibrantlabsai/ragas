import pytest
from pydantic import ValidationError

from ragas.metrics.collections.context_precision.util import ContextPrecisionOutput
from ragas.metrics.collections.context_recall.util import ContextRecallOutput


@pytest.mark.parametrize("value", [-1, 2])
def test_context_recall_rejects_non_binary_attribution(value):
    classification = {"statement": "A", "reason": "Example", "attributed": value}
    with pytest.raises(ValidationError) as exc:
        ContextRecallOutput.model_validate({"classifications": [classification]})
    assert exc.value.errors()[0]["loc"] == ("classifications", 0, "attributed")


@pytest.mark.parametrize("value", [-1, 2])
def test_context_precision_rejects_non_binary_verdict(value):
    with pytest.raises(ValidationError) as exc:
        ContextPrecisionOutput(reason="Example", verdict=value)
    assert exc.value.errors()[0]["loc"] == ("verdict",)


@pytest.mark.parametrize("value", [0, 1])
def test_context_metrics_preserve_binary_judgments(value):
    classification = {"statement": "A", "reason": "Example", "attributed": value}
    recall = ContextRecallOutput.model_validate({"classifications": [classification]})
    precision = ContextPrecisionOutput(reason="Example", verdict=value)
    assert recall.classifications[0].attributed == value
    assert precision.verdict == value
