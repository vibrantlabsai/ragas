import math

import pytest

from ragas.callbacks import ChainRun
from ragas.dataset_schema import EvaluationDataset, EvaluationResult


def _evaluation_result(scores):
    dataset = EvaluationDataset.from_list(
        [{"user_input": str(i)} for i in range(len(scores))]
    )
    root = ChainRun(
        run_id="run", parent_run_id=None, name="evaluation", inputs={}, metadata={}
    )
    return EvaluationResult(
        scores=scores, dataset=dataset, ragas_traces={root.run_id: root}
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_evaluation_result_aligns_sparse_metrics(reverse):
    scores = [{"recall": 1.0}, {"recall": 0.0, "precision": 0.75}]
    if reverse:
        scores.reverse()

    result = _evaluation_result(scores)

    expected = [0.75, math.nan] if reverse else [math.nan, 0.75]
    assert result["precision"] == pytest.approx(expected, nan_ok=True)
    assert result.to_pandas()["precision"].tolist() == pytest.approx(
        expected, nan_ok=True
    )
    assert result["recall"] == [row["recall"] for row in scores]
    assert repr(result) == "{'recall': 0.5000, 'precision': 0.7500}"
    assert "precision" not in result.scores[1 if reverse else 0]
    with pytest.raises(KeyError):
        result["unknown"]


def test_evaluation_result_aligns_empty_row_and_explicit_nan():
    result = _evaluation_result([{}, {"recall": math.nan}])

    assert len(result["recall"]) == 2
    assert all(math.isnan(value) for value in result["recall"])
    assert repr(result) == "{'recall': nan}"


def test_evaluation_result_keeps_dense_metric_order_and_means():
    result = _evaluation_result(
        [{"recall": 0.0, "precision": 0.5}, {"precision": 1.0, "recall": 1.0}]
    )

    assert result["recall"] == [0.0, 1.0]
    assert result["precision"] == [0.5, 1.0]
    assert repr(result) == "{'recall': 0.5000, 'precision': 0.7500}"
