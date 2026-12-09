import asyncio
import math

import numpy as np
import pytest

from ragas.dataset_schema import SingleTurnSample
from ragas.metrics._datacompy_score import DataCompyScore
from ragas.metrics._nv_metrics import (
    AnswerAccuracy,
    ContextRelevance,
    ResponseGroundedness,
)


@pytest.mark.parametrize(
    "response, expected",
    [
        ("4", 1.0),
        ("4.0", 1.0),
        ("Rating: 4 (scale 0-4)", 1.0),
        ("On a 0-4 scale, rating is 4", 1.0),
        ("100% accurate, rating 4", 1.0),
        ("2", 0.5),
        ("0", 0.0),
    ],
)
def test_answer_accuracy_process_score_parses_standalone_rating(response, expected):
    metric = AnswerAccuracy()
    assert metric.process_score(response) == expected


def test_answer_accuracy_process_score_returns_nan_when_missing():
    metric = AnswerAccuracy()
    assert math.isnan(metric.process_score("No numeric rating provided"))


@pytest.mark.parametrize("cls", [AnswerAccuracy, ContextRelevance, ResponseGroundedness])
def test_nv_metrics_average_scores_is_symmetric_with_nan(cls):
    metric = cls()
    assert metric.average_scores(np.nan, 1.0) == 1.0
    assert metric.average_scores(1.0, np.nan) == 1.0
    assert metric.average_scores(0.5, 1.0) == 0.75
    assert math.isnan(metric.average_scores(np.nan, np.nan))


def test_datacompy_score_zero_matches_and_empty_rows_return_zero():
    class _FakeCompare:
        def __init__(self, *_a, **_k):
            self.column_stats = [{"unequal_cnt": 1}]

        def count_matching_rows(self):
            return 0

    class _FakeDF:
        def __init__(self, shape):
            self.shape = shape

    class _FakePD:
        @staticmethod
        def read_csv(buf):
            text = buf.getvalue().strip()
            rows = max(0, len(text.splitlines()) - 1)
            cols = len(text.splitlines()[0].split(",")) if text else 0
            return _FakeDF((rows, cols))

    scorer = object.__new__(DataCompyScore)
    scorer.mode = "rows"
    scorer.metric = "f1"
    scorer.Compare = _FakeCompare
    scorer.pd = _FakePD()

    sample_disjoint = SingleTurnSample(reference="a,b\n1,2\n", response="a,b\n9,9\n")
    assert asyncio.run(scorer._single_turn_ascore(sample_disjoint, None)) == 0.0

    sample_empty = SingleTurnSample(reference="a,b\n", response="a,b\n")
    assert asyncio.run(scorer._single_turn_ascore(sample_empty, None)) == 0.0
