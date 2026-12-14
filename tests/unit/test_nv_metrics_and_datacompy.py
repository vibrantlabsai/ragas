import math

import pytest

from ragas.dataset_schema import SingleTurnSample
from ragas.metrics._datacompy_score import DataCompyScore
from ragas.metrics._nv_metrics import (
    AnswerAccuracy,
    ContextRelevance,
    ResponseGroundedness,
)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("4", 1.0),
        ("4.0", 1.0),
        ("Rating: 4 (scale 0-4)", 1.0),
        ("100% accurate, rating 4", 1.0),
        ("2", 0.5),
        ("0", 0.0),
    ],
)
def test_answer_accuracy_process_score_avoids_zero_substring_trap(response, expected):
    metric = AnswerAccuracy()
    assert metric.process_score(response) == expected


def test_answer_accuracy_process_score_returns_nan_for_invalid_response():
    metric = AnswerAccuracy()
    assert math.isnan(metric.process_score("no rating"))


@pytest.mark.parametrize("metric_cls", [ContextRelevance, ResponseGroundedness])
def test_nv_two_point_metrics_process_score(metric_cls):
    metric = metric_cls()
    assert metric.process_score("2.0") == 1.0
    assert metric.process_score("Rating: 2 (scale 0-2)") == 1.0
    assert metric.process_score("100% supported, rating 1") == 0.5
    assert metric.process_score("0") == 0.0
    assert math.isnan(metric.process_score("unparseable"))


@pytest.mark.parametrize(
    "metric_cls", [AnswerAccuracy, ContextRelevance, ResponseGroundedness]
)
def test_nv_average_scores_is_order_independent_with_nan(metric_cls):
    metric = metric_cls()
    nan = float("nan")
    assert metric.average_scores(nan, 1.0) == 1.0
    assert metric.average_scores(1.0, nan) == 1.0
    assert math.isnan(metric.average_scores(nan, nan))
    assert metric.average_scores(0.5, 1.0) == 0.75


@pytest.mark.asyncio
async def test_datacompy_score_zero_matches_and_empty_dataframe():
    class FakeDF:
        def __init__(self, rows, cols):
            self.shape = (rows, cols)

    class FakeCompare:
        def __init__(self, df1, df2, on_index=True):
            self.column_stats = [{"unequal_cnt": 1}]

        def count_matching_rows(self):
            return 0

    metric = object.__new__(DataCompyScore)
    metric.mode = "rows"
    metric.metric = "f1"
    metric.Compare = FakeCompare
    metric.pd = type("FakePd", (), {"read_csv": staticmethod(lambda _: FakeDF(2, 2))})()

    sample = SingleTurnSample(reference="a,b\n1,2", response="a,b\n3,4")
    assert await metric._single_turn_ascore(sample, callbacks=[]) == 0.0

    metric.mode = "columns"
    assert await metric._single_turn_ascore(sample, callbacks=[]) == 0.0

    metric.pd = type(
        "EmptyPd", (), {"read_csv": staticmethod(lambda _: FakeDF(0, 0))}
    )()
    metric.mode = "rows"
    assert await metric._single_turn_ascore(sample, callbacks=[]) == 0.0
