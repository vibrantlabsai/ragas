import typing as t
from dataclasses import dataclass, field

import pytest
from datasets import Dataset

from ragas.metrics.base import MetricType
from ragas.validation import remap_column_names, validate_supported_metrics

column_maps = [
    {
        "question": "query",
        "answer": "rag_answer",
        "contexts": "rag_contexts",
        "ground_truth": "original_answer",
    },  # all columns present
    {
        "question": "query",
        "answer": "rag_answer",
    },  # subset of columns present
]


def test_validate_required_columns():
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
    from ragas.metrics.base import Metric

    @dataclass
    class MockMetric(Metric):
        name = "mock_metric"  # type: ignore
        _required_columns: t.Dict[MetricType, t.Set[str]] = field(
            default_factory=lambda: {MetricType.SINGLE_TURN: {"user_input", "response"}}
        )

        def init(self, run_config):
            pass

        async def _ascore(self, row, callbacks):
            return 0.0

    m = MockMetric()
    sample1 = SingleTurnSample(user_input="What is X")
    sample2 = SingleTurnSample(user_input="What is Z")
    ds = EvaluationDataset(samples=[sample1, sample2])
    with pytest.raises(ValueError):
        validate_supported_metrics(ds, [m])


def test_valid_data_type():
    from ragas.dataset_schema import EvaluationDataset, MultiTurnSample
    from ragas.messages import HumanMessage
    from ragas.metrics.base import MetricWithLLM, SingleTurnMetric

    @dataclass
    class MockMetric(MetricWithLLM, SingleTurnMetric):
        name = "mock_metric"
        _required_columns: t.Dict[MetricType, t.Set[str]] = field(
            default_factory=lambda: {MetricType.SINGLE_TURN: {"user_input"}}
        )

        def init(self, run_config):
            pass

        async def _single_turn_ascore(self, sample, callbacks):
            return 0.0

        async def _ascore(self, row, callbacks):
            return 0.0

    m = MockMetric()
    sample1 = MultiTurnSample(user_input=[HumanMessage(content="What is X")])
    sample2 = MultiTurnSample(user_input=[HumanMessage(content="What is X")])
    ds = EvaluationDataset(samples=[sample1, sample2])
    with pytest.raises(ValueError):
        validate_supported_metrics(ds, [m])


@pytest.mark.parametrize("column_map", column_maps)
def test_column_remap(column_map):
    """
    test cases:
    - extra columns present in the dataset
    - not all columsn selected
    - column names are different
    """
    TEST_DATASET = Dataset.from_dict(
        {
            "query": [""],
            "rag_answer": [""],
            "rag_contexts": [[""]],
            "original_answer": [""],
            "another_column": [""],
            "rag_answer_v2": [""],
            "rag_contexts_v2": [[""]],
        }
    )
    remapped_dataset = remap_column_names(TEST_DATASET, column_map)
    assert all(col in remapped_dataset.column_names for col in column_map.keys())


def test_column_remap_omit():
    TEST_DATASET = Dataset.from_dict(
        {
            "query": [""],
            "answer": [""],
            "contexts": [[""]],
        }
    )

    column_map = {
        "question": "query",
        "contexts": "contexts",
        "answer": "answer",
    }

    remapped_dataset = remap_column_names(TEST_DATASET, column_map)
    assert remapped_dataset.column_names == ["question", "answer", "contexts"]


def test_validate_unique_metric_names():
    from ragas.metrics.base import SingleTurnMetric
    from ragas.validation import validate_unique_metric_names

    @dataclass
    class Judge(SingleTurnMetric):
        name: str = "judge"
        _required_columns: t.Dict[MetricType, t.Set[str]] = field(
            default_factory=lambda: {MetricType.SINGLE_TURN: {"response"}}
        )

        def init(self, run_config):
            pass

        async def _single_turn_ascore(self, sample, callbacks):
            return 0.0

    # Plain distinct names pass
    validate_unique_metric_names([Judge(name="a"), Judge(name="b")])

    # Plain duplicates raise and deduplicate reported names
    with pytest.raises(ValueError, match=r"Duplicate metric names found: 'judge'\."):
        validate_unique_metric_names(
            [Judge(name="judge"), Judge(name="judge"), Judge(name="judge")]
        )


def test_validate_unique_metric_names_with_modes():
    from ragas.metrics.base import SingleTurnMetric
    from ragas.validation import validate_unique_metric_names

    @dataclass
    class ModeJudge(SingleTurnMetric):
        name: str = "fc"
        mode: str = "precision"
        _required_columns: t.Dict[MetricType, t.Set[str]] = field(
            default_factory=lambda: {MetricType.SINGLE_TURN: {"response"}}
        )

        def init(self, run_config):
            pass

        async def _single_turn_ascore(self, sample, callbacks):
            return 0.0

    @dataclass
    class PlainJudge(SingleTurnMetric):
        name: str = "fc(mode=precision)"
        _required_columns: t.Dict[MetricType, t.Set[str]] = field(
            default_factory=lambda: {MetricType.SINGLE_TURN: {"response"}}
        )

        def init(self, run_config):
            pass

        async def _single_turn_ascore(self, sample, callbacks):
            return 0.0

    # Same name with different modes produces distinct result keys
    validate_unique_metric_names(
        [ModeJudge(name="fc", mode="precision"), ModeJudge(name="fc", mode="recall")]
    )

    # Same name and same mode collides
    with pytest.raises(
        ValueError, match=r"Duplicate metric names found: 'fc\(mode=precision\)'"
    ):
        validate_unique_metric_names(
            [
                ModeJudge(name="fc", mode="precision"),
                ModeJudge(name="fc", mode="precision"),
            ]
        )

    # Mode metric key colliding with a plain metric name also raises
    with pytest.raises(
        ValueError, match=r"Duplicate metric names found: 'fc\(mode=precision\)'"
    ):
        validate_unique_metric_names(
            [ModeJudge(name="fc", mode="precision"), PlainJudge()]
        )


def test_evaluate_rejects_duplicate_metric_names_before_running():
    from ragas import evaluate
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
    from ragas.metrics.base import SingleTurnMetric

    calls = []

    @dataclass
    class Judge(SingleTurnMetric):
        name: str = "judge"
        score: float = 0.0
        _required_columns: t.Dict[MetricType, t.Set[str]] = field(
            default_factory=lambda: {MetricType.SINGLE_TURN: {"response"}}
        )

        def init(self, run_config):
            calls.append(("init", self.score))

        async def _single_turn_ascore(self, sample, callbacks):
            calls.append(("score", self.score))
            return self.score

    ds = EvaluationDataset([SingleTurnSample(user_input="q0", response="a0")])
    with pytest.raises(ValueError, match="Duplicate metric names found: 'judge'"):
        evaluate(
            ds,
            metrics=[Judge(name="judge", score=0.0), Judge(name="judge", score=1.0)],
            llm=None,
            embeddings=None,
            show_progress=False,
        )

    assert calls == []
