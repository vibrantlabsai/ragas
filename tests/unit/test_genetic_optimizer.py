from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from ragas.optimizers.genetic import GeneticOptimizer
from ragas.optimizers.utils import hamming_distance


def test_hamming_distance_is_symmetric_with_zero_diagonal():
    vectors = np.array(
        [
            [1, 1, 1, 1],
            [0, 0, 0, 0],
            [1, 1, 1, 0],
            [0, 0, 0, 1],
        ]
    )
    distances = hamming_distance(vectors)

    expected = np.array(
        [
            [0, 4, 1, 3],
            [4, 0, 3, 1],
            [1, 3, 0, 4],
            [3, 1, 4, 0],
        ]
    )
    assert np.array_equal(distances, expected)
    assert np.array_equal(distances, distances.T)


def test_hamming_distance_empty_and_mismatched_lengths():
    empty = hamming_distance(np.array([]))
    assert empty.shape == (0, 0)

    with pytest.raises(ValueError, match="same dimensions"):
        hamming_distance([[1, 0], [1, 0, 1]])


def test_cross_over_mutation_selects_closest_distinct_parent():
    optimizer = GeneticOptimizer()
    optimizer.metric = MagicMock()
    optimizer.metric.name = "score"
    optimizer.llm = MagicMock()

    candidates = [
        {"instruction": "c0"},
        {"instruction": "c1"},
        {"instruction": "c2"},
        {"instruction": "c3"},
    ]
    y_true = [1, 1, 1, 1]
    preds_by_candidate = [
        [1, 1, 1, 1],  # closest to c2 (distance 1)
        [0, 0, 0, 0],  # closest to c3 (distance 1)
        [1, 1, 1, 0],  # closest to c0 (distance 1)
        [0, 0, 0, 1],  # closest to c1 (distance 1)
    ]

    def fake_evaluate_candidate(*, candidate, **kwargs):
        idx = candidates.index(candidate)
        result = MagicMock()
        result.to_pandas.return_value = {
            "score": MagicMock(values=np.array(preds_by_candidate[idx]))
        }
        return result

    submitted_pairs = []

    class FakeExecutor:
        def __init__(self, **kwargs):
            pass

        def submit(self, fn, *, parent_x, parent_y, **kwargs):
            submitted_pairs.append((parent_x["instruction"], parent_y["instruction"]))

        def results(self):
            return [{"instruction": f"{x}+{y}"} for x, y in submitted_pairs]

    dataset = MagicMock()
    with (
        patch.object(
            optimizer, "_get_evaluation_dataset", return_value=(MagicMock(), y_true)
        ),
        patch.object(
            optimizer, "evaluate_candidate", side_effect=fake_evaluate_candidate
        ),
        patch("ragas.optimizers.genetic.Executor", FakeExecutor),
    ):
        offspring = optimizer.cross_over_mutation(
            candidates=candidates, dataset=dataset
        )

    assert submitted_pairs == [
        ("c0", "c2"),
        ("c1", "c3"),
        ("c2", "c0"),
        ("c3", "c1"),
    ]
    assert len(offspring) == 4


def test_cross_over_mutation_single_candidate_falls_back_to_itself():
    optimizer = GeneticOptimizer()
    optimizer.metric = MagicMock()
    optimizer.metric.name = "score"
    optimizer.llm = MagicMock()

    candidates = [{"instruction": "only"}]
    result_mock = MagicMock()
    result_mock.to_pandas.return_value = {"score": MagicMock(values=np.array([1, 0]))}

    submitted_pairs = []

    class FakeExecutor:
        def __init__(self, **kwargs):
            pass

        def submit(self, fn, *, parent_x, parent_y, **kwargs):
            submitted_pairs.append((parent_x["instruction"], parent_y["instruction"]))

        def results(self):
            return [{"instruction": "only"}]

    with (
        patch.object(
            optimizer, "_get_evaluation_dataset", return_value=(MagicMock(), [1, 0])
        ),
        patch.object(optimizer, "evaluate_candidate", return_value=result_mock),
        patch("ragas.optimizers.genetic.Executor", FakeExecutor),
    ):
        optimizer.cross_over_mutation(candidates=candidates, dataset=MagicMock())

    assert submitted_pairs == [("only", "only")]
