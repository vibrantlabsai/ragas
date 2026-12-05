"""Tests for RankingMetric.get_correlation and its rank-correlation helpers."""

import pytest

from ragas.metrics import RankingMetric
from ragas.metrics.ranking import _kendall_tau_b, _parse_ranking

metric = RankingMetric(name="test_ranking", prompt="Rank these: {items}")


class TestParseRanking:
    """Labels reach get_correlation stringified by validate_alignment."""

    def test_parses_stringified_list(self):
        assert _parse_ranking("['a', 'b', 'c']") == ["a", "b", "c"]

    def test_parses_stringified_tuple(self):
        assert _parse_ranking("('a', 'b')") == ["a", "b"]

    def test_casts_non_string_items(self):
        assert _parse_ranking("[1, 2]") == ["1", "2"]

    def test_accepts_sequences_directly(self):
        assert _parse_ranking(["a", "b"]) == ["a", "b"]

    def test_unparseable_string_becomes_single_item(self):
        assert _parse_ranking("pass") == ["pass"]


class TestKendallTauB:
    def test_identical_ranks(self):
        assert _kendall_tau_b([0, 1, 2], [0, 1, 2]) == pytest.approx(1.0)

    def test_reversed_ranks(self):
        assert _kendall_tau_b([0, 1, 2], [2, 1, 0]) == pytest.approx(-1.0)

    def test_single_adjacent_swap(self):
        assert _kendall_tau_b([0, 1, 2], [0, 2, 1]) == pytest.approx(1 / 3)

    def test_ties_are_adjusted(self):
        # tau-b divides by the tie-adjusted denominator, unlike tau-a.
        assert _kendall_tau_b([0, 0, 1], [0, 1, 1]) == pytest.approx(0.5)

    def test_undefined_when_one_side_is_constant(self):
        assert _kendall_tau_b([0, 0, 0], [0, 1, 2]) == 0.0

    def test_pairs_tied_on_both_sides_are_ignored(self):
        assert _kendall_tau_b([0, 0, 1], [0, 0, 1]) == pytest.approx(1.0)


class TestGetCorrelation:
    def test_identical_rankings(self):
        assert metric.get_correlation(["['a','b','c']"], ["['a','b','c']"]) == 1.0

    def test_reversed_ranking(self):
        assert metric.get_correlation(["['a','b','c']"], ["['c','b','a']"]) == -1.0

    def test_partial_agreement(self):
        score = metric.get_correlation(["['a','b','c']"], ["['a','c','b']"])
        assert score == pytest.approx(1 / 3)

    def test_averages_over_pairs(self):
        score = metric.get_correlation(
            ["['a','b','c']", "['x','y','z']"],
            ["['a','b','c']", "['z','y','x']"],
        )
        assert score == pytest.approx(0.0)

    def test_items_missing_from_a_ranking_rank_last(self):
        # 'c' and 'd' swap positions, 'a' and 'b' keep theirs.
        score = metric.get_correlation(["['a','b','c']"], ["['a','b','d']"])
        assert 0.0 < score < 1.0

    def test_single_item_rankings(self):
        assert metric.get_correlation(["['a']"], ["['a']"]) == 1.0
        assert metric.get_correlation(["['a']"], ["['b']"]) == -1.0

    def test_unparseable_labels_do_not_raise(self):
        # Regression: the previous implementation called cohen_kappa_score on
        # two bare strings, which raised InvalidParameterError.
        assert metric.get_correlation(["pass"], ["fail"]) == -1.0

    def test_empty_inputs(self):
        assert metric.get_correlation([], []) == 0.0

    def test_ignores_extra_predictions(self):
        assert metric.get_correlation(["['a','b']"], ["['a','b']", "['x','y']"]) == 1.0
