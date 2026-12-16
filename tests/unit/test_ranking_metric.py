import pytest

from ragas.metrics import RankingMetric


def test_ranking_metric_get_correlation_raises_on_unequal_lengths():
    metric = RankingMetric(name="ranking", prompt="Rank: {x}", allowed_values=2)
    with pytest.raises(ValueError, match="same length"):
        metric.get_correlation([["a", "b"], ["c", "d"]], [["a", "b"]])
    with pytest.raises(ValueError, match="same length"):
        metric.get_correlation([["a", "b"]], [["a", "b"], ["c", "d"]])


def test_ranking_metric_get_correlation_raises_on_empty_inputs():
    metric = RankingMetric(name="ranking", prompt="Rank: {x}", allowed_values=2)
    with pytest.raises(ValueError, match="empty"):
        metric.get_correlation([], [])
