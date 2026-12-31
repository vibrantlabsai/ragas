"""Brier score for forecasts of a binary event."""

from math import fsum

from ragas.metrics.collections.base import BaseMetric
from ragas.metrics.result import MetricResult


class BrierScore(BaseMetric):
    """Mean squared error of event probabilities. Lower is better."""

    def __init__(self, name: str = "brier_score", **base_kwargs):
        super().__init__(name=name, **base_kwargs)

    async def ascore(
        self, probabilities: list[float], outcomes: list[bool]
    ) -> MetricResult:
        """Score one cohort of probabilities and observed events aligned by position.

        Each probability refers to the same positive event as its boolean
        outcome. Pass separate cohorts to batch_score for separate means.
        """
        if (
            not isinstance(probabilities, list)
            or not isinstance(outcomes, list)
            or not probabilities
            or len(probabilities) != len(outcomes)
        ):
            raise ValueError("Supply non-empty lists of equal length")
        if any(
            isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 1
            for p in probabilities
        ):
            raise ValueError("Probabilities must be finite numbers in [0, 1]")
        if any(not isinstance(y, bool) for y in outcomes):
            raise ValueError("Outcomes must be booleans")

        squared_errors = [(p - int(y)) ** 2 for p, y in zip(probabilities, outcomes)]
        return MetricResult(
            value=fsum(squared_errors) / len(squared_errors),
            reason=f"Mean squared error over {len(outcomes)} binary events (lower is better)",
            traces={"output": {"squared_errors": squared_errors}},
        )
