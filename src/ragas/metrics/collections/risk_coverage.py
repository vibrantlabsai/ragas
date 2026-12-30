"""Evaluate selective prediction at the thresholds attainable with tied scores."""

from itertools import groupby
from math import fsum
from operator import itemgetter

from ragas.metrics.collections.base import BaseMetric
from ragas.metrics.result import MetricResult


class RiskCoverageArea(BaseMetric):
    """Empirical area under the risk-coverage curve. Lower is better."""

    def __init__(self, name: str = "risk_coverage_area", **base_kwargs):
        super().__init__(name=name, **base_kwargs)

    async def ascore(
        self, confidences: list[float], correct: list[bool]
    ) -> MetricResult:
        """Score one labeled cohort with higher scores indicating more confidence.

        Pair predictions and correctness labels by position. A threshold accepts
        all examples at or above it. Weight the error rate at each threshold by
        the increase in coverage, keeping equal confidence scores together.
        """
        if (
            not isinstance(confidences, list)
            or not isinstance(correct, list)
            or not confidences
            or len(confidences) != len(correct)
        ):
            raise ValueError("Expected non-empty lists of equal length")
        if any(
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not 0 <= score <= 1
            for score in confidences
        ):
            raise ValueError("Confidences must be finite numbers in [0, 1]")
        if any(not isinstance(label, bool) for label in correct):
            raise ValueError("Correctness labels must be booleans")

        by_score = itemgetter(0)
        ranked = sorted(zip(confidences, correct), key=by_score, reverse=True)
        total = len(ranked)
        accepted = errors = 0
        areas = []
        curve = []
        for threshold, group in groupby(ranked, key=by_score):
            previous = accepted
            for _, label in group:
                accepted += 1
                errors += int(not label)
            risk = errors / accepted
            areas.append((accepted - previous) * risk)
            curve.append(
                {
                    "threshold": threshold,
                    "accepted": accepted,
                    "coverage": accepted / total,
                    "risk": risk,
                }
            )

        return MetricResult(
            value=fsum(areas) / total,
            reason=f"Evaluated {total} predictions at {len(curve)} thresholds (lower area is better)",
            traces={"output": {"curve": curve}},
        )
