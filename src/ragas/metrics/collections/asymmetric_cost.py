"""Cost-sensitive evaluation of paired binary decisions."""

import math
import typing as t

from ragas.metrics.collections.base import BaseMetric
from ragas.metrics.result import MetricResult


class AsymmetricDecisionCost(BaseMetric):
    """Mean decision cost divided by the larger error cost (lower is better).

    Supply one prediction and verified boolean reference per case in the
    same order. Correct decisions have zero cost. The trace identifies
    errors by zero-based position without storing the underlying inputs.
    """

    def __init__(
        self,
        false_positive_cost: float = 1.0,
        false_negative_cost: float = 1.0,
        name: str = "asymmetric_decision_cost",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        for cost in (false_positive_cost, false_negative_cost):
            if (
                isinstance(cost, bool)
                or not isinstance(cost, (int, float))
                or cost < 0
                or not math.isfinite(cost)
            ):
                raise ValueError("Costs must be finite non-negative numbers")
        if max(false_positive_cost, false_negative_cost) == 0:
            raise ValueError("At least one cost must be positive")
        self.false_positive_cost = false_positive_cost
        self.false_negative_cost = false_negative_cost

    async def ascore(
        self, predictions: t.List[bool], references: t.List[bool]
    ) -> MetricResult:
        """Calculate normalized cost for one aligned panel of decisions."""
        for labels in (predictions, references):
            if (
                not isinstance(labels, list)
                or not labels
                or any(not isinstance(v, bool) for v in labels)
            ):
                raise ValueError("Expected non-empty lists of booleans")
        if len(predictions) != len(references):
            raise ValueError("Predictions and references must have equal lengths")

        fp, fn = [], []
        for index, (predicted, expected) in enumerate(zip(predictions, references)):
            if predicted and not expected:
                fp.append(index)
            elif expected and not predicted:
                fn.append(index)

        scale = max(self.false_positive_cost, self.false_negative_cost)
        # Scale first so a sum of many large, finite costs cannot overflow.
        loss = (
            len(fp) * (self.false_positive_cost / scale)
            + len(fn) * (self.false_negative_cost / scale)
        ) / len(references)
        return MetricResult(
            value=loss,
            traces={
                "output": {
                    "false_positive_indices": fp,
                    "false_negative_indices": fn,
                    "mean_cost": loss * scale,
                    "case_count": len(references),
                }
            },
        )
