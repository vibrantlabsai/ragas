"""Measure retrieval and handling of annotated counterevidence for one case."""

from collections.abc import Mapping
from typing import Literal

from ragas.metrics.collections.base import BaseMetric
from ragas.metrics.result import MetricResult

Decision = Literal["accept", "exclude"]


class CounterevidenceRecall(BaseMetric):
    """Fraction of required counterevidence IDs found in the retrieval log.

    Each reference item must be checked, even when the expected decision is
    to exclude it. The trace distinguishes retrieval misses from subsequent
    decision errors. Both rates use the full reference set as denominator.
    """

    def __init__(self, name: str = "counterevidence_recall", **kwargs):
        super().__init__(name=name, **kwargs)

    async def ascore(
        self,
        reference_decisions: Mapping[str, Decision],
        retrieved_context_ids: list[str],
        predicted_decisions: Mapping[str, Decision],
    ) -> MetricResult:
        """Compare exact, case-sensitive IDs. Omit unassessed predictions.

        Each reference receives one outcome. The additional list of decisions
        without a retrieval record can overlap with missing references.
        """
        for name, decisions in (
            ("reference_decisions", reference_decisions),
            ("predicted_decisions", predicted_decisions),
        ):
            if not isinstance(decisions, Mapping):
                raise ValueError(f"{name} must map evidence IDs to decisions")
            for key, decision in decisions.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError(f"{name} requires non-blank string IDs")
                if decision not in ("accept", "exclude"):
                    raise ValueError(f"{name} decisions must be 'accept' or 'exclude'")
        if not reference_decisions:
            raise ValueError("reference_decisions cannot be empty")
        if not isinstance(retrieved_context_ids, list) or not all(
            isinstance(key, str) and key.strip() for key in retrieved_context_ids
        ):
            raise ValueError(
                "retrieved_context_ids must be a list of non-blank strings"
            )

        retrieved = set(retrieved_context_ids)
        correct, missing, unassessed = [], [], []
        wrongly_accepted, wrongly_excluded = [], []
        for key, expected in reference_decisions.items():
            actual = predicted_decisions.get(key)
            if key not in retrieved:
                missing.append(key)
            elif actual is None:
                unassessed.append(key)
            elif actual == expected:
                correct.append(key)
            elif actual == "accept":
                wrongly_accepted.append(key)
            else:
                wrongly_excluded.append(key)

        total = len(reference_decisions)
        found = total - len(missing)
        return MetricResult(
            value=found / total,
            reason=f"Retrieved {found}/{total} items, correctly handled {len(correct)}/{total}",
            traces={
                "output": {
                    "correct_disposition_rate": len(correct) / total,
                    "correct_ids": correct,
                    "missing_ids": missing,
                    "unassessed_ids": unassessed,
                    "wrongly_accepted_ids": wrongly_accepted,
                    "wrongly_excluded_ids": wrongly_excluded,
                    "unretrieved_decision_ids": [
                        key for key in predicted_decisions if key not in retrieved
                    ],
                }
            },
        )
