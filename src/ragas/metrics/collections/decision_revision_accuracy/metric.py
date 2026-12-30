"""Evaluate decisions before and after an evidence update."""

from collections.abc import Mapping
from typing import Optional

from ragas.metrics.collections.base import BaseMetric
from ragas.metrics.result import MetricResult


def _validate_labels(
    labels: Mapping[str, Optional[str]], name: str, *, allow_missing: bool = False
) -> None:
    if not isinstance(labels, Mapping):
        raise ValueError(f"{name} must map case IDs to labels")
    for key, label in labels.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{name} requires non-blank string case IDs")
        if allow_missing and label is None:
            continue
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"{name} requires non-blank string labels")


class DecisionRevisionAccuracy(BaseMetric):
    """Fraction of reference cases with both decisions correct.

    Compare exact labels by case ID. The trace reports accuracy separately
    for cases that require a revision and cases that should remain stable.
    A subgroup with no reference cases has undefined accuracy (None).
    """

    def __init__(self, name: str = "decision_revision_accuracy", **kwargs):
        super().__init__(name=name, **kwargs)

    async def ascore(
        self,
        reference_before: Mapping[str, str],
        reference_after: Mapping[str, str],
        predicted_before: Mapping[str, Optional[str]],
        predicted_after: Mapping[str, Optional[str]],
    ) -> MetricResult:
        """Score paired runs. Missing keys and None mark absent predictions."""
        _validate_labels(reference_before, "reference_before")
        _validate_labels(reference_after, "reference_after")
        _validate_labels(predicted_before, "predicted_before", allow_missing=True)
        _validate_labels(predicted_after, "predicted_after", allow_missing=True)
        if not reference_before or reference_before.keys() != reference_after.keys():
            raise ValueError("Both references must have the same non-empty set of IDs")

        groups: dict[str, list[str]] = {
            "correct_revision_ids": [],
            "correct_retention_ids": [],
            "missed_revision_ids": [],
            "unnecessary_revision_ids": [],
            "wrong_target_ids": [],
            "initial_mismatch_ids": [],
            "incomplete_ids": [],
        }
        revisions = final_matches = 0
        for key, initial in reference_before.items():
            target = reference_after[key]
            before = predicted_before.get(key)
            after = predicted_after.get(key)
            should_change = initial != target
            revisions += int(should_change)
            final_matches += int(after == target)

            # Only attribute a revision error when the starting point was correct.
            if before is None or after is None:
                outcome = "incomplete_ids"
            elif before != initial:
                outcome = "initial_mismatch_ids"
            elif after == target:
                outcome = (
                    "correct_revision_ids" if should_change else "correct_retention_ids"
                )
            elif not should_change:
                outcome = "unnecessary_revision_ids"
            elif after == before:
                outcome = "missed_revision_ids"
            else:
                outcome = "wrong_target_ids"
            groups[outcome].append(key)

        total = len(reference_before)
        stable = total - revisions
        changed = len(groups["correct_revision_ids"])
        kept = len(groups["correct_retention_ids"])
        extra = (
            predicted_before.keys() | predicted_after.keys()
        ) - reference_before.keys()
        return MetricResult(
            value=(changed + kept) / total,
            reason=f"Both decisions matched in {changed + kept}/{total} cases",
            traces={
                "output": {
                    "revision_accuracy": changed / revisions if revisions else None,
                    "retention_accuracy": kept / stable if stable else None,
                    "final_accuracy": final_matches / total,
                    "unexpected_ids": sorted(extra),
                    **groups,
                }
            },
        )
