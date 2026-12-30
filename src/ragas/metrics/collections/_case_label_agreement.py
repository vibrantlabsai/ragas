"""Compare categorical decisions across a fixed set of reviewed cases."""

from collections.abc import Mapping
from typing import Optional

from ragas.metrics.collections.base import BaseMetric
from ragas.metrics.result import MetricResult


class CaseLabelAgreement(BaseMetric):
    """Fraction of reference cases with an exact label match by case ID.

    A missing prediction earns no credit. Extra IDs have no effect on the
    score. The output trace separates coverage from agreement on covered cases.
    """

    def __init__(self, name: str = "case_label_agreement", **kwargs):
        super().__init__(name=name, **kwargs)

    async def ascore(
        self,
        reference_labels: Mapping[str, str],
        predicted_labels: Mapping[str, Optional[str]],
    ) -> MetricResult:
        """Compare two mappings keyed by stable, non-blank string IDs.

        Supply a non-empty reference set. Labels are case-sensitive strings.
        An absent key or a prediction of None marks a missing result.
        """
        for name, labels in (
            ("reference_labels", reference_labels),
            ("predicted_labels", predicted_labels),
        ):
            if not isinstance(labels, Mapping):
                raise ValueError(f"{name} must map case IDs to labels")
            for case_id, label in labels.items():
                if not isinstance(case_id, str) or not case_id.strip():
                    raise ValueError(f"{name} requires non-blank string case IDs")
                if name == "predicted_labels" and label is None:
                    continue
                if not isinstance(label, str) or not label.strip():
                    raise ValueError(f"{name} requires non-blank string labels")

        if not reference_labels:
            raise ValueError("reference_labels cannot be empty")

        missing = []
        disagreements = []
        for case_id, reference in reference_labels.items():
            prediction = predicted_labels.get(case_id)
            if prediction is None:
                missing.append(case_id)
            elif prediction != reference:
                disagreements.append(case_id)

        total = len(reference_labels)
        covered = total - len(missing)
        matched = covered - len(disagreements)
        return MetricResult(
            value=matched / total,
            reason=f"Matched {matched}/{total} reference cases ({covered} covered)",
            traces={
                "output": {
                    "coverage": covered / total,
                    "agreement_on_covered": matched / covered if covered else None,
                    "disagreement_ids": disagreements,
                    "missing_ids": missing,
                    "unexpected_ids": [
                        key for key in predicted_labels if key not in reference_labels
                    ],
                }
            },
        )
