"""Utilities for calculating agreement between two sets of categorical labels."""

import math
import typing as t
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class PerLabelAgreement:
    """Agreement statistics for one label.

    Attributes:
        label: The categorical label.
        judge_count: Number of items assigned this label by the judge.
        reference_count: Number of items assigned this label by the reference.
        agreed_count: Number of items assigned this label by both.
        agreement: Of the items assigned this label by either the judge or the
            reference, the fraction assigned this label by both.
    """

    label: t.Hashable
    judge_count: int
    reference_count: int
    agreed_count: int
    agreement: float

    def to_dict(self) -> t.Dict[str, t.Any]:
        """Return a dictionary representation of the label statistics."""
        return {
            "label": self.label,
            "judge_count": self.judge_count,
            "reference_count": self.reference_count,
            "agreed_count": self.agreed_count,
            "agreement": self.agreement,
        }


@dataclass(frozen=True)
class JudgeAgreementResult:
    """Structured result returned by :func:`compute_judge_agreement`.

    Attributes:
        kappa: Cohen's kappa.
        observed_agreement: Fraction of items given the same label by both.
        expected_agreement: Agreement expected from the two label
            distributions if the labels were assigned independently.
        num_items: Number of paired labels.
        labels: Labels used by the judge, the reference, or both, in
            first-seen order.
        per_label_agreement: Agreement statistics keyed by label.
    """

    kappa: float
    observed_agreement: float
    expected_agreement: float
    num_items: int
    labels: t.Tuple[t.Hashable, ...]
    per_label_agreement: t.Dict[t.Hashable, PerLabelAgreement]

    def to_dict(self) -> t.Dict[str, t.Any]:
        """Return a dictionary representation of the agreement result."""
        return {
            "kappa": self.kappa,
            "observed_agreement": self.observed_agreement,
            "expected_agreement": self.expected_agreement,
            "num_items": self.num_items,
            "labels": list(self.labels),
            "per_label_agreement": {
                label: agreement.to_dict()
                for label, agreement in self.per_label_agreement.items()
            },
        }


def _validate_labels(labels: t.Iterable[t.Hashable], name: str) -> t.List[t.Hashable]:
    """Validate and copy an iterable of categorical labels.

    Lists and tuples are the expected inputs; other ordered non-string
    iterables of labels, such as NumPy arrays and pandas Series, are also
    accepted. Unordered containers such as sets are rejected because the
    labels are paired by position, and NaN labels are rejected because NaN
    is not equal to itself, so it could never register as agreement.
    """
    if isinstance(labels, (str, bytes, t.Mapping)):
        raise ValueError(f"{name} must be a sequence of categorical labels")
    if isinstance(labels, (set, frozenset)):
        raise ValueError(
            f"{name} must be an ordered sequence of categorical labels; "
            "unordered containers such as sets are not accepted"
        )

    try:
        validated = list(labels)
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence of categorical labels") from exc
    for label in validated:
        if label is None:
            raise ValueError(f"{name} must not contain None labels")
        if isinstance(label, float) and math.isnan(label):
            raise ValueError(f"{name} must not contain NaN labels")
        try:
            hash(label)
        except TypeError as exc:
            raise ValueError(f"{name} must contain only hashable labels") from exc
    return validated


def compute_judge_agreement(
    judge_labels: t.Iterable[t.Hashable],
    reference_labels: t.Iterable[t.Hashable],
) -> JudgeAgreementResult:
    """Compute Cohen's kappa and related agreement statistics.

    Args:
        judge_labels: One categorical label per item from an LLM judge or
            another automated rater.
        reference_labels: The corresponding label for each item from a human
            reference or a second judge. The two sequences must be in the
            same item order.

    Returns:
        A :class:`JudgeAgreementResult` containing Cohen's kappa, observed
        and chance-expected agreement, and per-label agreement.

    Raises:
        ValueError: If the sequences have different lengths, are empty, are
            unordered containers such as sets, or contain missing (None or
            NaN) or unhashable labels.

    Note:
        Cohen's kappa is undefined when both raters use one identical label
        for every item because chance-expected agreement is 1. This function
        follows the convention of returning ``1.0`` for that case because the
        observed agreement is also perfect.
    """
    judge = _validate_labels(judge_labels, "judge_labels")
    reference = _validate_labels(reference_labels, "reference_labels")

    if len(judge) != len(reference):
        raise ValueError(
            "judge_labels and reference_labels must have the same length: "
            f"got {len(judge)} and {len(reference)}"
        )
    if not judge:
        raise ValueError("judge_labels and reference_labels must not be empty")

    num_items = len(judge)
    labels = tuple(dict.fromkeys([*judge, *reference]))
    judge_counts = Counter(judge)
    reference_counts = Counter(reference)

    observed_agreement = (
        sum(
            1
            for judge_label, reference_label in zip(judge, reference)
            if judge_label == reference_label
        )
        / num_items
    )
    expected_agreement = sum(
        (judge_counts[label] / num_items) * (reference_counts[label] / num_items)
        for label in labels
    )

    if math.isclose(expected_agreement, 1.0, rel_tol=0.0, abs_tol=1e-12):
        kappa = 1.0 if observed_agreement == 1.0 else 0.0
    else:
        kappa = (observed_agreement - expected_agreement) / (1.0 - expected_agreement)

    per_label_agreement: t.Dict[t.Hashable, PerLabelAgreement] = {}
    for label in labels:
        agreed_count = sum(
            1
            for judge_label, reference_label in zip(judge, reference)
            if judge_label == reference_label == label
        )
        either_count = judge_counts[label] + reference_counts[label] - agreed_count
        per_label_agreement[label] = PerLabelAgreement(
            label=label,
            judge_count=judge_counts[label],
            reference_count=reference_counts[label],
            agreed_count=agreed_count,
            agreement=agreed_count / either_count if either_count else 0.0,
        )

    return JudgeAgreementResult(
        kappa=float(kappa),
        observed_agreement=float(observed_agreement),
        expected_agreement=float(expected_agreement),
        num_items=num_items,
        labels=labels,
        per_label_agreement=per_label_agreement,
    )


def cohens_kappa(
    judge_labels: t.Iterable[t.Hashable],
    reference_labels: t.Iterable[t.Hashable],
) -> float:
    """Return Cohen's kappa for two paired sequences of categorical labels."""
    return compute_judge_agreement(judge_labels, reference_labels).kappa
