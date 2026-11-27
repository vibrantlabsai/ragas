"""Utilities for calculating agreement between two sets of categorical labels."""

import math
import typing as t
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import pandas as pd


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
            order in which they are first seen.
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


def _is_nan_label(label: t.Hashable) -> bool:
    """Return True for a NaN label in any numeric type that can arrive.

    The check is scoped by type so legitimate labels are never affected.
    It covers Python floats (including NumPy float64, a float subclass),
    NumPy floating and complex scalars of every width, Python complex
    values with a NaN component, and Decimal values, whose ``is_nan``
    also covers signaling NaN.
    """
    if isinstance(label, float):
        return math.isnan(label)
    if isinstance(label, complex):
        return math.isnan(label.real) or math.isnan(label.imag)
    if isinstance(label, np.floating):
        return bool(np.isnan(label))
    if isinstance(label, np.complexfloating):
        return bool(np.isnan(label.real) or np.isnan(label.imag))
    if isinstance(label, Decimal):
        return label.is_nan()
    return False


def _is_missing_label(label: t.Hashable) -> bool:
    """Return True for a pandas or NumPy sentinel label that marks a missing value.

    Covers ``pd.NA``, ``pd.NaT``, and NumPy datetime64 or timedelta64
    NaT values of every unit. These sentinels are hashable, so the
    hashability check cannot catch them: ``pd.NA`` then crashes the
    agreement sum because its equality has no truth value, and the NaT
    forms compare unequal to themselves, so they silently corrupt the
    agreement statistics instead of registering as agreement.
    """
    if label is pd.NA or label is pd.NaT:
        return True
    if isinstance(label, (np.datetime64, np.timedelta64)):
        return bool(np.isnat(label))
    return False


def _validate_labels(labels: t.Iterable[t.Hashable], name: str) -> t.List[t.Hashable]:
    """Validate and copy an iterable of categorical labels.

    Lists and tuples are the expected inputs; other ordered iterables
    of labels that are not strings, such as NumPy arrays and pandas
    Series, are also accepted. Unordered containers such as sets are rejected because the
    labels are paired by position, and missing labels are rejected in
    every form the accepted containers can carry: None, NaN in any
    numeric type or width, and the pandas and NumPy missing sentinels
    pd.NA and NaT. A missing label could never register as agreement:
    NaN and NaT are not equal to themselves, and pd.NA has no equality
    truth value, so scoring one would crash or silently corrupt the
    agreement statistics.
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
        if _is_missing_label(label):
            raise ValueError(
                f"{name} must not contain missing labels such as pd.NA or NaT"
            )
        if _is_nan_label(label):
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
        and agreement expected by chance, and agreement for each label.

    Raises:
        ValueError: If the sequences have different lengths, are empty, are
            unordered containers such as sets, or contain missing labels
            (None, NaN, pd.NA, or NaT) or unhashable labels.

    Note:
        Cohen's kappa is undefined when both raters use one identical label
        for every item because agreement expected by chance is 1. This function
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
