"""Judge agreement metric - Modern collections implementation."""

import typing as t

from ragas.metrics.collections.base import BaseMetric
from ragas.metrics.result import MetricResult

from .util import JudgeAgreementResult, compute_judge_agreement


class JudgeAgreement(BaseMetric):
    """
    Measure categorical agreement between an LLM judge and a reference.

    The metric calculates Cohen's kappa over paired labels for the same
    items. It is deterministic and does not call an LLM: the judge labels are
    supplied by the caller, as are the human or second judge reference labels.

    Cohen's kappa is ``(observed_agreement - expected_agreement) /
    (1 - expected_agreement)``. A value of 1 indicates perfect agreement,
    0 indicates the agreement expected from the two raters' label
    frequencies, and a negative value indicates less agreement than that
    chance baseline.

    The complete result from the most recent calculation is available as
    ``last_result``. It includes observed agreement, agreement
    expected by chance, and agreement for each label in addition to kappa.

    Usage:
        >>> from ragas.metrics.collections import JudgeAgreement
        >>>
        >>> metric = JudgeAgreement()
        >>> result = await metric.ascore(
        ...     judge_labels=["pass", "pass", "fail", "fail"],
        ...     reference_labels=["pass", "fail", "fail", "fail"],
        ... )
        >>> print(result.value)
        0.5
        >>> print(metric.last_result.observed_agreement)
        0.75

    Attributes:
        name: The metric name.
        allowed_values: Cohen's kappa range (-1.0 to 1.0).
        last_result: Structured agreement details from the latest scoring
            call, or ``None`` before the metric has been run.
    """

    last_result: t.Optional[JudgeAgreementResult]

    def __init__(self, name: str = "judge_agreement", **kwargs):
        """
        Initialize JudgeAgreement.

        Args:
            name: The metric name (default: "judge_agreement").
            **kwargs: Additional arguments passed to BaseMetric. The metric
                range defaults to (-1.0, 1.0), the possible range of
                Cohen's kappa.
        """
        kwargs.setdefault("allowed_values", (-1.0, 1.0))
        super().__init__(name=name, **kwargs)
        self.last_result = None

    async def ascore(
        self,
        judge_labels: t.Iterable[t.Hashable],
        reference_labels: t.Iterable[t.Hashable],
    ) -> MetricResult:
        """
        Calculate Cohen's kappa asynchronously.

        Args:
            judge_labels: One categorical label per item from the judge.
            reference_labels: The reference label for each corresponding
                item, in the same order.

        Returns:
            MetricResult whose value is Cohen's kappa. The result's reason
            summarizes observed agreement and agreement expected by chance; complete
            statistics are stored on ``last_result``.

        Raises:
            ValueError: If the label sequences have different lengths, are
                empty, are unordered containers such as sets, or contain
                missing labels (None, NaN, pd.NA, or NaT) or unhashable
                labels.
        """
        agreement = compute_judge_agreement(judge_labels, reference_labels)
        self.last_result = agreement

        return MetricResult(
            value=agreement.kappa,
            reason=(
                f"Cohen's kappa is {agreement.kappa:.3f} over "
                f"{agreement.num_items} items (observed agreement "
                f"{agreement.observed_agreement:.1%}; agreement expected "
                f"by chance {agreement.expected_agreement:.1%})."
            ),
        )
