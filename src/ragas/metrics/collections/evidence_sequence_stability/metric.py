"""Score successive decisions and compare controlled evidence perturbations."""

from collections.abc import Sequence
from typing import Optional

from ragas.metrics.collections.base import BaseMetric
from ragas.metrics.result import MetricResult

Run = Sequence[Sequence[str]]


def _decisions(run: Run, name: str) -> dict[str, str]:
    """Preserve presentation order and reject ambiguous evidence IDs."""
    if not isinstance(run, (list, tuple)):
        raise ValueError(f"{name} must contain ordered (evidence ID, label) pairs")
    decisions = {}
    for pair in run:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or not all(isinstance(value, str) and value.strip() for value in pair)
        ):
            raise ValueError(f"{name} requires pairs of non-blank strings")
        key, label = pair
        if key in decisions:
            raise ValueError(f"{name} requires unique evidence IDs")
        decisions[key] = label
    return decisions


def _sensitivity(comparisons: dict[int, bool]) -> dict:
    # Both validated variants always have a comparable final round.
    changed = [i for i, different in comparisons.items() if different]
    return {
        "compared_rounds": list(comparisons),
        "changed_rounds": changed,
        "sensitivity": len(changed) / len(comparisons),
        "final_changed": comparisons[max(comparisons)],
    }


def _order(baseline: dict[str, str], variant: dict[str, str]) -> dict:
    if baseline.keys() != variant.keys() or list(baseline) == list(variant):
        raise ValueError("reordered must be a different permutation of the same IDs")
    positions = {key: i for i, key in enumerate(baseline, 1)}
    comparisons = {}
    diverged = False
    furthest = 0
    for i, (original, key) in enumerate(zip(baseline, variant), 1):
        diverged = diverged or original != key
        furthest = max(furthest, positions[key])
        # With unique IDs, i items drawn from the first i positions cover
        # exactly the same set. Earlier differences can still affect the answer.
        if diverged and furthest == i:
            comparisons[i] = baseline[original] != variant[key]
    return _sensitivity(comparisons)


def _distractor(baseline: dict[str, str], variant: dict[str, str]) -> dict:
    original = [key for key in variant if key in baseline]
    if original != list(baseline) or len(variant) == len(baseline):
        raise ValueError(
            "with_distractors must insert new IDs and preserve baseline order"
        )
    comparisons = {}
    inserted = False
    last = None
    for i, (key, label) in enumerate(variant.items(), 1):
        if key in baseline:
            last = key
        else:
            inserted = True
        if inserted and last is not None:
            comparisons[i] = baseline[last] != label
    return _sensitivity(comparisons)


class EvidenceSequenceStability(BaseMetric):
    """Fraction of consecutive baseline pairs matching both reference labels.

    Each run lists (evidence ID, decision after seeing it) pairs for one
    case. Optional variants measure disagreement with the baseline at
    comparable checkpoints. Trace round numbers start at one in each run.
    """

    def __init__(self, name: str = "evidence_sequence_stability", **kwargs):
        super().__init__(name=name, **kwargs)

    async def ascore(
        self,
        reference: Run,
        baseline: Run,
        reordered: Optional[Run] = None,
        with_distractors: Optional[Run] = None,
    ) -> MetricResult:
        """Compare exact labels. Additional IDs must be known distractors."""
        expected = _decisions(reference, "reference")
        actual = _decisions(baseline, "baseline")
        keys = list(expected)
        if len(keys) < 2 or keys != list(actual):
            raise ValueError(
                "reference and baseline need the same ordered IDs (at least two)"
            )

        correct = [actual[key] == expected[key] for key in keys]
        matched = sum(a and b for a, b in zip(correct, correct[1:]))
        total = len(keys) - 1
        output: dict = {
            "incorrect_rounds": [i for i, ok in enumerate(correct, 1) if not ok],
            "regression_rounds": [
                i + 1
                for i in range(1, len(keys))
                if correct[i - 1]
                and not correct[i]
                and expected[keys[i - 1]] == expected[keys[i]]
            ],
        }
        if reordered is not None:
            output["order"] = _order(actual, _decisions(reordered, "reordered"))
        if with_distractors is not None:
            output["distractor"] = _distractor(
                actual, _decisions(with_distractors, "with_distractors")
            )

        return MetricResult(
            value=matched / total,
            reason=f"Both decisions matched in {matched}/{total} adjacent pairs",
            traces={"output": output},
        )
