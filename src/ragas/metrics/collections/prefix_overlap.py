"""Ranked retrieval stability without relevance labels."""

import typing as t
from statistics import mean

from ragas.metrics.collections.base import BaseMetric
from ragas.metrics.result import MetricResult


class AveragePrefixOverlap(BaseMetric):
    """Mean top-d set overlap for d from one to the shared cutoff.

    Compare two ordered lists of distinct nonblank string IDs. A higher value
    indicates more stable rankings. The metric is symmetric and runs in O(k)
    expected time and O(k) space for rankings of length k.
    """

    def __init__(self, name: str = "average_prefix_overlap", **kwargs):
        super().__init__(name=name, **kwargs)

    async def ascore(
        self, baseline_ids: t.List[str], candidate_ids: t.List[str]
    ) -> MetricResult:
        """Return overlap averaged over prefixes, with one trace entry per depth."""
        for ids in (baseline_ids, candidate_ids):
            if not isinstance(ids, list) or not ids:
                raise ValueError("Provide two non-empty lists of IDs")
            if any(not isinstance(item, str) or not item.strip() for item in ids):
                raise ValueError("IDs must be nonblank strings")
            if len(set(ids)) != len(ids):
                raise ValueError("Each ranking must contain unique IDs")
        if len(baseline_ids) != len(candidate_ids):
            raise ValueError("Rankings must have equal lengths")

        baseline: t.Set[str] = set()
        candidate: t.Set[str] = set()
        common = 0
        overlaps = []
        for depth, (left, right) in enumerate(zip(baseline_ids, candidate_ids), 1):
            # Add one shared ID for a tie or up to two previously unmatched IDs.
            if left == right:
                common += 1
            else:
                common += int(left in candidate) + int(right in baseline)
            baseline.add(left)
            candidate.add(right)
            overlaps.append(common / depth)
        return MetricResult(
            value=mean(overlaps), traces={"output": {"overlap_by_depth": overlaps}}
        )
