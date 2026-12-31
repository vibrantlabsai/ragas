"""Measure retrieval of explicitly excluded sources in a ranked prefix."""

from typing import Optional

from ragas.metrics.collections.base import BaseMetric
from ragas.metrics.result import MetricResult


class UnwantedContextRate(BaseMetric):
    """Fraction of returned positions occupied by known exclusions. Lower is better."""

    def __init__(
        self,
        k: Optional[int] = None,
        name: str = "unwanted_context_rate",
        **base_kwargs,
    ):
        super().__init__(name=name, **base_kwargs)
        if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k < 1):
            raise ValueError("k must be a positive integer or None")
        self.k = k

    async def ascore(
        self, retrieved_context_ids: list[str], excluded_context_ids: list[str]
    ) -> MetricResult:
        """Score exact string IDs, counting repeated exposures at their own ranks.

        A short prefix is scored over actual returned positions. Require explicit
        negative annotations and at least one result to define a rate.
        """
        for ids in (retrieved_context_ids, excluded_context_ids):
            if (
                not isinstance(ids, list)
                or not ids
                or any(not isinstance(x, str) or not x.strip() for x in ids)
            ):
                raise ValueError("Supply non-empty lists of non-blank string IDs")
        excluded = set(excluded_context_ids)
        prefix = retrieved_context_ids[: self.k]
        ranks = [rank for rank, key in enumerate(prefix, 1) if key in excluded]
        return MetricResult(
            value=len(ranks) / len(prefix),
            reason=f"Excluded sources occupied {len(ranks)}/{len(prefix)} positions (lower is better)",
            traces={
                "output": {"excluded_ranks": ranks, "evaluated_positions": len(prefix)}
            },
        )
