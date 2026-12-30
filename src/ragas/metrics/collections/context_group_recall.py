"""Recall over requirements that can be satisfied by alternative context IDs."""

from ragas.metrics.collections.base import BaseMetric
from ragas.metrics.result import MetricResult


def _validate_ids(ids: list[str], field: str) -> None:
    if not isinstance(ids, list) or any(
        not isinstance(item, str) or not item.strip() for item in ids
    ):
        raise ValueError(f"{field} must be a list of non-blank string IDs")


class ContextGroupRecall(BaseMetric):
    """Fraction of required context groups with at least one retrieved ID."""

    def __init__(self, name: str = "context_group_recall", **base_kwargs):
        super().__init__(name=name, **base_kwargs)

    async def ascore(
        self,
        reference_context_groups: list[list[str]],
        retrieved_context_ids: list[str],
    ) -> MetricResult:
        """Match exact IDs, recording the first retrieval position for each hit.

        Each group lists alternative sources for one requirement. A source
        annotated in several distinct groups can satisfy all of them.
        """
        if (
            not isinstance(reference_context_groups, list)
            or not reference_context_groups
        ):
            raise ValueError("reference_context_groups must be a non-empty list")
        _validate_ids(retrieved_context_ids, "retrieved_context_ids")
        first_rank: dict[str, int] = {}
        for rank, item in enumerate(retrieved_context_ids):
            first_rank.setdefault(item, rank)

        seen: set[frozenset[str]] = set()
        matches = []
        missing = []
        for index, group in enumerate(reference_context_groups):
            _validate_ids(group, f"reference_context_groups[{index}]")
            alternatives = frozenset(group)
            if not alternatives or alternatives in seen:
                raise ValueError("Each reference group must be non-empty and distinct")
            seen.add(alternatives)
            first = min(
                (first_rank[item] for item in alternatives if item in first_rank),
                default=None,
            )
            if first is None:
                missing.append(index)
            else:
                matches.append({"group_index": index, "retrieved_index": first})

        total = len(reference_context_groups)
        return MetricResult(
            value=len(matches) / total,
            reason=f"Retrieved a matching context for {len(matches)}/{total} groups",
            traces={
                "output": {"matched_groups": matches, "missing_group_indices": missing}
            },
        )
