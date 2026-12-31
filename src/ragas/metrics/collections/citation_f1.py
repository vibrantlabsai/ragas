"""Evaluate explicit links from claims to sources."""

from ragas.metrics.collections.base import BaseMetric
from ragas.metrics.result import MetricResult


def _links(citations: dict[str, list[str]]) -> set[tuple[str, str]]:
    if not isinstance(citations, dict):
        raise ValueError("Expected a dictionary of claim IDs to source ID lists")
    pairs = set()
    for claim, sources in citations.items():
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("Expected a non-blank claim ID")
        if not isinstance(sources, list):
            raise ValueError("Supply a list of source IDs for each claim")
        for source in sources:
            if not isinstance(source, str) or not source.strip():
                raise ValueError("Expected a non-blank source ID")
            pairs.add((claim, source))
    return pairs


class CitationF1(BaseMetric):
    """Micro F1 of unique (claim ID, source ID) pairs within one answer."""

    def __init__(self, name: str = "citation_f1", **base_kwargs):
        super().__init__(name=name, **base_kwargs)

    async def ascore(
        self,
        reference_citations: dict[str, list[str]],
        response_citations: dict[str, list[str]],
    ) -> MetricResult:
        """Compare exact links in a shared ID space against exhaustive annotations."""
        expected = _links(reference_citations)
        if not expected:
            raise ValueError("At least one reference citation is required")
        actual = _links(response_citations)
        hits = len(expected & actual)
        return MetricResult(
            value=2 * hits / (len(expected) + len(actual)),
            reason=f"Matched {hits} of {len(expected)} reference links across {len(actual)} submitted links",
            traces={
                "output": {
                    "missing_links": [list(link) for link in sorted(expected - actual)],
                    "unexpected_links": [
                        list(link) for link in sorted(actual - expected)
                    ],
                }
            },
        )
