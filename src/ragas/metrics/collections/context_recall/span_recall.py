"""Measure retrieval of annotated text spans without an LLM or tokenizer."""

from ragas.metrics.collections.base import BaseMetric
from ragas.metrics.result import MetricResult


class ContextSpanRecall(BaseMetric):
    """Fraction of distinct reference spans found within retrieved passages.

    Matching is case-sensitive and collapses whitespace. Each span must occur
    in a single passage. Duplicate spans and hits use their first input index.
    """

    def __init__(self, name: str = "context_span_recall", **kwargs):
        super().__init__(name=name, **kwargs)

    async def ascore(
        self, reference_contexts: list[str], retrieved_contexts: list[str]
    ) -> MetricResult:
        """Score non-blank reference spans and trace their zero-based indices.

        An empty retrieval scores zero. Empty or blank references are invalid
        because they provide no evidence to check.
        """
        for name, contexts in (
            ("reference_contexts", reference_contexts),
            ("retrieved_contexts", retrieved_contexts),
        ):
            if not isinstance(contexts, list) or not all(
                isinstance(text, str) for text in contexts
            ):
                raise ValueError(f"{name} must be a list of strings")

        references: dict[str, int] = {}
        for index, text in enumerate(reference_contexts):
            references.setdefault(" ".join(text.split()), index)
        if not references or "" in references:
            raise ValueError("reference_contexts must contain non-blank spans")

        passages = [" ".join(text.split()) for text in retrieved_contexts]
        matches = []
        missing = []
        for span, index in references.items():
            for passage_index, passage in enumerate(passages):
                if span in passage:
                    matches.append(
                        {"reference_index": index, "retrieved_index": passage_index}
                    )
                    break
            else:
                missing.append(index)

        return MetricResult(
            value=len(matches) / len(references),
            reason=f"Matched {len(matches)}/{len(references)} distinct reference spans",
            traces={
                "output": {"matches": matches, "missing_reference_indices": missing}
            },
        )
