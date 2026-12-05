"""Base class for ranking metrics"""

__all__ = ["ranking_metric", "RankingMetric"]

import ast
import typing as t
from dataclasses import dataclass

from pydantic import Field

if t.TYPE_CHECKING:
    from ragas.metrics.base import EmbeddingModelType

from .base import SimpleLLMMetric
from .decorator import RankingMetricProtocol, create_metric_decorator
from .validators import RankingValidator


def _parse_ranking(label: t.Any) -> t.List[str]:
    """Normalise a single ranking label into an ordered list of items.

    ``validate_alignment`` stringifies every score before handing it to
    ``get_correlation``, so a ranking arrives as ``"['a', 'b', 'c']"``. Anything
    that cannot be parsed as a literal is treated as a single-item ranking.
    """
    if isinstance(label, str):
        try:
            label = ast.literal_eval(label)
        except (ValueError, SyntaxError):
            return [label]

    if isinstance(label, (list, tuple)):
        return [str(item) for item in label]

    return [str(label)]


def _kendall_tau_b(x: t.Sequence[float], y: t.Sequence[float]) -> float:
    """Kendall's tau-b between two equally sized sequences of ranks.

    tau-b is the tie-adjusted variant of Kendall's tau, so it stays well defined
    when a ranking omits items that the other one contains (those items are all
    ranked last and therefore tied). Returns 0.0 when tau-b is undefined, i.e.
    when one side carries no ordering information at all.
    """
    n = len(x)
    concordant = discordant = ties_x = ties_y = 0

    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                # Tied on both sides: excluded from tau-b entirely.
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif (dx > 0) == (dy > 0):
                concordant += 1
            else:
                discordant += 1

    denominator = (
        (concordant + discordant + ties_x) * (concordant + discordant + ties_y)
    ) ** 0.5
    if denominator == 0:
        return 0.0

    return (concordant - discordant) / denominator


@dataclass(repr=False)
class RankingMetric(SimpleLLMMetric, RankingValidator):
    """
    Metric for evaluations that produce ranked lists of items.

    This class is used for metrics that output ordered lists, such as
    ranking search results, prioritizing features, or ordering responses
    by relevance. Uses the instructor library for structured LLM outputs.

    Attributes
    ----------
    allowed_values : int
        Expected number of items in the ranking list. Default is 2.
    llm : Optional[BaseRagasLLM]
        The language model instance for evaluation. Can be created using llm_factory().
    prompt : Optional[Union[str, Prompt]]
        The prompt template for the metric. Should contain placeholders for
        evaluation inputs that will be formatted at runtime.

    Examples
    --------
    >>> from ragas.metrics import RankingMetric
    >>> from ragas.llms import llm_factory
    >>> from openai import OpenAI
    >>>
    >>> # Create an LLM instance
    >>> client = OpenAI(api_key="your-api-key")
    >>> llm = llm_factory("gpt-4o-mini", client=client)
    >>>
    >>> # Create a ranking metric that returns top 3 items
    >>> metric = RankingMetric(
    ...     name="relevance_ranking",
    ...     llm=llm,
    ...     prompt="Rank these results by relevance: {results}",
    ...     allowed_values=3
    ... )
    >>>
    >>> # Score with the metric
    >>> result = metric.score(
    ...     llm=llm,
    ...     results="result1, result2, result3"
    ... )
    >>> print(result.value)  # Output: a list of 3 ranked items
    """

    allowed_values: int = 2

    def __post_init__(self):
        super().__post_init__()
        # Use the factory to create and mark the model as auto-generated
        from ragas.metrics.base import create_auto_response_model

        self._response_model = create_auto_response_model(
            "RankingResponseModel",
            reason=(str, Field(..., description="Reasoning for the ranking")),
            value=(t.List[str], Field(..., description="List of ranked items")),
        )

    def get_correlation(
        self, gold_labels: t.List[str], predictions: t.List[str]
    ) -> float:
        """
        Calculate the rank correlation between gold and predicted rankings.

        Each label is an ordered list of items. For every (gold, prediction) pair
        the items of both rankings are aligned on their union — items missing from
        a ranking are ranked last — and Kendall's tau-b is computed on the
        resulting rank vectors. The per-pair scores are averaged.

        Kendall's tau-b is used rather than Cohen's kappa because the labels are
        orderings, not categories: it measures agreement in the relative order of
        items and stays defined when the two rankings cover different item sets.
        """
        scores = []
        for gold_item, prediction in zip(gold_labels, predictions):
            gold_ranking = _parse_ranking(gold_item)
            pred_ranking = _parse_ranking(prediction)

            if gold_ranking == pred_ranking:
                scores.append(1.0)
                continue

            items = list(dict.fromkeys(gold_ranking + pred_ranking))
            if len(items) < 2:
                # A single item carries no ordering information.
                scores.append(0.0)
                continue

            gold_positions = {}
            for index, item in enumerate(gold_ranking):
                gold_positions.setdefault(item, index)
            pred_positions = {}
            for index, item in enumerate(pred_ranking):
                pred_positions.setdefault(item, index)

            gold_ranks = [gold_positions.get(item, len(gold_ranking)) for item in items]
            pred_ranks = [pred_positions.get(item, len(pred_ranking)) for item in items]

            scores.append(_kendall_tau_b(gold_ranks, pred_ranks))

        return sum(scores) / len(scores) if scores else 0.0

    @classmethod
    def load(
        cls, path: str, embedding_model: t.Optional["EmbeddingModelType"] = None
    ) -> "RankingMetric":
        """
        Load a RankingMetric from a JSON file.

        Parameters:
        -----------
        path : str
            File path to load from. Supports .gz compressed files.
        embedding_model : Optional[Any]
            Embedding model for DynamicFewShotPrompt. Required if the original used one.

        Returns:
        --------
        RankingMetric
            Loaded metric instance

        Raises:
        -------
        ValueError
            If file cannot be loaded or is not a RankingMetric
        """
        # Validate metric type before loading
        cls._validate_metric_type(path)

        # Load using parent class method
        metric = super().load(path, embedding_model=embedding_model)

        # Additional type check for safety
        if not isinstance(metric, cls):
            raise ValueError(f"Loaded metric is not a {cls.__name__}")

        return metric


def ranking_metric(
    *,
    name: t.Optional[str] = None,
    allowed_values: t.Optional[int] = None,
    **metric_params: t.Any,
) -> t.Callable[[t.Callable[..., t.Any]], RankingMetricProtocol]:
    """
    Decorator for creating ranking/ordering metrics.

    This decorator transforms a regular function into a RankingMetric instance
    that outputs ordered lists of items.

    Parameters
    ----------
    name : str, optional
        Name for the metric. If not provided, uses the function name.
    allowed_values : int, optional
        Expected number of items in the ranking list. Default is 2.
    **metric_params : Any
        Additional parameters to pass to the metric initialization.

    Returns
    -------
    Callable[[Callable[..., Any]], RankingMetricProtocol]
        A decorator that transforms a function into a RankingMetric instance.

    Examples
    --------
    >>> from ragas.metrics import ranking_metric
    >>>
    >>> @ranking_metric(name="priority_ranker", allowed_values=3)
    >>> def rank_by_urgency(user_input: str, responses: list) -> list:
    ...     '''Rank responses by urgency keywords.'''
    ...     urgency_keywords = ["urgent", "asap", "critical"]
    ...     scored = []
    ...     for resp in responses:
    ...         score = sum(kw in resp.lower() for kw in urgency_keywords)
    ...         scored.append((score, resp))
    ...     # Sort by score descending and return top items
    ...     ranked = sorted(scored, key=lambda x: x[0], reverse=True)
    ...     return [item[1] for item in ranked[:3]]
    >>>
    >>> result = rank_by_urgency(
    ...     user_input="What should I do first?",
    ...     responses=["This is urgent", "Take your time", "Critical issue!"]
    ... )
    >>> print(result.value)  # Ranked list of responses
    """
    if allowed_values is None:
        allowed_values = 2

    decorator_factory = create_metric_decorator()
    return decorator_factory(name=name, allowed_values=allowed_values, **metric_params)  # type: ignore[return-value]
