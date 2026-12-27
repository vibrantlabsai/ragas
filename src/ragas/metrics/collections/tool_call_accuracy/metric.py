"""Tool Call Accuracy metric - Modern collections implementation."""

import typing as t
import warnings
from itertools import groupby
from operator import attrgetter
from typing import List

from ragas.messages import AIMessage, ToolCall
from ragas.metrics.collections.base import BaseMetric
from ragas.metrics.result import MetricResult

from .util import best_argument_score, exact_match_args, sorted_key_for_tool_call

if t.TYPE_CHECKING:
    from ragas.messages import HumanMessage, ToolMessage


class ToolCallAccuracy(BaseMetric):
    """
    Modern implementation of Tool Call Accuracy metric.

    Measures how accurately an LLM agent makes tool calls compared to reference tool calls.
    This is a rule-based metric that evaluates:
    1. Sequence alignment: Whether predicted and reference tool calls match in the required order
    2. Argument accuracy: How well tool call arguments match between predicted and reference

    The metric supports two evaluation modes:
    - Strict order (default): Tool calls must match exactly in sequence
    - Flexible order: Tool calls can be in any order (parallel evaluation)

    Score calculation:
    - If sequences don't align: score = 0
    - If sequences align: score = (average argument accuracy) * sequence_alignment_factor
    - Flexible order pairs calls of the same name to maximize total argument accuracy.

    Usage:
        >>> from ragas.metrics.collections import ToolCallAccuracy
        >>> from ragas.messages import HumanMessage, AIMessage, ToolCall
        >>>
        >>> metric = ToolCallAccuracy(strict_order=True)
        >>>
        >>> result = await metric.ascore(
        ...     user_input=[
        ...         HumanMessage(content="What's the weather in Paris?"),
        ...         AIMessage(
        ...             content="Let me check",
        ...             tool_calls=[ToolCall(name="get_weather", args={"location": "Paris"})]
        ...         )
        ...     ],
        ...     reference_tool_calls=[
        ...         ToolCall(name="get_weather", args={"location": "Paris"})
        ...     ]
        ... )
        >>> print(f"Tool Call Accuracy: {result.value}")

    Attributes:
        strict_order: If True (default), tool calls must match exactly in sequence.
                     If False, tool calls can be in any order.
        name: The metric name
        allowed_values: Score range (0.0 to 1.0, higher is better)
    """

    def __init__(
        self,
        strict_order: bool = True,
        name: str = "tool_call_accuracy",
        **kwargs,
    ):
        """
        Initialize ToolCallAccuracy metric.

        Args:
            strict_order: If True, tool calls must match exactly in sequence.
                         If False, tool calls can be in any order (default: True)
            name: The metric name (default: "tool_call_accuracy")
            **kwargs: Additional arguments passed to BaseMetric
        """
        self.strict_order = strict_order
        super().__init__(name=name, **kwargs)

    async def ascore(
        self,
        user_input: List[t.Union["HumanMessage", "AIMessage", "ToolMessage"]],
        reference_tool_calls: List[ToolCall],
    ) -> MetricResult:
        """
        Calculate tool call accuracy score asynchronously.

        Args:
            user_input: List of conversation messages (HumanMessage, AIMessage, ToolMessage)
            reference_tool_calls: List of expected tool calls

        Returns:
            MetricResult with accuracy score (0.0-1.0, higher is better)
        """
        # Input validation
        if not isinstance(user_input, list):
            raise ValueError("user_input must be a list of messages")
        if not isinstance(reference_tool_calls, list):
            raise ValueError("reference_tool_calls must be a list")

        # Extract predicted tool calls from AI messages
        pred_tool_calls = []
        for item in user_input:
            if isinstance(item, AIMessage) and item.tool_calls is not None:
                pred_tool_calls.extend(item.tool_calls)

        # Handle edge cases
        if not pred_tool_calls and not reference_tool_calls:
            return MetricResult(value=1.0)
        elif not pred_tool_calls:
            warnings.warn("No tool calls found in the user input")
            return MetricResult(value=0.0)
        elif not reference_tool_calls:
            warnings.warn("Reference tool calls are empty but predictions exist")
            return MetricResult(value=0.0)

        if len(pred_tool_calls) != len(reference_tool_calls):
            warnings.warn(
                f"Length mismatch: predicted tool calls ({len(pred_tool_calls)}) "
                f"vs reference tool calls ({len(reference_tool_calls)})."
            )
            return MetricResult(value=0.0)

        if not self.strict_order:
            pred_tool_calls = sorted(pred_tool_calls, key=sorted_key_for_tool_call)
            reference_tool_calls = sorted(
                reference_tool_calls, key=sorted_key_for_tool_call
            )

        if any(p.name != r.name for p, r in zip(pred_tool_calls, reference_tool_calls)):
            return MetricResult(value=0.0)

        if self.strict_order:
            # Keep the original accumulation order for reproducible strict scores.
            score = 0.0
            for p, r in zip(pred_tool_calls, reference_tool_calls):
                score += exact_match_args(p.args, r.args)
        else:
            # Names and multiplicities agree, so each tool can be matched independently.
            predictions = groupby(pred_tool_calls, key=attrgetter("name"))
            references = groupby(reference_tool_calls, key=attrgetter("name"))
            score = sum(
                best_argument_score(list(pred), list(ref))
                for (_, pred), (_, ref) in zip(predictions, references)
            )
        return MetricResult(value=score / len(reference_tool_calls))
