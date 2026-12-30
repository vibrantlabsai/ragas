"""Check required tool calls without imposing one total order."""

from graphlib import TopologicalSorter
from typing import Optional, Union

from ragas.messages import AIMessage, HumanMessage, ToolCall, ToolMessage
from ragas.metrics.collections.base import BaseMetric
from ragas.metrics.collections.tool_call_f1.util import tool_call_to_hashable
from ragas.metrics.result import MetricResult


def _index_steps(
    steps: dict[str, ToolCall], dependencies: dict[str, list[str]]
) -> dict:
    if not isinstance(steps, dict) or not steps:
        raise ValueError("required_steps must be a non-empty dictionary")
    index = {}
    for name, call in steps.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(call, ToolCall)
        ):
            raise ValueError(
                "required_steps must map non-blank step IDs to ToolCall objects"
            )
        signature = tool_call_to_hashable(call)
        if signature in index:
            raise ValueError("Each required step needs a distinct tool call")
        index[signature] = name

    if not isinstance(dependencies, dict):
        raise ValueError("prerequisites must be a dictionary")
    for step, parents in dependencies.items():
        if (
            step not in steps
            or not isinstance(parents, list)
            or not all(
                isinstance(parent, str) and parent in steps for parent in parents
            )
        ):
            raise ValueError(
                "prerequisites must map step IDs to lists of known step IDs"
            )
    TopologicalSorter(dependencies).prepare()  # Raises CycleError for impossible plans.
    return index


class ToolCallPathAdherence(BaseMetric):
    """Fraction of required steps completed with their prerequisites satisfied.

    A step matches by tool name and arguments. Calls in the same AI message
    run in parallel. Only earlier messages can satisfy a prerequisite.
    The trace contains step IDs and zero-based call indices, never arguments.
    """

    def __init__(self, name: str = "tool_call_path_adherence", **kwargs):
        super().__init__(name=name, **kwargs)

    async def ascore(
        self,
        user_input: list[Union[HumanMessage, AIMessage, ToolMessage]],
        required_steps: dict[str, ToolCall],
        finalized: bool,
        prerequisites: Optional[dict[str, list[str]]] = None,
        failed_call_indices: Optional[list[int]] = None,
    ) -> MetricResult:
        """Pass one trace up to the decision point. Mark known failures explicitly."""
        dependencies = {} if prerequisites is None else prerequisites
        steps = _index_steps(required_steps, dependencies)
        if not isinstance(finalized, bool):
            raise ValueError("finalized must be a boolean")
        if not isinstance(user_input, list) or not all(
            isinstance(m, (AIMessage, HumanMessage, ToolMessage)) for m in user_input
        ):
            raise ValueError("user_input must be a list of messages")
        turns = [
            m.tool_calls
            for m in user_input
            if isinstance(m, AIMessage) and m.tool_calls
        ]
        count = sum(len(calls) for calls in turns)
        failures = [] if failed_call_indices is None else failed_call_indices
        if not isinstance(failures, list) or not all(
            type(i) is int and 0 <= i < count for i in failures
        ):
            raise ValueError(
                "failed_call_indices must be valid zero-based call indices"
            )
        failed = set(failures)

        attempted: set[str] = set()
        completed: set[str] = set()
        seen = set()
        repeated, extra, early = [], [], []
        offset = 0
        for calls in turns:
            ready = set()
            for i, call in enumerate(calls, offset):
                signature = tool_call_to_hashable(call)
                step = steps.get(signature)
                if step is None:
                    extra.append(i)
                else:
                    attempted.add(step)
                if i in failed:
                    continue

                parents = dependencies.get(step, []) if step is not None else []
                missing = [p for p in parents if p not in completed]
                # A retry after a failed call or newly satisfied prerequisite
                # has a different context from a redundant query.
                context = (signature, tuple(missing))
                if context in seen:
                    repeated.append(i)
                seen.add(context)
                if missing:
                    early.append(
                        {
                            "call_index": i,
                            "step": step,
                            "missing_prerequisites": missing,
                        }
                    )
                elif step is not None:
                    ready.add(step)
            completed.update(ready)
            offset += len(calls)

        unmet = [step for step in required_steps if step not in completed]
        return MetricResult(
            value=len(completed) / len(required_steps),
            reason=f"Completed {len(completed)}/{len(required_steps)} required steps in a valid order",
            traces={
                "output": {
                    "missing_steps": [
                        step for step in required_steps if step not in attempted
                    ],
                    "unmet_steps": unmet,
                    "out_of_order": early,
                    "failed_call_indices": sorted(failed),
                    "extra_call_indices": extra,
                    "repeated_call_indices": repeated,
                    "repeat_rate": len(repeated) / count if count else None,
                    "premature_termination": finalized and bool(unmet),
                }
            },
        )
