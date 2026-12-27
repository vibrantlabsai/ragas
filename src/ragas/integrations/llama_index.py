from __future__ import annotations

import logging
import math
import typing as t
from collections import Counter

from ragas.dataset_schema import EvaluationDataset, EvaluationResult, SingleTurnSample
from ragas.embeddings import LlamaIndexEmbeddingsWrapper
from ragas.evaluation import evaluate as ragas_evaluate
from ragas.executor import Executor
from ragas.llms import LlamaIndexLLMWrapper
from ragas.messages import AIMessage, HumanMessage, Message, ToolCall, ToolMessage
from ragas.metrics.base import Metric
from ragas.run_config import RunConfig

if t.TYPE_CHECKING:
    from langchain_core.callbacks import Callbacks
    from llama_index.core.base.embeddings.base import (
        BaseEmbedding as LlamaIndexEmbeddings,
    )
    from llama_index.core.base.llms.base import BaseLLM as LlamaindexLLM
    from llama_index.core.base.response.schema import Response as LlamaIndexResponse
    from llama_index.core.workflow import Event

    from ragas.cost import TokenUsageParser


logger = logging.getLogger(__name__)


def evaluate(
    query_engine,
    dataset: EvaluationDataset,
    metrics: list[Metric],
    llm: t.Optional[LlamaindexLLM] = None,
    embeddings: t.Optional[LlamaIndexEmbeddings] = None,
    callbacks: t.Optional[Callbacks] = None,
    in_ci: bool = False,
    run_config: t.Optional[RunConfig] = None,
    batch_size: t.Optional[int] = None,
    token_usage_parser: t.Optional[TokenUsageParser] = None,
    raise_exceptions: bool = False,
    column_map: t.Optional[t.Dict[str, str]] = None,
    show_progress: bool = True,
) -> EvaluationResult:
    column_map = column_map or {}

    # wrap llms and embeddings
    li_llm = None
    if llm is not None:
        li_llm = LlamaIndexLLMWrapper(llm, run_config=run_config)
    li_embeddings = None
    if embeddings is not None:
        li_embeddings = LlamaIndexEmbeddingsWrapper(embeddings, run_config=run_config)

    # validate and transform dataset
    if dataset is None or not isinstance(dataset, EvaluationDataset):
        raise ValueError("Please provide a dataset that is of type EvaluationDataset")

    exec = Executor(
        desc="Running Query Engine",
        keep_progress_bar=True,
        show_progress=show_progress,
        raise_exceptions=raise_exceptions,
        run_config=run_config,
        batch_size=batch_size,
    )

    # check if multi-turn
    if dataset.is_multi_turn():
        raise NotImplementedError(
            "Multi-turn evaluation is not implemented yet. Please do raise an issue on GitHub if you need this feature and we will prioritize it"
        )
    samples = t.cast(t.List[SingleTurnSample], dataset.samples)

    # get query and make jobs
    queries = [sample.user_input for sample in samples]
    for i, q in enumerate(queries):
        exec.submit(query_engine.aquery, q, name=f"query-{i}")

    # get responses and retrieved contexts
    responses: t.List[t.Optional[str]] = []
    retrieved_contexts: t.List[t.Optional[t.List[str]]] = []
    results = exec.results()
    for i, r in enumerate(results):
        # Handle failed jobs which are recorded as NaN in the executor
        if isinstance(r, float) and math.isnan(r):
            responses.append(None)
            retrieved_contexts.append(None)
            logger.warning(f"Query engine failed for query {i}: '{queries[i]}'")
            continue

        # Cast to LlamaIndex Response type for proper type checking
        response: LlamaIndexResponse = t.cast("LlamaIndexResponse", r)
        responses.append(response.response if response.response is not None else "")
        retrieved_contexts.append([n.get_text() for n in response.source_nodes])

    # append the extra information to the dataset
    for i, sample in enumerate(samples):
        sample.response = responses[i]
        sample.retrieved_contexts = retrieved_contexts[i]

    results = ragas_evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=li_llm,
        embeddings=li_embeddings,
        raise_exceptions=raise_exceptions,
        callbacks=callbacks,
        show_progress=show_progress,
        run_config=run_config or RunConfig(),
        token_usage_parser=token_usage_parser,
        return_executor=False,
    )

    # Type assertion since return_executor=False guarantees EvaluationResult
    return t.cast(EvaluationResult, results)


def convert_to_ragas_messages(events: t.List[Event]) -> t.List[Message]:
    """
    Convert a sequence of LlamaIndex agent events into Ragas message objects.

    This function processes a list of `Event` objects (e.g., `AgentInput`, `AgentOutput`,
    and `ToolCallResult`) and converts them into a list of `Message` objects (`HumanMessage`,
    `AIMessage`, and `ToolMessage`) that can be used for evaluation with the Ragas framework.

    Parameters
    ----------
    events : List[Event]
        A list of agent events that represent a conversation trace. These can include
        user inputs (`AgentInput`), model outputs (`AgentOutput`), and tool responses
        (`ToolCallResult`). Include the `StopEvent` to identify which of several
        direct results the workflow returned. Without it, the first successful
        direct result in the stream is used.

    Returns
    -------
    List[Message]
        A list of Ragas `Message` objects corresponding to the structured conversation.
        Calls repeated in a final output are counted only once. A direct answer
        follows the other results from its step. Errors and handoffs remain tool
        messages.
    """
    try:
        from llama_index.core.agent.workflow import (
            AgentInput,
            AgentOutput,
            ToolCall as LlamaToolCall,
            ToolCallResult,
        )
        from llama_index.core.base.llms.types import MessageRole, TextBlock
        from llama_index.core.workflow import StopEvent
    except ImportError:
        raise ImportError(
            "Please install the llama_index package to use this function."
        )
    ragas_messages: t.List[Message] = []
    seen_ids: t.Set[str] = set()
    output: t.Optional[AgentOutput] = None
    results: t.List[ToolCallResult] = []
    call_started = False

    def direct_answer(
        next_event: t.Optional[Event],
    ) -> t.Tuple[t.Optional[ToolCallResult], t.Optional[str]]:
        """Identify the result used verbatim, if any, and the final answer."""
        candidates = [
            r for r in results if r.return_direct and not r.tool_output.is_error
        ]
        direct = [r for r in candidates if r.tool_name != "handoff"]
        if not direct:
            return None, None

        # Parallel tools may be collected in a different order than they
        # streamed. Finalization can also change the text (e.g. ReActAgent).
        if isinstance(next_event, StopEvent) and isinstance(
            next_event.result, AgentOutput
        ):
            answer = next_event.result.response.content
            source = next((r for r in direct if r.tool_output.content == answer), None)
            return source, answer

        if candidates[0].tool_name == "handoff" or (
            isinstance(next_event, (AgentInput, AgentOutput))
            and len(candidates) != len(direct)
        ):
            return None, None
        return direct[0], direct[0].tool_output.content

    def append_step(next_event: t.Optional[Event] = None) -> None:
        # A final AgentOutput can repeat calls from earlier steps. Once a
        # tool starts, keep the whole step, including reused or empty IDs
        # whose results may not have arrived yet.
        returned = Counter(result.tool_id for result in results)
        calls = []
        if output is not None:
            calls = [
                call
                for call in getattr(output, "tool_calls", [])
                if not isinstance(call, ToolCallResult)
                and (call_started or results or call.tool_id not in seen_ids)
            ]
            seen_ids.update(call.tool_id for call in calls)
            content = "\n".join(
                str(block.text)
                for block in output.response.blocks
                if isinstance(block, TextBlock)
            )
            ragas_messages.append(
                AIMessage(
                    content=content,
                    tool_calls=[
                        ToolCall(name=call.tool_name, args=call.tool_kwargs)
                        for call in calls
                    ]
                    or None,
                )
            )

        # A partial trace still contains evidence, but no final answer.
        source, answer = None, None
        if results and returned == Counter(call.tool_id for call in calls):
            source, answer = direct_answer(next_event)

        for result in results:
            if result is not source:
                ragas_messages.append(ToolMessage(content=result.tool_output.content))
        if answer is not None:
            ragas_messages.append(AIMessage(content=answer))

    for event in events:
        if isinstance(event, LlamaToolCall):
            call_started = True
            continue
        if isinstance(event, ToolCallResult):
            results.append(event)
            continue
        if not isinstance(event, (AgentInput, AgentOutput, StopEvent)):
            continue

        append_step(event)
        call_started = False
        results.clear()
        if isinstance(event, AgentOutput):
            output = event
            continue

        output = None
        if isinstance(event, StopEvent):
            continue
        last_chat_message = event.input[-1]
        if last_chat_message.role == MessageRole.USER:
            if ragas_messages and isinstance(ragas_messages[-1], ToolMessage):
                continue
            content = "\n".join(
                str(block.text)
                for block in last_chat_message.blocks or []
                if isinstance(block, TextBlock)
            )
            ragas_messages.append(HumanMessage(content=content))

    append_step()
    return ragas_messages
