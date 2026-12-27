"""LlamaIndex tool events should describe the answer the workflow returned."""

import pytest

from ragas.dataset_schema import MultiTurnSample
from ragas.integrations.llama_index import convert_to_ragas_messages
from ragas.messages import AIMessage, ToolMessage

workflow = pytest.importorskip("llama_index.core.agent.workflow")
StopEvent = pytest.importorskip("llama_index.core.workflow").StopEvent
tools = pytest.importorskip("llama_index.core.tools")
llms = pytest.importorskip("llama_index.core.llms")


def _output(*names, content=""):
    return workflow.AgentOutput(
        response=llms.ChatMessage(role="assistant", content=content),
        current_agent_name="agent",
        tool_calls=[
            tools.ToolSelection(tool_id=name, tool_name=name, tool_kwargs={})
            for name in names
        ],
    )


def _result(name, *, direct=True, error=False):
    return workflow.ToolCallResult(
        tool_name=name,
        tool_id=name,
        tool_kwargs={},
        return_direct=direct,
        tool_output=tools.ToolOutput(
            tool_name=name,
            content=f"{name} result",
            is_error=error,
            raw_input={},
            raw_output=None,
        ),
    )


def _messages(*events):
    messages = convert_to_ragas_messages(list(events))
    return MultiTurnSample(user_input=messages).user_input


def test_direct_tool_error_is_not_an_agent_answer():
    messages = _messages(
        _output("lookup"),
        _result("lookup", error=True),
        # The final AgentOutput includes calls from earlier steps.
        _output("lookup", content="Please try again later."),
    )
    assert messages[1:] == [
        ToolMessage(content="lookup result"),
        AIMessage(content="Please try again later."),
    ]


@pytest.mark.parametrize("direct_first", [True, False])
def test_direct_answer_follows_parallel_tool_results(direct_first):
    results = [_result("lookup"), _result("calendar", direct=False)]
    if not direct_first:
        results.reverse()
    messages = _messages(_output("lookup", "calendar"), *results)
    assert messages[1:] == [
        ToolMessage(content="calendar result"),
        AIMessage(content="lookup result"),
    ]


@pytest.mark.parametrize(
    "first, second, answer",
    [
        (_result("a"), _result("b"), "a"),
        (_result("b"), _result("a"), "b"),
        (_result("a", error=True), _result("b"), "b"),
    ],
)
def test_only_first_successful_direct_result_is_an_answer(first, second, answer):
    messages = _messages(_output("a", "b"), first, second)
    other = "b" if answer == "a" else "a"
    assert messages[1:] == [
        ToolMessage(content=f"{other} result"),
        AIMessage(content=f"{answer} result"),
    ]


@pytest.mark.parametrize("shared_id", [None, "", "0"])
def test_repeated_calls_to_one_tool_are_counted_separately(shared_id):
    output = _output("first", "second")
    results = [_result("first"), _result("second", direct=False)]
    for call, result in zip(output.tool_calls, results):
        call.tool_name = result.tool_name = "lookup"
        if shared_id is not None:
            call.tool_id = result.tool_id = shared_id

    messages = _messages(output, *results)
    assert [c.name for c in messages[0].tool_calls] == ["lookup", "lookup"]
    assert messages[1:] == [
        ToolMessage(content="second result"),
        AIMessage(content="first result"),
    ]


def test_reused_id_in_a_later_step_still_declares_a_call():
    first, second = _output("lookup"), _output("calendar")
    result = _result("calendar")
    second.tool_calls[0].tool_id = result.tool_id = "lookup"
    messages = _messages(first, _result("lookup", direct=False), second, result)
    assert messages[2].tool_calls[0].name == "calendar"
    assert messages[-1] == AIMessage(content="calendar result")


def test_stop_event_identifies_the_answer_even_if_it_streamed_last():
    messages = _messages(
        _output("a", "b"),
        _result("a"),
        _result("b"),
        StopEvent(result=_output("b", "a", content="b result")),
    )
    assert messages[1:] == [
        ToolMessage(content="a result"),
        AIMessage(content="b result"),
    ]


def test_finalized_answer_preserves_the_original_tool_output():
    messages = _messages(
        _output("lookup"),
        _result("lookup"),
        StopEvent(result=_output("lookup", content="Finalized answer")),
    )
    assert messages[1:] == [
        ToolMessage(content="lookup result"),
        AIMessage(content="Finalized answer"),
    ]


@pytest.mark.parametrize("handoff_first", [True, False])
def test_handoff_continues_the_workflow(handoff_first):
    results = [_result("handoff"), _result("lookup")]
    if not handoff_first:
        results.reverse()
    messages = _messages(
        _output("handoff", "lookup"),
        *results,
        _output("handoff", "lookup", content="From the next agent."),
    )
    assert messages[1:] == [
        *(ToolMessage(content=r.tool_output.content) for r in results),
        AIMessage(content="From the next agent."),
    ]


def test_incomplete_batch_does_not_fabricate_a_final_answer():
    messages = _messages(_output("a", "b"), _result("a"))
    assert messages[1:] == [ToolMessage(content="a result")]


@pytest.mark.parametrize("has_result", [False, True])
def test_truncated_step_keeps_reused_ids_that_are_still_pending(has_result):
    messages = _messages(
        _output("a", "b"),
        _result("a", direct=False),
        _result("b", error=True),
        _output("a", "b"),
        _result("a")
        if has_result
        else workflow.ToolCall(tool_id="a", tool_name="a", tool_kwargs={}),
    )
    assert [c.name for c in messages[3].tool_calls] == ["a", "b"]
    if has_result:
        assert messages[-1] == ToolMessage(content="a result")


def test_incomplete_step_does_not_affect_the_next_step():
    messages = _messages(_output("a", "b"), _result("a"), _output("c"), _result("c"))
    assert messages[1] == ToolMessage(content="a result")
    assert messages[-1] == AIMessage(content="c result")


def test_single_direct_result_is_still_the_answer():
    messages = _messages(_output("lookup"), _result("lookup"))
    assert messages[1:] == [AIMessage(content="lookup result")]
