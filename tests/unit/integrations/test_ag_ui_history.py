"""Offline replay of tool results through the AG-UI client."""

import json
from unittest.mock import patch

import pytest

from ragas.integrations.ag_ui import (
    call_ag_ui_endpoint,
    convert_messages_snapshot,
    convert_messages_to_ag_ui,
    convert_to_ragas_messages,
)
from ragas.messages import AIMessage, HumanMessage, ToolCall, ToolMessage

ag = pytest.importorskip("ag_ui.core")


def _request(*cities: str) -> AIMessage:
    return AIMessage(
        content="Checking",
        tool_calls=[ToolCall(name="weather", args={"city": city}) for city in cities],
    )


def _call(key: str, city: str) -> list:
    return [
        ag.ToolCallStartEvent(tool_call_id=key, tool_call_name="weather"),
        ag.ToolCallArgsEvent(tool_call_id=key, delta=json.dumps({"city": city})),
        ag.ToolCallEndEvent(tool_call_id=key),
    ]


def _result(key: str, content: str):
    return ag.ToolCallResultEvent(
        tool_call_id=key, message_id=f"msg-{key}", content=content
    )


def test_results_follow_generated_ids_without_metadata():
    history = [
        HumanMessage(content="Compare the weather"),
        _request("Oslo", "Rome"),
        ToolMessage(content="Snow"),
        ToolMessage(content="Sun"),
        AIMessage(content="Rome is warmer"),
    ]
    converted = convert_messages_to_ag_ui(history)

    assert [m.role for m in converted] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "assistant",
    ]
    assert [tc.id for tc in converted[1].tool_calls] == ["tc-1-0", "tc-1-1"]
    assert [(m.tool_call_id, m.content) for m in converted[2:4]] == [
        ("tc-1-0", "Snow"),
        ("tc-1-1", "Sun"),
    ]
    assert all(m.metadata is None for m in history)


@pytest.mark.parametrize("assistant_position", ["before", "after", "absent"])
def test_parallel_results_keep_identity_in_reverse_arrival_order(assistant_position):
    text = [
        ag.TextMessageStartEvent(message_id="a", role="assistant"),
        ag.TextMessageContentEvent(message_id="a", delta="Checking"),
        ag.TextMessageEndEvent(message_id="a"),
    ]
    events = [
        *(text if assistant_position == "before" else []),
        *_call("north", "Oslo"),
        *_call("south", "Rome"),
        *(text if assistant_position == "after" else []),
        _result("south", "Sun"),
        _result("north", "Snow"),
    ]
    history = convert_to_ragas_messages(events, metadata=True)
    before = [m.model_dump() for m in history]
    converted = convert_messages_to_ag_ui(history)

    assert [tc.id for tc in converted[0].tool_calls] == ["north", "south"]
    assert [m.tool_call_id for m in converted[1:]] == ["south", "north"]
    assert [m.content for m in converted[1:]] == ["Sun", "Snow"]
    assert [m.model_dump() for m in history] == before


def test_stream_extends_calls_on_the_same_message():
    history = convert_to_ragas_messages(
        [
            *_call("one", "Oslo"),
            ag.TextMessageChunkEvent(
                message_id="a", role="assistant", delta="Checking"
            ),
            _result("one", "Snow"),
            *_call("two", "Rome"),
            _result("two", "Sun"),
        ],
        metadata=True,
    )
    converted = convert_messages_to_ag_ui(history)
    assert [tc.id for tc in converted[0].tool_calls] == ["one", "two"]
    assert [m.tool_call_id for m in converted[1:]] == ["one", "two"]


def test_history_with_id_only_on_the_single_result():
    result = ToolMessage(content="Snow", metadata={"tool_call_id": "original"})
    request, output = convert_messages_to_ag_ui([_request("Oslo"), result])
    assert request.tool_calls[0].id == output.tool_call_id == "original"


@pytest.mark.parametrize("invalid_ids", [["a"], ["a", "a"], ["", "b"], "ab"])
def test_invalid_call_ids_are_rejected(invalid_ids):
    request = _request("Oslo", "Rome")
    request.metadata = {"tool_call_ids": invalid_ids}
    with pytest.raises(ValueError, match="tool_call_ids"):
        convert_messages_to_ag_ui([request])


def test_snapshot_preserves_call_and_result_ids():
    snapshot = ag.MessagesSnapshotEvent(
        messages=[
            ag.AssistantMessage(
                id="a",
                content="Checking",
                tool_calls=[
                    ag.ToolCall(
                        id="lookup",
                        function=ag.FunctionCall(name="weather", arguments="{}"),
                    )
                ],
            ),
            ag.ToolMessage(id="t", content="Snow", tool_call_id="lookup"),
        ]
    )
    history = convert_messages_snapshot(snapshot, metadata=True)
    converted = convert_messages_to_ag_ui(history)
    assert converted[0].tool_calls[0].id == converted[1].tool_call_id == "lookup"


def test_foreign_and_repeated_results_do_not_consume_other_calls(caplog):
    request = _request("Oslo", "Rome")
    request.metadata = {"tool_call_ids": ["north", "south"]}
    result = ToolMessage(content="Snow", metadata={"tool_call_id": "north"})
    converted = convert_messages_to_ag_ui(
        [
            request,
            ToolMessage(content="Unknown", metadata={"tool_call_id": "other"}),
            result,
            result,
            ToolMessage(content="Sun", metadata={"tool_call_id": "south"}),
        ]
    )
    assert [m.content for m in converted[1:]] == ["Snow", "Sun"]
    assert "Skipping ToolMessage" in caplog.text


@pytest.mark.parametrize(
    "boundary", [HumanMessage(content="Next"), AIMessage(content="Done")]
)
def test_unmatched_results_cannot_cross_turn_boundaries(boundary):
    converted = convert_messages_to_ag_ui(
        [
            ToolMessage(content="Orphan"),
            _request("Oslo"),
            boundary,
            ToolMessage(content="Late"),
        ]
    )
    assert [m.content for m in converted] == ["Checking", boundary.content]


@pytest.mark.asyncio
async def test_endpoint_serializes_the_linked_tool_history():
    import httpx

    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, text="")

    history = [
        _request("Oslo"),
        ToolMessage(content="Snow"),
        HumanMessage(content="Why?"),
    ]
    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with patch("httpx.AsyncClient", return_value=client):
        await call_ag_ui_endpoint(
            "https://agent.example/test", history, thread_id="thread"
        )

    (payload,) = requests
    assert payload["threadId"] == "thread"
    assistant, result, user = payload["messages"]
    assert result["role"] == "tool"
    assert result["toolCallId"] == assistant["toolCalls"][0]["id"]
    assert result["content"] == "Snow"
    assert user["content"] == "Why?"
