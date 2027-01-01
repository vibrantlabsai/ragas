"""Exercise agent traces through the public evaluation dataset file API."""

import json

import pytest
from pydantic import ValidationError

from ragas.dataset_schema import EvaluationDataset, MultiTurnSample
from ragas.messages import AIMessage, HumanMessage, ToolCall, ToolMessage


def test_jsonl_preserves_ordered_calls_responses_and_reference(tmp_path):
    first = ToolCall(
        name="search",
        args={"filters": {"city": "北京", "archived": False}, "offset": 0},
    )
    second = ToolCall(
        name="search", args={"filters": {"tags": ["a", "b"]}, "offset": 1}
    )
    trace = MultiTurnSample(
        user_input=[
            HumanMessage(content="查找两个来源"),
            AIMessage(content="", tool_calls=[first, second]),
            ToolMessage(content="第一行\n第二行", metadata={"rank": 0}),
            ToolMessage(content="B", metadata={"rank": 1}),
            AIMessage(content="Found both."),
        ],
        reference_tool_calls=[second, first],
    )
    followup = MultiTurnSample(
        user_input=[HumanMessage(content="Hello"), AIMessage(content="Hello!")]
    )
    path = tmp_path / "traces.jsonl"
    EvaluationDataset(samples=[trace, followup]).to_jsonl(path)
    rows = path.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 2
    payload = json.loads(rows[0])
    assert payload["user_input"][1]["tool_calls"] == [
        first.model_dump(),
        second.model_dump(),
    ]
    assert payload["user_input"][2]["content"] == "第一行\n第二行"
    loaded = EvaluationDataset.from_jsonl(path)
    assert loaded.is_multi_turn()
    assert loaded.samples == [trace, followup]
    assert isinstance(loaded[0].user_input[2], ToolMessage)


@pytest.mark.parametrize(
    "preceding",
    [
        [{"type": "human", "content": "Hi"}],
        [{"type": "ai", "content": "No tools called"}],
        [
            {
                "type": "ai",
                "content": "",
                "tool_calls": [{"name": "search", "args": {}}],
            },
            {"type": "human", "content": "Wait"},
        ],
    ],
)
def test_jsonl_validates_tool_message_order_on_later_rows(tmp_path, preceding):
    path = tmp_path / "traces.jsonl"
    valid = {"user_input": [{"type": "human", "content": "Hello"}]}
    invalid = {"user_input": [*preceding, {"type": "tool", "content": "Unexpected"}]}
    path.write_text(
        json.dumps(valid) + "\n" + json.dumps(invalid) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValidationError, match="ToolMessage must"):
        EvaluationDataset.from_jsonl(path)
