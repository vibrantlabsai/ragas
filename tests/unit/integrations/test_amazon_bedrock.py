import json

import pytest

from ragas.integrations.amazon_bedrock import convert_to_ragas_messages
from ragas.messages import AIMessage, HumanMessage


def _trace(**fields):
    return {"trace": {"orchestrationTrace": fields}}


def _invocation():
    messages = [
        {"role": "user", "content": "What's on the menu?"},
        {"role": "assistant", "content": ""},
    ]
    return _trace(modelInvocationInput={"text": json.dumps({"messages": messages})})


@pytest.mark.parametrize(
    "observation",
    [
        {"knowledgeBaseLookupOutput": {"retrievedReferences": []}},
        {"actionGroupInvocationOutput": {"text": "booking confirmed"}},
        {},
        {"finalResponse": {}},
    ],
)
def test_intermediate_observation_does_not_add_a_reply(observation):
    traces = [_invocation(), _trace(observation=observation)]

    assert convert_to_ragas_messages(traces) == [
        HumanMessage(content="What's on the menu?")
    ]


def test_only_final_reply_after_latest_invocation_is_appended():
    traces = [
        _trace(observation={"finalResponse": {"text": "Previous answer"}}),
        _invocation(),
    ]
    assert convert_to_ragas_messages(traces) == [
        HumanMessage(content="What's on the menu?")
    ]

    traces.append(_trace(observation={"finalResponse": {"text": "Soup"}}))
    assert convert_to_ragas_messages(traces) == [
        HumanMessage(content="What's on the menu?"),
        AIMessage(content="Soup"),
    ]


def test_multi_turn_trace_only_appends_the_final_answer():
    messages = [
        {"role": "user", "content": "What's on the menu?"},
        {"role": "assistant", "content": "Soup"},
        {"role": "user", "content": "Is it vegetarian?"},
        {"role": "assistant", "content": ""},
    ]
    traces = [
        _invocation(),
        _trace(observation={"finalResponse": {"text": "Soup"}}),
        _trace(modelInvocationInput={"text": json.dumps({"messages": messages})}),
        _trace(observation={"knowledgeBaseLookupOutput": {"retrievedReferences": []}}),
        _trace(
            observation={"actionGroupInvocationOutput": {"text": "vegetable stock"}}
        ),
        _trace(),
    ]
    history = [
        HumanMessage(content="What's on the menu?"),
        AIMessage(content="Soup"),
        HumanMessage(content="Is it vegetarian?"),
    ]
    assert convert_to_ragas_messages(traces) == history

    traces.append(_trace(observation={"finalResponse": {"text": "Yes"}}))
    assert convert_to_ragas_messages(traces) == [*history, AIMessage(content="Yes")]
