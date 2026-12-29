from unittest.mock import Mock

import pytest

from ragas.llms.base import InstructorBaseRagasLLM
from ragas.messages import AIMessage, HumanMessage, ToolCall
from ragas.metrics.collections import (
    AgentGoalAccuracyWithoutReference,
    AgentGoalAccuracyWithReference,
)
from ragas.metrics.collections.agent_goal_accuracy.util import (
    CompareOutcomeOutput,
    WorkflowOutput,
)


@pytest.fixture
def judge():
    llm = Mock(spec=InstructorBaseRagasLLM)
    llm.agenerate.side_effect = [
        WorkflowOutput(user_goal="Find a train", end_state="Train found"),
        CompareOutcomeOutput(reason="The train was found", verdict="1"),
    ]
    return llm


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metric_cls, kwargs",
    [
        (AgentGoalAccuracyWithReference, {"reference": "Train found"}),
        (AgentGoalAccuracyWithoutReference, {}),
    ],
)
@pytest.mark.parametrize(
    "messages",
    [
        [],
        [HumanMessage(content=" \n"), AIMessage(content="", tool_calls=[])],
    ],
)
async def test_empty_workflow_is_not_judged(judge, metric_cls, kwargs, messages):
    with pytest.raises(ValueError, match="user_input"):
        await metric_cls(llm=judge).ascore(user_input=messages, **kwargs)
    judge.agenerate.assert_not_called()


@pytest.mark.asyncio
async def test_blank_reference_is_not_judged(judge):
    with pytest.raises(ValueError, match="reference"):
        await AgentGoalAccuracyWithReference(llm=judge).ascore(
            user_input=[HumanMessage(content="Find a train")], reference=" \t"
        )
    judge.agenerate.assert_not_called()


@pytest.mark.asyncio
async def test_workflow_with_only_tool_calls_has_content(judge):
    result = await AgentGoalAccuracyWithReference(llm=judge).ascore(
        user_input=[
            AIMessage(content="", tool_calls=[ToolCall(name="find_train", args={})])
        ],
        reference="Train found",
    )
    assert result.value == 1.0
    assert "find_train" in judge.agenerate.call_args_list[0].args[0]
