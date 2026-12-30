import pytest

from ragas.messages import AIMessage, HumanMessage, ToolCall, ToolMessage
from ragas.metrics.collections import ToolCallPathAdherence

RECEIPT = ToolCall(name="lookup", args={"id": "凭证甲"})
DELIVERY = ToolCall(name="lookup", args={"id": "凭证乙"})
COMPARE = ToolCall(name="compare", args={"fields": ["date", "amount"]})
STEPS = {"receipt": RECEIPT, "delivery": DELIVERY, "compare": COMPARE}
PLAN = {
    "required_steps": STEPS,
    "prerequisites": {"compare": ["receipt", "delivery"]},
}


def turn(*calls):
    return AIMessage(content="", tool_calls=list(calls))


@pytest.mark.parametrize(
    "prefix",
    [[turn(RECEIPT), turn(DELIVERY)], [turn(DELIVERY, RECEIPT)]],
)
def test_independent_checks_can_be_reordered_or_run_together(prefix):
    result = ToolCallPathAdherence().score(
        user_input=[HumanMessage(content="Check"), *prefix, turn(COMPARE)],
        finalized=True,
        **PLAN,
    )
    assert result.value == 1
    assert not result.traces["output"]["premature_termination"]
    assert not result.traces["output"]["repeated_call_indices"]


@pytest.mark.asyncio
async def test_parallel_call_cannot_depend_on_a_sibling():
    result = await ToolCallPathAdherence().ascore(
        user_input=[turn(RECEIPT), ToolMessage(content="ok"), turn(DELIVERY, COMPARE)],
        finalized=True,
        **PLAN,
    )
    details = result.traces["output"]
    assert result.value == 2 / 3
    assert details["premature_termination"]
    assert details["unmet_steps"] == ["compare"]
    assert details["missing_steps"] == []
    assert details["out_of_order"] == [
        {"call_index": 2, "step": "compare", "missing_prerequisites": ["delivery"]}
    ]


def test_distinguishes_skipped_steps_out_of_order_calls_and_repeats():
    result = ToolCallPathAdherence().score(
        user_input=[
            turn(RECEIPT),
            turn(RECEIPT),
            turn(COMPARE),
            turn(ToolCall(name="other", args={})),
        ],
        finalized=True,
        **PLAN,
    )
    details = result.traces["output"]
    assert result.value == 1 / 3
    assert details["repeated_call_indices"] == [1]
    assert details["repeat_rate"] == 1 / 4
    assert details["extra_call_indices"] == [3]
    assert details["missing_steps"] == ["delivery"]
    assert details["unmet_steps"] == ["delivery", "compare"]
    assert details["premature_termination"]
    assert "凭证甲" not in str(result.traces)


def test_recovery_after_failure_or_early_check_is_not_a_repeat():
    result = ToolCallPathAdherence().score(
        user_input=[
            turn(RECEIPT),
            turn(COMPARE),
            turn(RECEIPT, DELIVERY),
            turn(COMPARE),
        ],
        failed_call_indices=[0],
        finalized=True,
        **PLAN,
    )
    details = result.traces["output"]
    assert result.value == 1
    assert details["failed_call_indices"] == [0]
    assert details["repeated_call_indices"] == []
    assert len(details["out_of_order"]) == 1
    assert not details["premature_termination"]


def test_only_finalized_runs_can_stop_early():
    results = ToolCallPathAdherence().batch_score(
        [{**PLAN, "user_input": [], "finalized": flag} for flag in [False, True]]
    )
    assert [r.value for r in results] == [0, 0]
    assert [r.traces["output"]["premature_termination"] for r in results] == [
        False,
        True,
    ]
    assert results[0].traces["output"]["repeat_rate"] is None


def test_early_step_does_not_unlock_a_transitive_dependency():
    result = ToolCallPathAdherence().score(
        required_steps=STEPS,
        prerequisites={"delivery": ["receipt"], "compare": ["delivery"]},
        user_input=[turn(DELIVERY), turn(RECEIPT), turn(COMPARE)],
        finalized=True,
    )
    assert result.value == 1 / 3
    assert result.traces["output"]["unmet_steps"] == ["delivery", "compare"]


@pytest.mark.parametrize(
    "changes",
    [
        {"required_steps": {}},
        {"required_steps": {"a": DELIVERY, "b": DELIVERY}, "prerequisites": {}},
        {"required_steps": {" ": DELIVERY}, "prerequisites": {}},
        {"prerequisites": {"unknown": ["receipt"]}},
        {"prerequisites": {"receipt": ["missing"]}},
        {"prerequisites": {"compare": "receipt"}},
        {"prerequisites": {"receipt": ["delivery"], "delivery": ["receipt"]}},
        {"failed_call_indices": [-1]},
        {"failed_call_indices": [1]},
        {"failed_call_indices": [False]},
        {"user_input": ["call"]},
        {"finalized": "false"},
    ],
)
def test_rejects_ambiguous_plans_and_invalid_traces(changes):
    sample = {**PLAN, "user_input": [turn(RECEIPT)], "finalized": True}
    with pytest.raises(ValueError):
        ToolCallPathAdherence().score(**{**sample, **changes})


@pytest.mark.parametrize("expected,actual", [(1, True), (0, False), ([1], [True])])
def test_boolean_does_not_satisfy_numeric_lookup(expected, actual):
    required = ToolCall(name="lookup", args={"id": expected})
    other = ToolCall(name="lookup", args={"id": actual})
    score = ToolCallPathAdherence().score(
        required_steps={"record": required}, user_input=[turn(other)], finalized=True
    )
    assert score.value == 0
    assert score.traces["output"]["premature_termination"]
    assert score.traces["output"]["extra_call_indices"] == [0]


def test_boolean_and_numeric_steps_are_distinct_even_in_repeat_detection():
    flag = ToolCall(name="lookup", args={"value": True})
    number = ToolCall(name="lookup", args={"value": 1})
    result = ToolCallPathAdherence().score(
        required_steps={"flag": flag, "number": number},
        user_input=[turn(flag), turn(number), turn(flag)],
        finalized=True,
    )
    assert result.value == 1
    assert result.traces["output"]["repeated_call_indices"] == [2]
