import json
import math
from collections import deque

import httpx
import pytest
from openai import OpenAI

from ragas.llms import llm_factory
from ragas.metrics.collections import ContextRecall, Faithfulness

FIRST = "Dr. Li works in Oslo."
SECOND = "Li teaches physics."
ANSWER = f"{FIRST} {SECOND}"
QUESTION = {"user_input": "What does Li do?", "retrieved_contexts": [FIRST]}


@pytest.fixture
def judge():
    """Feed offline completions through the SDK, Instructor and the Ragas adapter."""
    replies = deque()

    def complete(request):
        return httpx.Response(
            200,
            json={
                "id": "offline",
                "object": "chat.completion",
                "created": 0,
                "model": "offline",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(replies.popleft()),
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    with OpenAI(
        api_key="offline",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(complete)),
    ) as client:
        llm = llm_factory("offline", client=client, max_retries=2)

        def respond(*outputs):
            replies.extend(outputs)
            return llm

        yield respond


def verdicts(*decisions):
    return {
        "statements": [
            {"statement": text, "reason": "offline", "verdict": value}
            for text, value in decisions
        ]
    }


def classifications(*decisions):
    return {
        "classifications": [
            {"statement": text, "reason": "offline", "attributed": value}
            for text, value in decisions
        ]
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "emitted",
    [[FIRST], [FIRST, SECOND, SECOND], [], [FIRST, FIRST], [FIRST, "Li is a pilot."]],
    ids=["missing", "extra", "empty", "duplicate", "wrong-statement"],
)
async def test_faithfulness_rejects_unmatched_verdicts(judge, emitted):
    llm = judge({"statements": [FIRST, SECOND]}, verdicts(*[(s, 1) for s in emitted]))
    with pytest.raises(ValueError, match="verdict"):
        await Faithfulness(llm=llm).ascore(**QUESTION, response=ANSWER)


def test_faithfulness_checks_multiplicity_for_repeated_inputs(judge):
    llm = judge(
        {"statements": [FIRST, FIRST, SECOND]},
        verdicts((FIRST, 1), (SECOND, 0), (SECOND, 0)),
    )
    with pytest.raises(ValueError, match="verdict"):
        Faithfulness(llm=llm).score(**QUESTION, response=f"{FIRST} {ANSWER}")


def test_faithfulness_accepts_a_verdict_for_each_repeated_statement(judge):
    llm = judge(
        {"statements": [FIRST, FIRST, SECOND]},
        verdicts((SECOND, 0), (FIRST, 1), (FIRST, 1)),
    )
    result = Faithfulness(llm=llm).score(**QUESTION, response=f"{FIRST} {ANSWER}")
    assert result.value == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "spans",
    [
        [FIRST],
        [SECOND],
        [FIRST, SECOND, FIRST],
        [],
        [FIRST, FIRST],
        [SECOND, FIRST],
        ["Li works in Oslo.", SECOND],
        [FIRST, "", SECOND],
    ],
    ids=[
        "missing-tail",
        "missing-start",
        "extra",
        "empty",
        "duplicate",
        "reordered",
        "rewritten",
        "empty-span",
    ],
)
def test_context_recall_rejects_incomplete_reference_coverage(judge, spans):
    llm = judge(classifications(*[(s, 1) for s in spans]))
    with pytest.raises(ValueError, match="reference"):
        ContextRecall(llm=llm).score(**QUESTION, reference=ANSWER)


@pytest.mark.parametrize(
    "first, second, expected", [(0, 0, 0.0), (1, 1, 1.0), (1, 0, 0.5)]
)
def test_faithfulness_scores_complete_verdicts_in_any_order(
    judge, first, second, expected
):
    llm = judge(
        {"statements": [FIRST, SECOND]}, verdicts((SECOND, second), (FIRST, first))
    )
    assert Faithfulness(llm=llm).score(**QUESTION, response=ANSWER).value == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first, second, expected", [(0, 0, 0.0), (1, 1, 1.0), (1, 0, 0.5)]
)
async def test_context_recall_scores_complete_reference(judge, first, second, expected):
    llm = judge(classifications((FIRST, first), (SECOND, second)))
    result = await ContextRecall(llm=llm).ascore(
        **QUESTION, reference=f"  {FIRST}\n\t{SECOND}  "
    )
    assert result.value == expected


def test_context_recall_accepts_repeated_spans_without_a_space(judge):
    llm = judge(classifications(("晴。", 1), ("晴。", 1)))
    assert ContextRecall(llm=llm).score(**QUESTION, reference="晴。晴。").value == 1.0


def test_faithfulness_with_no_generated_statements(judge):
    llm = judge({"statements": []})
    assert math.isnan(Faithfulness(llm=llm).score(**QUESTION, response=ANSWER).value)


def test_context_recall_with_no_reference_text_to_classify(judge):
    llm = judge(classifications())
    assert math.isnan(ContextRecall(llm=llm).score(**QUESTION, reference=" \t").value)


@pytest.mark.parametrize(
    "metric, field", [(Faithfulness, "response"), (ContextRecall, "reference")]
)
def test_empty_metric_input_is_rejected(judge, metric, field):
    with pytest.raises(ValueError, match=field):
        metric(llm=judge()).score(**QUESTION, **{field: ""})


def test_context_recall_validates_coverage_after_instructor_retries(judge):
    # The first completion lacks the required classification list.
    llm = judge({}, classifications((FIRST, 1)))
    with pytest.raises(ValueError, match="reference"):
        ContextRecall(llm=llm).score(**QUESTION, reference=ANSWER)
