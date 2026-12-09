from unittest.mock import AsyncMock

import pytest

from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import SummaryScore
from ragas.metrics.collections.summary_score.util import (
    AnswersGenerated,
    ExtractedKeyphrases,
    QuestionsGenerated,
)

CONTEXT = "The museum opened in 1998. It is located in Quito."
SUMMARY = "The museum opened in 1998."
QUESTIONS = ["Did the museum open in 1998?", "Is the museum located in Quito?"]


def summary_judge(answers):
    llm = AsyncMock(spec=InstructorBaseRagasLLM)
    llm.agenerate.side_effect = [
        ExtractedKeyphrases(keyphrases=["1998", "Quito"]),
        QuestionsGenerated(questions=QUESTIONS),
        AnswersGenerated(answers=answers),
    ]
    return llm


@pytest.mark.asyncio
async def test_summary_score_checks_all_generated_questions():
    llm = summary_judge(["1", "0"])
    metric = SummaryScore(llm=llm, length_penalty=False)

    result = await metric.ascore(reference_contexts=[CONTEXT], response=SUMMARY)

    prompt, schema = llm.agenerate.await_args.args
    assert schema is AnswersGenerated
    assert all(question in prompt for question in QUESTIONS)
    assert result.value == 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize("answers", [["1"], ["1", "0", "1"], []])
async def test_summary_score_rejects_mismatched_judge_answer_counts(answers):
    llm = summary_judge(answers)
    metric = SummaryScore(llm=llm, length_penalty=False)

    with pytest.raises(
        ValueError, match=rf"Expected 2 summary answers, received {len(answers)}"
    ):
        await metric.ascore(reference_contexts=[CONTEXT], response=SUMMARY)

    prompt, schema = llm.agenerate.await_args.args
    assert schema is AnswersGenerated
    assert all(question in prompt for question in QUESTIONS)


@pytest.mark.asyncio
async def test_summary_score_does_not_request_answers_for_an_empty_question_set():
    llm = AsyncMock(spec=InstructorBaseRagasLLM)
    llm.agenerate.side_effect = [
        ExtractedKeyphrases(keyphrases=["1998"]),
        QuestionsGenerated(questions=[]),
        AnswersGenerated(answers=["1"]),
    ]
    metric = SummaryScore(llm=llm, length_penalty=False)

    with pytest.raises(
        ValueError, match="Summary judge generated no assessment questions"
    ):
        await metric.ascore(reference_contexts=[CONTEXT], response=SUMMARY)

    assert llm.agenerate.await_count == 2
