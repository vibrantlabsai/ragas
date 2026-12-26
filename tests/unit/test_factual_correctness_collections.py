from unittest.mock import Mock

import pytest

from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import FactualCorrectness
from ragas.metrics.collections.factual_correctness.util import (
    ClaimDecompositionOutput,
    NLIStatementOutput,
    StatementFaithfulnessAnswer,
)


def judge_output(*statements):
    return NLIStatementOutput(
        statements=[
            StatementFaithfulnessAnswer(statement=text, reason="test", verdict=verdict)
            for text, verdict in statements
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "verdicts",
    [
        judge_output(),
        judge_output(("A", 1)),
        judge_output(("A", 1), ("A", 1)),
        judge_output(("A", 1), ("C", 0)),
        judge_output(("A", 1), ("B", 0), ("C", 1)),
    ],
    ids=["empty", "missing", "duplicate", "substituted", "extra"],
)
async def test_precision_rejects_mismatched_verdicts(verdicts):
    llm = Mock(spec=InstructorBaseRagasLLM)
    llm.agenerate.side_effect = [ClaimDecompositionOutput(claims=["A", "B"]), verdicts]
    metric = FactualCorrectness(llm=llm, mode="precision")

    with pytest.raises(ValueError, match="one verdict per claim"):
        await metric.ascore(response="A. B.", reference="A.")


@pytest.mark.asyncio
async def test_f1_rejects_partial_verdicts_when_verifying_reference():
    llm = Mock(spec=InstructorBaseRagasLLM)
    llm.agenerate.side_effect = [
        ClaimDecompositionOutput(claims=["A"]),
        judge_output(("A", 1)),
        ClaimDecompositionOutput(claims=["A", "B"]),
        judge_output(("A", 1)),
    ]
    metric = FactualCorrectness(llm=llm)

    with pytest.raises(ValueError, match="one verdict per claim"):
        await metric.ascore(response="A.", reference="A. B.")


@pytest.mark.asyncio
async def test_precision_accepts_reordered_verdicts_including_repeated_claims():
    llm = Mock(spec=InstructorBaseRagasLLM)
    llm.agenerate.side_effect = [
        ClaimDecompositionOutput(claims=["A", "B", "A"]),
        judge_output(("A", 1), ("A", 1), ("B", 0)),
    ]
    metric = FactualCorrectness(llm=llm, mode="precision")

    result = await metric.ascore(response="A. B. A.", reference="A.")

    assert result.value == 0.67
