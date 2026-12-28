"""Offline unit tests for the legacy FactualCorrectness metric entry points."""

import pytest

from ragas.metrics._factual_correctness import (
    ClaimDecompositionOutput,
    FactualCorrectness,
)
from ragas.metrics._faithfulness import (
    NLIStatementOutput,
    StatementFaithfulnessAnswer,
)


def _make_metric(all_verdicts: int) -> FactualCorrectness:
    metric = FactualCorrectness(llm=object())

    async def fake_decompose(data, llm=None, callbacks=None):
        if data.response == "response text":
            return ClaimDecompositionOutput(claims=["response claim"])
        return ClaimDecompositionOutput(claims=["reference claim"])

    async def fake_nli(data, llm=None, callbacks=None):
        return NLIStatementOutput(
            statements=[
                StatementFaithfulnessAnswer(
                    statement=claim, reason="stub", verdict=all_verdicts
                )
                for claim in data.statements
            ]
        )

    metric.claim_decomposition_prompt.generate = fake_decompose
    metric.nli_prompt.generate = fake_nli
    return metric


@pytest.mark.asyncio
async def test_factual_correctness_ascore_supported():
    metric = _make_metric(1)
    row = {"response": "response text", "reference": "reference text"}

    score = await metric._ascore(row, None)

    assert score == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_factual_correctness_ascore_unsupported():
    metric = _make_metric(0)
    row = {"response": "response text", "reference": "reference text"}

    score = await metric._ascore(row, None)

    assert score == pytest.approx(0.0)
