from unittest.mock import AsyncMock, Mock

import pytest

from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics._faithfulness import NLIStatementOutput
from ragas.metrics._noise_sensitivity import NoiseSensitivity as LegacyNoiseSensitivity
from ragas.metrics.collections import NoiseSensitivity
from ragas.metrics.collections.noise_sensitivity.util import (
    StatementFaithfulnessAnswer,
    StatementFaithfulnessOutput,
    StatementGeneratorOutput,
)


def verdicts(*pairs):
    return StatementFaithfulnessOutput(
        statements=[
            StatementFaithfulnessAnswer(statement=text, reason="test", verdict=value)
            for text, value in pairs
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("omit_verdict", [False, True])
async def test_noise_sensitivity_requires_one_verdict_per_answer_claim(omit_verdict):
    red, round_claim = "The ball is red.", "The ball is round."
    reference_verdicts = [(red, 1), (round_claim, 0)]
    llm = Mock(spec=InstructorBaseRagasLLM)
    llm.agenerate = AsyncMock(
        side_effect=[
            StatementGeneratorOutput(statements=[red]),
            StatementGeneratorOutput(statements=[red, round_claim]),
            verdicts((red, 1)),
            verdicts((red, 1), (round_claim, 1)),
            verdicts(*(reference_verdicts[:1] if omit_verdict else reference_verdicts)),
        ]
    )
    score = NoiseSensitivity(llm=llm).ascore(
        user_input="Describe the ball.",
        reference=red,
        response=f"{red} {round_claim}",
        retrieved_contexts=[f"{red} {round_claim}"],
    )
    if omit_verdict:
        with pytest.raises(
            ValueError, match=r"one verdict per statement \(2\), received 1"
        ):
            await score
    else:
        assert (await score).value == 0.5


@pytest.mark.asyncio
async def test_legacy_noise_sensitivity_rejects_extra_verdict(fake_llm, monkeypatch):
    metric = LegacyNoiseSensitivity(llm=fake_llm)
    monkeypatch.setattr(
        metric.nli_statements_prompt,
        "generate",
        AsyncMock(
            return_value=NLIStatementOutput.model_validate(
                verdicts(("Red.", 1), ("Round.", 1)).model_dump()
            )
        ),
    )
    with pytest.raises(
        ValueError, match=r"one verdict per statement \(1\), received 2"
    ):
        await metric._evaluate_statement_faithfulness(["Red."], "Red.", [])
