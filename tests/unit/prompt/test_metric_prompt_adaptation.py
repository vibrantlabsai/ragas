from unittest.mock import MagicMock

import pytest

from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections.faithfulness.util import (
    StatementGeneratorInput,
    StatementGeneratorPrompt,
)


@pytest.mark.asyncio
async def test_adapt_instruction_without_examples():
    prompt = StatementGeneratorPrompt()
    prompt.examples = []
    llm = MagicMock(spec=InstructorBaseRagasLLM)
    translation = "Extrae las afirmaciones de la respuesta."
    llm.agenerate.return_value.statements = [translation]

    adapted = await prompt.adapt("spanish", llm, adapt_instruction=True)

    sample = StatementGeneratorInput(
        question="¿Cuánto es dos más dos?", answer="Cuatro."
    )
    assert adapted.to_string(sample).startswith(translation)
    assert adapted.language == "spanish"
    assert adapted.examples == []
    assert prompt.instruction == StatementGeneratorPrompt.instruction
    assert prompt.language == "english"
    llm.agenerate.assert_awaited_once()
    assert prompt.instruction in llm.agenerate.await_args.args[0]


@pytest.mark.asyncio
async def test_adapt_without_examples_skips_translation_by_default():
    prompt = StatementGeneratorPrompt()
    prompt.examples = []
    llm = MagicMock(spec=InstructorBaseRagasLLM)

    adapted = await prompt.adapt("spanish", llm)

    assert adapted.language == "spanish"
    assert adapted.instruction == prompt.instruction
    llm.agenerate.assert_not_awaited()
