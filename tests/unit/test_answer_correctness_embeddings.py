"""Regression tests for embedding arithmetic in AnswerCorrectness."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections.answer_correctness import AnswerCorrectness


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response,reference,expected",
    [
        (np.array([100, 0], dtype=np.int8), np.array([60, 80], dtype=np.int8), 0.6),
        (
            np.array([300, 400], dtype=np.float16),
            np.array([300, 400], dtype=np.float16),
            1.0,
        ),
        ([3e200, 4e200], [1.0, 0.0], 0.6),
        ([3e-200, 4e-200], [1.0, 0.0], 0.6),
        ([3.0, 4.0], [1.0, 0.0], 0.6),
        ([0.0, 0.0], [1.0, 0.0], 0.0),
    ],
)
async def test_answer_correctness_similarity(response, reference, expected):
    llm = Mock(spec=InstructorBaseRagasLLM)
    llm.agenerate = AsyncMock(return_value=SimpleNamespace(statements=[]))
    embeddings = Mock(spec=BaseRagasEmbedding)
    embeddings.aembed_text = AsyncMock(side_effect=[response, reference])
    metric = AnswerCorrectness(llm=llm, embeddings=embeddings, weights=[0.0, 1.0])

    result = await metric.ascore(
        user_input="Question", response="Answer", reference="Reference"
    )

    assert result.value == pytest.approx(expected)
