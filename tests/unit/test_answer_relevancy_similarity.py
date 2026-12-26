from unittest.mock import Mock

import numpy as np
import pytest

from ragas.embeddings.base import BaseRagasEmbedding, BaseRagasEmbeddings
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics._answer_relevance import ResponseRelevancy
from ragas.metrics.collections import AnswerRelevancy
from ragas.metrics.collections.answer_relevancy.util import AnswerRelevanceOutput


@pytest.fixture(
    params=[
        ([0.0, 0.0], [[1.0, 0.0]], [0.0]),
        ([1.0, 0.0], [[0.0, 0.0], [2.0, 0.0]], [0.0, 1.0]),
        ([2.0, 0.0], [[3.0, 4.0]], [0.6]),
    ]
)
def similarity_case(request):
    return request.param


@pytest.mark.asyncio
async def test_answer_relevancy_cosine_similarity(similarity_case):
    query, questions, expected = similarity_case
    llm = Mock(spec=InstructorBaseRagasLLM)
    llm.agenerate.return_value = AnswerRelevanceOutput(question="Q", noncommittal=0)
    embeddings = Mock(spec=BaseRagasEmbedding)
    embeddings.aembed_text.return_value = query
    embeddings.aembed_texts.return_value = questions
    metric = AnswerRelevancy(llm=llm, embeddings=embeddings, strictness=len(questions))

    with np.errstate(invalid="raise", divide="raise"):
        result = await metric.ascore(user_input="Q", response="A")

    assert result.value == pytest.approx(np.mean(expected))


def test_legacy_response_relevancy_cosine_similarity(similarity_case):
    query, questions, expected = similarity_case
    legacy_embeddings = Mock(spec=BaseRagasEmbeddings)
    legacy_embeddings.embed_query.return_value = query
    legacy_embeddings.embed_documents.return_value = questions
    legacy = ResponseRelevancy(embeddings=legacy_embeddings)

    with np.errstate(invalid="raise", divide="raise"):
        similarities = legacy.calculate_similarity("Q", ["Q"] * len(questions))

    assert similarities == pytest.approx(expected)
