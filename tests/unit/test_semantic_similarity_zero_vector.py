import json

import pytest

from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.metrics._answer_similarity import SemanticSimilarity as LegacySimilarity
from ragas.metrics.collections import SemanticSimilarity


class MockEmbeddings(BaseRagasEmbedding):
    def embed_text(self, text, **kwargs):
        return [0.0, 0.0] if text == "zero" else [1.0, 2.0]

    async def aembed_text(self, text, **kwargs):
        return self.embed_text(text, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reference", "response", "expected"),
    [("zero", "valid", 0.0), ("valid", "zero", 0.0), ("valid", "valid", 1.0)],
)
async def test_semantic_similarity_with_zero_embedding(reference, response, expected):
    embeddings = MockEmbeddings()
    modern_result = await SemanticSimilarity(embeddings=embeddings).ascore(
        reference=reference, response=response
    )
    legacy_score = await LegacySimilarity(embeddings=embeddings).single_turn_ascore(
        SingleTurnSample(reference=reference, response=response)
    )

    scores = json.loads(
        json.dumps([modern_result.value, legacy_score], allow_nan=False)
    )
    assert scores == pytest.approx([expected, expected])
