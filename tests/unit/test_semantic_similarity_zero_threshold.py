import asyncio
from unittest.mock import Mock

from ragas.embeddings.base import BaseRagasEmbedding
from ragas.metrics.collections import SemanticSimilarity


def test_zero_similarity_threshold():
    embeddings = Mock(spec=BaseRagasEmbedding)
    embeddings.embed_text.side_effect = [[1.0, 0.0], [0.0, 1.0]]
    metric = SemanticSimilarity(embeddings=embeddings, threshold=0.0)

    result = asyncio.run(metric.ascore(reference="a", response="b"))
    assert result.value == 1.0
