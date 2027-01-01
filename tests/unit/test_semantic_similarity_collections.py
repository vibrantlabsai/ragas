from unittest.mock import MagicMock

import pytest

from ragas.embeddings.base import BaseRagasEmbedding
from ragas.metrics.collections import SemanticSimilarity


@pytest.mark.asyncio
async def test_semantic_similarity_zero_norm_and_zero_threshold():
    mock_embeddings = MagicMock(spec=BaseRagasEmbedding)
    mock_embeddings.embed_text = MagicMock(side_effect=[[0.0, 0.0], [1.0, 0.0]])

    metric = SemanticSimilarity(embeddings=mock_embeddings)
    result = await metric.ascore(reference="ref", response="resp")
    assert result.value == 0.0

    mock_embeddings.embed_text = MagicMock(side_effect=[[1.0, 0.0], [0.0, 1.0]])
    metric_with_zero_threshold = SemanticSimilarity(
        embeddings=mock_embeddings, threshold=0.0
    )
    threshold_result = await metric_with_zero_threshold.ascore(
        reference="ref", response="resp"
    )
    assert threshold_result.value == 1.0

    mock_embeddings.embed_text = MagicMock(side_effect=[[1.0, 0.0], [-1.0, 0.0]])
    neg_result = await metric_with_zero_threshold.ascore(
        reference="ref", response="resp"
    )
    assert neg_result.value == 0.0
