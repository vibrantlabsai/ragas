from unittest.mock import Mock

import pytest

from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.metrics._answer_similarity import SemanticSimilarity as LegacySimilarity
from ragas.metrics.collections import SemanticSimilarity


@pytest.mark.asyncio
@pytest.mark.parametrize("metric_type", [SemanticSimilarity, LegacySimilarity])
@pytest.mark.parametrize(
    "left, right, threshold, expected",
    [
        ([1.0, 1.0], [1.0, 1.0], None, 1.0),
        ([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], None, 1.0),
        ([1.0, 1.0], [1.0, 1.0], 1.0, 1.0),
        ([1.0, 1.0], [1.0, 1.0001], 1.0, 0.0),
    ],
)
async def test_semantic_similarity_identity(
    metric_type, left, right, threshold, expected
):
    embeddings = Mock(spec=BaseRagasEmbedding)
    embeddings.embed_text.side_effect = [left, right]
    embeddings.aembed_text.side_effect = [left, right]
    metric = metric_type(embeddings=embeddings, threshold=threshold)
    sample = SingleTurnSample(reference="reference", response="response")

    if metric_type is LegacySimilarity:
        score = await metric.single_turn_ascore(sample)
    else:
        result = await metric.ascore(reference="reference", response="response")
        score = result.value

    assert score == expected
