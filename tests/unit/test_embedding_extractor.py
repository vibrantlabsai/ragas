from unittest.mock import Mock

import pytest

from ragas.embeddings import BaseRagasEmbedding, BaseRagasEmbeddings
from ragas.testset.graph import Node
from ragas.testset.transforms import EmbeddingExtractor


@pytest.mark.asyncio
async def test_awaits_modern_embeddings_without_is_async_flag() -> None:
    model = Mock(spec=BaseRagasEmbedding)
    model.aembed_text.return_value = [0.1, 0.2]
    extractor = EmbeddingExtractor(embedding_model=model)

    result = await extractor.extract(Node(properties={"page_content": "sample"}))

    model.aembed_text.assert_awaited_once_with("sample")
    model.embed_text.assert_not_called()
    assert result == ("embedding", [0.1, 0.2])


@pytest.mark.asyncio
async def test_uses_sync_embeddings_for_explicitly_sync_clients() -> None:
    model = Mock(spec=BaseRagasEmbedding)
    model.is_async = False
    model.embed_text.return_value = [0.3, 0.4]
    extractor = EmbeddingExtractor(embedding_model=model)

    with pytest.warns(UserWarning, match="Using sync embedding model"):
        result = await extractor.extract(Node(properties={"page_content": "sample"}))

    model.embed_text.assert_called_once_with("sample")
    model.aembed_text.assert_not_called()
    assert result == ("embedding", [0.3, 0.4])


@pytest.mark.asyncio
async def test_awaits_legacy_embed_text() -> None:
    model = Mock(spec=BaseRagasEmbeddings)
    model.embed_text.return_value = [0.5, 0.6]
    extractor = EmbeddingExtractor(embedding_model=model)

    result = await extractor.extract(Node(properties={"page_content": "sample"}))

    model.embed_text.assert_awaited_once_with("sample")
    assert result == ("embedding", [0.5, 0.6])
