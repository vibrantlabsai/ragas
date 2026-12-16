import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from ragas.embeddings.litellm_provider import LiteLLMEmbeddings


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def embed_batch(monkeypatch, request):
    send = AsyncMock() if request.param else Mock()
    client = (
        SimpleNamespace(aembedding=send)
        if request.param
        else SimpleNamespace(embedding=send)
    )
    monkeypatch.setattr(
        "ragas.embeddings.litellm_provider.safe_import", lambda *_: client
    )
    provider = LiteLLMEmbeddings(model="text-embedding-3-small", batch_size=2)
    if request.param:
        return lambda texts: asyncio.run(provider.aembed_texts(texts)), send
    return provider.embed_texts, send


def test_batch_embeddings_are_returned_in_input_order(embed_batch):
    embed, send = embed_batch
    send.side_effect = [
        SimpleNamespace(
            data=[{"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}]
        ),
        SimpleNamespace(data=[{"index": 0, "embedding": [3.0]}]),
    ]

    assert embed(["first", "second", "third"]) == [[1.0], [2.0], [3.0]]
    assert [call.kwargs["input"] for call in send.call_args_list] == [
        ["first", "second"],
        ["third"],
    ]


@pytest.mark.parametrize("indices", [[0], [0, 0], [0, 2], [0, None]])
def test_invalid_batch_embedding_indices_raise(embed_batch, indices):
    embed, send = embed_batch
    send.return_value = SimpleNamespace(
        data=[{"index": index, "embedding": [1.0]} for index in indices]
    )

    with pytest.raises(ValueError, match="LiteLLM embedding response"):
        embed(["first", "second"])
