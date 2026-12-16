"""Tests for OpenAI-compatible embedding batches with explicit item indices."""

import asyncio

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI

from ragas.embeddings import OpenAIEmbeddings


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    "indices", [(0, 1, 2), (2, 0, 1), (0, 0, 2), (0, 2), (0, 1, 3)]
)
def test_embeddings_are_aligned_to_input_positions(async_mode, indices):
    def respond(request):
        assert request.url.path == "/v1/embeddings"
        return httpx.Response(
            200,
            json={
                "object": "list",
                "model": "text-embedding-3-small",
                "data": [
                    {
                        "object": "embedding",
                        "embedding": [float(index + 1)],
                        "index": index,
                    }
                    for index in indices
                ],
                "usage": {"prompt_tokens": 3, "total_tokens": 3},
            },
        )

    texts = ["one", "two", "three"]
    transport = httpx.MockTransport(respond)

    async def embed_async():
        async with AsyncOpenAI(
            api_key="fixture-token",
            base_url="https://example.invalid/v1",
            http_client=httpx.AsyncClient(transport=transport),
        ) as client:
            return await OpenAIEmbeddings(client).aembed_texts(texts)

    def embed():
        if async_mode:
            return asyncio.run(embed_async())
        with OpenAI(
            api_key="fixture-token",
            base_url="https://example.invalid/v1",
            http_client=httpx.Client(transport=transport),
        ) as client:
            return OpenAIEmbeddings(client).embed_texts(texts)

    if set(indices) == {0, 1, 2}:
        assert embed() == [[1.0], [2.0], [3.0]]
    else:
        with pytest.raises(ValueError, match="one embedding for each input index"):
            embed()
