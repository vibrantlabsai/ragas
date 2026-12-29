"""Local embeddings with Infinity's dynamic batching engine."""

import asyncio
import typing as t

from ragas.cache import CacheInterface

from .base import BaseRagasEmbedding
from .utils import validate_texts


class InfinityEmbeddings(BaseRagasEmbedding):
    """Use a caller-owned infinity_emb.SyncEngineArray for sync and async requests.

    Pass the served model name as model. Keep the client alive across calls so
    Infinity can combine concurrent requests, then stop it when evaluation ends.
    """

    PROVIDER_NAME = "infinity"
    REQUIRES_CLIENT = True
    REQUIRES_MODEL = True

    def __init__(
        self,
        model: str,
        client: t.Any,
        cache: t.Optional[CacheInterface] = None,
    ):
        super().__init__(cache=cache)
        if self._check_client_async(client, "embed"):
            raise TypeError(
                "Use infinity_emb.SyncEngineArray for both sync and async calls"
            )
        self.model = model
        self.client = client

    def embed_text(self, text: str, **kwargs: t.Any) -> t.List[float]:
        return self.embed_texts([text], **kwargs)[0]

    async def aembed_text(self, text: str, **kwargs: t.Any) -> t.List[float]:
        return (await self.aembed_texts([text], **kwargs))[0]

    def embed_texts(self, texts: t.List[str], **kwargs: t.Any) -> t.List[t.List[float]]:
        future = self.client.embed(
            model=self.model, sentences=validate_texts(texts), **kwargs
        )
        vectors, _ = future.result()
        return [list(map(float, vector)) for vector in vectors]

    async def aembed_texts(
        self, texts: t.List[str], **kwargs: t.Any
    ) -> t.List[t.List[float]]:
        # Infinity schedules inference on its own event loop and returns a
        # concurrent.futures.Future. Await it without blocking this loop.
        future = self.client.embed(
            model=self.model, sentences=validate_texts(texts), **kwargs
        )
        vectors, _ = await asyncio.wrap_future(future)
        return [list(map(float, vector)) for vector in vectors]
