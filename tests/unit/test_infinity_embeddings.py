import asyncio
from concurrent.futures import Future
from unittest.mock import AsyncMock, Mock, call

import numpy as np
import pytest

from ragas.cache import DiskCacheBackend
from ragas.embeddings.base import embedding_factory


def test_infinity_batch():
    client = Mock()
    response = Future()
    response.set_result(([np.array([0.5]), np.array([0.25])], 7))
    client.embed.return_value = response
    provider = embedding_factory("infinity/local", client=client)

    assert provider.embed_texts(["red", "blue"], matryoshka_dim=1) == [[0.5], [0.25]]
    client.embed.assert_called_once_with(
        model="local", sentences=["red", "blue"], matryoshka_dim=1
    )
    client.stop.assert_not_called()


@pytest.mark.asyncio
async def test_infinity_concurrent_requests():
    client = Mock()
    first, second = Future(), Future()
    client.embed.side_effect = [first, second]
    provider = embedding_factory("infinity", model="local", client=client)

    single = asyncio.create_task(provider.aembed_text("blue"))
    batch = asyncio.create_task(provider.aembed_texts(["red", "green"]))
    await asyncio.sleep(0)
    assert client.embed.call_args_list == [
        call(model="local", sentences=["blue"]),
        call(model="local", sentences=["red", "green"]),
    ]
    second.set_result(([[0.5], [0.25]], 2))
    assert await batch == [[0.5], [0.25]]
    assert not single.done()
    first.set_result(([[1.0]], 1))
    assert await single == [1.0]


def test_infinity_single_error():
    client = Mock()
    response = Future()
    response.set_exception(RuntimeError("engine stopped"))
    client.embed.return_value = response
    provider = embedding_factory("infinity", model="local", client=client)

    with pytest.raises(RuntimeError, match="engine stopped"):
        provider.embed_text("red")


def test_infinity_requires_sync_engine():
    with pytest.raises(TypeError, match="SyncEngineArray"):
        embedding_factory("infinity", model="local", client=Mock(embed=AsyncMock()))


def test_infinity_reuses_cached_vectors(tmp_path):
    client = Mock()
    response = Future()
    response.set_result(([[0.25]], 1))
    client.embed.return_value = response
    provider = embedding_factory(
        "infinity",
        model="local",
        client=client,
        cache=DiskCacheBackend(cache_dir=str(tmp_path)),
    )
    assert provider.embed_text("red") == [0.25]
    assert provider.embed_text("red") == [0.25]
    client.embed.assert_called_once_with(model="local", sentences=["red"])
