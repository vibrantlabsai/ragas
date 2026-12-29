"""Unit tests for BaseRagasEmbedding._from_factory and embedding_factory client forwarding."""

from __future__ import annotations

import typing as t
from unittest.mock import MagicMock

import pytest

from ragas.embeddings.base import BaseRagasEmbedding, embedding_factory
from ragas.embeddings.google_provider import GoogleEmbeddings


def _make_stub_genai_client() -> MagicMock:
    """Create a minimal stub resembling a legacy genai module with embed_content."""
    client = MagicMock(spec=["embed_content"])
    return client


def test_google_from_factory_forwards_client():
    """GoogleEmbeddings._from_factory must forward an explicitly passed client."""
    mock_client = _make_stub_genai_client()

    embedder = GoogleEmbeddings._from_factory(client=mock_client)

    assert isinstance(embedder, GoogleEmbeddings)
    assert embedder._original_client is mock_client
    assert embedder.client is mock_client


def test_embedding_factory_google_forwards_client():
    """embedding_factory('google', client=...) must forward the client."""
    mock_client = _make_stub_genai_client()

    embedder = embedding_factory("google", client=mock_client)

    assert isinstance(embedder, GoogleEmbeddings)
    assert embedder._original_client is mock_client
    assert embedder.client is mock_client


def test_google_from_factory_without_client(monkeypatch):
    """GoogleEmbeddings._from_factory() without client still auto-imports genai."""
    stub_client = _make_stub_genai_client()
    mock_import = MagicMock(return_value=stub_client)
    monkeypatch.setattr(GoogleEmbeddings, "_import_genai_module", mock_import)

    embedder = GoogleEmbeddings._from_factory()

    assert isinstance(embedder, GoogleEmbeddings)
    assert embedder._original_client is None
    assert embedder.client is stub_client
    mock_import.assert_called_once()


def test_requires_client_provider_validation_and_forwarding():
    """A REQUIRES_CLIENT=True provider rejects client=None and forwards client."""

    class _RequiredClientProvider(BaseRagasEmbedding):
        PROVIDER_NAME = "required_client"
        REQUIRES_CLIENT = True

        def __init__(self, client: t.Any, model: t.Optional[str] = None):
            super().__init__()
            self.client = client
            self.model = model

        def embed_text(self, text: str, **kwargs: t.Any) -> t.List[float]:
            return []

        async def aembed_text(self, text: str, **kwargs: t.Any) -> t.List[float]:
            return []

    with pytest.raises(ValueError, match="required_client provider requires a client"):
        _RequiredClientProvider._from_factory(client=None)

    mock_client = object()
    embedder = _RequiredClientProvider._from_factory(
        client=mock_client, model="custom-model"
    )
    assert isinstance(embedder, _RequiredClientProvider)
    assert embedder.client is mock_client
    assert embedder.model == "custom-model"


def test_optional_var_keyword_provider_does_not_receive_client():
    """A REQUIRES_CLIENT=False provider with only **kwargs must not receive client."""

    class _VarKeywordProvider(BaseRagasEmbedding):
        PROVIDER_NAME = "var_kw"
        REQUIRES_CLIENT = False

        def __init__(self, model: t.Optional[str] = None, **kwargs: t.Any):
            super().__init__()
            self.model = model
            self.received_kwargs = kwargs

        def embed_text(self, text: str, **kwargs: t.Any) -> t.List[float]:
            return []

        async def aembed_text(self, text: str, **kwargs: t.Any) -> t.List[float]:
            return []

    mock_client = object()
    embedder = _VarKeywordProvider._from_factory(
        client=mock_client, model="some-model", extra_opt=123
    )
    assert isinstance(embedder, _VarKeywordProvider)
    assert embedder.model == "some-model"
    assert embedder.received_kwargs == {"extra_opt": 123}
    assert "client" not in embedder.received_kwargs
