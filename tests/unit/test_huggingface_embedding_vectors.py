"""Tests for pooled vector shapes returned by the Hugging Face SDK."""

import asyncio

import numpy as np
import pytest

from ragas.embeddings import HuggingFaceEmbeddings


@pytest.fixture
def hosted_embeddings(monkeypatch):
    class Client:
        def feature_extraction(self, text, **kwargs):
            value = len(text)
            vector = [value / 2, value / 4]
            if text == "token sequence":
                return np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
            if text == "flat":
                return np.array(vector, dtype=np.float32)
            return np.array([vector], dtype=np.float32)

    monkeypatch.setattr(
        HuggingFaceEmbeddings,
        "_setup_api_client",
        lambda self: setattr(self, "client", Client()),
    )
    return HuggingFaceEmbeddings(model="fixture-model", use_api=True, batch_size=1)


def test_single_pooled_embedding_is_a_flat_array(hosted_embeddings):
    assert hosted_embeddings.embed_text("nested") == [3.0, 1.5]
    assert hosted_embeddings.embed_text("flat") == [2.0, 1.0]


@pytest.mark.parametrize("async_mode", [False, True])
def test_hosted_batch_keeps_one_flat_vector_per_input(hosted_embeddings, async_mode):
    texts = ["flat", "nested"]
    if async_mode:
        result = asyncio.run(hosted_embeddings.aembed_texts(texts))
    else:
        result = hosted_embeddings.embed_texts(texts)
    assert result == [[2.0, 1.0], [3.0, 1.5]]
    assert all(isinstance(value, float) for vector in result for value in vector)


def test_token_embeddings_are_rejected_with_a_pooling_hint(hosted_embeddings):
    with pytest.raises(ValueError, match="single pooled embedding"):
        hosted_embeddings.embed_text("token sequence")
