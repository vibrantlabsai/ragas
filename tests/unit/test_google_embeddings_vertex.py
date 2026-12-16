"""Vertex embeddings should use the configured Google Gen AI client."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ragas.embeddings import GoogleEmbeddings


@pytest.fixture
def genai_module(monkeypatch):
    class Client:
        def __init__(self, *, vertexai=False, project=None, location=None):
            self.vertexai = vertexai
            self.project = project
            self.location = location
            self.models = SimpleNamespace(
                embed_content=Mock(side_effect=self.embed_content)
            )

        def embed_content(self, *, model, contents, **kwargs):
            if self.vertexai and isinstance(contents, list):
                raise ValueError("This Vertex model takes one input per request")
            texts = contents if isinstance(contents, list) else [contents]
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[len(text)]) for text in texts]
            )

    google = SimpleNamespace(genai=SimpleNamespace(Client=Client))
    monkeypatch.setitem(sys.modules, "google", google)
    return google.genai


def test_vertex_factory_uses_documented_project_and_location(genai_module):
    embeddings = GoogleEmbeddings(
        model="gemini-embedding-001",
        use_vertex=True,
        project_id="user-project",
        location="europe-west4",
    )

    assert isinstance(embeddings.client, genai_module.Client)
    assert embeddings.client.vertexai is True
    assert embeddings.client.project == "user-project"
    assert embeddings.client.location == "europe-west4"
    assert embeddings.embed_text("query") == [5]


@pytest.mark.parametrize("async_mode", [False, True])
def test_vertex_batch_uses_the_supplied_client_in_order(genai_module, async_mode):
    client = genai_module.Client(
        vertexai=True, project="user-project", location="global"
    )
    embeddings = GoogleEmbeddings(client=client, use_vertex=True)

    texts = ["short", "longer passage"]
    if async_mode:
        results = asyncio.run(
            embeddings.aembed_texts(texts, config={"task_type": "RETRIEVAL_QUERY"})
        )
    else:
        results = embeddings.embed_texts(texts, config={"task_type": "RETRIEVAL_QUERY"})

    assert results == [[5], [14]]
    assert [
        call.kwargs["contents"] for call in client.models.embed_content.call_args_list
    ] == texts
    assert all(
        call.kwargs["config"] == {"task_type": "RETRIEVAL_QUERY"}
        for call in client.models.embed_content.call_args_list
    )


def test_google_ai_still_sends_a_batch(genai_module):
    client = genai_module.Client()
    embeddings = GoogleEmbeddings(client=client)

    assert embeddings.embed_texts(["short", "longer passage"]) == [[5], [14]]
    client.models.embed_content.assert_called_once_with(
        model="gemini-embedding-001", contents=["short", "longer passage"]
    )
