"""Served-model recording on InstructorLLM (vibrantlabsai/ragas#3222).

The provider's reply carries the snapshot that actually served the call in
its `model` field, but `InstructorLLM` used to return only the parsed object
from `create`, dropping it. These tests run fully offline against a mock
OpenAI transport that serves a chosen snapshot per call.
"""

import json

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel

from ragas.llms import llm_factory
from ragas.llms.base import InstructorLLM


class Verdict(BaseModel):
    reason: str
    verdict: int


def _completion_payload(model):
    payload = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": json.dumps({"reason": "ok", "verdict": 1}),
                },
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    if model is not None:
        payload["model"] = model
    return payload


def _mock_openai_client(snapshot=None, snapshots=None, async_client=False):
    """OpenAI client whose transport serves `snapshot`, or cycles `snapshots`."""
    state = {"n": 0}

    def handler(request):
        if snapshots is not None:
            model = snapshots[state["n"] % len(snapshots)]
        else:
            model = snapshot
        state["n"] += 1
        return httpx.Response(200, json=_completion_payload(model))

    transport = httpx.MockTransport(handler)
    if async_client:
        return AsyncOpenAI(
            api_key="sk-test", http_client=httpx.AsyncClient(transport=transport)
        )
    return OpenAI(api_key="sk-test", http_client=httpx.Client(transport=transport))


class _PlainCreateCompletions:
    @staticmethod
    def create(*args, **kwargs):
        return Verdict(reason="ok", verdict=1)


class _PlainCreateChat:
    completions = _PlainCreateCompletions()


class _PlainCreateClient:
    """Client with only `create` — no `create_with_completion` (old path)."""

    chat = _PlainCreateChat()


def test_generate_records_served_model():
    llm = llm_factory(
        "gpt-4o-mini",
        client=_mock_openai_client("gpt-4o-mini-2024-07-18"),
    )
    result = llm.generate("Is it polite?", Verdict)

    assert result.verdict == 1
    assert llm.served_models == ["gpt-4o-mini-2024-07-18"]


def test_generate_records_each_call_in_order():
    llm = llm_factory(
        "gpt-4o-mini",
        client=_mock_openai_client(
            snapshots=["gpt-4o-mini-2024-07-18", "gpt-4o-mini-2026-11-01"]
        ),
    )
    llm.generate("Is it polite?", Verdict)
    llm.generate("Is it polite?", Verdict)

    assert llm.served_models == [
        "gpt-4o-mini-2024-07-18",
        "gpt-4o-mini-2026-11-01",
    ]


@pytest.mark.asyncio
async def test_agenerate_records_served_model():
    llm = llm_factory(
        "gpt-4o-mini",
        client=_mock_openai_client("gpt-4o-mini-2024-07-18", async_client=True),
    )
    result = await llm.agenerate("Is it polite?", Verdict)

    assert result.verdict == 1
    assert llm.served_models == ["gpt-4o-mini-2024-07-18"]


def test_generate_without_create_with_completion_falls_back():
    llm = InstructorLLM(
        client=_PlainCreateClient(), model="gpt-4o-mini", provider="openai"
    )
    result = llm.generate("Is it polite?", Verdict)

    assert result.verdict == 1
    assert llm.served_models == []


def test_generate_ignores_reply_without_model_field():
    llm = llm_factory("gpt-4o-mini", client=_mock_openai_client(snapshot=None))
    result = llm.generate("Is it polite?", Verdict)

    assert result.verdict == 1
    assert llm.served_models == []
