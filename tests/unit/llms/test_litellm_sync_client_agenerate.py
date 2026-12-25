"""LiteLLMStructuredLLM.agenerate() must work with a synchronous client (#2599)."""

import threading
from unittest.mock import Mock

import pytest
from pydantic import BaseModel

from ragas.llms.litellm_llm import LiteLLMStructuredLLM


class Answer(BaseModel):
    content: str


class SyncClient:
    """Stand-in for an instructor-wrapped synchronous LiteLLM client."""

    def __init__(self):
        self.calls = []
        self.call_thread = None
        self.chat = Mock()
        self.chat.completions = Mock()

        def create(*args, **kwargs):
            self.call_thread = threading.current_thread()
            self.calls.append(kwargs)
            return Answer(content="sync answer")

        self.chat.completions.create = create


class AsyncClient:
    def __init__(self):
        self.calls = []
        self.chat = Mock()
        self.chat.completions = Mock()

        async def create(*args, **kwargs):
            self.calls.append(kwargs)
            return Answer(content="async answer")

        self.chat.completions.create = create


@pytest.mark.asyncio
async def test_agenerate_with_sync_client_runs_in_a_worker_thread():
    client = SyncClient()
    llm = LiteLLMStructuredLLM(
        client=client, model="gemini-2.0-flash", provider="google", temperature=0.2
    )
    assert llm.is_async is False

    result = await llm.agenerate("Hello", Answer)

    assert result.content == "sync answer"
    # Offloaded so the blocking call does not stall the event loop.
    assert client.call_thread is not threading.current_thread()
    assert client.calls[0]["model"] == "gemini-2.0-flash"
    assert client.calls[0]["response_model"] is Answer
    assert client.calls[0]["temperature"] == 0.2
    assert client.calls[0]["messages"] == [{"role": "user", "content": "Hello"}]


@pytest.mark.asyncio
async def test_agenerate_with_sync_client_sends_system_prompt():
    client = SyncClient()
    llm = LiteLLMStructuredLLM(
        client=client,
        model="gemini-2.0-flash",
        provider="google",
        system_prompt="You are terse",
    )

    await llm.agenerate("Hello", Answer)

    assert client.calls[0]["messages"] == [
        {"role": "system", "content": "You are terse"},
        {"role": "user", "content": "Hello"},
    ]


def test_generate_with_sync_client_is_unchanged():
    client = SyncClient()
    llm = LiteLLMStructuredLLM(
        client=client, model="gemini-2.0-flash", provider="google"
    )

    result = llm.generate("Hello", Answer)

    assert result.content == "sync answer"
    assert client.call_thread is threading.current_thread()


@pytest.mark.asyncio
async def test_agenerate_with_async_client_is_unchanged():
    client = AsyncClient()
    llm = LiteLLMStructuredLLM(
        client=client, model="gemini-2.0-flash", provider="google"
    )
    assert llm.is_async is True

    result = await llm.agenerate("Hello", Answer)

    assert result.content == "async answer"
    assert client.calls[0]["messages"] == [{"role": "user", "content": "Hello"}]
