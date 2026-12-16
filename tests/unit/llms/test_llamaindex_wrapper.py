import warnings
from types import SimpleNamespace

import pytest
from langchain_core.prompt_values import StringPromptValue

from ragas.llms.base import LlamaIndexLLMWrapper


class RecordingLLM:
    def __init__(self):
        self.calls = []

    def complete(self, prompt, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text="ok")

    async def acomplete(self, prompt, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text="ok")


def make_wrapper(**kwargs):
    llm = RecordingLLM()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        wrapper = LlamaIndexLLMWrapper(llm, **kwargs)
    return wrapper, llm


@pytest.mark.parametrize("use_async", [False, True])
def test_bypass_temperature_drops_temperature(use_async):
    wrapper, llm = make_wrapper(bypass_temperature=True)
    prompt = StringPromptValue(text="hi")

    if use_async:
        import asyncio

        asyncio.run(wrapper.agenerate_text(prompt))
    else:
        wrapper.generate_text(prompt)

    assert "temperature" not in llm.calls[0]


@pytest.mark.parametrize("use_async", [False, True])
def test_temperature_none_uses_default(use_async):
    wrapper, llm = make_wrapper()
    prompt = StringPromptValue(text="hi")

    if use_async:
        import asyncio

        asyncio.run(wrapper.agenerate_text(prompt, temperature=None))
    else:
        wrapper.generate_text(prompt, temperature=None)

    assert llm.calls[0]["temperature"] == wrapper.get_temperature(1)
