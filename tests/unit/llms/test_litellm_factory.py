from unittest.mock import AsyncMock, Mock

import instructor
import pytest
from pydantic import BaseModel

from ragas.llms import llm_factory


class Answer(BaseModel):
    text: str


def test_litellm_generate_omits_default_mode() -> None:
    client = Mock()
    create = client.chat.completions.create
    create.return_value = Answer(text="Paris")
    llm = llm_factory("test-model", client=client, adapter="litellm", temperature=0.2)

    llm.generate("Capital of France?", Answer)

    create.assert_called_once_with(
        model="test-model",
        messages=[{"role": "user", "content": "Capital of France?"}],
        response_model=Answer,
        temperature=0.2,
    )


@pytest.mark.asyncio
async def test_litellm_agenerate_omits_explicit_instructor_mode() -> None:
    client = Mock()
    create = AsyncMock(return_value=Answer(text="Paris"))
    client.chat.completions.create = create
    llm = llm_factory(
        "test-model", client=client, adapter="litellm", mode=instructor.Mode.JSON
    )

    await llm.agenerate("Capital of France?", Answer)

    create.assert_awaited_once_with(
        model="test-model",
        messages=[{"role": "user", "content": "Capital of France?"}],
        response_model=Answer,
    )
