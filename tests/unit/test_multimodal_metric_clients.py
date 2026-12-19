import base64
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from ragas.llms.base import InstructorLLM
from ragas.metrics.collections.multi_modal_faithfulness import MultiModalFaithfulness
from ragas.metrics.collections.multi_modal_faithfulness.util import (
    MultiModalFaithfulnessOutput,
)
from ragas.metrics.collections.multi_modal_relevance import MultiModalRelevance
from ragas.metrics.collections.multi_modal_relevance.util import (
    MultiModalRelevanceOutput,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("create_type", [Mock, AsyncMock])
@pytest.mark.parametrize(
    "metric_type,inputs,verdict",
    [
        (MultiModalFaithfulness, {}, MultiModalFaithfulnessOutput(faithful=True)),
        (
            MultiModalRelevance,
            {"user_input": "What color is the button?"},
            MultiModalRelevanceOutput(relevant=True),
        ),
    ],
)
async def test_multimodal_metric_client(create_type, metric_type, inputs, verdict):
    create = create_type(return_value=verdict)
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    llm = InstructorLLM(
        client=client,
        model="vision",
        provider="openai",
        system_prompt="Judge the screenshot.",
    )
    buffer = BytesIO()
    Image.new("RGB", (8, 8), "red").save(buffer, format="PNG")
    image = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    result = await metric_type(llm=llm).ascore(
        response="Red", retrieved_contexts=[image], **inputs
    )

    assert result.value == 1.0
    create.assert_called_once()
    assert create.call_args.kwargs["response_model"] is type(verdict)
    messages = create.call_args.kwargs["messages"]
    assert messages[0] == {"role": "system", "content": "Judge the screenshot."}
    assert {"type": "image_url", "image_url": {"url": image}} in messages[1]["content"]
