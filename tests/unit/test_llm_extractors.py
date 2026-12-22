from unittest.mock import AsyncMock, Mock

import pytest

from ragas.testset.graph import Node
from ragas.testset.transforms.extractors import (
    SummaryExtractor,
    TitleExtractor,
    TopicDescriptionExtractor,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extractor_cls", [SummaryExtractor, TitleExtractor, TopicDescriptionExtractor]
)
async def test_empty_page_skips_generation(extractor_cls):
    tokenizer = Mock()
    tokenizer.encode.return_value = []
    prompt = Mock(generate=AsyncMock())
    extractor = extractor_cls(llm=Mock(), tokenizer=tokenizer, prompt=prompt)

    result = await extractor.extract(Node(properties={"page_content": ""}))

    assert result == (extractor.property_name, None)
    prompt.generate.assert_not_awaited()
