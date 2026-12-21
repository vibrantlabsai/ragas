import pytest

from ragas.testset.graph import Node
from ragas.testset.transforms.extractors.regex_based import RegexBasedExtractor


@pytest.mark.asyncio
async def test_regex_based_extractor_honors_is_multiline():
    node = Node(properties={"page_content": "line1\nline2"})

    single = RegexBasedExtractor(
        pattern=r"^line2", is_multiline=False, property_name="m"
    )
    multi = RegexBasedExtractor(
        pattern=r"^line2", is_multiline=True, property_name="m"
    )

    _, single_matches = await single.extract(node)
    _, multi_matches = await multi.extract(node)
    assert single_matches == []
    assert multi_matches == ["line2"]
