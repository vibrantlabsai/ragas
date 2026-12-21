import pytest

from ragas.testset.graph import Node
from ragas.testset.transforms.extractors.regex_based import links_extractor


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Check https://example.com/ and https://a.b/?x=1&y=",
            ["https://example.com/", "https://a.b/?x=1&y="],
        ),
        (
            "See (www.example.com/docs/) or https://example.org/id-, please.",
            ["www.example.com/docs/", "https://example.org/id-"],
        ),
        (
            'See "https://example.com/help", then HTTP://example.org/docs.',
            ["https://example.com/help", "HTTP://example.org/docs"],
        ),
        ("This document has no links.", []),
    ],
)
async def test_links_keep_path_and_query_suffixes(
    text: str, expected: list[str]
) -> None:
    node = Node(properties={"page_content": text})

    assert await links_extractor.extract(node) == ("links", expected)
