import asyncio

import pytest

from ragas.testset.graph import Node
from ragas.testset.transforms.extractors.regex_based import (
    RegexBasedExtractor,
    links_extractor,
)


def _extract(extractor: RegexBasedExtractor, text: str):
    node = Node(properties={"page_content": text})
    return asyncio.run(extractor.extract(node))


@pytest.mark.parametrize(
    ("is_multiline", "expected"),
    [(False, []), (True, ["line2"])],
)
def test_is_multiline_controls_line_anchors(is_multiline, expected):
    extractor = RegexBasedExtractor(
        pattern=r"^line2", is_multiline=is_multiline, property_name="m"
    )
    assert _extract(extractor, "line1\nline2") == ("m", expected)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Check https://example.com/ and https://a.b/?x=1&y=",
            ["https://example.com/", "https://a.b/?x=1&y="],
        ),
        # trailing sentence punctuation is not part of the URL
        ("See https://example.com.", ["https://example.com"]),
        ("(docs at www.foo.org/path), then", ["www.foo.org/path"]),
        ("Go to https://x.io/a-b?q=1#frag!", ["https://x.io/a-b?q=1#frag"]),
    ],
)
def test_links_extractor_keeps_trailing_url_characters(text, expected):
    assert _extract(links_extractor, text) == ("links", expected)
