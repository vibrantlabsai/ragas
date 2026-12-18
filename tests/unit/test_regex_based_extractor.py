import pytest

from ragas.testset.graph import Node
from ragas.testset.transforms.extractors.regex_based import (
    RegexBasedExtractor,
    markdown_headings_extractor,
)

TEXT = "Title: first\nbody text\nTitle: second\n"


def make_node(text):
    return Node(properties={"page_content": text})


@pytest.mark.asyncio
async def test_regex_extractor_without_multiline_anchors_to_document_start():
    extractor = RegexBasedExtractor(
        pattern=r"^Title:.*", is_multiline=False, property_name="titles"
    )
    name, matches = await extractor.extract(make_node(TEXT))
    assert name == "titles"
    assert matches == ["Title: first"]


@pytest.mark.asyncio
async def test_regex_extractor_with_multiline_matches_every_line():
    extractor = RegexBasedExtractor(
        pattern=r"^Title:.*", is_multiline=True, property_name="titles"
    )
    name, matches = await extractor.extract(make_node(TEXT))
    assert name == "titles"
    assert matches == ["Title: first", "Title: second"]


@pytest.mark.asyncio
async def test_markdown_headings_extractor_still_matches_all_headings():
    text = "# Intro\nsome text\n## Details\nmore text\n"
    name, matches = await markdown_headings_extractor.extract(make_node(text))
    assert name == "headings"
    assert matches == [("#", "Intro"), ("##", "Details")]
