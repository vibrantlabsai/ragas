import pytest

from ragas.testset.graph import Node
from ragas.testset.transforms.extractors.regex_based import (
    RegexBasedExtractor,
    emails_extractor,
    links_extractor,
    markdown_headings_extractor,
)


@pytest.mark.asyncio
async def test_regex_extractor_respects_is_multiline_false():
    node = Node(properties={"page_content": "line1\nline2"})

    start_extractor = RegexBasedExtractor(
        pattern=r"^line2", is_multiline=False, property_name="m"
    )
    assert await start_extractor.extract(node) == ("m", [])

    end_extractor = RegexBasedExtractor(
        pattern=r"line1$", is_multiline=False, property_name="m"
    )
    assert await end_extractor.extract(node) == ("m", [])

    whole_start_extractor = RegexBasedExtractor(
        pattern=r"^line1", is_multiline=False, property_name="m"
    )
    assert await whole_start_extractor.extract(node) == ("m", ["line1"])

    whole_end_extractor = RegexBasedExtractor(
        pattern=r"line2$", is_multiline=False, property_name="m"
    )
    assert await whole_end_extractor.extract(node) == ("m", ["line2"])


@pytest.mark.asyncio
async def test_regex_extractor_default_is_multiline_false():
    node = Node(properties={"page_content": "line1\nline2"})
    extractor = RegexBasedExtractor(pattern=r"^line2", property_name="m")

    assert extractor.is_multiline is False
    assert await extractor.extract(node) == ("m", [])


@pytest.mark.asyncio
async def test_regex_extractor_respects_is_multiline_true():
    node = Node(properties={"page_content": "line1\nline2"})
    extractor = RegexBasedExtractor(
        pattern=r"^line\d", is_multiline=True, property_name="m"
    )

    assert await extractor.extract(node) == ("m", ["line1", "line2"])


@pytest.mark.asyncio
async def test_builtin_regex_extractors():
    md_node = Node(properties={"page_content": "# Title\nbody text\n## Section 2"})
    assert await markdown_headings_extractor.extract(md_node) == (
        "headings",
        [("#", "Title"), ("##", "Section 2")],
    )

    links_node = Node(
        properties={
            "page_content": "Visit https://example.com\nand http://ragas.io/docs"
        }
    )
    assert await links_extractor.extract(links_node) == (
        "links",
        ["https://example.com", "http://ragas.io/docs"],
    )

    emails_node = Node(
        properties={"page_content": "Contact a@example.com\nor b@ragas.io"}
    )
    assert await emails_extractor.extract(emails_node) == (
        "emails",
        ["a@example.com", "b@ragas.io"],
    )


@pytest.mark.asyncio
async def test_regex_extractor_raises_for_non_string_page_content():
    node = Node(properties={"page_content": 123})
    extractor = RegexBasedExtractor(pattern=r"123", property_name="m")

    with pytest.raises(ValueError, match="must be a string"):
        await extractor.extract(node)
