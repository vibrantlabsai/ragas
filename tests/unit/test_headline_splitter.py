import pytest

from ragas.testset.graph import Node, NodeType
from ragas.testset.transforms.splitters import headline


@pytest.mark.asyncio
async def test_split_unspaced_section_preserves_text(monkeypatch):
    # Count characters as tokens so the test needs no downloaded vocabulary.
    monkeypatch.setattr(headline, "num_tokens_from_string", len)
    text = "中文知识检索。" * 12
    node = Node(
        type=NodeType.DOCUMENT,
        properties={"page_content": text, "headlines": []},
    )
    splitter = headline.HeadlineSplitter(min_tokens=4, max_tokens=16)

    nodes, _ = await splitter.split(node)
    parts = [part.get_property("page_content") for part in nodes]

    assert all(part.type == NodeType.CHUNK for part in nodes)
    assert all(0 < len(part) <= splitter.max_tokens for part in parts)
    assert "".join(parts) == text


def test_long_word_inside_section_does_not_exceed_budget(monkeypatch):
    monkeypatch.setattr(headline, "num_tokens_from_string", len)
    splitter = headline.HeadlineSplitter(min_tokens=2, max_tokens=8)
    word = "x" * 30

    parts = splitter.adjust_chunks([f"prefix {word} suffix"])

    assert all(0 < len(part) <= splitter.max_tokens for part in parts)
    assert parts[0] == "prefix"
    assert "".join(parts[1:-1]) == word
    assert parts[-1] == "suffix"
