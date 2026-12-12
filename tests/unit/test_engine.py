import asyncio
import types
import typing as t

import pytest

from ragas.testset.graph import KnowledgeGraph, Node, NodeType, Relationship
from ragas.testset.transforms.base import BaseGraphTransformation, Extractor, Splitter
from ragas.testset.transforms.engine import Parallel, apply_transforms, get_desc
from ragas.testset.transforms.splitters import HeadlineSplitter


class DummyTransformation(BaseGraphTransformation):
    def __init__(self, name="Dummy"):
        self.name = name

    def generate_execution_plan(self, kg):
        return [self.double(node) for node in kg.nodes]

    async def transform(
        self, kg: KnowledgeGraph
    ) -> t.List[t.Tuple[Node, t.Tuple[str, t.Any]]]:
        filtered = self.filter(kg)
        nodes = sorted(
            filtered.nodes, key=lambda n: n.get_property("page_content") or ""
        )
        return [(node, await self.double(node)) for node in nodes]

    async def double(self, node):
        # Repeat the text in a single node's 'page_content' property
        content = node.get_property("page_content")
        if content is not None:
            node.properties["page_content"] = content * 2
        return node


@pytest.fixture
def kg():
    import string

    kg = KnowledgeGraph()
    for letter in string.ascii_uppercase[:10]:
        node = Node(
            properties={"page_content": letter},
            type=NodeType.DOCUMENT,
        )
        kg.add(node)
    return kg


def test_parallel_stores_transformations():
    t1 = DummyTransformation("A")
    t2 = DummyTransformation("B")
    p = Parallel(t1, t2)
    assert p.transformations == [t1, t2]


def test_parallel_generate_execution_plan_aggregates(kg):
    t1 = DummyTransformation("A")
    t2 = DummyTransformation("B")
    p = Parallel(t1, t2)
    coros = p.generate_execution_plan(kg)
    assert len(coros) == len(kg.nodes) * 2  # Each transformation runs on each node
    assert all(isinstance(c, types.CoroutineType) for c in coros)

    # Await all coroutines to avoid RuntimeWarning
    async def run_all():
        await asyncio.gather(*coros)

    asyncio.run(run_all())


def test_parallel_nested(kg):
    t1 = DummyTransformation("A")
    t2 = DummyTransformation("B")
    p_inner = Parallel(t1)
    p_outer = Parallel(p_inner, t2)
    coros = p_outer.generate_execution_plan(kg)
    assert len(coros) == len(kg.nodes) * 2  # Each transformation runs on each node
    assert all(isinstance(c, types.CoroutineType) for c in coros)

    # Await all coroutines to avoid RuntimeWarning
    async def run_all():
        await asyncio.gather(*coros)

    asyncio.run(run_all())


def test_get_desc_parallel_and_single():
    t1 = DummyTransformation("A")
    p = Parallel(t1)
    desc_p = get_desc(p)
    desc_t = get_desc(t1)
    assert "Parallel" not in desc_t
    assert "DummyTransformation" in desc_p or "DummyTransformation" in desc_t


def test_apply_transforms_single(kg):
    t1 = DummyTransformation()
    apply_transforms(kg, t1)
    # All nodes' page_content should be doubled
    for node in kg.nodes:
        content = node.get_property("page_content")
        assert content == (content[0] * 2)


def test_apply_transforms_list(kg):
    t1 = DummyTransformation()
    t2 = DummyTransformation()
    apply_transforms(kg, [t1, t2])
    # Each transformation doubles the content, so after two: x -> xxxx
    for node in kg.nodes:
        content = node.get_property("page_content")
        assert content == (content[0] * 2 * 2)


def test_apply_transforms_parallel(kg):
    t1 = DummyTransformation()
    t2 = DummyTransformation()
    p = Parallel(t1, t2)
    apply_transforms(kg, p)
    # Each transformation in parallel doubles the content, but both operate on the same initial state, so after both: x -> xx (not xxxx)
    for node in kg.nodes:
        content = node.get_property("page_content")
        assert content == (content[0] * 2 * 2)


def test_apply_transforms_invalid():
    kg = KnowledgeGraph()
    with pytest.raises(ValueError):
        apply_transforms(kg, 123)  # type: ignore


class CountingExtractor(Extractor):
    def __init__(self, property_name: str = "summary"):
        super().__init__()
        self.property_name = property_name
        self.call_count = 0

    async def extract(self, node: Node) -> t.Tuple[str, t.Any]:
        self.call_count += 1
        return self.property_name, f"extracted-{self.call_count}"


def test_apply_transforms_headline_splitter_does_not_duplicate_short_node():
    doc = Node(
        type=NodeType.DOCUMENT,
        properties={"page_content": "Short document content.", "headlines": []},
    )
    kg = KnowledgeGraph(nodes=[doc])

    apply_transforms(kg, HeadlineSplitter(min_tokens=500))

    assert len(kg.nodes) == 1
    assert kg.nodes[0].id == doc.id
    assert kg.relationships == []


def test_apply_transforms_headline_splitter_does_not_duplicate_single_chunk_node():
    doc = Node(
        type=NodeType.DOCUMENT,
        properties={"page_content": "word " * 600, "headlines": []},
    )
    kg = KnowledgeGraph(nodes=[doc])
    extractor = CountingExtractor()

    apply_transforms(kg, [HeadlineSplitter(min_tokens=500, max_tokens=1000), extractor])

    assert len(kg.nodes) == 1
    assert kg.nodes[0].id == doc.id
    assert extractor.call_count == 1
    assert doc.get_property("summary") == "extracted-1"


def test_apply_transforms_headline_splitter_adds_new_chunks_without_duplicating_unsplit_docs():
    splittable_doc = Node(
        type=NodeType.DOCUMENT,
        properties={
            "page_content": (
                "Section One\n"
                + "alpha beta gamma delta epsilon zeta eta theta iota kappa. " * 2
                + "\nSection Two\n"
                + "lambda mu nu xi omicron pi rho sigma tau upsilon. " * 2
            ),
            "headlines": ["Section One", "Section Two"],
        },
    )
    unsplit_doc = Node(
        type=NodeType.DOCUMENT,
        properties={"page_content": "Too short to split.", "headlines": []},
    )
    kg = KnowledgeGraph(nodes=[splittable_doc, unsplit_doc])

    apply_transforms(kg, HeadlineSplitter(min_tokens=10, max_tokens=100))

    node_ids = [n.id for n in kg.nodes]
    assert len(node_ids) == len(set(node_ids))
    assert node_ids.count(splittable_doc.id) == 1
    assert node_ids.count(unsplit_doc.id) == 1

    chunk_nodes = [n for n in kg.nodes if n.type == NodeType.CHUNK]
    assert len(chunk_nodes) == 2
    child_rels = [r for r in kg.relationships if r.type == "child"]
    next_rels = [r for r in kg.relationships if r.type == "next"]
    assert len(child_rels) == 2
    assert len(next_rels) == 1


def test_apply_transforms_splitter_deduplicates_existing_and_duplicate_outputs():
    original = Node(type=NodeType.DOCUMENT, properties={"page_content": "doc"})
    chunk = Node(type=NodeType.CHUNK, properties={"page_content": "chunk"})
    existing_rel = Relationship(source=original, target=original, type="self_ref")
    new_rel = Relationship(source=original, target=chunk, type="child")
    kg = KnowledgeGraph(nodes=[original], relationships=[existing_rel])

    class DuplicateEmittingSplitter(Splitter):
        async def split(
            self, node: Node
        ) -> t.Tuple[t.List[Node], t.List[Relationship]]:
            if node.id == original.id:
                return (
                    [node, node.model_copy(), chunk, chunk],
                    [existing_rel, new_rel, new_rel],
                )
            return [node], []

    splitter = DuplicateEmittingSplitter()
    apply_transforms(kg, splitter)
    apply_transforms(kg, splitter)

    assert [n.id for n in kg.nodes] == [original.id, chunk.id]
    assert [r.id for r in kg.relationships] == [existing_rel.id, new_rel.id]
