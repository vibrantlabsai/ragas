import pytest

from ragas.testset.graph import KnowledgeGraph, Node, Relationship
from ragas.testset.graph_queries import get_child_nodes, get_parent_nodes


@pytest.mark.parametrize("query", [get_child_nodes, get_parent_nodes])
def test_hierarchy_counts_shared_evidence_once_and_excludes_origin(query):
    root, a, b, shared, leaf = [Node() for _ in range(5)]
    edges = [
        (root, a),
        (root, b),
        (a, shared),
        (b, shared),
        (shared, leaf),
        (shared, root),
    ]
    if query is get_parent_nodes:
        edges = [(target, source) for source, target in edges]
    graph = KnowledgeGraph(
        nodes=[root, a, b, shared, leaf],
        relationships=[
            Relationship(source=source, target=target, type="child")
            for source, target in edges
        ]
        + [Relationship(source=root, target=leaf, type="similarity")],
    )
    assert query(root, graph, level=0) == []
    assert query(root, graph) == [a, b]
    assert set(query(root, graph, level=2)) == {a, b, shared}
    result = query(root, graph, level=5)
    assert len(result) == 4
    assert set(result) == {a, b, shared, leaf}
