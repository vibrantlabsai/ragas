"""Directed path sampling inside a single Leiden community."""

import pytest

from ragas.testset.graph import KnowledgeGraph, Node, Relationship


@pytest.fixture
def chain(monkeypatch):
    import numpy as np
    from sknetwork.clustering import Leiden

    # Isolate path sampling from the community boundaries chosen by Leiden.
    monkeypatch.setattr(
        Leiden,
        "fit_predict",
        lambda self, adjacency: np.zeros(adjacency.shape[0], dtype=int),
    )
    nodes = [Node() for _ in range(10)]
    return KnowledgeGraph(
        nodes=nodes,
        relationships=[
            Relationship(source=a, target=b, type="link")
            for a, b in zip(nodes, nodes[1:])
        ],
    )


def test_sampled_paths_include_sinks(chain):
    clusters = chain.find_indirect_clusters(depth_limit=3)
    expected = {
        frozenset(chain.nodes[start : start + width])
        for width in (2, 3, 4)
        for start in range(len(chain.nodes) - width + 1)
    }
    assert {frozenset(group) for group in clusters} == expected


def test_sampling_still_bounded_when_limit_exceeds_community_size(chain, monkeypatch):
    import networkx as nx

    def unexpected_exhaustive_search(*args, **kwargs):
        pytest.fail("A high depth limit should not force exhaustive path enumeration")

    monkeypatch.setattr(nx, "all_simple_paths", unexpected_exhaustive_search)
    clusters = chain.find_indirect_clusters(depth_limit=20)
    assert set(chain.nodes) in clusters
