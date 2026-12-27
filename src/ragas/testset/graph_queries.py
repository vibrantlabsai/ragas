import typing as t

from ragas.testset.graph import KnowledgeGraph, Node


def _hierarchy_nodes(
    node: Node, graph: KnowledgeGraph, level: int, *, parents: bool
) -> t.List[Node]:
    if level < 1:
        return []
    neighbors: t.Dict[Node, t.List[Node]] = {}
    for rel in graph.relationships:
        if rel.type == "child":
            start, end = (
                (rel.target, rel.source) if parents else (rel.source, rel.target)
            )
            neighbors.setdefault(start, []).append(end)

    # Visit the shortest path first so shared nodes retain the full depth budget.
    seen = {node}
    frontier = [node]
    result = []
    for _ in range(level):
        next_level = []
        for current in frontier:
            for neighbor in neighbors.get(current, []):
                if neighbor not in seen:
                    seen.add(neighbor)
                    next_level.append(neighbor)
        if not next_level:
            break
        result.extend(next_level)
        frontier = next_level
    return result


def get_child_nodes(node: Node, graph: KnowledgeGraph, level: int = 1) -> t.List[Node]:
    """
    Get the child nodes of a given node up to a specified level.

    Parameters
    ----------
    node : Node
        The node to get the children of.
    graph : KnowledgeGraph
        The knowledge graph containing the node.
    level : int
        The maximum level to which child nodes are searched.

    Returns
    -------
    List[Node]
        The list of child nodes up to the specified level.
    """
    return _hierarchy_nodes(node, graph, level, parents=False)


def get_parent_nodes(node: Node, graph: KnowledgeGraph, level: int = 1) -> t.List[Node]:
    """
    Get the parent nodes of a given node up to a specified level.

    Parameters
    ----------
    node : Node
        The node to get the parents of.
    graph : KnowledgeGraph
        The knowledge graph containing the node.
    level : int
        The maximum level to which parent nodes are searched.

    Returns
    -------
    List[Node]
        The list of parent nodes up to the specified level.
    """
    return _hierarchy_nodes(node, graph, level, parents=True)
