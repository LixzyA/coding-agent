from langgraph.pregel import Pregel

from graph import graph


def test_graph_compiled() -> None:
    """Graph object is a compiled Pregel."""
    assert isinstance(graph, Pregel)
