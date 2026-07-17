from agent.graph import graph
from langgraph.pregel import Pregel


def test_graph_compiled() -> None:
    """Graph object is a compiled Pregel."""
    assert isinstance(graph, Pregel)
