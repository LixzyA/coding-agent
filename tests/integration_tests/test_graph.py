import pytest
from agent.graph import graph
from langchain.messages import HumanMessage

pytestmark = pytest.mark.anyio


@pytest.mark.langsmith
async def test_agent_simple_passthrough() -> None:
    inputs = {"messages": [HumanMessage(content="Say hello in one word.")]}
    res = await graph.ainvoke(inputs)
    assert res is not None
    assert "messages" in res
