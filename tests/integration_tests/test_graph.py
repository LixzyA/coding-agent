import os

import pytest
from langchain_core.messages import HumanMessage

from graph import graph

pytestmark = pytest.mark.anyio

_LANGSMITH_CREDS = bool(
    os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
)
_HAS_HF_TOKEN = bool(os.getenv("HF_TOKEN"))

# ponytail: apply the langsmith harness only when both preconditions (per CLAUDE.md)
# are present; plain skip otherwise. A skipif beside the langsmith mark loses the
# plugin's ordering race, so gate the mark itself — and HF_TOKEN, since a valid
# key without it fails later inside graph.ainvoke with a worse message.
_can_run = _LANGSMITH_CREDS and _HAS_HF_TOKEN
_credentialed = (
    pytest.mark.langsmith
    if _can_run
    else pytest.mark.skip(reason="requires LANGSMITH_API_KEY + HF_TOKEN + network")
)


@_credentialed
async def test_agent_simple_passthrough() -> None:
    inputs = {"messages": [HumanMessage(content="Say hello in one word.")]}
    res = await graph.ainvoke(inputs)
    assert res is not None
    assert "messages" in res
