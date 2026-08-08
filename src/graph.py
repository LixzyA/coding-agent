"""Module-scope graph construction for LangGraph Server/Studio.

Loads the plan-then-execute coding-agent graph:
    START -> planner -> plan_router -> (executor -> step_router -> (executor | reporter)) | reporter -> END

``planner`` may short-circuit: when it emits a ``direct_answer`` step (the task
needs no tool use), ``plan_router`` routes straight to ``reporter`` and the
executor never runs. ``executor`` otherwise loops over the planner's ActionPlan
list one step per superstep; ``step_router`` hands off to ``reporter`` once the
plan is exhausted.

The planner/executor/reporter nodes are ``async def`` and perform non-blocking
I/O. The graph is therefore **async-only**: drive it with ``ainvoke`` /
``astream`` (as LangGraph Server/Studio and the integration test already do).
A synchronous ``graph.invoke()`` raises under LangGraph because at least one
node is a coroutine function.
"""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from utils.agent import CodingAgent
from utils.state import State as AgentState

load_dotenv(Path.cwd() / ".env", override=False)
load_dotenv(Path.home() / ".coding-agent" / ".env", override=False)

# ponytail: model id via env var with a sane default; HF_TOKEN still required at runtime.
DEFAULT_MODEL_ID = os.getenv("HF_MODEL_ID", "google/gemma-4-31B-it")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(filename)s:%(lineno)d - %(message)s",
)
logger = logging.getLogger(__name__)


agent = CodingAgent()
agent.init_model(repo_id=DEFAULT_MODEL_ID)

builder = StateGraph(AgentState)
builder.add_node("planner", agent.planner)
builder.add_node("executor", agent.executor)
builder.add_node("reporter", agent.reporter)
builder.add_edge(START, "planner")
builder.add_conditional_edges("planner", agent.plan_router, ["executor", "reporter"])
builder.add_conditional_edges("executor", agent.step_router, ["executor", "reporter"])
builder.add_edge("reporter", END)
checkpointer = InMemorySaver()
graph = builder.compile(name="coding-agent", checkpointer=checkpointer)
