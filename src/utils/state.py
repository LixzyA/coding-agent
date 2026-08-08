"""Agent state schema and action-plan model."""

from operator import add
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel


class ActionPlan(BaseModel):
    """Plan for each user query."""

    action_name: Literal[
        "read_file",
        "list_files",
        "write_file",
        "run_terminal",
        "search_web",
        "direct_answer",
    ]
    args: dict[str, Any]


class State(TypedDict):
    """Agent state."""

    messages: Annotated[list[AnyMessage], add_messages]

    plan: list[ActionPlan]
    current_step: int
    task: str

    execution_history: Annotated[list[dict[str, Any]], add]
