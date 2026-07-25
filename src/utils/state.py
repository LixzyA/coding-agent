"""Agent state schema and action-plan model."""

from operator import add
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel


class ActionPlan(BaseModel):
    """Plan for each user query."""

    action_name: Literal[
        "read_file", "write_file", "run_terminal", "think", "direct_answer"
    ]
    args: dict[str, Any]


class State(TypedDict):
    """Agent state."""

    messages: Annotated[list[AnyMessage], add_messages]

    plan: list[ActionPlan]
    current_step: int
    task: str

    terminal_output: str
    test_results: str
    linter_errors: str
    execution_history: Annotated[list[dict[str, Any]], add]

    edited_file: list[str]
    opened_file: list[str]

    status: str
    iterations: int
