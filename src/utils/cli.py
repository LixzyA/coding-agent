"""Interactive command-line interface for the coding agent."""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage

from graph import graph

PROMPT = "agent> "
WELCOME = "Coding Agent REPL. Type /help for commands."
HELP = "Commands: /help  show this help; /exit or /quit  close the REPL"


def _response_text(result: dict[str, Any]) -> str:
    """Extract the last assistant response from a graph result."""
    messages = result.get("messages", [])
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            content = message.content
            return content if isinstance(content, str) else str(content)
    raise RuntimeError("The agent completed without an assistant response.")


async def run_prompt(prompt: str, app_graph: Any = graph) -> str:
    """Run one independent coding task and return the agent's final response."""
    config = {"configurable": {"thread_id": str(uuid4())}}
    result = await app_graph.ainvoke(
        {"messages": [HumanMessage(content=prompt)]},
        config=config,
    )
    if not isinstance(result, dict):
        raise RuntimeError("The agent returned an invalid result.")
    return _response_text(result)


async def repl(
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    app_graph: Any = graph,
) -> int:
    """Read tasks until the user exits, executing each through the graph."""
    output_fn(WELCOME)
    while True:
        try:
            prompt = input_fn(PROMPT).strip()
        except EOFError:
            output_fn("")
            return 0
        except KeyboardInterrupt:
            output_fn("\nInterrupted. Type /exit to quit.")
            continue

        if not prompt:
            continue

        command = prompt.lower()
        if command in {"/exit", "/quit"}:
            return 0
        if command == "/help":
            output_fn(HELP)
            continue

        try:
            output_fn(await run_prompt(prompt, app_graph))
        except KeyboardInterrupt:
            output_fn("\nAgent run cancelled.")
        except Exception as exc:
            output_fn(f"Error: {exc}")


def main() -> int:
    """Run the coding-agent console script."""
    if not os.getenv("HF_TOKEN"):
        sys.stderr.write(
            "Error: HF_TOKEN is not set. Add it to .env before starting the REPL.\n"
        )
        return 2
    return asyncio.run(repl())


if __name__ == "__main__":
    raise SystemExit(main())
