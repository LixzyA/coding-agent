"""Offline tests for the command-line REPL."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage

from utils.cli import HELP, PROMPT, WELCOME, repl, run_prompt

pytestmark = pytest.mark.anyio


class FakeGraph:
    def __init__(self) -> None:
        self.calls: list[tuple[dict[str, Any], dict[str, Any]]] = []

    async def ainvoke(
        self, inputs: dict[str, Any], config: dict[str, Any]
    ) -> dict[str, Any]:
        self.calls.append((inputs, config))
        text = str(inputs["messages"][0].content)
        return {"messages": [*inputs["messages"], AIMessage(content=f"done: {text}")]}


async def test_run_prompt_invokes_graph_with_thread_id() -> None:
    fake = FakeGraph()

    response = await run_prompt("fix the tests", fake)

    assert response == "done: fix the tests"
    inputs, config = fake.calls[0]
    assert inputs["messages"][0].content == "fix the tests"
    assert config["configurable"]["thread_id"]


async def test_repl_handles_help_prompt_and_exit() -> None:
    fake = FakeGraph()
    commands = iter(["/help", "", "build it", "/exit"])
    prompts: list[str] = []
    output: list[str] = []

    def read(prompt: str) -> str:
        prompts.append(prompt)
        return next(commands)

    status = await repl(input_fn=read, output_fn=output.append, app_graph=fake)

    assert status == 0
    assert prompts == [PROMPT, PROMPT, PROMPT, PROMPT]
    assert output == [WELCOME, HELP, "done: build it"]
    assert len(fake.calls) == 1


async def test_repl_reports_agent_errors_and_continues() -> None:
    class BrokenGraph:
        async def ainvoke(self, inputs: object, config: object) -> object:
            raise RuntimeError("model unavailable")

    commands = iter(["try this", "/quit"])
    output: list[str] = []

    status = await repl(
        input_fn=lambda _: next(commands),
        output_fn=output.append,
        app_graph=BrokenGraph(),
    )

    assert status == 0
    assert output[-1] == "Error: model unavailable"
