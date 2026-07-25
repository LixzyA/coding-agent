"""Coding agent: plan-then-execute graph logic.

Planner asks the LLM for a JSON-ordered plan of ActionPlan steps; executor
runs each step deterministically (no LLM) against the sandboxed tools; reporter
summarizes the execution history into a final assistant message.
"""

import json
import logging
import os
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from pydantic import ValidationError

from utils.state import ActionPlan, State
from utils.tools import arun_terminal, read_file, think, write_file

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(filename)s:%(lineno)d - %(message)s",
)
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are an expert coding agent operating on a codebase. "
    "Given a task, you produce a precise ordered plan to accomplish it; "
    "execution then happens step by step and you summarize the result."
)

PLANNER_PROMPT = """You plan a coding task as a STRICT JSON array of steps. Each step is:
{"action_name": "<read_file | write_file | run_terminal | think | direct_answer>", "args": {...}}

- read_file:     {"path": "<relative path>"}
- write_file:    {"path": "<relative path>", "content": "<full new file text>"}
- run_terminal:  {"cmd": "<command>"}  # allowed: rg, ls, cat, find, grep, python, pip, uv, ruff, mypy, pytest, git
- think:         {"thought": "<reasoning>"}
- direct_answer: {"answer": "<your full answer to the user>"}  # use ONLY when the task needs no file or tool action

Rules: output ONLY the JSON array, no markdown fences, no prose. If the task can be
answered directly without reading, writing, or running anything, output a single
direct_answer step with your full answer and nothing else — do not plan tool steps.
Otherwise, prefer read_file to inspect before write_file, then verify edits with
run_terminal (ruff/mypy/pytest)."""

REPORTER_PROMPT = (
    "Summarize the execution history for the task into a concise final answer "
    "to the user. If the plan did not accomplish the task, say so plainly."
)

MAX_ITER = 5


class CodingAgent:
    """Plan-then-execute coding agent backed by a Hugging Face endpoint."""

    def __init__(self) -> None:
        """Create an uninitialized agent; call ``init_model`` before running."""
        self._chat: BaseChatModel | None = None
        self._hf_model: HuggingFaceEndpoint | None = None

    def init_model(self, repo_id: str) -> None:
        """Initialize the chat model on a Hugging Face endpoint.

        If ``HF_TOKEN`` is unset, the model is left unconstructed so the module
        imports offline; invoking a node then raises with a clear message.
        """
        token = os.getenv("HF_TOKEN")
        if token is None:
            logger.warning("HF_TOKEN not set; agent cannot call the model until set.")
            return
        self._hf_model = HuggingFaceEndpoint(
            model=repo_id,
            repetition_penalty=1.03,
        )
        self._chat = ChatHuggingFace(llm=self._hf_model, verbose=True)

    def _llm(self) -> BaseChatModel:
        if self._chat is None:
            raise RuntimeError(
                "Model not initialized. Set HF_TOKEN and call init_model()."
            )
        return self._chat

    # ---- graph nodes ----
    async def planner(self, state: State) -> dict[str, Any]:
        """Ask the LLM for an ordered plan; store it in state with the task."""
        messages = state.get("messages", [])
        if messages:
            content = messages[-1].content
            task = content if isinstance(content, str) else str(content)
        else:
            task = "No task given."

        response = await self._llm().ainvoke(
            [SystemMessage(content=PLANNER_PROMPT), HumanMessage(content=task)]
        )
        raw = (
            response.content
            if isinstance(response.content, str)
            else str(response.content)
        )
        plan = self._parse_plan(raw)
        logger.info(
            "Planned %d steps (%s iterations) for: %s",
            len(plan),
            state.get("iterations", -1),
            task[:120],
        )
        return {
            "plan": plan,
            "current_step": 0,
            "task": task,
            "iterations": state.get("iterations", 0) + 1,
        }

    def plan_router(self, state: State) -> str:
        """Route after the planner: skip execution when the model answered directly.

        If the planner's first step is a ``direct_answer``, the task needs no tool
        use — hand straight to the reporter and never enter the executor.
        """
        plan = state.get("plan") or []
        if plan and plan[0].action_name == "direct_answer":
            return "reporter"
        return "executor"

    async def executor(self, state: State) -> dict[str, Any]:
        """Execute the current plan step deterministically; advance the cursor."""
        plan: list[ActionPlan] = state.get("plan") or []
        idx: int = state.get("current_step", 0)
        if idx >= len(plan):
            return {}

        step = plan[idx]
        action = step.action_name
        args: dict[str, Any] = step.args or {}
        result = ""

        edited: list[str] = list(state.get("edited_file") or [])
        opened: list[str] = list(state.get("opened_file") or [])
        terminal: str = state.get("terminal_output", "")
        tests: str = state.get("test_results", "")
        lint: str = state.get("linter_errors", "")

        if action == "read_file":
            result = read_file(args.get("path", ""))
            opened.append(str(args.get("path", "")))
        elif action == "write_file":
            result = write_file(args.get("path", ""), args.get("content", ""))
            edited.append(str(args.get("path", "")))
        elif action == "run_terminal":
            cmd = str(args.get("cmd", ""))
            out = await arun_terminal(cmd)
            result = f"$ {cmd}\n[{out['returncode']}] {out['stdout']}{out['stderr']}".rstrip()
            blob = f"{out['stdout']}\n{out['stderr']}".strip()
            if "pytest" in cmd:
                tests = blob
            elif "ruff" in cmd or "mypy" in cmd:
                lint = blob
            else:
                terminal = blob
        elif action == "think":
            result = think(str(args.get("thought", "")))
        else:
            result = f"unknown action: {action}"

        entry: dict[str, Any] = {
            "step": idx,
            "action": action,
            "args": args,
            "result": result,
        }
        logger.info("exec[%d] %s -> %s", idx, action, result[:120])
        return {
            "current_step": idx + 1,
            "execution_history": [entry],
            "terminal_output": terminal,
            "test_results": tests,
            "linter_errors": lint,
            "edited_file": edited,
            "opened_file": opened,
        }

    async def reporter(self, state: State) -> dict[str, Any]:
        """Summarize execution history into a final assistant message.

        Short-circuits when the planner already answered directly: the answer is
        emitted verbatim and no LLM call is made.
        """
        plan = state.get("plan") or []
        if plan and plan[0].action_name == "direct_answer":
            answer = str(plan[0].args.get("answer", ""))
            logger.info("Direct answer (no execution): %s", answer[:120])
            return {"messages": [AIMessage(content=answer)], "status": "completed"}

        digest = json.dumps(state.get("execution_history", []), indent=2, default=str)[
            :4000
        ]
        user_msg = HumanMessage(
            content=(
                f"Task: {state.get('task', '')}\n\n"
                f"Execution history (JSON):\n{digest}\n\n{REPORTER_PROMPT}"
            )
        )
        response = await self._llm().ainvoke(
            [SystemMessage(content=SYSTEM_PROMPT), user_msg]
        )
        content = (
            response.content
            if isinstance(response.content, str)
            else str(response.content)
        )
        return {"messages": [AIMessage(content=content)], "status": "completed"}

    def step_router(self, state: State) -> str:
        """Decide next node after executor: loop executor, or hand to reporter."""
        if state.get("iterations", 0) >= MAX_ITER:
            return "reporter"
        if state.get("current_step", 0) >= len(state.get("plan") or []):
            return "reporter"
        return "executor"

    # ---- helpers ----
    @staticmethod
    def _parse_plan(text: str) -> list[ActionPlan]:
        """Extract an ActionPlan list from possibly noisy LLM text.

        The array is found by first-``[`` / last-``]`` — works for bare JSON and
        for ``json``-fenced output alike (the fence label has no brackets). Each
        entry is validated through ``ActionPlan`` itself: the ``Literal`` on
        ``action_name`` rejects unknown actions, so no separate allowlist set
        is needed.
        """
        body = text.strip()
        start = body.find("[")
        end = body.rfind("]")
        if start != -1 and end > start:
            body = body[start : end + 1]

        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            return [
                ActionPlan(
                    action_name="think",
                    args={"thought": f"planner parse error: {exc}; raw={text[:200]}"},
                )
            ]

        if not isinstance(data, list):
            data = [data]

        plans: list[ActionPlan] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            name: Any = item.get("action_name")
            try:
                plans.append(
                    ActionPlan(
                        action_name=name,
                        args=item.get("args") or {},
                    )
                )
            except ValidationError:
                continue

        if not plans:
            return [
                ActionPlan(
                    action_name="think",
                    args={"thought": "planner produced an empty plan"},
                )
            ]
        return plans
