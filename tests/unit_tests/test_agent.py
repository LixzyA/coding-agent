"""Offline unit tests: plan parsing + tool sandbox (no LLM calls)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch, sentinel

import pytest
from langchain_core.messages import AIMessage

from utils.agent import CodingAgent
from utils.state import ActionPlan
from utils.tools import (
    _safe_resolve,
    arun_terminal,
    list_files,
    read_file,
    search_web,
    write_file,
)

# Async tests (arun_terminal + the async graph nodes) run under anyio's asyncio
# backend; the marker is a no-op for the sync tests in this module.
pytestmark = pytest.mark.anyio


class TestParsePlan:
    def test_valid_array(self) -> None:
        plan = CodingAgent._parse_plan(
            json.dumps([{"action_name": "read_file", "args": {"path": "foo.py"}}])
        )
        assert len(plan) == 1, plan
        assert plan[0].action_name == "read_file"

    def test_with_markdown_fence(self) -> None:
        plan = CodingAgent._parse_plan(
            '```json\n[{"action_name":"read_file","args":{"path":"foo.py"}}]\n```'
        )
        assert len(plan) == 1
        assert plan[0].action_name == "read_file"

    def test_prose_around_json(self) -> None:
        plan = CodingAgent._parse_plan(
            'Here is the plan:\n[{"action_name":"run_terminal","args":{"cmd":"ls"}}]\nEnd.'
        )
        assert len(plan) == 1
        assert plan[0].action_name == "run_terminal"

    def test_invalid_json_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid planner output"):
            CodingAgent._parse_plan("not json at all")

    def test_empty_array_raises(self) -> None:
        with pytest.raises(ValueError, match="empty plan"):
            CodingAgent._parse_plan("[]")

    def test_unknown_action_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid planner output"):
            CodingAgent._parse_plan('[{"action_name":"fire_missiles","args":{}}]')

    def test_non_dict_entries_raise(self) -> None:
        with pytest.raises(ValueError, match="Invalid planner output"):
            CodingAgent._parse_plan('[["bad"]]')


class TestTools:
    def test_safe_resolve_ok(self, tmp_path: Path) -> None:
        (tmp_path / "a").mkdir()
        res = _safe_resolve("a", tmp_path)
        assert res == (tmp_path / "a")

    def test_safe_resolve_escape_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            _safe_resolve("../../etc/passwd", tmp_path)

    def test_read_write_in_workspace(self, tmp_path: Path) -> None:
        with patch("utils.tools.WORKSPACE", tmp_path):
            w = write_file("test.txt", "hello")
            assert "wrote" in w
            r = read_file("test.txt")
            assert r == "hello"

    def test_read_nonexistent(self, tmp_path: Path) -> None:
        with patch("utils.tools.WORKSPACE", tmp_path):
            r = read_file("nope.txt")
        assert r.startswith("Error:")

    def test_list_files_is_cross_platform_and_bounded_to_workspace(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "app.py").write_text("", encoding="utf-8")
        (tmp_path / ".git").mkdir()
        (tmp_path / ".git" / "secret").write_text("", encoding="utf-8")

        with patch("utils.tools.WORKSPACE", tmp_path):
            output = list_files()

        assert output == "src/app.py"


class TestModelConfiguration:
    def test_model_allows_complete_code_generation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HF_TOKEN", "test-token")
        with (
            patch(
                "utils.agent.HuggingFaceEndpoint", return_value=sentinel.endpoint
            ) as endpoint,
            patch("utils.agent.ChatHuggingFace"),
        ):
            CodingAgent().init_model("test/model")

        endpoint.assert_called_once_with(
            model="test/model",
            max_new_tokens=4096,
            repetition_penalty=1.03,
        )


class TestDirectAnswer:
    """Direct-answer short-circuit: skip execution when no tool use is needed."""

    def test_parse_accepts_direct_answer(self) -> None:
        plan = CodingAgent._parse_plan(
            json.dumps([{"action_name": "direct_answer", "args": {"answer": "hi"}}])
        )
        assert len(plan) == 1
        assert plan[0].action_name == "direct_answer"
        assert plan[0].args["answer"] == "hi"

    def test_plan_router_skips_executor_for_direct_answer(self) -> None:
        ag = CodingAgent()
        direct = [ActionPlan(action_name="direct_answer", args={"answer": "hi"})]
        normal = [ActionPlan(action_name="read_file", args={"path": "x"})]
        assert ag.plan_router({"plan": direct}) == "reporter"
        assert ag.plan_router({"plan": normal}) == "executor"
        assert ag.plan_router({"plan": []}) == "executor"

    async def test_reporter_emits_direct_answer_without_llm(self) -> None:
        # No init_model(): _chat is None, so _llm() would raise if called.
        ag = CodingAgent()
        plan = [ActionPlan(action_name="direct_answer", args={"answer": "Hello"})]
        out = await ag.reporter(
            {"plan": plan, "execution_history": [], "task": "say hello"}
        )
        assert isinstance(out["messages"], list)
        assert isinstance(out["messages"][0], AIMessage)
        assert out["messages"][0].content == "Hello"


class TestAsyncTools:
    """Non-blocking subprocess execution via arun_terminal."""

    async def test_arun_terminal_allowed(self, tmp_path: Path) -> None:
        with patch("utils.tools.WORKSPACE", tmp_path):
            out = await arun_terminal("echo hello")
        assert out["returncode"] == 0
        assert "hello" in str(out["stdout"])

    async def test_arun_terminal_disallowed_command(self) -> None:
        out = await arun_terminal("/bin/bash")
        assert out["returncode"] == 2
        assert "disallowed" in str(out["stderr"])

    async def test_arun_terminal_timeout(self) -> None:
        out = await arun_terminal('python -c "import time; time.sleep(5)"', timeout=0.1)
        assert out["returncode"] == 124
        assert "timeout" in str(out["stderr"])

    async def test_search_web_normalizes_bounded_sources(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TAVILY_API_KEY", "test-key")
        calls: dict[str, object] = {}

        class FakeClient:
            def __init__(self, api_key: str) -> None:
                calls["api_key"] = api_key

            async def search(self, query: str, **kwargs: object) -> dict[str, object]:
                calls["query"] = query
                calls["kwargs"] = kwargs
                return {
                    "results": [
                        {
                            "title": "Example",
                            "url": "https://example.com",
                            "content": "a" * 500,
                        },
                        {"title": "Missing URL", "content": "ignored"},
                    ]
                }

        monkeypatch.setattr("utils.tools.AsyncTavilyClient", FakeClient)
        out = await search_web("current events", max_results=3, time_range="week")
        assert calls["api_key"] == "test-key"
        assert calls["query"] == "current events"
        assert out["results"] == [
            {
                "title": "Example",
                "url": "https://example.com",
                "content": "a" * 400,
            }
        ]

    async def test_search_web_missing_key_returns_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        out = await search_web("current events")
        assert out["results"] == []
        assert "TAVILY_API_KEY" in str(out["error"])


class TestAsyncExecutor:
    """Async executor dispatches the run_terminal action to arun_terminal."""

    async def test_executor_runs_arun_terminal(self, tmp_path: Path) -> None:
        ag = CodingAgent()  # no init_model(): executor does not call the LLM
        plan = [ActionPlan(action_name="run_terminal", args={"cmd": "echo hi"})]
        state = {
            "plan": plan,
            "current_step": 0,
            "execution_history": [],
        }
        with patch("utils.tools.WORKSPACE", tmp_path):
            out = await ag.executor(state)
        assert out["current_step"] == 1
        assert out["execution_history"][0]["action"] == "run_terminal"
        assert "hi" in str(out["execution_history"][0]["result"])

    async def test_executor_survives_spawn_failure(self) -> None:
        # Reproduces the graph crash: a spawn OSError (e.g. a WSL rg.exe that
        # Linux can't exec) must surface as a normal error entry, not propagate
        # out of the executor and abort graph.ainvoke.
        ag = CodingAgent()  # no init_model(): executor does not call the LLM
        plan = [ActionPlan(action_name="run_terminal", args={"cmd": "rg foo"})]
        state = {
            "plan": plan,
            "current_step": 0,
            "execution_history": [],
        }
        err = PermissionError(13, "Permission denied", "rg")

        async def _boom(*argv: str, **kwargs: object) -> None:
            raise err

        with patch("utils.tools.asyncio.create_subprocess_exec", side_effect=_boom):
            out = await ag.executor(state)
        assert out["current_step"] == 1  # cursor advanced: the step "ran"
        entry = out["execution_history"][0]
        assert entry["action"] == "run_terminal"
        assert "126" in str(entry["result"])  # 126 = not executable
        assert "Permission denied" in str(entry["result"])

    async def test_executor_records_search_result(self) -> None:
        ag = CodingAgent()
        plan = [ActionPlan(action_name="search_web", args={"query": "Tavily"})]
        state = {
            "plan": plan,
            "current_step": 0,
            "execution_history": [],
        }

        async def fake_search(query: str, **kwargs: object) -> dict[str, object]:
            assert query == "Tavily"
            return {
                "query": query,
                "results": [
                    {
                        "title": "Tavily docs",
                        "url": "https://docs.tavily.com",
                        "content": "Search API docs",
                    }
                ],
            }

        with patch("utils.agent.search_web", side_effect=fake_search):
            out = await ag.executor(state)
        assert out["execution_history"][0]["action"] == "search_web"
        assert "https://docs.tavily.com" in out["execution_history"][0]["result"]


class TestSpawnFailure:
    """Spawn OSError (binary missing / not executable) returns an error dict,
    not an exception — so step_router reasons about failure uniformly."""

    async def test_arun_terminal_permission_error(self) -> None:
        err = PermissionError(13, "Permission denied", "rg")

        async def _boom(*argv: str, **kwargs: object) -> None:
            raise err

        with patch("utils.tools.asyncio.create_subprocess_exec", side_effect=_boom):
            out = await arun_terminal("rg foo")
        assert out["returncode"] == 126
        assert "Permission denied" in str(out["stderr"])

    async def test_arun_terminal_file_not_found(self) -> None:
        err = FileNotFoundError(2, "No such file", "nope")

        async def _boom(*argv: str, **kwargs: object) -> None:
            raise err

        with patch("utils.tools.asyncio.create_subprocess_exec", side_effect=_boom):
            out = await arun_terminal("rg foo")
        assert out["returncode"] == 127
