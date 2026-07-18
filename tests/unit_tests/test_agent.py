"""Offline unit tests: plan parsing + tool sandbox (no LLM calls)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from utils.agent import CodingAgent
from utils.tools import (
    _safe_resolve,
    read_file,
    run_terminal,
    think,
    write_file,
)


class TestParsePlan:
    def test_valid_array(self) -> None:
        plan = CodingAgent._parse_plan(
            json.dumps([{"action_name": "think", "args": {"thought": "hello"}}])
        )
        assert len(plan) == 1, plan
        assert plan[0].action_name == "think"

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

    def test_invalid_json_falls_back_to_think(self) -> None:
        plan = CodingAgent._parse_plan("not json at all")
        assert len(plan) == 1
        assert plan[0].action_name == "think"

    def test_empty_array_falls_back(self) -> None:
        plan = CodingAgent._parse_plan("[]")
        assert len(plan) == 1
        assert plan[0].action_name == "think"

    def test_unknown_action_skipped(self) -> None:
        plan = CodingAgent._parse_plan(
            '[{"action_name":"fire_missiles","args":{}},{"action_name":"think","args":{"thought":"safe"}}]'
        )
        assert len(plan) == 1
        assert plan[0].action_name == "think"

    def test_non_dict_entries_skipped(self) -> None:
        plan = CodingAgent._parse_plan(
            '[["bad"], {"action_name":"think", "args":{"thought":"survives"}}]'
        )
        assert len(plan) == 1
        assert plan[0].args["thought"] == "survives"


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
            w = write_file("test.txt", "hello", root=tmp_path)
            assert "wrote" in w
            r = read_file("test.txt", root=tmp_path)
            assert r == "hello"

    def test_read_nonexistent(self, tmp_path: Path) -> None:
        r = read_file("nope.txt", root=tmp_path)
        assert r.startswith("Error:")

    def test_think_passthrough(self) -> None:
        assert think("hello") == "hello"

    def test_run_terminal_allowed(self, tmp_path: Path) -> None:
        with patch("utils.tools.WORKSPACE", tmp_path):
            out = run_terminal("echo hello")
            assert out["returncode"] == 0
            assert "hello" in str(out["stdout"])

    def test_run_terminal_disallowed_command(self) -> None:
        out = run_terminal("/bin/bash")
        assert out["returncode"] == 2
        assert "disallowed" in str(out["stderr"])

    def test_run_terminal_timeout(self) -> None:
        with patch(
            "utils.tools.subprocess.run",
            side_effect=subprocess.TimeoutExpired(["sleep"], 0.01),
        ):
            out = run_terminal("sleep 999", timeout=0.01)
        assert out["returncode"] == 124
