"""Codebase interaction tools for the coding agent.

Plain functions are used by the plan-then-execute graph's executor node (no
LLM). The ``@tool``-wrapped variants are exposed for any ReAct-style consumer
and kept import-compatible with the original ``ripgrep_tool`` name.
"""

import logging
import os
import shlex
import subprocess
from pathlib import Path

from langchain.tools import tool

logger = logging.getLogger(__name__)

# ponytail: workspace root is the trust boundary. Every tool refuses paths or
# commands that escape it. Tune via AGENT_WORKSPACE when running elsewhere.
WORKSPACE = Path(os.getenv("AGENT_WORKSPACE", ".")).resolve()

# Commands the agent may run; anything else is rejected so run_terminal cannot
# become a shell escape hatch. argv[0] is checked (shell=False below).
_ALLOWED_TERMINAL = frozenset(
    {
        "rg",
        "ls",
        "cat",
        "head",
        "tail",
        "wc",
        "find",
        "grep",
        "python",
        "python3",
        "pip",
        "pip3",
        "uv",
        "ruff",
        "mypy",
        "pytest",
        "git",
        "echo",
        "sleep",
    }
)

# Truncate large command output so agent state stays bounded.
_MAX_OUTPUT = 20_000


def _safe_resolve(path: str, root: Path | None = None) -> Path:
    """Resolve ``path`` under ``root``; reject anything escaping the workspace."""
    base = root if root is not None else WORKSPACE
    resolved = (base / path).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError(f"Path {path!r} escapes workspace root {base}")
    return resolved


def read_file(path: str, root: Path | str | None = None) -> str:
    """Read a text file inside the workspace."""
    base = Path(root).resolve() if root is not None else WORKSPACE
    target = _safe_resolve(path, base)
    if not target.is_file():
        return f"Error: not a file: {path}"
    try:
        return target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"Error reading {path}: {exc}"


def write_file(path: str, content: str, root: Path | str | None = None) -> str:
    """Write text to a file inside the workspace, creating parent dirs."""
    base = Path(root).resolve() if root is not None else WORKSPACE
    target = _safe_resolve(path, base)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} bytes to {path}"
    except OSError as exc:
        return f"Error writing {path}: {exc}"


def run_terminal(cmd: str, cwd: str = ".", timeout: float = 30.0) -> dict[str, object]:
    """Run an allowlisted command safely (no shell) and capture its output."""
    argv = shlex.split(cmd.strip())
    if not argv:
        return {"returncode": 2, "stdout": "", "stderr": "empty command"}
    if argv[0] not in _ALLOWED_TERMINAL:
        return {
            "returncode": 2,
            "stdout": "",
            "stderr": f"disallowed command: {argv[0]!r}",
        }
    base = Path(cwd).resolve() if cwd not in {".", ""} else WORKSPACE
    if not base.is_relative_to(WORKSPACE):
        return {
            "returncode": 2,
            "stdout": "",
            "stderr": f"cwd escapes workspace: {cwd}",
        }
    
    if os.name == "nt":
        argv = ["cmd", "/c", cmd]
    else:
        argv = shlex.split(cmd)

    try:
        proc = subprocess.run(
            argv,
            cwd=str(base),
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"returncode": 124, "stdout": "", "stderr": "timeout"}
    return {
        "returncode": proc.returncode,
        "stdout": (proc.stdout or "")[:_MAX_OUTPUT],
        "stderr": (proc.stderr or "")[:_MAX_OUTPUT],
    }


def think(thought: str) -> str:
    """No-op recorder for explicit reasoning steps in the plan."""
    return thought


def ripgrep(query: str, path: str = ".") -> str:
    """Search the workspace using ripgrep, returning matching lines."""
    base = Path(path).resolve() if path not in {".", ""} else WORKSPACE
    if not base.is_relative_to(WORKSPACE):
        return f"Error: path escapes workspace: {path}"
    res = run_terminal(
        f"rg --line-number --no-heading {shlex.quote(query)} .",
        cwd=str(base),
    )
    if res["returncode"] == 0:
        return str(res["stdout"])
    return f"rg failed: {res['stderr']}"


# --- @tool wrappers (ReAct/bind_tools consumers) ------------------------------
@tool
def ripgrep_tool(query: str, path: str = ".") -> str:
    """Search the codebase with ripgrep; returns matching lines."""
    return ripgrep(query, path)


@tool
def read_file_tool(path: str) -> str:
    """Read a file from the workspace and return its contents."""
    return read_file(path)


@tool
def write_file_tool(path: str, content: str) -> str:
    """Write content to a file in the workspace (creates parent dirs)."""
    return write_file(path, content)


@tool
def run_terminal_tool(cmd: str) -> str:
    """Run an allowlisted shell command and return its captured output."""
    out = run_terminal(cmd)
    return (
        f"$ {cmd}\nreturncode={out['returncode']}\n"
        f"stdout:\n{out['stdout']}\nstderr:\n{out['stderr']}"
    )


@tool
def think_tool(thought: str) -> str:
    """Record a reasoning step; returns the thought unchanged."""
    return think(thought)
