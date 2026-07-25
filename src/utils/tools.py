"""Codebase interaction tools for the coding agent.

Plain functions used by the plan-then-execute graph's executor node (no LLM).
"""

import asyncio
import logging
import os
import shlex
from pathlib import Path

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


def read_file(path: str) -> str:
    """Read a text file inside the workspace."""
    target = _safe_resolve(path)
    if not target.is_file():
        return f"Error: not a file: {path}"
    try:
        return target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"Error reading {path}: {exc}"


def write_file(path: str, content: str) -> str:
    """Write text to a file inside the workspace, creating parent dirs."""
    target = _safe_resolve(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} bytes to {path}"
    except OSError as exc:
        return f"Error writing {path}: {exc}"


def _resolve_terminal_argv(
    cmd: str, cwd: str
) -> tuple[list[str], Path] | dict[str, object]:
    """Validate and resolve a terminal command into ``(argv, base_cwd)``.

    Used by ``arun_terminal``: allowlist, cwd-escape, and Windows ``cmd /c``
    logic live in one place. Returns an error dict (returncode 2) on the first
    validation failure; otherwise the ``(argv, base)`` tuple to spawn. ``shell``
    is never used, so there is no shell-injection vector.
    """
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
        # Windows shims through cmd /c; untested by CI (project runs Linux/WSL).
        argv = ["cmd", "/c", cmd]
    return argv, base


def _spawn_error(exc: OSError) -> dict[str, object]:
    """Map a subprocess spawn ``OSError`` to a consistent arun_terminal error dict.

    A spawn failure (binary missing or not executable — e.g. a WSL ``rg.exe``
    shadowed on PATH that Linux can't exec) is returned as a normal error dict
    so the executor/reporter can reason about it like any other tool failure
    instead of letting the exception crash the graph run. 127 = command not
    found (``FileNotFoundError``), 126 = found but not executable (any other
    ``OSError`` such as ``PermissionError``); matches shell conventions.
    """
    code = 127 if isinstance(exc, FileNotFoundError) else 126
    where = f": {exc.filename!r}" if exc.filename else ""
    return {"returncode": code, "stdout": "", "stderr": f"{exc.strerror or exc}{where}"}


async def arun_terminal(
    cmd: str, cwd: str = ".", timeout: float = 30.0
) -> dict[str, object]:
    """Run an allowlisted command non-blocking (no shell); capture its output.

    The executor dispatches the ``run_terminal`` action here. The process is
    spawned with ``asyncio.create_subprocess_exec`` (no shell — no injection
    vector) and both pipes are drained concurrently via ``proc.communicate()``
    to avoid the deadlock that sequential ``stdout``/``stderr`` reads hit when
    a pipe fills its buffer before the other is drained. On timeout the child
    is killed and reaped: ``asyncio.wait_for`` cancels the communicate task but
    does NOT terminate the OS process, so an explicit ``kill`` + ``wait`` is
    required or the child is orphaned and the pipe FDs leak.

    Args:
        cmd: command string; argv[0] must be in ``_ALLOWED_TERMINAL``.
        cwd: working directory resolved under ``WORKSPACE`` (``.`` = workspace).
        timeout: seconds before the process is killed; returns returncode 124.

    Returns:
        ``{"returncode": int, "stdout": str, "stderr": str}``. Decoding uses
        ``errors="replace"`` — mirroring ``read_file``'s defensive decode. A
        spawn failure (binary missing or not executable) returns a 127/126 error
        dict rather than raising, so the executor treats it like any other tool
        failure.
    """
    resolved = _resolve_terminal_argv(cmd, cwd)
    if isinstance(resolved, dict):
        return resolved
    argv, base = resolved

    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(base),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        return _spawn_error(exc)
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return {"returncode": 124, "stdout": "", "stderr": "timeout"}

    stdout = ((stdout_b or b"").decode("utf-8", errors="replace"))[:_MAX_OUTPUT]
    stderr = ((stderr_b or b"").decode("utf-8", errors="replace"))[:_MAX_OUTPUT]
    return {
        "returncode": proc.returncode if proc.returncode is not None else 1,
        "stdout": stdout,
        "stderr": stderr,
    }


def think(thought: str) -> str:
    """No-op recorder for explicit reasoning steps in the plan."""
    return thought
