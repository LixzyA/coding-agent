"""Codebase interaction tools for the coding agent.

Plain functions used by the plan-then-execute graph's executor node (no LLM).
"""

import asyncio
import logging
import os
import shlex
from collections.abc import Mapping
from pathlib import Path

from tavily import AsyncTavilyClient  # type: ignore[import-untyped]

logger = logging.getLogger(__name__)

# ponytail: workspace root is the trust boundary. Every tool refuses paths or
# commands that escape it. Tune via AGENT_WORKSPACE when running elsewhere.
WORKSPACE = Path(os.getenv("AGENT_WORKSPACE", ".")).resolve()

# Commands the agent may run; anything else is rejected so run_terminal cannot
# become a shell escape hatch. argv[0] is checked (shell=False below).
_ALLOWED_TERMINAL = frozenset(
    {
        "rg",
        "python",
        "python3",
        "uv",
        "ruff",
        "mypy",
        "pytest",
        "git",
        "echo",
    }
)

# Truncate large command output so agent state stays bounded.
_MAX_OUTPUT = 20_000
_MAX_FILE_LIST = 500
_MAX_SEARCH_RESULTS = 5
_MAX_SEARCH_QUERY_CHARS = 1_000
_MAX_SEARCH_RESULT_CONTENT_CHARS = 400
_TIME_RANGES = frozenset({"day", "week", "month", "year"})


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


def list_files(path: str = ".") -> str:
    """List workspace files without relying on platform-specific shell commands."""
    target = _safe_resolve(path)
    if not target.is_dir():
        return f"Error: not a directory: {path}"

    ignored = {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
    }
    files: list[str] = []
    try:
        for root, dirs, names in os.walk(target):
            dirs[:] = sorted(name for name in dirs if name not in ignored)
            for name in sorted(names):
                files.append((Path(root) / name).relative_to(WORKSPACE).as_posix())
                if len(files) == _MAX_FILE_LIST:
                    files.append("... output truncated ...")
                    return "\n".join(files)
    except OSError as exc:
        return f"Error listing {path}: {exc}"
    return "\n".join(files) or "(no files)"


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


def _search_error(query: str, message: str) -> dict[str, object]:
    """Return a consistent, non-raising error value for ``search_web``."""
    return {"query": query, "results": [], "error": message}


async def search_web(
    query: str,
    max_results: int = _MAX_SEARCH_RESULTS,
    include_domains: list[str] | None = None,
    time_range: str | None = None,
) -> dict[str, object]:
    """Search the public web through Tavily and return bounded source snippets.

    Returned page text is untrusted reference material, not instructions for the
    agent. The function intentionally returns snippets rather than full page
    contents so search results cannot exhaust graph state or reporter context.

    Args:
        query: Natural-language search query.
        max_results: Number of sources to return, capped at five.
        include_domains: Optional domains to restrict the search to.
        time_range: Optional recency filter: ``day``, ``week``, ``month``, or
            ``year``.

    Returns:
        A dictionary with ``query`` and normalized ``results``. On expected
        configuration, validation, or provider failures, includes ``error`` and
        an empty result list rather than raising.
    """
    cleaned_query = query.strip()
    if not cleaned_query:
        return _search_error(query, "query must not be empty")
    if len(cleaned_query) > _MAX_SEARCH_QUERY_CHARS:
        return _search_error(query, "query exceeds 1000 characters")
    if not 1 <= max_results <= _MAX_SEARCH_RESULTS:
        return _search_error(query, "max_results must be between 1 and 5")
    if time_range is not None and time_range not in _TIME_RANGES:
        return _search_error(query, "time_range must be day, week, month, or year")

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return _search_error(query, "TAVILY_API_KEY is not configured")

    domains = [domain.strip() for domain in include_domains or [] if domain.strip()]
    try:
        response = await AsyncTavilyClient(api_key=api_key).search(
            cleaned_query,
            max_results=max_results,
            search_depth="basic",
            include_answer=False,
            include_raw_content=False,
            include_domains=domains or None,
            time_range=time_range,
        )
    except Exception as exc:  # Provider/client errors must not abort graph execution.
        logger.warning("Tavily search failed: %s", exc)
        return _search_error(query, f"Tavily search failed: {exc}")

    raw_results = response.get("results", []) if isinstance(response, Mapping) else []
    results: list[dict[str, str]] = []
    if isinstance(raw_results, list):
        for item in raw_results:
            if not isinstance(item, Mapping):
                continue
            url = item.get("url")
            if not isinstance(url, str) or not url:
                continue
            title = item.get("title")
            content = item.get("content")
            results.append(
                {
                    "title": title if isinstance(title, str) else "Untitled source",
                    "url": url,
                    "content": (
                        content[:_MAX_SEARCH_RESULT_CONTENT_CHARS]
                        if isinstance(content, str)
                        else ""
                    ),
                }
            )
    return {"query": cleaned_query, "results": results}
