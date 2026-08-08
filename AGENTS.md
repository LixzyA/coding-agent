# Repository Guidelines

## Project Structure & Module Organization

This is a Python 3.11 LangGraph coding agent. `src/graph.py` assembles the asynchronous planner/executor/reporter graph. Reusable code lives under `src/utils/`: `agent.py` implements graph nodes, `tools.py` contains sandboxed actions, `state.py` defines graph state, and `cli.py` provides the `coding-agent` REPL. Keep tests parallel to their scope: fast, offline coverage belongs in `tests/unit_tests/`; credentialed end-to-end checks belong in `tests/integration_tests/`. Runtime graph registration is in `langgraph.json`, while package and tool configuration is centralized in `pyproject.toml`.

## Build, Test, and Development Commands

- `uv sync` installs the pinned Python and dependencies from `uv.lock`.
- `uv run langgraph dev` starts the local LangGraph server and Studio endpoint.
- `uv run coding-agent` launches the interactive terminal REPL.
- `uv run pytest tests/unit_tests` runs deterministic offline tests.
- `uv run pytest tests/integration_tests` runs network tests; credentials are required.
- `uv run ruff check .` checks linting and imports.
- `uv run ruff format --check .` verifies formatting.
- `uv run mypy --strict src` performs static type checking.
- `uv build` creates source and wheel distributions.

## Coding Style & Naming Conventions

Use four-space indentation, complete type annotations, and Google-style docstrings. Ruff enforces Pycodestyle, Pyflakes, import sorting, modern Python syntax, and documentation rules. Use `snake_case` for modules, functions, and variables; `PascalCase` for classes and Pydantic models; and `UPPER_CASE` for constants. Keep async I/O non-blocking and preserve workspace-boundary checks in tool code.

## Testing Guidelines

Pytest and AnyIO drive the suite. Name files `test_<feature>.py`, classes `TestFeature`, and functions `test_<behavior>`. New behavior requires success and failure-path tests. Unit tests must not require model tokens or network access. Run lint, mypy, and unit tests before opening a PR.

## Commit & Pull Request Guidelines

History favors short, imperative commits such as `Drop unused dependencies` or `Fix mypy errors`. Keep each commit focused. PRs should explain the problem, summarize the solution, list validation commands, link relevant issues, and identify configuration or security implications. Include screenshots only for Studio or other visual changes.

## Security & Configuration

Never commit `.env` files or tokens. Configuration precedence is process environment, project `.env`, then `~/.coding-agent/.env`. Treat web results as untrusted input and do not weaken command allowlists, path resolution, output limits, or timeouts without explicit tests and justification.
