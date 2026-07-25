# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

LangGraph coding-agent plan-then-execute template. An LLM planner emits an ordered
`ActionPlan` list; a deterministic executor dispatches each step against sandboxed
tools (`read_file`, `write_file`, `run_terminal`, `think`, `ripgrep`); a reporter
node summarizes the execution history into a final assistant message.

Backed by a Hugging Face inference endpoint, served via LangGraph Server / Studio.

## Commands

Uses `uv` (lockfile + `.python-version` pinned to **3.11.15**; CI matrix runs 3.11 and 3.12).

```bash
uv sync                         # install deps + dev group (langgraph-cli[inmem], ruff, mypy, pytest)
uv run langgraph dev            # start LangGraph Server + Studio (hot reload)
uv run pytest tests/unit_tests                                    # unit tests (offline — no API key)
uv run pytest tests/unit_tests/test_agent.py                      # one file
uv run pytest tests/unit_tests/test_agent.py::TestParsePlan::test_valid_array  # one test
uv run pytest tests/integration_tests     # exercises graph.ainvoke — needs HF_TOKEN + network
uv run ruff check .             # lint
uv run ruff format .             # format
uv run ruff check --select I --fix .  # import sort
uv run mypy --strict            # type check (CI gate; config in pyproject.toml)
uv run codespell --toml pyproject.toml   # spell check (CI runs on src/ + README.md)
```

Make wrappers mirror the above: `make test`, `make test TEST_FILE=tests/unit_tests/test_agent.py`,
`make integration_tests`, `make lint`, `make format`, `make spell_check`.

## Architecture

**Entrypoint:** `langgraph.json` declares `"agent": "./src/graph.py:graph"` — the module-level
`graph` object is what LangGraph Server/Studio loads.

**Graph:** `START → planner → plan_router → (executor → step_router → (executor | reporter)) | reporter → END`.
The planner may emit a single `direct_answer` step when the task needs no tool use; `plan_router`
then routes straight to the reporter, skipping the executor entirely. Each invocation of
`executor` processes one plan step; `step_router` loops back until the plan is exhausted or the
iteration cap (`MAX_ITER=5`) fires.

### Key modules

| File | Role |
|------|------|
| `src/graph.py` | Module-scope graph construction. Instantiates `CodingAgent`, calls `init_model`, wires nodes. |
| `src/agent.py` | `CodingAgent` — `planner` (LLM → JSON plan via HuggingFace), `executor` (deterministic dispatch), `reporter` (LLM summary, or verbatim `direct_answer` passthrough), `plan_router` + `step_router` (conditional), `_parse_plan` (defensive JSON extractor). |
| `src/state.py` | `State` TypedDict (messages, plan, current_step, execution_history, terminal_output, test_results, linter_errors, edited_file, opened_file, status, iterations) + `ActionPlan` BaseModel. |
| `src/tools.py` | Sandboxed plain functions: `read_file`, `write_file`, `run_terminal`, `think`, `ripgrep`. Also exports `@tool`-wrapped variants (`ripgrep_tool`, `read_file_tool`, …) for ReAct consumers (unused by the current graph). |

### Planner contract

The planner LLM receives a strict prompt: output ONLY a JSON array of step objects like
`{"action_name": "read_file", "args": {"path": "foo.py"}}`. `_parse_plan` strips markdown
fences and stray prose before parsing. Unparseable input → single `think` fallback step.

When the task needs no tool use, the planner emits a single
`{"action_name": "direct_answer", "args": {"answer": "..."}}` step. `plan_router` then
routes straight to `reporter`, which emits the answer verbatim — skipping the executor and
the LLM summary entirely. This is the short-circuit that prevents wasteful execution when
the model can answer the prompt directly.

### Executor dispatch

All tool calls are deterministic Python — no LLM involved per step. `run_terminal` outputs
are classified by heuristic: `pytest` → `test_results`, `ruff`/`mypy` → `linter_errors`,
everything else → `terminal_output`. See `.claude/skills/add-tool/SKILL.md` for the
step-by-step checklist when wiring up a new tool.

### Reporter

Receives the accumulated `execution_history` (JSON digest, truncated to 4K) and produces
a final `AIMessage`. Sets `status = "completed"`.

## Sandboxing

All file reads/writes resolve through `_safe_resolve(path, root)` which rejects paths
escaping the workspace root (`AGENT_WORKSPACE` env var, default `.`). `run_terminal` enforces
a command allowlist and always uses `shell=False` (no shell injection). Timeout default 30 s.

## Coding Conventions

- **Type hints are mandatory.** `mypy --strict` is a CI gate — every function, including
  tool functions in `tools.py`, needs complete parameter and return annotations. Prefer
  `X | None` over `Optional[X]` (3.11 baseline).
- **Named constants, not magic numbers.** `MAX_ITER`, the `run_terminal` timeout (30s
  default), and the execution-history truncation (4K) are named constants — follow that
  pattern for any new limit rather than inlining a literal.
- **Docstrings on every tool in `tools.py`.** One-line summary plus `Args:` / `Returns:`.
  The docstring is also what the planner prompt shows the LLM as the description of that
  action, so keep it accurate and current.
- **Pydantic v2 for structured LLM output, not dataclasses.** `ActionPlan` and any new
  structured output the planner or reporter produces should be a `BaseModel` with
  `Field(..., description=...)` — the prompt can point at those descriptions directly
  instead of duplicating them in prose.
- **Naming.** `snake_case` for functions and tool names — a tool's function name should
  match the `action_name` string the planner emits for it, exactly. `PascalCase` for
  Pydantic models and TypedDicts. `SCREAMING_SNAKE_CASE` for module-level constants.
- **New nodes or tools ship with a test.** Mirror the structure in
  `tests/unit_tests/test_agent.py`; mock the HF client so new tests stay in the
  offline-safe suite instead of requiring `HF_TOKEN` + network.
- **Confirm idempotency before adding retries.** `run_terminal` in particular should not
  be retried automatically unless the underlying command is known to be safe to repeat.
- **Tool failure convention: `[fill in]`.** State here whether a tool signals failure by
  raising (caught by `executor`, logged into `execution_history`) or by returning an
  error value. Whichever it is, keep every tool consistent — `step_router` needs to
  reason about failure the same way regardless of which tool failed.

## Gotchas

- **HF_TOKEN.** `CodingAgent.init_model` requires `HF_TOKEN` env var; without it the model is
  left uninitialized and the graph imports offline. `HF_MODEL_ID` env var overrides the default
  model id at the graph level (implemented).
- **UV is canonical.** `uv sync` + `uv run` everywhere. Python pinned to 3.11.15 via `.python-version`.