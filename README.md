# Deep Agent Lab

**A small, safety-hardened research agent — Deep Agents + LangGraph, exposed as both a CLI and an API.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)
[![Tests: 316 passing](https://img.shields.io/badge/tests-316%20passing-brightgreen.svg)](#testing)

Given a query, Deep Agent Lab plans, delegates to `web-researcher`, `local-researcher`, and
`synthesis-checker` subagents (web search via Exa, sandboxed local-file search), and returns a
cited brief answer, a Markdown report, and a structured JSON dossier. The same workflow is
exposed two ways — a Typer CLI (`deep-agent-lab`) and a FastAPI service on `127.0.0.1:3310` —
both backed by one shared research service, so behavior and output schemas stay identical across
interfaces.

> **Provenance / scope.** This is a reference implementation derived from the public LangChain
> `deepagents` "research agent" pattern (same web/local/synthesis subagent structure). Its
> value-add over the tutorial is the dual CLI + API surface, a hardened local-file safety layer,
> secret redaction, bounded provider retries, and an extensive test suite — not a novel research
> method.

## Features

- **Deep Agents orchestration** — a research coordinator that uses `write_todos` for planning and
  the `task` tool to delegate to three role-specific subagents (web, local, synthesis/verification).
- **Two surfaces, one core** — Typer CLI and FastAPI service both call the same
  `research_service.run_research`, so results are identical across interfaces.
- **Web research via Exa** — bounded search + full-content retrieval with result normalization and
  deduplication.
- **Sandboxed local-file research** — list/search/read tools confined to `RESEARCH_LOCAL_ROOT`,
  with path-traversal / symlink-escape rejection and secret/hidden-file denial.
- **Structured, cited output** — brief answer with cited source IDs, a Markdown report, and a JSON
  dossier; citations are normalized (`[web-1]`, `[local-1]`) and reconciled against the source list.
- **`--no-local` for web-only runs** — excludes local-file tools from the agent and strips dangling
  `[local-N]` citations from the output. (`--no-web` is accepted for CLI flag-conflict validation
  but is not yet wired to exclude web tools — see
  [Limitations](#limitations--whats-stubbed).)
- **Safety by default** — API keys held as `SecretStr`, redacted from errors and outputs, with a
  fail-closed secret scan before the CLI prints results.
- **Bounded provider retries** — transient Exa/provider failures retried with exponential backoff
  (max 3 attempts) via `tenacity`.
- **Best-effort tracing** — optional Langfuse tracing per CLI/API run; tracing failures never fail
  a research run.

## Stack / Architecture

| Category | Details |
| --- | --- |
| Language / tooling | Python 3.12, [uv](https://docs.astral.sh/uv/) project; `ruff`, `mypy --strict`, `pytest` |
| Agent | `deepagents` (Deep Agents) on top of LangChain / LangGraph |
| LLM | OpenRouter via `langchain-openrouter` (default model `openai/gpt-4o-mini`, override with `OPENROUTER_MODEL`) |
| Web search | Exa (`exa-py`) |
| Interfaces | Typer + `rich` CLI; FastAPI + `uvicorn` service (`:3310`) |
| Config / validation | `pydantic` v2 + `pydantic-settings` (typed settings, `SecretStr`) |
| Resilience / tracing | `tenacity` (retry); `langfuse-langchain` (tracing) |

```text
                 ┌──────────────┐        ┌──────────────┐
   CLI  ───────► │              │        │  OpenRouter  │  (LLM synthesis)
 (Typer)         │  research_   │ ─────► ├──────────────┤
                 │  service     │        │  Exa         │  (web search)
   API  ───────► │  .run_       │        ├──────────────┤
 (FastAPI :3310) │  research()  │ ─────► │  local files │  (RESEARCH_LOCAL_ROOT)
                 └──────┬───────┘        └──────────────┘
                        │  Deep Agents coordinator
                        ▼
         web-researcher · local-researcher · synthesis-checker
                        │
                        ▼  ResearchResult
        brief answer (cited) + Markdown report + JSON dossier
```

**Source layout:**

| Path | Purpose |
| --- | --- |
| `src/deep_agent_lab/agent.py` | Coordinator + subagent definitions, tool wiring |
| `src/deep_agent_lab/research_service.py` | Shared boundary (validation, invoke, source extraction, result normalization, file output) |
| `src/deep_agent_lab/api.py` | FastAPI app (`/health`, `/research`) |
| `src/deep_agent_lab/cli.py` | Typer CLI (`research`, `version`) |
| `src/deep_agent_lab/tools/` | Exa web tools and sandboxed local-file tools |
| `src/deep_agent_lab/config.py` | Typed settings + secret redaction |
| `src/deep_agent_lab/tracing.py` | Langfuse callback factory |

## Install & Run

You can run Deep Agent Lab either as a container (FastAPI service + CLI) or natively as a Python
package (library / CLI). Copy `.env.example` to `.env` and fill in values first — see
[Configuration](#configuration).

### Docker

The image installs the project with `uv` against the locked dependency set and serves the FastAPI
API on port 3310 by default. The `deep-agent-lab` CLI is also on `PATH` inside the image, and a
small `sample_corpus/` is bundled so local-file research works out of the box.

```bash
# Build
docker build -t deep-agent-lab:0.1.0 .

# Run the API (map the port, pass credentials via --env-file)
docker run --rm -p 3310:3310 --env-file .env deep-agent-lab:0.1.0

# Health check (no credentials required)
curl http://127.0.0.1:3310/health

# Run the CLI instead by overriding the default command
docker run --rm --env-file .env deep-agent-lab:0.1.0 \
  deep-agent-lab research "Summarize the latest LangGraph patterns"
```

> The container binds uvicorn to `0.0.0.0` so the service is reachable from the host. There is
> **no authentication** on the API — do not expose it to untrusted networks (see
> [Security](#security-notes)).

### Native (uv, from source)

```bash
git clone https://github.com/narcolepticchicken/deep-agent-lab.git
cd deep-agent-lab
uv sync --all-extras --dev        # exact versions come from uv.lock

# CLI
uv run deep-agent-lab --help
uv run deep-agent-lab version
uv run deep-agent-lab research "Summarize the latest LangGraph patterns"

# API
uv run uvicorn deep_agent_lab.api:app --host 127.0.0.1 --port 3310
```

### Native (built wheel)

The project is a standard Python package; `uv build` (or `python -m build`) produces a wheel and
sdist under `dist/`:

```bash
uv build
# -> dist/deep_agent_lab-0.1.0-py3-none-any.whl
# -> dist/deep_agent_lab-0.1.0.tar.gz

# Install the wheel into any environment and use the console script
uv pip install dist/deep_agent_lab-0.1.0-py3-none-any.whl
deep-agent-lab version
```

### CLI examples

```bash
uv run deep-agent-lab research "Compare local notes with current web sources" --format markdown
uv run deep-agent-lab research "Web research only" --no-local
uv run deep-agent-lab research "Write a report" --output-dir reports
```

Use `--local-root` to narrow a run to a subdirectory under `RESEARCH_LOCAL_ROOT`. File outputs are
written under `RESEARCH_OUTPUT_DIR`.

### API example

```bash
curl -X POST http://127.0.0.1:3310/research \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the key features of LangGraph?", "enable_local": true, "max_tokens": 2048, "timeout": 120}'
```

Interactive docs are served at `/docs` (Swagger) and `/redoc`.

## Configuration

All configuration is read from environment variables / a `.env` file in the repo root. Copy
[`.env.example`](.env.example) to `.env` and fill it in; `.env` is gitignored and must never
contain committed secrets.

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `OPENROUTER_API_KEY` | **yes** | — | OpenRouter key; gates **all** LLM synthesis (the agent itself). |
| `EXA_API_KEY` | **yes** | — | Exa key; gates web search / content retrieval. |
| `LANGFUSE_PUBLIC_KEY` | **yes** | — | Langfuse public key (tracing). |
| `LANGFUSE_SECRET_KEY` | **yes** | — | Langfuse secret key (tracing). |
| `RESEARCH_LOCAL_ROOT` | **yes** | — | Directory the local-file tools are confined to. |
| `OPENROUTER_MODEL` | no | `openai/gpt-4o-mini` | OpenRouter model id (must be available on your account). |
| `OPENROUTER_SITE_URL` | no | `http://localhost:3310` | `HTTP-Referer` sent to OpenRouter. |
| `OPENROUTER_APP_NAME` | no | `deep-agent-lab` | `X-Title` sent to OpenRouter. |
| `LANGFUSE_HOST` | no | `http://127.0.0.1:8220` | Langfuse ingestion host. |
| `RESEARCH_API_HOST` | no | `127.0.0.1` | Bind host for the API (informational; the Docker CMD binds `0.0.0.0`). |
| `RESEARCH_API_PORT` | no | `3310` | Bind port for the API. |
| `RESEARCH_OUTPUT_DIR` | no | unset | Directory for `--output-dir` file writes; required only when writing files. |

**What is key- / service-gated:**

- **OpenRouter (`OPENROUTER_API_KEY`)** gates every research run, including `--no-web` runs — the
  coordinator and all subagents are LLM calls. There is no offline/mock model path (see
  [Limitations](#limitations--whats-stubbed)).
- **Exa (`EXA_API_KEY`)** gates web search and content retrieval.
- **Langfuse** (`LANGFUSE_*`, host `:8220`) gates tracing only. Tracing is best-effort: if Langfuse
  is unreachable or misconfigured, research still runs.
- **Integration tests** additionally require real OpenRouter/Exa keys and the `--run-integration`
  flag.

The **local-file tools** and the **CLI/API scaffolding** (validation, routing, error handling,
safety layer) run without any credentials — this is what the default unit-test suite exercises.

## Testing

```bash
cp .env.example .env          # unit tests load Settings; dummy values are fine
uv run ruff check .
uv run mypy src tests
uv run pytest                 # unit suite, no real credentials needed
uv run pytest --run-integration   # integration suite (needs real OpenRouter/Exa keys)
```

Current status on this codebase:

- `uv run pytest` → **316 passed, 59 skipped** (the 59 integration tests are collected only with
  `--run-integration`).
- `uv run ruff check .` → clean.
- `uv run mypy src tests` → clean.

Note: a few unit tests construct the typed `Settings` object and therefore need the required
variables to be present (a `.env` copied from `.env.example` with placeholder values is
sufficient). Running `pytest` with **no** `.env` and only a partial ambient environment will fail
those config-dependent tests — that is a configuration gap, not a code failure. The tests are
substantive (path traversal / symlink-escape rejection, secret/hidden-file denial, retry
classification, fail-closed secret redaction, schema/citation consistency, CLI/API output shapes),
not vacuous smoke tests.

## Limitations / what's stubbed

- **The core research flow is key-gated; there is no offline/mock model path.** Every run needs a
  paid `OPENROUTER_API_KEY` (and `EXA_API_KEY` for web search). Only the local-file tooling and the
  CLI/API plumbing are exercisable without credentials (via the unit tests). If you want a keyless
  demo of the full loop, you would need to add a stub chat model — not included here.
- **`--no-web` does not currently exclude web tools; there is no local-only mode.** The CLI parses
  `--no-web` and rejects combining it with `--no-local`, but that flag is never threaded into agent
  construction or the research service — Exa tools stay registered and the coordinator can still
  search the web on a `--no-web` run. `--no-local` is fully wired (excludes local-file tools, strips
  `[local-N]` citations) and is the only scope toggle that actually changes agent behavior today.
- **Reference implementation, not a novel system.** The agent structure follows the public
  LangChain `deepagents` research-agent example; treat it as a hardened, dual-surfaced reference
  rather than original research tooling.
- **Langfuse tracing is best-effort and only *ingests*.** Against a plain local Langfuse ingestion
  endpoint (`:8220`) without a worker service, traces are accepted but are **not** queryable via
  `/api/public/traces`. Tracing failures are swallowed so they never break a research run.
- **Output quality is unmeasured.** There are no gold labels or answer-quality benchmarks;
  correctness of the synthesized answers depends on the underlying model and retrieved sources.
- **Source extraction is heuristic.** When subagents return prose rather than structured tool
  results, sources are recovered by scanning text for URLs and file paths, which can miss or
  mislabel sources.
- **Reproducibility depends on `uv.lock`.** The dependency lower bounds in `pyproject.toml` reflect
  the versions developed/tested against; exact, reproducible versions are pinned in `uv.lock`
  (`uv sync`).

## Security notes

- **Local-file sandbox.** Local research is confined to `RESEARCH_LOCAL_ROOT`; per-run
  `--local-root` overrides must be safe relative paths. Path traversal and symlink escapes are
  rejected, and secret/hidden files are denied.
- **Output sandbox.** File writes are confined under `RESEARCH_OUTPUT_DIR`; traversal and
  absolute-path output directories are rejected.
- **Secret handling.** API keys are `SecretStr` and are redacted from error messages and results.
  The CLI performs a fail-closed scan and refuses to print output if any credential value is
  detected in it.
- **No API authentication.** The FastAPI service has no auth/authorization. It binds to
  `127.0.0.1` by default (config), but the Docker image binds `0.0.0.0` for container
  reachability — put it behind a trusted proxy and do not expose it to untrusted networks.
- **Keep secrets out of git.** `.env`, `*.key`, and `*.pem` are gitignored and excluded from the
  Docker build context (`.dockerignore`). Do not commit a populated `.env`; if a real key has ever
  been written to disk or shared, rotate it.
- **LangSmith is not used.** Do not set LangSmith tracing variables for this project.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 narcolepticchicken.
