# scip-documenter

`scip-documenter` automatically writes high-level, idiomatic API documentation for a project using [SCIP](https://github.com/scip-code/scip) code intelligence (`scip-reader`) and freshly initialized programmatic LLM harnesses (OpenAI & Google Gemini).

## What It Documents

For every discovered source file, `scip-documenter` adds clear, synthesized prose documentation (never 1:1 line-by-line code translation) across four levels:

- **File level** — module/file responsibility and architectural role
- **Type level** — classes, interfaces, structs, traits, enums, and type aliases
- **Function / method level** — purpose, parameters, returns, side effects, and edge cases
- **Important code level** — non-obvious invariants, algorithms, and design rationale

## Prerequisites

1. Python 3.11+ and [`uv`](https://docs.astral.sh/uv/)
2. `scip-reader` installed on `PATH` (see [`skills/scip-reader/SKILL.md`](skills/scip-reader/SKILL.md))
3. A git repository (`.git`) containing a generated `*.scip` (or `*.scip.gz`) index in its root
4. An API key in the environment:
   - OpenAI: `OPENAI_API_KEY`
   - Google Gemini: `GEMINI_API_KEY` (or `GOOGLE_API_KEY`)

## Installation

```bash
uv sync
# Or install globally as a CLI tool:
uv tool install .
```

## Usage

Run from inside the root of your target project:

```bash
# Interactive mode: selects provider & model (defaults: gpt-6.3-sol / gemini-helium), then confirms
scip-documenter

# Explicit provider (uses default model: gpt-6.3-sol for openai, gemini-helium for gemini)
scip-documenter --provider openai
scip-documenter --provider gemini

# Explicit provider and custom model
scip-documenter --provider openai --model gpt-6.3-sol
scip-documenter --provider gemini --model gemini-helium

# Parallelize per-file harnesses (git commits are still serialized 1 commit per file)
scip-documenter --concurrency 4

# Non-interactive confirmation & custom branch name
scip-documenter --yes --branch docs/api-comments

# Dry run (verify SCIP index size, file count, and language without modifying git)
scip-documenter --dry-run
```

## Workflow

1. **Init**: Validates `*.scip` and `.git` in the project root, unpacks the SCIP index into a temporary DuckDB database, recursively counts source files, detects the project language(s), displays the pre-flight summary (including SCIP file size), asks for confirmation, and creates a new git branch.
2. **Loop**: For each source file (sequentially or in parallel via `--concurrency`), fetches file symbols, dependencies (`deps`), reverse dependencies (`rdeps`), and dependency code snippets via `scip-reader`, launches a **fresh** programmatic LLM harness equipped with `scip_reader`, `read_file`, and `write_documented_file` tools, and creates a **single git commit per file**.
3. **Finish**: Cleans up temporary index files and prints a Rich summary table of files documented, commits created, and total AIC (tokens, API/tool calls, and estimated USD cost).

## Development & Tests

```bash
uv run pytest
```
