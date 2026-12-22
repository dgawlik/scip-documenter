"""Prompt construction and skills/scip-reader/SKILL.md loader."""

from __future__ import annotations

from pathlib import Path

from scip_documenter.language import get_language_spec
from scip_documenter.models import FileDependencyContext

_FALLBACK_SKILL_SUMMARY = """
Available `scip_reader` tool subcommands (read-only):
- `symbols <file> [--freq]`: List symbols defined in a file.
- `deps <file-or-sym> [--file|--symbol] [--limit 50]`: List outbound dependencies.
- `rdeps <file> [--counts] [--transitive]`: List files that depend on a file.
- `code <symbol> [--path PREFIX] [--doc] [--max-lines 80]`: Read a symbol's definition body.
- `refs <symbol> [--path PREFIX] [--limit 10] [--include-impls]`: Find where a symbol is used.
- `members <type> [--names-only]`: List class/struct/interface/module members.
- `search <pattern> [--kind KIND] [--limit 10]`: Find symbols matching a pattern.
- `info`: Show index metadata and languages.
- `analyze [target] [--limit 20]`: Run codebase/file health checks.
""".strip()


def load_scip_reader_skill(project_root: Path | None = None) -> str:
    """Load skills/scip-reader/SKILL.md from package data, repo root, or project root."""
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "skills" / "scip-reader" / "SKILL.md",
        pkg_dir.parent.parent / "skills" / "scip-reader" / "SKILL.md",
    ]
    if project_root is not None:
        candidates.append(project_root.resolve() / "skills" / "scip-reader" / "SKILL.md")

    for path in candidates:
        if path.is_file():
            try:
                text = path.read_text(encoding="utf-8", errors="replace").strip()
                if text:
                    return text
            except OSError:
                continue

    return _FALLBACK_SKILL_SUMMARY


def build_system_prompt(
    language: str,
    primary_project_language: str,
    skill_text: str,
) -> str:
    """Build the system instruction for a fresh per-file documentation harness."""
    spec = get_language_spec(language)
    return f"""You are an expert software architect and technical writer tasked with writing comprehensive, idiomatic API documentation for a single source file.

## Documentation Goals
Add detailed, clear, high-level documentation comments to the target file across four levels:
1. **File level**: A concise top-of-file module/file overview explaining the file's responsibility, key abstractions, and role in the broader project.
2. **Type level**: Documentation for every class, interface, struct, trait, enum, protocol, or significant type alias explaining what it models, its invariants, and how collaborators interact with it.
3. **Function & method level**: Documentation for functions, methods, and constructors explaining their purpose, inputs/parameters, return values, side effects, and notable error/edge conditions.
4. **Important code level**: Targeted inline comments explaining non-obvious algorithms, subtle invariants, concurrency/ordering constraints, or design rationale ("why", not "what").

## Writing Style Rules
- **Synthesize into understandable high-level prose.** NEVER translate code 1:1 line-by-line (e.g., avoid redundant comments like `// increment counter by 1` or `// loop over items`).
- **Preserve 100% of executable code semantics.** Do NOT rename symbols, refactor logic, remove code, change imports, or alter behavior. Only add or improve comments/docstrings.
- **Language conventions ({spec.name}, project primary language: {primary_project_language})**:
  - Comment syntax: {spec.comment_style}
  - Conventions: {spec.doc_conventions}
- Keep existing valid comments/docstrings when they are already accurate, upgrading or expanding them where helpful. Preserve shebangs (`#!...`), encoding headers, lint/formatter directives, and license headers in their proper positions.

## Workflow & Tools
You have a fresh session dedicated exclusively to this one file.
1. Review the target file and the pre-fetched SCIP dependency context provided in the user message.
2. If you need more context about imported types, callers, interface implementations, or referenced symbols, call `scip_reader` (following the skill reference below) or `read_file`.
3. Once you have full understanding, call `write_documented_file` with the complete updated source code for the target file and a concise summary of what you documented.
4. After `write_documented_file` succeeds, respond with a short final confirmation (no need to paste the full file again).

## scip-reader Skill Reference (`skills/scip-reader/SKILL.md`)
{skill_text}
"""


def build_file_user_prompt(
    relative_path: str,
    language: str,
    file_content: str,
    dep_context: FileDependencyContext,
) -> str:
    """Build the initial user message containing the file and pre-fetched SCIP context."""
    sections: list[str] = [
        f"# Target File\n- **Path**: `{relative_path}`\n- **Language**: `{language}`",
        "## Current Source Code\n```\n" + file_content + "\n```",
    ]

    if dep_context.symbols_listing:
        sections.append(
            "## SCIP Symbols Defined in This File (`scip-reader symbols --freq`)\n```\n"
            + dep_context.symbols_listing
            + "\n```"
        )

    if dep_context.outbound_deps:
        sections.append(
            "## SCIP Outbound Dependencies (`scip-reader deps --file`)\n```\n"
            + dep_context.outbound_deps
            + "\n```"
        )

    if dep_context.reverse_deps:
        sections.append(
            "## SCIP Reverse Dependencies / Consumers (`scip-reader rdeps --counts`)\n```\n"
            + dep_context.reverse_deps
            + "\n```"
        )

    if dep_context.dependency_snippets:
        snippet_blocks: list[str] = []
        for header, snippet in dep_context.dependency_snippets:
            snippet_blocks.append(f"### {header}\n```\n{snippet}\n```")
        sections.append(
            "## Pre-Fetched Dependency Definitions (`scip-reader code`)\n\n"
            + "\n\n".join(snippet_blocks)
        )

    sections.append(
        "## Task\n"
        f"Document `{relative_path}` thoroughly at the file, type, function/method, and important code levels. "
        "Use `scip_reader` or `read_file` if you need additional context about any dependency or caller, "
        "then call `write_documented_file` to save the documented file."
    )

    return "\n\n".join(sections)
