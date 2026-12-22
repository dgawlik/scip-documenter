"""Sandboxed per-file tool schemas and execution layer for LLM harnesses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scip_documenter.scip_client import ALLOWED_TOOL_SUBCOMMANDS, ScipClient


@dataclass(frozen=True)
class ToolSpec:
    """Provider-agnostic tool declaration using JSON Schema."""

    name: str
    description: str
    parameters: dict[str, Any]


TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="scip_reader",
        description=(
            "Query the project's unpacked SCIP code intelligence index using scip-reader. "
            "Use this to inspect symbol definitions (`code`), usages (`refs`), file/symbol "
            "dependencies (`deps`, `rdeps`), class/struct members (`members`), file symbols "
            "(`symbols`), or pattern searches (`search`)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "subcommand": {
                    "type": "string",
                    "enum": sorted(ALLOWED_TOOL_SUBCOMMANDS),
                    "description": "The read-only scip-reader subcommand to execute.",
                },
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Arguments passed to the subcommand, e.g. ['Widget.run', '--doc'] "
                        "or ['src/auth.py', '--file']."
                    ),
                },
            },
            "required": ["subcommand", "args"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="read_file",
        description=(
            "Read a UTF-8 text file inside the project repository (for example, to inspect "
            "a dependency or related module in full). Optionally specify 1-based start_line "
            "and end_line."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path from the project root (POSIX style).",
                },
                "start_line": {
                    "type": "integer",
                    "description": "Optional 1-based start line (inclusive).",
                },
                "end_line": {
                    "type": "integer",
                    "description": "Optional 1-based end line (inclusive).",
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="write_documented_file",
        description=(
            "Write the complete updated source code with added/improved documentation comments "
            "back to the assigned target file. Must preserve all executable code unchanged."
        ),
        parameters={
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "The complete file contents with documentation comments added.",
                },
                "summary": {
                    "type": "string",
                    "description": "A brief 1-sentence summary of the documentation added.",
                },
            },
            "required": ["content", "summary"],
            "additionalProperties": False,
        },
    ),
)


class FileToolExecutor:
    """Executes tool calls for a single file harness with strict write confinement."""

    def __init__(
        self,
        project_root: Path,
        target_relative_path: str,
        scip_client: ScipClient,
        original_line_ending: str = "\n",
    ) -> None:
        self.project_root = project_root.resolve()
        self.target_relative_path = target_relative_path.replace("\\", "/")
        self.target_abs_path = (self.project_root / self.target_relative_path).resolve()
        self.scip_client = scip_client
        self.original_line_ending = original_line_ending
        self.file_written = False
        self.write_summary = ""
        self.tool_calls = 0

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Dispatch a tool call and return a textual tool result."""
        self.tool_calls += 1

        if name == "scip_reader":
            return self._handle_scip_reader(arguments)
        if name == "read_file":
            return self._handle_read_file(arguments)
        if name == "write_documented_file":
            return self._handle_write_documented_file(arguments)
        return f"Error: unknown tool '{name}'."

    def _resolve_within_root(self, rel_path: str) -> Path | None:
        cleaned = rel_path.replace("\\", "/").lstrip("/")
        candidate = (self.project_root / cleaned).resolve()
        try:
            candidate.relative_to(self.project_root)
        except ValueError:
            return None
        return candidate

    def _handle_scip_reader(self, arguments: dict[str, Any]) -> str:
        subcommand = str(arguments.get("subcommand", "")).strip()
        raw_args = arguments.get("args", [])
        if not isinstance(raw_args, list):
            return "Error: 'args' must be a list of strings."
        args = [str(item) for item in raw_args]
        return self.scip_client.run_safe_tool_command(subcommand, args)

    def _handle_read_file(self, arguments: dict[str, Any]) -> str:
        rel_path = str(arguments.get("path", "")).strip()
        if not rel_path:
            return "Error: 'path' is required."

        resolved = self._resolve_within_root(rel_path)
        if resolved is None:
            return f"Error: path '{rel_path}' escapes the project root."
        if not resolved.is_file():
            return f"Error: file '{rel_path}' does not exist."

        try:
            text = resolved.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return f"Error reading '{rel_path}': {exc}"

        lines = text.splitlines()
        start = arguments.get("start_line")
        end = arguments.get("end_line")

        start_idx = max(0, int(start) - 1) if isinstance(start, int) and start > 0 else 0
        end_idx = min(len(lines), int(end)) if isinstance(end, int) and end > 0 else len(lines)
        selected = lines[start_idx:end_idx]

        numbered = [f"{i}: {line}" for i, line in enumerate(selected, start=start_idx + 1)]
        result = "\n".join(numbered)
        if len(result) > 24_000:
            result = result[:24_000] + "\n... [file content truncated]"
        return result or "(empty file)"

    def _handle_write_documented_file(self, arguments: dict[str, Any]) -> str:
        content = arguments.get("content")
        summary = str(arguments.get("summary", "")).strip()
        if not isinstance(content, str) or not content.strip():
            return "Error: 'content' must be a non-empty string containing the full documented file."

        # Normalize line endings to match the original file.
        normalized = content.replace("\r\n", "\n").replace("\r", "\n")
        if self.original_line_ending == "\r\n":
            normalized = normalized.replace("\n", "\r\n")

        try:
            with self.target_abs_path.open("w", encoding="utf-8", newline="") as fh:
                fh.write(normalized)
        except OSError as exc:
            return f"Error writing '{self.target_relative_path}': {exc}"

        self.file_written = True
        self.write_summary = summary or f"Documented {self.target_relative_path}"
        return f"Successfully wrote documented content to {self.target_relative_path}."
