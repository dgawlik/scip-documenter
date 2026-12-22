"""Interface to the scip-reader CLI for unpacking and querying SCIP indexes."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from scip_documenter.models import FileDependencyContext, ScipIndexInfo

ALLOWED_TOOL_SUBCOMMANDS = frozenset(
    {"info", "symbols", "deps", "rdeps", "code", "refs", "members", "search", "analyze"}
)


class ScipError(RuntimeError):
    """Raised when locating, unpacking, or querying a SCIP index fails."""


def find_scip_file(project_root: Path, explicit_path: Path | None = None) -> Path | None:
    """Locate a *.scip (or *.scip.gz) file in the project root."""
    if explicit_path is not None:
        candidate = explicit_path if explicit_path.is_absolute() else (project_root / explicit_path)
        return candidate.resolve() if candidate.is_file() else None

    root = project_root.resolve()
    scip_matches = sorted(p for p in root.glob("*.scip") if p.is_file())
    if scip_matches:
        # Prefer index.scip if multiple exist.
        for match in scip_matches:
            if match.name.lower() == "index.scip":
                return match
        return scip_matches[0]

    gz_matches = sorted(p for p in root.glob("*.scip.gz") if p.is_file())
    if gz_matches:
        for match in gz_matches:
            if match.name.lower() == "index.scip.gz":
                return match
        return gz_matches[0]

    return None


class ScipClient:
    """Manages an unpacked temporary DuckDB index and runs read-only scip-reader queries."""

    def __init__(
        self,
        project_root: Path,
        scip_path: Path,
        executable: str | None = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.scip_path = scip_path.resolve()
        self.executable = executable or shutil.which("scip-reader") or "scip-reader"
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self.db_path: Path | None = None

    def ensure_binary_available(self) -> None:
        """Verify that scip-reader is executable."""
        if shutil.which(self.executable) is None and not Path(self.executable).is_file():
            raise ScipError(
                f"'{self.executable}' CLI was not found on PATH. "
                "Please install scip-reader so scip-documenter can query SCIP indexes."
            )

    def unpack(self) -> ScipIndexInfo:
        """Unpack the .scip index into an isolated temporary DuckDB file."""
        self.ensure_binary_available()
        self._temp_dir = tempfile.TemporaryDirectory(prefix="scip-documenter-")
        self.db_path = Path(self._temp_dir.name) / "index.duckdb"

        res = subprocess.run(
            [
                self.executable,
                "unpack",
                str(self.scip_path),
                "-o",
                str(self.db_path),
                "-q",
            ],
            cwd=str(self.project_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode != 0 or not self.db_path.is_file():
            err = res.stderr.strip() or res.stdout.strip() or "unknown error"
            raise ScipError(f"Failed to unpack SCIP index '{self.scip_path}': {err}")

        info = ScipIndexInfo(
            scip_path=self.scip_path,
            scip_size_bytes=self.scip_path.stat().st_size,
            db_path=self.db_path,
        )
        self._populate_metadata(info)
        return info

    def close(self) -> None:
        """Clean up temporary unpacked DuckDB directory."""
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None
            self.db_path = None

    def __enter__(self) -> ScipClient:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def run_command(self, args: list[str], timeout: int = 30) -> tuple[int, str, str]:
        """Run a scip-reader query command bound to the unpacked DB and project root."""
        if self.db_path is None:
            raise ScipError("SCIP index has not been unpacked yet.")

        cmd = [
            self.executable,
            "--db",
            str(self.db_path),
            "--root",
            str(self.project_root),
            *args,
        ]
        try:
            res = subprocess.run(
                cmd,
                cwd=str(self.project_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            return res.returncode, res.stdout.strip(), res.stderr.strip()
        except subprocess.TimeoutExpired:
            return 1, "", f"scip-reader timed out after {timeout}s"
        except OSError as exc:
            return 1, "", f"Failed to execute scip-reader: {exc}"

    def run_safe_tool_command(self, subcommand: str, args: list[str]) -> str:
        """Execute an LLM-requested read-only scip-reader subcommand safely."""
        sub = subcommand.strip().lower()
        if sub not in ALLOWED_TOOL_SUBCOMMANDS:
            allowed = ", ".join(sorted(ALLOWED_TOOL_SUBCOMMANDS))
            return f"Error: subcommand '{subcommand}' is not allowed. Allowed: {allowed}"

        # Reject flags that could redirect DB/root or attempt mutations.
        forbidden = {"-d", "--db", "--root", "--write"}
        for arg in args:
            if arg in forbidden or arg.startswith("--db=") or arg.startswith("--root="):
                return f"Error: flag '{arg}' is managed automatically and cannot be overridden."

        code, stdout, stderr = self.run_command([sub, *args])
        if code != 0 and not stdout:
            return stderr or f"(no results from scip-reader {sub})"
        output = stdout
        if stderr:
            output = f"{output}\n[stderr]: {stderr}" if output else f"[stderr]: {stderr}"
        if len(output) > 24_000:
            output = output[:24_000] + "\n... [output truncated]"
        return output or "(no results)"

    def query_json(self, sql: str) -> list[dict]:
        """Run a read-only SQL query via `scip-reader query --format json`."""
        code, stdout, _ = self.run_command(["query", sql, "--format", "json"])
        if code != 0 or not stdout:
            return []
        try:
            parsed = json.loads(stdout)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []

    def _populate_metadata(self, info: ScipIndexInfo) -> None:
        meta_rows = self.query_json("SELECT tool_name, tool_version FROM metadata LIMIT 1")
        if meta_rows:
            info.tool_name = str(meta_rows[0].get("tool_name") or "")
            info.tool_version = str(meta_rows[0].get("tool_version") or "")

        doc_rows = self.query_json(
            "SELECT relative_path, language FROM documents ORDER BY relative_path"
        )
        lang_counts: dict[str, int] = {}
        indexed: list[str] = []
        for row in doc_rows:
            rel = str(row.get("relative_path") or "").replace("\\", "/")
            if rel:
                indexed.append(rel)
            lang = str(row.get("language") or "").strip()
            if lang:
                lang_counts[lang] = lang_counts.get(lang, 0) + 1

        info.indexed_files = indexed
        info.languages = lang_counts

    def get_document_languages(self) -> dict[str, str]:
        """Return a mapping of POSIX relative path -> SCIP language name."""
        rows = self.query_json("SELECT relative_path, language FROM documents")
        result: dict[str, str] = {}
        for row in rows:
            rel = str(row.get("relative_path") or "").replace("\\", "/")
            lang = str(row.get("language") or "").strip()
            if rel and lang:
                result[rel] = lang
        return result

    def build_file_context(
        self,
        relative_path: str,
        max_dep_snippets: int = 12,
        max_snippet_lines: int = 50,
        max_total_chars: int = 24_000,
    ) -> FileDependencyContext:
        """Fetch symbols, dependencies, reverse dependencies, and dependency code for a file."""
        posix_path = relative_path.replace("\\", "/")
        ctx = FileDependencyContext(relative_path=posix_path)

        _, symbols_out, _ = self.run_command(["symbols", posix_path, "--freq", "--limit", "100"])
        ctx.symbols_listing = symbols_out

        _, deps_out, _ = self.run_command(["deps", posix_path, "--file", "--limit", "60"])
        ctx.outbound_deps = deps_out

        _, rdeps_out, _ = self.run_command(["rdeps", posix_path, "--counts", "--limit", "30"])
        ctx.reverse_deps = rdeps_out

        # Parse unique dependent symbols from `deps` lines (`target:line  kind short_name`)
        # and fetch their definitions via `scip-reader code` so the AI starts with full context.
        seen_targets: set[tuple[str, str]] = set()
        total_chars = 0

        for line in deps_out.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) < 3:
                continue
            target_loc = parts[0]
            symbol_name = parts[-1]
            target_path = target_loc.rsplit(":", 1)[0] if ":" in target_loc else ""
            key = (target_path, symbol_name)
            if key in seen_targets:
                continue
            seen_targets.add(key)

            code_args = ["code", symbol_name, "--doc", "--max-lines", str(max_snippet_lines), "--limit", "2"]
            if target_path:
                code_args.extend(["--path", target_path])

            rc, snippet, _ = self.run_command(code_args)
            if rc == 0 and snippet:
                if total_chars + len(snippet) > max_total_chars:
                    remaining = max_total_chars - total_chars
                    if remaining > 400:
                        ctx.dependency_snippets.append(
                            (f"{symbol_name} ({target_path})", snippet[:remaining] + "\n... [truncated]")
                        )
                    break
                ctx.dependency_snippets.append((f"{symbol_name} ({target_path})", snippet))
                total_chars += len(snippet)
                if len(ctx.dependency_snippets) >= max_dep_snippets:
                    break

        return ctx
