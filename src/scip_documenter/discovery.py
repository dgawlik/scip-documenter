"""Recursive source file discovery for a target project."""

from __future__ import annotations

import os
from pathlib import Path

from scip_documenter.git_ops import GitManager
from scip_documenter.language import is_known_source_extension

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
        "bower_components",
        "dist",
        "build",
        "out",
        "target",
        "vendor",
        ".next",
        ".nuxt",
        ".turbo",
        ".gradle",
        ".idea",
        ".vscode",
        "coverage",
        "htmlcov",
    }
)


def _is_binary_file(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            chunk = fh.read(2048)
        return b"\x00" in chunk
    except OSError:
        return True


def discover_source_files(
    project_root: Path,
    indexed_files: list[str] | None = None,
    git: GitManager | None = None,
    include_patterns: list[str] | None = None,
    exclude_patterns: list[str] | None = None,
) -> list[str]:
    """Recursively count and list source files in the project root as POSIX relative paths.

    Combines SCIP-indexed files (that exist on disk) with recursively discovered
    source files, skipping common build/dependency/VCS directories and gitignored files.
    """
    root = project_root.resolve()
    discovered: set[str] = set()
    tracked = git.list_tracked_files() if git is not None else None

    # 1. Include existing files known to the SCIP index.
    if indexed_files:
        for rel in indexed_files:
            posix = rel.replace("\\", "/").lstrip("./")
            if not posix:
                continue
            parts = Path(posix).parts
            if any(part in IGNORED_DIRS for part in parts):
                continue
            full = root / posix
            if full.is_file() and not _is_binary_file(full):
                discovered.add(posix)

    # 2. Walk the project recursively to capture source files on disk.
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in IGNORED_DIRS and not d.startswith(".pytest")
        )
        base = Path(dirpath)
        for fname in sorted(filenames):
            full = base / fname
            if not is_known_source_extension(full):
                continue
            try:
                rel_posix = full.relative_to(root).as_posix()
            except ValueError:
                continue
            if rel_posix in discovered:
                continue
            if tracked is not None and rel_posix not in tracked:
                if git is not None and git.is_ignored(rel_posix):
                    continue
            if not _is_binary_file(full):
                discovered.add(rel_posix)

    results = sorted(discovered)

    if include_patterns:
        results = [
            p
            for p in results
            if any(Path(p).match(pat) or pat in p for pat in include_patterns)
        ]

    if exclude_patterns:
        results = [
            p
            for p in results
            if not any(Path(p).match(pat) or pat in p for pat in exclude_patterns)
        ]

    return results
