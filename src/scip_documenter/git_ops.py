"""Git repository checks, branch management, and serialized per-file commits."""

from __future__ import annotations

import subprocess
import threading
from datetime import datetime
from pathlib import Path


class GitError(RuntimeError):
    """Raised when a required git operation fails."""


class GitManager:
    """Thread-safe wrapper around git CLI operations for a project repository."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self._lock = threading.Lock()

    def _run(self, args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            ["git", *args],
            cwd=str(self.project_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if check and result.returncode != 0:
            stderr = result.stderr.strip() or result.stdout.strip()
            raise GitError(f"git {' '.join(args)} failed: {stderr}")
        return result

    def has_git_catalog(self) -> bool:
        """Return True if a .git directory or file exists in the project root."""
        return (self.project_root / ".git").exists()

    def current_branch(self) -> str:
        """Return the currently checked-out branch name (or HEAD if detached)."""
        res = self._run(["rev-parse", "--abbrev-ref", "HEAD"], check=False)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
        return "HEAD"

    def has_uncommitted_changes(self) -> bool:
        """Return True if the working tree has modified or staged tracked changes."""
        res = self._run(["status", "--porcelain", "--untracked-files=no"], check=False)
        return bool(res.stdout.strip())

    def default_branch_name(self) -> str:
        """Generate a unique timestamped documentation branch name."""
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return f"docs/scip-documenter-{stamp}"

    def create_and_checkout_branch(self, branch_name: str) -> str:
        """Create and switch to a new branch from HEAD."""
        with self._lock:
            self._run(["checkout", "-b", branch_name])
            return branch_name

    def list_tracked_files(self) -> set[str] | None:
        """Return POSIX relative paths of git-tracked files, or None on error."""
        res = self._run(["ls-files"], check=False)
        if res.returncode != 0:
            return None
        return {line.strip().replace("\\", "/") for line in res.stdout.splitlines() if line.strip()}

    def is_ignored(self, relative_path: str) -> bool:
        """Check whether a relative path is ignored by .gitignore."""
        res = self._run(["check-ignore", "-q", "--", relative_path], check=False)
        return res.returncode == 0

    def commit_file(self, relative_path: str, message: str | None = None) -> str | None:
        """Stage and commit a single modified file in a thread-safe manner.

        Returns the short commit SHA if a commit was created, or None if the file
        had no changes relative to HEAD.
        """
        posix_path = relative_path.replace("\\", "/")
        commit_msg = message or f"docs: document {posix_path}"

        with self._lock:
            status = self._run(["status", "--porcelain", "--", posix_path])
            if not status.stdout.strip():
                return None

            self._run(["add", "--", posix_path])

            diff_cached = self._run(["diff", "--cached", "--name-only", "--", posix_path])
            if not diff_cached.stdout.strip():
                return None

            self._run(["commit", "-m", commit_msg, "--", posix_path])
            sha_res = self._run(["rev-parse", "--short", "HEAD"])
            return sha_res.stdout.strip()
