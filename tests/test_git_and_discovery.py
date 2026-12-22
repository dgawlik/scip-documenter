"""Tests for git operations and recursive source file discovery."""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scip_documenter.discovery import discover_source_files
from scip_documenter.git_ops import GitManager


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(repo), check=True)


def test_git_catalog_branch_and_concurrent_single_file_commits(tmp_path: Path) -> None:
    git = GitManager(tmp_path)
    assert git.has_git_catalog() is False

    _init_git_repo(tmp_path)
    assert git.has_git_catalog() is True

    files = ["src/a.py", "src/b.py", "src/c.py"]
    (tmp_path / "src").mkdir()
    for rel in files:
        (tmp_path / rel).write_text("def f():\n    return 1\n", encoding="utf-8")

    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=str(tmp_path), check=True)

    git.create_and_checkout_branch("docs/test-branch")
    assert git.current_branch() == "docs/test-branch"

    # Unchanged file should not create a commit.
    assert git.commit_file("src/a.py") is None

    # Modify and commit all 3 files concurrently; lock ensures 1 clean commit per file.
    def modify_and_commit(rel: str) -> str | None:
        target = tmp_path / rel
        target.write_text(f'"""Module {rel}."""\n\ndef f():\n    return 1\n', encoding="utf-8")
        return git.commit_file(rel)

    with ThreadPoolExecutor(max_workers=3) as pool:
        shas = list(pool.map(modify_and_commit, files))

    assert all(sha is not None for sha in shas)
    assert len(set(shas)) == 3

    log = subprocess.run(
        ["git", "log", "--pretty=%s", "main..HEAD"],
        cwd=str(tmp_path),
        check=True,
        capture_output=True,
        text=True,
    )
    subjects = sorted(line.strip() for line in log.stdout.splitlines() if line.strip())
    assert subjects == [
        "docs: document src/a.py",
        "docs: document src/b.py",
        "docs: document src/c.py",
    ]


def test_discover_source_files_ignores_build_and_gitignored(tmp_path: Path) -> None:
    _init_git_repo(tmp_path)
    (tmp_path / ".gitignore").write_text("ignored_dir/\n*.generated.py\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / "src" / "helper.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "src" / "auto.generated.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / "ignored_dir").mkdir()
    (tmp_path / "ignored_dir" / "skip.py").write_text("z = 3\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "pkg.js").write_text("module.exports = {}\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# readme\n", encoding="utf-8")
    (tmp_path / "index.scip").write_bytes(b"scip")

    git = GitManager(tmp_path)
    found = discover_source_files(tmp_path, git=git)
    assert found == ["src/helper.py", "src/main.py"]
