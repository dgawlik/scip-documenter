"""End-to-end tests for Init -> Loop -> Finish orchestration and CLI."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

from rich.console import Console

from scip_documenter.cli import main as cli_main
from scip_documenter.config import RunConfig
from scip_documenter.harness.base import AgentHarness, HarnessResult
from scip_documenter.models import TokenUsage
from scip_documenter.pricing import record_usage
from scip_documenter.runner import run_documenter
from scip_documenter.tools import FileToolExecutor
from scip_documenter.ui import TerminalUI


def _create_fake_scip_reader(bin_dir: Path) -> str:
    """Create a cross-platform fake scip-reader CLI script for E2E testing."""
    py_script = bin_dir / "fake_scip_reader.py"
    py_script.write_text(
        '''import json, sys
from pathlib import Path

args = sys.argv[1:]
# Strip global flags --db / -d / --root
cleaned = []
i = 0
while i < len(args):
    if args[i] in ("--db", "-d", "--root"):
        i += 2
    else:
        cleaned.append(args[i])
        i += 1

cmd = cleaned[0] if cleaned else ""
rest = cleaned[1:]

if cmd == "unpack":
    out = "index.duckdb"
    if "-o" in rest:
        out = rest[rest.index("-o") + 1]
    Path(out).write_text("fake-duckdb", encoding="utf-8")
    sys.exit(0)

if cmd == "query":
    sql = rest[0] if rest else ""
    if "FROM metadata" in sql:
        print(json.dumps([{"tool_name": "scip-python", "tool_version": "0.6.0"}]))
    elif "FROM documents" in sql:
        print(json.dumps([
            {"relative_path": "src/math_utils.py", "language": "python"},
            {"relative_path": "src/service.py", "language": "python"},
        ]))
    else:
        print("[]")
    sys.exit(0)

if cmd == "symbols":
    target = rest[0] if rest else ""
    if "math_utils" in target:
        print("1-3 function add (2)")
    else:
        print("3-8 class Calculator (1)")
    sys.exit(0)

if cmd == "deps":
    target = rest[0] if rest else ""
    if "service" in target:
        print("src/math_utils.py:1  function add")
    sys.exit(0)

if cmd == "rdeps":
    target = rest[0] if rest else ""
    if "math_utils" in target:
        print("1\\tsrc/service.py")
    sys.exit(0)

if cmd == "code":
    print("// src/math_utils.py:1-3\\n1: def add(a: int, b: int) -> int:\\n2:     return a + b")
    sys.exit(0)

sys.exit(0)
''',
        encoding="utf-8",
    )

    if sys.platform == "win32":
        wrapper = bin_dir / "scip-reader.cmd"
        wrapper.write_text(f'@echo off\n"{sys.executable}" "{py_script}" %*\n', encoding="utf-8")
        return str(wrapper)

    wrapper = bin_dir / "scip-reader"
    wrapper.write_text(f'#!/usr/bin/env sh\nexec "{sys.executable}" "{py_script}" "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)
    return str(wrapper)


def _setup_sample_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "dev@example.com"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "Dev"], cwd=str(repo), check=True)

    (repo / "index.scip").write_bytes(b"SCIP" * 256)
    (repo / "src").mkdir()
    (repo / "src" / "math_utils.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (repo / "src" / "service.py").write_text(
        "from src.math_utils import add\n\nclass Calculator:\n    def total(self, x: int, y: int) -> int:\n        return add(x, y)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-m", "initial commit"], cwd=str(repo), check=True)


class _RecordingFakeHarness(AgentHarness):
    def __init__(self, model: str, api_key: str, records: list[dict]) -> None:
        super().__init__(model=model, api_key=api_key)
        self.records = records

    def run(
        self,
        system_prompt: str,
        user_prompt: str,
        executor: FileToolExecutor,
    ) -> HarnessResult:
        self.records.append(
            {
                "harness_id": id(self),
                "target": executor.target_relative_path,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )
        # Exercise scip_reader tool inside the harness
        executor.execute("scip_reader", {"subcommand": "symbols", "args": [executor.target_relative_path]})

        original = (executor.project_root / executor.target_relative_path).read_text(encoding="utf-8")
        documented = f'"""High-level API documentation for {executor.target_relative_path}."""\n\n{original}'
        executor.execute(
            "write_documented_file",
            {"content": documented, "summary": f"Documented {executor.target_relative_path}"},
        )

        usage = TokenUsage()
        record_usage(usage, self.model, input_tokens=1000, output_tokens=300, api_calls=2, tool_calls=2)
        return HarnessResult(file_written=executor.file_written, summary=executor.write_summary, usage=usage)


def _make_ui() -> tuple[TerminalUI, io.StringIO]:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=120)
    return TerminalUI(console=console), buf


def test_quits_when_scip_file_missing(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=str(tmp_path), check=True, capture_output=True)
    ui, buf = _make_ui()
    cfg = RunConfig(project_root=tmp_path, provider="openai", model="gpt-4.1-mini", api_key="sk-x", yes=True)
    code, summary = run_documenter(cfg, ui=ui)
    assert code == 1
    assert summary is None
    assert "SCIP Index Not Found" in buf.getvalue()


def test_quits_when_git_catalog_missing(tmp_path: Path) -> None:
    (tmp_path / "index.scip").write_bytes(b"SCIP")
    ui, buf = _make_ui()
    cfg = RunConfig(project_root=tmp_path, provider="openai", model="gpt-4.1-mini", api_key="sk-x", yes=True)
    code, summary = run_documenter(cfg, ui=ui)
    assert code == 1
    assert summary is None
    assert "Git Repository Not Found" in buf.getvalue()


def test_full_end_to_end_sequential_and_parallel(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_scip_bin = _create_fake_scip_reader(bin_dir)

    for concurrency in (1, 2):
        repo = tmp_path / f"repo_{concurrency}"
        repo.mkdir()
        _setup_sample_repo(repo)

        records: list[dict] = []

        def factory(cfg: RunConfig, _rec=records) -> AgentHarness:
            return _RecordingFakeHarness(cfg.model, cfg.api_key, _rec)

        ui, buf = _make_ui()
        cfg = RunConfig(
            project_root=repo,
            provider="openai",
            model="gpt-4.1-mini",
            api_key="sk-fake",
            branch_name="docs/auto-test",
            concurrency=concurrency,
            yes=True,
        )

        code, summary = run_documenter(
            cfg,
            ui=ui,
            harness_factory=factory,
            scip_executable=fake_scip_bin,
        )

        output = buf.getvalue()
        assert code == 0
        assert summary is not None
        assert summary.primary_language == "Python"
        assert summary.documented_count == 2
        assert summary.commits_created == 2
        assert summary.total_usage.total_tokens == 2600
        assert summary.total_usage.api_calls == 4

        # Fresh harness created per file (distinct instance IDs)
        assert len(records) == 2
        assert len({r["harness_id"] for r in records}) == 2

        # Verify service.py received pre-fetched dependency snippet for math_utils.add
        service_rec = next(r for r in records if r["target"] == "src/service.py")
        assert "src/math_utils.py:1  function add" in service_rec["user_prompt"]
        assert "def add(a: int, b: int) -> int:" in service_rec["user_prompt"]
        assert "scip-reader" in service_rec["system_prompt"]

        # Verify git branch and 1 commit per file
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(repo),
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        assert branch == "docs/auto-test"

        commits = subprocess.run(
            ["git", "log", "--pretty=%s", "main..HEAD"],
            cwd=str(repo),
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        assert sorted(commits) == [
            "docs: document src/math_utils.py",
            "docs: document src/service.py",
        ]

        # Verify pretty console output contains pre-flight size & finish AIC summary
        assert "1.00 KB" in output
        assert "AIC Usage Summary" in output


def test_aborts_cleanly_when_user_declines_confirmation(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_scip_bin = _create_fake_scip_reader(bin_dir)

    repo = tmp_path / "repo"
    repo.mkdir()
    _setup_sample_repo(repo)

    ui, buf = _make_ui()
    ui.confirm_proceed = lambda: False  # type: ignore[method-assign]
    cfg = RunConfig(
        project_root=repo,
        provider="openai",
        model="gpt-4.1-mini",
        api_key="sk-fake",
        branch_name="docs/should-not-exist",
        yes=False,
    )

    code, summary = run_documenter(cfg, ui=ui, scip_executable=fake_scip_bin)
    assert code == 0
    assert summary is None
    assert "Aborted by user" in buf.getvalue()

    branch = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=str(repo),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert branch == "main"


def test_dry_run_displays_plan_without_modifying_git(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_scip_bin = _create_fake_scip_reader(bin_dir)

    repo = tmp_path / "repo"
    repo.mkdir()
    _setup_sample_repo(repo)

    ui, buf = _make_ui()
    cfg = RunConfig(
        project_root=repo,
        provider="gemini",
        model="gemini-2.5-flash",
        api_key="",
        dry_run=True,
    )

    code, summary = run_documenter(cfg, ui=ui, scip_executable=fake_scip_bin)
    assert code == 0
    assert summary is None
    assert "Dry run complete" in buf.getvalue()
    assert "Python" in buf.getvalue()


def test_interactive_provider_and_model_selection(tmp_path: Path, monkeypatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_scip_bin = _create_fake_scip_reader(bin_dir)

    repo = tmp_path / "repo"
    repo.mkdir()
    _setup_sample_repo(repo)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test")

    ui, buf = _make_ui()
    ui.select_provider = lambda default_provider, available_providers: "gemini"  # type: ignore[method-assign]
    ui.select_model = lambda provider, default_model, suggested_models: default_model  # type: ignore[method-assign]
    ui.confirm_proceed = lambda: True  # type: ignore[method-assign]

    records: list[dict] = []

    def factory(cfg: RunConfig) -> AgentHarness:
        return _RecordingFakeHarness(cfg.model, cfg.api_key, records)

    cfg = RunConfig(
        project_root=repo,
        provider="openai",
        model="gpt-6.3-sol",
        api_key="sk-test",
        branch_name="docs/interactive-test",
        yes=False,
        provider_explicit=False,
        model_explicit=False,
    )

    code, summary = run_documenter(
        cfg,
        ui=ui,
        harness_factory=factory,
        scip_executable=fake_scip_bin,
    )
    assert code == 0
    assert summary is not None
    assert summary.provider == "gemini"
    assert summary.model == "gemini-helium"
    assert "gemini-helium" in buf.getvalue()


def test_cli_version_flag() -> None:
    assert cli_main(["--version"]) == 0
