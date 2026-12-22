"""Tests for tools, prompts, OpenAIHarness, and GeminiHarness."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from scip_documenter.harness.gemini_harness import GeminiHarness
from scip_documenter.harness.openai_harness import OpenAIHarness
from scip_documenter.models import FileDependencyContext
from scip_documenter.prompts import (
    build_file_user_prompt,
    build_system_prompt,
    load_scip_reader_skill,
)
from scip_documenter.tools import FileToolExecutor


class _FakeScipClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def run_safe_tool_command(self, subcommand: str, args: list[str]) -> str:
        self.calls.append((subcommand, args))
        if subcommand not in {"info", "symbols", "deps", "rdeps", "code", "refs", "members", "search", "analyze"}:
            return f"Error: subcommand '{subcommand}' is not allowed."
        return f"mock-scip-output:{subcommand}:{' '.join(args)}"


def test_prompts_embed_skill_and_dependencies(tmp_path: Path) -> None:
    skill = load_scip_reader_skill(tmp_path)
    assert "scip-reader" in skill
    assert "rdeps" in skill

    sys_prompt = build_system_prompt("Python", "Python", skill)
    assert "File level" in sys_prompt
    assert "Type level" in sys_prompt
    assert "Function & method level" in sys_prompt
    assert "Important code level" in sys_prompt
    assert "NEVER translate code 1:1" in sys_prompt

    dep_ctx = FileDependencyContext(
        relative_path="src/service.py",
        symbols_listing="1-10 class Service",
        outbound_deps="src/repo.py:5  class Repo",
        reverse_deps="2\tsrc/app.py",
        dependency_snippets=[("Repo (src/repo.py)", "class Repo:\n    pass")],
    )
    user_prompt = build_file_user_prompt("src/service.py", "Python", "class Service: pass", dep_ctx)
    assert "src/service.py" in user_prompt
    assert "src/repo.py:5  class Repo" in user_prompt
    assert "class Repo:\n    pass" in user_prompt


def test_file_tool_executor_sandboxing_and_line_endings(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    target = tmp_path / "src" / "mod.py"
    target.write_bytes(b"def add(a, b):\r\n    return a + b\r\n")
    (tmp_path / "src" / "other.py").write_text("line1\nline2\nline3\n", encoding="utf-8")

    scip = _FakeScipClient()
    executor = FileToolExecutor(
        project_root=tmp_path,
        target_relative_path="src/mod.py",
        scip_client=scip,  # type: ignore[arg-type]
        original_line_ending="\r\n",
    )

    # Path traversal blocked
    assert "escapes the project root" in executor.execute("read_file", {"path": "../secret.txt"})

    # Valid read_file with line slice
    snippet = executor.execute("read_file", {"path": "src/other.py", "start_line": 2, "end_line": 3})
    assert "2: line2" in snippet and "3: line3" in snippet

    # scip_reader dispatch
    out = executor.execute("scip_reader", {"subcommand": "code", "args": ["Repo"]})
    assert out == "mock-scip-output:code:Repo"

    # Empty write rejected
    assert "Error" in executor.execute("write_documented_file", {"content": "   ", "summary": ""})
    assert executor.file_written is False

    # Valid write preserves CRLF
    ok = executor.execute(
        "write_documented_file",
        {
            "content": '"""Math module."""\n\ndef add(a, b):\n    """Sum two numbers."""\n    return a + b\n',
            "summary": "Added module and function docstrings",
        },
    )
    assert "Successfully wrote" in ok
    assert executor.file_written is True
    assert b"\r\n" in target.read_bytes()


def test_openai_harness_tool_loop(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("def greet(name):\n    return f'hi {name}'\n", encoding="utf-8")
    executor = FileToolExecutor(
        project_root=tmp_path,
        target_relative_path="app.py",
        scip_client=_FakeScipClient(),  # type: ignore[arg-type]
    )

    tc1 = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name="scip_reader", arguments=json.dumps({"subcommand": "deps", "args": ["app.py", "--file"]})),
    )
    tc2 = SimpleNamespace(
        id="call_2",
        function=SimpleNamespace(
            name="write_documented_file",
            arguments=json.dumps(
                {
                    "content": '"""Greeting helpers."""\n\ndef greet(name):\n    """Return a greeting."""\n    return f\'hi {name}\'\n',
                    "summary": "Documented app.py",
                }
            ),
        ),
    )

    resp1 = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=400, completion_tokens=50, prompt_tokens_details=SimpleNamespace(cached_tokens=100)),
        choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc1]))],
    )
    resp2 = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=600, completion_tokens=120, prompt_tokens_details=None),
        choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc2]))],
    )
    resp3 = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=650, completion_tokens=20, prompt_tokens_details=None),
        choices=[SimpleNamespace(message=SimpleNamespace(content="Done documenting app.py.", tool_calls=[]))],
    )

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [resp1, resp2, resp3]

    with patch("scip_documenter.harness.openai_harness.OpenAI", return_value=mock_client):
        harness = OpenAIHarness(model="gpt-4.1-mini", api_key="sk-fake")
        result = harness.run("sys", "user", executor)

    assert result.file_written is True
    assert result.summary == "Documented app.py"
    assert result.usage.api_calls == 3
    assert result.usage.tool_calls == 2
    assert result.usage.input_tokens == 1650
    assert result.usage.output_tokens == 190
    assert result.usage.cached_tokens == 100
    assert "Greeting helpers." in (tmp_path / "app.py").read_text(encoding="utf-8")


def test_gemini_harness_tool_loop(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("def greet(name):\n    return f'hi {name}'\n", encoding="utf-8")
    executor = FileToolExecutor(
        project_root=tmp_path,
        target_relative_path="app.py",
        scip_client=_FakeScipClient(),  # type: ignore[arg-type]
    )

    fc1 = SimpleNamespace(
        name="write_documented_file",
        args={
            "content": '"""Greeting helpers."""\n\ndef greet(name):\n    """Return a greeting."""\n    return f\'hi {name}\'\n',
            "summary": "Documented app.py via Gemini",
        },
    )
    resp1 = SimpleNamespace(
        usage_metadata=SimpleNamespace(prompt_token_count=500, candidates_token_count=100, cached_content_token_count=50),
        candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[]))],
        function_calls=[fc1],
        text="",
    )
    resp2 = SimpleNamespace(
        usage_metadata=SimpleNamespace(prompt_token_count=550, candidates_token_count=25, cached_content_token_count=0),
        candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[]))],
        function_calls=[],
        text="Finished.",
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [resp1, resp2]

    with patch("scip_documenter.harness.gemini_harness.genai.Client", return_value=mock_client):
        harness = GeminiHarness(model="gemini-2.5-flash", api_key="gem-fake")
        result = harness.run("sys", "user", executor)

    assert result.file_written is True
    assert result.summary == "Documented app.py via Gemini"
    assert result.usage.api_calls == 2
    assert result.usage.tool_calls == 1
    assert result.usage.input_tokens == 1050
    assert result.usage.output_tokens == 125
    assert result.usage.cached_tokens == 50
    assert "Greeting helpers." in (tmp_path / "app.py").read_text(encoding="utf-8")


def test_scip_client_safe_tool_command_blocks_unsafe_subcommands_and_flags(tmp_path: Path) -> None:
    from scip_documenter.scip_client import ScipClient

    scip_file = tmp_path / "index.scip"
    scip_file.write_bytes(b"SCIP")
    client = ScipClient(tmp_path, scip_file)

    assert "not allowed" in client.run_safe_tool_command("query", ["SELECT 1"])
    assert "not allowed" in client.run_safe_tool_command("unpack", ["index.scip"])
    assert "cannot be overridden" in client.run_safe_tool_command("symbols", ["a.py", "--db", "other.duckdb"])
    assert "cannot be overridden" in client.run_safe_tool_command("deps", ["a.py", "--root=/etc"])
    assert "cannot be overridden" in client.run_safe_tool_command("info", ["--write"])
