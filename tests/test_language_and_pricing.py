"""Tests for language detection, pricing/AIC estimation, and config resolution."""

from __future__ import annotations

import pytest

from scip_documenter.config import ConfigError, parse_config, resolve_provider_and_key
from scip_documenter.language import (
    detect_file_language,
    detect_project_languages,
    get_language_spec,
)
from scip_documenter.models import TokenUsage
from scip_documenter.pricing import estimate_cost_usd, format_bytes, record_usage


def test_language_detection_from_scip_and_extensions() -> None:
    primary, counts = detect_project_languages(
        source_files=["src/app.ts", "src/utils.ts", "scripts/build.py"],
        scip_language_counts={"typescript": 4, "python": 1},
    )
    assert primary == "TypeScript"
    assert counts == {"TypeScript": 4, "Python": 1}

    assert detect_file_language("src/app.ts", {"src/app.ts": "typescript"}) == "TypeScript"
    assert detect_file_language("cmd/main.go") == "Go"
    assert detect_file_language("src/lib.rs") == "Rust"
    assert "TSDoc" in get_language_spec("TypeScript").comment_style
    assert "PEP 257" in get_language_spec("Python").doc_conventions


def test_pricing_estimation_and_usage_accumulation() -> None:
    cost, known = estimate_cost_usd(
        "gpt-4.1-mini",
        input_tokens=1_000_000,
        output_tokens=500_000,
        cached_tokens=200_000,
    )
    assert known is True
    # 0.8M * 0.40 + 0.2M * 0.10 + 0.5M * 1.60 = 0.32 + 0.02 + 0.80 = 1.14
    assert pytest.approx(cost, rel=1e-6) == 1.14

    gemini_cost, gemini_known = estimate_cost_usd(
        "models/gemini-2.5-flash",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
    )
    assert gemini_known is True
    assert pytest.approx(gemini_cost, rel=1e-6) == 2.80

    unknown_cost, unknown_known = estimate_cost_usd("my-custom-local-llm", 1000, 1000)
    assert unknown_known is False
    assert unknown_cost == 0.0

    u1 = TokenUsage()
    record_usage(u1, "gpt-4.1-mini", input_tokens=500, output_tokens=250, cached_tokens=100, api_calls=1, tool_calls=2)
    u2 = TokenUsage()
    record_usage(u2, "gpt-4.1-mini", input_tokens=300, output_tokens=150, api_calls=1, tool_calls=1)
    u1.add(u2)
    assert u1.input_tokens == 800
    assert u1.output_tokens == 400
    assert u1.total_tokens == 1200
    assert u1.cached_tokens == 100
    assert u1.api_calls == 2
    assert u1.tool_calls == 3


def test_format_bytes() -> None:
    assert format_bytes(512) == "512 B"
    assert format_bytes(2048) == "2.00 KB"
    assert format_bytes(5 * 1024 * 1024) == "5.00 MB"


def test_provider_and_config_resolution() -> None:
    assert resolve_provider_and_key(None, {"OPENAI_API_KEY": "sk-test"}) == ("openai", "sk-test")
    assert resolve_provider_and_key(None, {"GEMINI_API_KEY": "gem-test"}) == ("gemini", "gem-test")
    assert resolve_provider_and_key(None, {"GOOGLE_API_KEY": "goog-test"}) == ("gemini", "goog-test")
    assert resolve_provider_and_key(
        "gemini",
        {"OPENAI_API_KEY": "sk-test", "GEMINI_API_KEY": "gem-test"},
    ) == ("gemini", "gem-test")

    with pytest.raises(ConfigError):
        resolve_provider_and_key(None, {})

    with pytest.raises(ConfigError):
        resolve_provider_and_key("openai", {"GEMINI_API_KEY": "gem-test"})

    cfg = parse_config(
        ["--provider", "gemini", "--concurrency", "3", "--yes"],
        env={"GEMINI_API_KEY": "gem-123"},
    )
    assert cfg.provider == "gemini"
    assert cfg.model == "gemini-2.5-flash"
    assert cfg.concurrency == 3
    assert cfg.yes is True
