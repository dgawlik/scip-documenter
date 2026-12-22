"""Configuration, CLI argument parsing, and API key resolution."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

from scip_documenter import __version__
from scip_documenter.models import ProviderName

DEFAULT_MODELS: dict[ProviderName, str] = {
    "openai": "gpt-4.1-mini",
    "gemini": "gemini-2.5-flash",
}


class ConfigError(RuntimeError):
    """Raised when CLI configuration or environment variables are invalid."""


@dataclass
class RunConfig:
    """Validated runtime configuration for a scip-documenter invocation."""

    project_root: Path
    provider: ProviderName
    model: str
    api_key: str
    scip_path: Path | None = None
    branch_name: str | None = None
    concurrency: int = 1
    max_turns: int = 12
    max_files: int | None = None
    yes: bool = False
    dry_run: bool = False
    base_url: str | None = None
    include_patterns: list[str] = field(default_factory=list)
    exclude_patterns: list[str] = field(default_factory=list)


def resolve_provider_and_key(
    requested_provider: str | None,
    env: dict[str, str] | None = None,
) -> tuple[ProviderName, str]:
    """Resolve the LLM provider and API key from environment variables.

    Supported env vars:
      - OpenAI: `OPENAI_API_KEY`
      - Google Gemini: `GEMINI_API_KEY` or `GOOGLE_API_KEY`
    """
    environ = env if env is not None else dict(os.environ)
    openai_key = environ.get("OPENAI_API_KEY", "").strip()
    gemini_key = (
        environ.get("GEMINI_API_KEY", "").strip()
        or environ.get("GOOGLE_API_KEY", "").strip()
    )

    if requested_provider:
        prov = requested_provider.strip().lower()
        if prov == "openai":
            if not openai_key:
                raise ConfigError(
                    "Provider 'openai' was selected, but OPENAI_API_KEY is not set."
                )
            return "openai", openai_key
        if prov == "gemini":
            if not gemini_key:
                raise ConfigError(
                    "Provider 'gemini' was selected, but neither GEMINI_API_KEY nor GOOGLE_API_KEY is set."
                )
            return "gemini", gemini_key
        raise ConfigError(f"Unsupported provider '{requested_provider}'. Use 'openai' or 'gemini'.")

    if openai_key:
        return "openai", openai_key
    if gemini_key:
        return "gemini", gemini_key

    raise ConfigError(
        "No LLM API key found in environment. Set OPENAI_API_KEY (for OpenAI) "
        "or GEMINI_API_KEY / GOOGLE_API_KEY (for Google Gemini)."
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for scip-documenter."""
    parser = argparse.ArgumentParser(
        prog="scip-documenter",
        description=(
            "Write high-level API documentation (file, type, function/method, and important "
            "code comments) across a project using SCIP code intelligence and OpenAI/Gemini."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=None,
        help="Project root directory (default: current working directory).",
    )
    parser.add_argument(
        "--scip",
        type=Path,
        default=None,
        help="Path to a .scip or .scip.gz file (default: auto-detect *.scip in project root).",
    )
    parser.add_argument(
        "--provider",
        choices=["openai", "gemini"],
        default=None,
        help="LLM provider to use (default: auto-detected from OPENAI_API_KEY or GEMINI_API_KEY).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Model name (default: gpt-4.1-mini for OpenAI, gemini-2.5-flash for Gemini, "
            "or SCIP_DOCUMENTER_MODEL env var)."
        ),
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional custom base URL for OpenAI-compatible APIs.",
    )
    parser.add_argument(
        "--branch",
        type=str,
        default=None,
        help="Name of the new git branch to create (default: docs/scip-documenter-<timestamp>).",
    )
    parser.add_argument(
        "-j",
        "--concurrency",
        type=int,
        default=1,
        help="Number of files to document in parallel (default: 1; git commits remain serialized).",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=12,
        help="Maximum agent tool-calling turns per file (default: 12).",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional limit on the number of source files to process.",
    )
    parser.add_argument(
        "--include",
        action="append",
        default=[],
        help="Only process files matching this glob or substring (repeatable).",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Exclude files matching this glob or substring (repeatable).",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip the interactive confirmation prompt and proceed automatically.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run initialization checks, count files, and display the plan without creating a branch or calling the LLM.",
    )
    return parser


def parse_config(argv: list[str] | None = None, env: dict[str, str] | None = None) -> RunConfig:
    """Parse CLI arguments and resolve provider/model/API key into a RunConfig."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    environ = env if env is not None else dict(os.environ)

    if args.concurrency < 1:
        raise ConfigError("--concurrency must be >= 1.")
    if args.max_turns < 1:
        raise ConfigError("--max-turns must be >= 1.")
    if args.max_files is not None and args.max_files < 1:
        raise ConfigError("--max-files must be >= 1.")

    project_root = (args.project_dir or Path.cwd()).resolve()

    if args.dry_run:
        # Allow dry-run even without an API key so users can inspect SCIP & file counts first.
        try:
            provider, api_key = resolve_provider_and_key(args.provider, env=environ)
        except ConfigError:
            provider = args.provider or "openai"
            api_key = ""
    else:
        provider, api_key = resolve_provider_and_key(args.provider, env=environ)

    model = (
        args.model
        or environ.get("SCIP_DOCUMENTER_MODEL", "").strip()
        or DEFAULT_MODELS[provider]
    )

    return RunConfig(
        project_root=project_root,
        provider=provider,
        model=model,
        api_key=api_key,
        scip_path=args.scip,
        branch_name=args.branch,
        concurrency=args.concurrency,
        max_turns=args.max_turns,
        max_files=args.max_files,
        yes=args.yes,
        dry_run=args.dry_run,
        base_url=args.base_url or environ.get("OPENAI_BASE_URL") or None,
        include_patterns=list(args.include or []),
        exclude_patterns=list(args.exclude or []),
    )
