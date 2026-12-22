"""Core data models for scip-documenter."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ProviderName = Literal["openai", "gemini"]
FileStatus = Literal["documented", "unchanged", "failed"]


@dataclass
class TokenUsage:
    """Tracks AI resource consumption (tokens, API calls, tool calls, cost)."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    api_calls: int = 0
    tool_calls: int = 0
    estimated_cost_usd: float = 0.0
    pricing_known: bool = True

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, other: TokenUsage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cached_tokens += other.cached_tokens
        self.api_calls += other.api_calls
        self.tool_calls += other.tool_calls
        self.estimated_cost_usd += other.estimated_cost_usd
        self.pricing_known = self.pricing_known and other.pricing_known


@dataclass
class ScipIndexInfo:
    """Metadata discovered from the project's SCIP index."""

    scip_path: Path
    scip_size_bytes: int
    db_path: Path
    tool_name: str = ""
    tool_version: str = ""
    languages: dict[str, int] = field(default_factory=dict)
    indexed_files: list[str] = field(default_factory=list)


@dataclass
class FileDependencyContext:
    """Pre-fetched SCIP code intelligence for a single source file."""

    relative_path: str
    symbols_listing: str = ""
    outbound_deps: str = ""
    reverse_deps: str = ""
    dependency_snippets: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class FileResult:
    """Outcome of documenting a single source file."""

    relative_path: str
    language: str
    status: FileStatus
    usage: TokenUsage = field(default_factory=TokenUsage)
    commit_sha: str | None = None
    elapsed_seconds: float = 0.0
    summary: str = ""
    error: str | None = None


@dataclass
class RunSummary:
    """Aggregate report for a completed scip-documenter run."""

    project_root: Path
    scip_path: Path
    scip_size_bytes: int
    branch_name: str
    provider: ProviderName
    model: str
    primary_language: str
    total_files: int
    results: list[FileResult] = field(default_factory=list)
    total_usage: TokenUsage = field(default_factory=TokenUsage)
    elapsed_seconds: float = 0.0

    @property
    def documented_count(self) -> int:
        return sum(1 for r in self.results if r.status == "documented")

    @property
    def unchanged_count(self) -> int:
        return sum(1 for r in self.results if r.status == "unchanged")

    @property
    def failed_count(self) -> int:
        return sum(1 for r in self.results if r.status == "failed")

    @property
    def commits_created(self) -> int:
        return sum(1 for r in self.results if r.commit_sha)
