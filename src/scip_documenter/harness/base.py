"""Abstract base interface and factory for per-file LLM harnesses."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from scip_documenter.models import ProviderName, TokenUsage
from scip_documenter.tools import FileToolExecutor


@dataclass
class HarnessResult:
    """Result returned by a single freshly-initialized per-file harness run."""

    file_written: bool
    summary: str = ""
    usage: TokenUsage = field(default_factory=TokenUsage)


class AgentHarness(ABC):
    """Protocol for a single-file programmatic agent harness."""

    def __init__(
        self,
        model: str,
        api_key: str,
        max_turns: int = 12,
        temperature: float = 0.2,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.max_turns = max_turns
        self.temperature = temperature

    @abstractmethod
    def run(
        self,
        system_prompt: str,
        user_prompt: str,
        executor: FileToolExecutor,
    ) -> HarnessResult:
        """Run a fresh agent session for one file until documented or max_turns reached."""


def create_harness(
    provider: ProviderName,
    model: str,
    api_key: str,
    max_turns: int = 12,
    base_url: str | None = None,
) -> AgentHarness:
    """Create a brand-new harness instance for the configured LLM provider."""
    if provider == "openai":
        from scip_documenter.harness.openai_harness import OpenAIHarness

        return OpenAIHarness(
            model=model,
            api_key=api_key,
            max_turns=max_turns,
            base_url=base_url,
        )
    if provider == "gemini":
        from scip_documenter.harness.gemini_harness import GeminiHarness

        return GeminiHarness(
            model=model,
            api_key=api_key,
            max_turns=max_turns,
        )
    raise ValueError(f"Unsupported provider: {provider}")
