"""AI Consumption (AIC) pricing and usage estimation utilities."""

from __future__ import annotations

from dataclasses import dataclass

from scip_documenter.models import TokenUsage


@dataclass(frozen=True)
class ModelPricing:
    """Per-1M-token USD pricing for a model."""

    input_per_1m: float
    output_per_1m: float
    cached_input_per_1m: float | None = None


# Prefix-matched pricing table (longest prefix wins). Rates are USD per 1M tokens.
MODEL_PRICING_TABLE: dict[str, ModelPricing] = {
    # OpenAI models
    "gpt-6.3-astra": ModelPricing(8.00, 40.00, 0.40),
    "gpt-6.3-sol": ModelPricing(2.00, 10.00, 0.10),
    "gpt-6.2-sol": ModelPricing(2.00, 10.00, 0.10),
    "gpt-6.1-sol": ModelPricing(2.00, 10.00, 0.10),
    "gpt-5.4-nano": ModelPricing(0.10, 0.40, 0.025),
    "gpt-5.4-mini": ModelPricing(0.40, 1.60, 0.10),
    "gpt-5.4": ModelPricing(2.50, 10.00, 0.625),
    "gpt-5-nano": ModelPricing(0.05, 0.40, 0.005),
    "gpt-5-mini": ModelPricing(0.25, 2.00, 0.025),
    "gpt-5": ModelPricing(1.25, 10.00, 0.125),
    "gpt-4.1-nano": ModelPricing(0.10, 0.40, 0.025),
    "gpt-4.1-mini": ModelPricing(0.40, 1.60, 0.10),
    "gpt-4.1": ModelPricing(2.00, 8.00, 0.50),
    "gpt-4o-mini": ModelPricing(0.15, 0.60, 0.075),
    "gpt-4o": ModelPricing(2.50, 10.00, 1.25),
    "o4-mini": ModelPricing(1.10, 4.40, 0.275),
    "o3-mini": ModelPricing(1.10, 4.40, 0.55),
    "o3": ModelPricing(2.00, 8.00, 0.50),
    # Google Gemini models
    "gemini-helium": ModelPricing(1.50, 7.50, 0.075),
    "gemini-2.5-flash-lite": ModelPricing(0.10, 0.40, 0.025),
    "gemini-2.5-flash": ModelPricing(0.30, 2.50, 0.075),
    "gemini-2.5-pro": ModelPricing(1.25, 10.00, 0.3125),
    "gemini-2.0-flash-lite": ModelPricing(0.075, 0.30, 0.01875),
    "gemini-2.0-flash": ModelPricing(0.10, 0.40, 0.025),
    "gemini-1.5-flash": ModelPricing(0.075, 0.30, 0.01875),
    "gemini-1.5-pro": ModelPricing(1.25, 5.00, 0.3125),
}


def lookup_model_pricing(model: str) -> ModelPricing | None:
    """Resolve model pricing via longest-prefix case-insensitive match."""
    normalized = model.strip().lower()
    if normalized.startswith("models/"):
        normalized = normalized[len("models/") :]

    best_prefix = ""
    best_pricing: ModelPricing | None = None
    for prefix, pricing in MODEL_PRICING_TABLE.items():
        if normalized == prefix or normalized.startswith(prefix):
            if len(prefix) > len(best_prefix):
                best_prefix = prefix
                best_pricing = pricing
    return best_pricing


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
) -> tuple[float, bool]:
    """Estimate USD cost for a call; returns (cost_usd, pricing_known)."""
    pricing = lookup_model_pricing(model)
    if pricing is None:
        return 0.0, False

    cached = max(0, min(cached_tokens, input_tokens))
    billable_input = max(0, input_tokens - cached)
    cached_rate = (
        pricing.cached_input_per_1m
        if pricing.cached_input_per_1m is not None
        else pricing.input_per_1m
    )

    cost = (
        (billable_input / 1_000_000.0) * pricing.input_per_1m
        + (cached / 1_000_000.0) * cached_rate
        + (max(0, output_tokens) / 1_000_000.0) * pricing.output_per_1m
    )
    return cost, True


def record_usage(
    target: TokenUsage,
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    api_calls: int = 1,
    tool_calls: int = 0,
) -> None:
    """Accumulate token and cost metrics into a TokenUsage instance."""
    cost, known = estimate_cost_usd(model, input_tokens, output_tokens, cached_tokens)
    target.input_tokens += max(0, input_tokens)
    target.output_tokens += max(0, output_tokens)
    target.cached_tokens += max(0, cached_tokens)
    target.api_calls += api_calls
    target.tool_calls += tool_calls
    target.estimated_cost_usd += cost
    target.pricing_known = target.pricing_known and known


def format_bytes(num_bytes: int) -> str:
    """Format byte size into a human-readable string."""
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"
