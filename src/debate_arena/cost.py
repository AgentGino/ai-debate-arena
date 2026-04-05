"""Cost analysis and reporting."""

from __future__ import annotations

from .models import TokenUsage, MODEL_PRICING


def estimate_cost(
    num_personas: int,
    num_rounds: int,
    avg_input_tokens: int = 800,
    avg_output_tokens: int = 500,
    model: str = "anthropic/claude-sonnet-4",
) -> dict:
    """Estimate debate cost before running."""
    # Each persona speaks once per round + judge at the end
    total_agent_calls = num_personas * num_rounds + 1  # +1 for judge
    total_input = total_agent_calls * avg_input_tokens
    total_output = total_agent_calls * avg_output_tokens

    pricing = MODEL_PRICING.get(model, (5.0, 15.0))
    if model not in MODEL_PRICING:
        for key, p in MODEL_PRICING.items():
            if key in model or model in key:
                pricing = p
                break

    cost = (total_input / 1_000_000) * pricing[0] + (total_output / 1_000_000) * pricing[1]

    return {
        "model": model,
        "num_personas": num_personas,
        "num_rounds": num_rounds,
        "total_calls": total_agent_calls,
        "est_input_tokens": total_input,
        "est_output_tokens": total_output,
        "est_cost_usd": round(cost, 4),
        "pricing_input_per_1M": pricing[0],
        "pricing_output_per_1M": pricing[1],
    }


def format_cost_report(
    usages: list[TokenUsage],
    model_overrides: dict[str, str] | None = None,
) -> str:
    """Format a detailed cost report from actual usage."""
    lines = []
    lines.append("COST BREAKDOWN")
    lines.append("=" * 50)

    # Group by persona
    by_persona: dict[str, list[TokenUsage]] = {}
    for u in usages:
        by_persona.setdefault(u.persona, []).append(u)

    for persona, uses in sorted(by_persona.items()):
        total_in = sum(u.input_tokens for u in uses)
        total_out = sum(u.output_tokens for u in uses)
        total_cost = sum(u.cost for u in uses)
        models_used = set(u.model for u in uses)
        model_str = ", ".join(models_used)

        lines.append(f"\n  {persona.upper()}")
        lines.append(f"    Model: {model_str}")
        lines.append(f"    Calls: {len(uses)}")
        lines.append(f"    Tokens: {total_in:,} in / {total_out:,} out")
        lines.append(f"    Cost: ${total_cost:.4f}")

    total = sum(u.cost for u in usages)
    total_in = sum(u.input_tokens for u in usages)
    total_out = sum(u.output_tokens for u in usages)

    lines.append(f"\n{'=' * 50}")
    lines.append(f"  TOTAL")
    lines.append(f"    Tokens: {total_in:,} in / {total_out:,} out")
    lines.append(f"    Cost: ${total:.4f}")
    lines.append("")

    return "\n".join(lines)


def model_comparison_table() -> str:
    """Show available models with pricing for easy selection."""
    lines = []
    lines.append(f"{'MODEL':<35} {'INPUT $/1M':<12} {'OUTPUT $/1M':<12} {'TIER'}")
    lines.append("-" * 75)

    tiers = {
        "gpt-4o": "Balanced",
        "gpt-4o-mini": "Budget",
        "gpt-4-turbo": "Premium",
        "gpt-3.5-turbo": "Budget",
        "claude-opus-4": "Premium",
        "claude-sonnet-4": "Balanced",
        "claude-3.5-sonnet": "Balanced",
        "claude-3.5-haiku": "Budget",
        "gemini-2.5-pro-preview": "Balanced",
        "gemini-2.0-flash": "Budget",
    }

    for model, (inp, out) in sorted(MODEL_PRICING.items()):
        if "/" in model and not model.startswith("open") and not model.startswith("anthr") and not model.startswith("goog"):
            continue  # Skip provider-prefixed duplicates for cleaner table
        tier = tiers.get(model, "—")
        lines.append(f"  {model:<33} ${inp:<11.2f} ${out:<11.2f} {tier}")

    return "\n".join(lines)
