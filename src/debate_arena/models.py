"""Model configuration and LLM call handling."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from openai import OpenAI

# Pricing per 1M tokens (input, output) in USD
# Source: provider pricing pages, updated periodically
MODEL_PRICING: dict[str, tuple[float, float]] = {
    # OpenAI
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4-turbo": (10.00, 30.00),
    "gpt-3.5-turbo": (0.50, 1.50),
    # Anthropic (via OpenRouter or direct)
    "claude-opus-4": (15.00, 75.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-3.5-sonnet": (3.00, 15.00),
    "claude-3.5-haiku": (0.80, 4.00),
    # Google
    "gemini-2.5-pro-preview": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    # OpenRouter pass-through pricing (approximate)
    "openai/gpt-4o": (2.50, 10.00),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "anthropic/claude-sonnet-4": (3.00, 15.00),
    "anthropic/claude-3.5-haiku": (0.80, 4.00),
    "google/gemini-2.0-flash": (0.10, 0.40),
    # Local / free
    "ollama/llama3": (0.0, 0.0),
    "ollama/mistral": (0.0, 0.0),
    "local": (0.0, 0.0),
}

# Default models per cost tier
CHEAP_MODEL = "openai/gpt-4o-mini"
BALANCED_MODEL = "anthropic/claude-sonnet-4"
SMART_MODEL = "anthropic/claude-sonnet-4"


@dataclass
class ModelConfig:
    """Configuration for an LLM endpoint."""
    model: str = BALANCED_MODEL
    base_url: str = "https://openrouter.ai/api/v1"
    api_key: str = ""
    temperature: float = 0.7
    max_tokens: int = 1024

    def __post_init__(self):
        if not self.api_key:
            self.api_key = (
                os.getenv("OPENROUTER_API_KEY")
                or os.getenv("OPENAI_API_KEY")
                or ""
            )
        if not self.api_key:
            raise ValueError(
                "No API key found. Set OPENROUTER_API_KEY or OPENAI_API_KEY env var, "
                "or pass --api-key."
            )

    def get_pricing(self) -> tuple[float, float]:
        """Get (input_price_per_1M, output_price_per_1M) for this model."""
        # Try exact match first, then partial match
        if self.model in MODEL_PRICING:
            return MODEL_PRICING[self.model]
        for key, pricing in MODEL_PRICING.items():
            if key in self.model or self.model in key:
                return pricing
        # Unknown model — return conservative estimate
        return (5.0, 15.0)

    def create_client(self) -> OpenAI:
        return OpenAI(base_url=self.base_url, api_key=self.api_key)


@dataclass
class TokenUsage:
    """Track token usage for cost analysis."""
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    persona: str = ""
    round_num: int = 0

    @property
    def cost(self) -> float:
        pricing = MODEL_PRICING.get(self.model, (5.0, 15.0))
        # Try partial match
        if self.model not in MODEL_PRICING:
            for key, p in MODEL_PRICING.items():
                if key in self.model or self.model in key:
                    pricing = p
                    break
        input_cost = (self.input_tokens / 1_000_000) * pricing[0]
        output_cost = (self.output_tokens / 1_000_000) * pricing[1]
        return input_cost + output_cost


def call_llm(
    client: OpenAI,
    model: str,
    messages: list[dict],
    temperature: float = 0.7,
    max_tokens: int = 1024,
) -> tuple[str, TokenUsage]:
    """Make an LLM call and return (response_text, token_usage)."""
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    text = response.choices[0].message.content or ""
    usage = TokenUsage(
        input_tokens=response.usage.prompt_tokens if response.usage else 0,
        output_tokens=response.usage.completion_tokens if response.usage else 0,
        model=model,
    )
    return text, usage
