"""Persona loading and management."""

from __future__ import annotations

import yaml
from dataclasses import dataclass
from pathlib import Path

PERSONAS_DIR = Path(__file__).parent / "personas"


@dataclass
class Persona:
    """A debate persona with name, emoji, and system prompt."""
    key: str
    name: str
    emoji: str
    system_prompt: str
    model: str = ""  # Override model for this persona (empty = use default)

    @property
    def display(self) -> str:
        return f"{self.emoji} {self.name}"


def load_persona(key: str, model_override: str = "") -> Persona:
    """Load a persona from its YAML file."""
    path = PERSONAS_DIR / f"{key}.yaml"
    if not path.exists():
        available = list_available()
        raise ValueError(
            f"Unknown persona '{key}'. Available: {', '.join(available)}"
        )
    with open(path) as f:
        data = yaml.safe_load(f)
    return Persona(
        key=key,
        name=data["name"],
        emoji=data["emoji"],
        system_prompt=data["system_prompt"].strip(),
        model=model_override,
    )


def list_available() -> list[str]:
    """List all available persona keys."""
    return sorted(p.stem for p in PERSONAS_DIR.glob("*.yaml"))


def load_personas(
    keys: list[str],
    model_overrides: dict[str, str] | None = None,
) -> list[Persona]:
    """Load multiple personas with optional per-persona model overrides."""
    overrides = model_overrides or {}
    return [load_persona(k, overrides.get(k, "")) for k in keys]
