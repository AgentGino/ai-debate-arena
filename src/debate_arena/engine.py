"""Debate engine — orchestrates multi-round agent debates."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from openai import OpenAI

from .models import ModelConfig, TokenUsage, call_llm
from .persona_loader import Persona


@dataclass
class DebateArgument:
    """A single argument made by a persona."""
    persona: Persona
    content: str
    round_num: int


@dataclass
class DebateResult:
    """Full result of a debate."""
    topic: str
    arguments: list[DebateArgument]
    conclusion: str
    token_usages: list[TokenUsage]
    rounds: int
    personas: list[Persona]

    @property
    def total_cost(self) -> float:
        return sum(u.cost for u in self.token_usages)

    @property
    def total_input_tokens(self) -> int:
        return sum(u.input_tokens for u in self.token_usages)

    @property
    def total_output_tokens(self) -> int:
        return sum(u.output_tokens for u in self.token_usages)


def _build_debate_context(
    topic: str,
    arguments: list[DebateArgument],
    current_round: int,
) -> str:
    """Build the context string from previous arguments."""
    if not arguments:
        return f"TOPIC: {topic}\n\nNo arguments have been made yet. Give your initial perspective."

    parts = [f"TOPIC: {topic}\n"]
    parts.append("Previous arguments in this debate:\n")

    for arg in arguments:
        parts.append(f"--- {arg.persona.display} (Round {arg.round_num}) ---")
        parts.append(arg.content)
        parts.append("")

    parts.append(
        f"\nNow it's Round {current_round}. Respond to the arguments above. "
        "You may agree, disagree, build on points, or raise new angles. "
        "Reference other participants by name when responding to them."
    )
    return "\n".join(parts)


def run_debate(
    topic: str,
    personas: list[Persona],
    config: ModelConfig,
    num_rounds: int = 3,
    verbose: bool = False,
) -> DebateResult:
    """Run a full debate with multiple rounds and a judge conclusion."""
    client = config.create_client()
    all_arguments: list[DebateArgument] = []
    all_usages: list[TokenUsage] = []

    for round_num in range(1, num_rounds + 1):
        if verbose:
            print(f"\n{'='*60}")
            print(f"  ROUND {round_num}")
            print(f"{'='*60}\n")

        for persona in personas:
            context = _build_debate_context(topic, all_arguments, round_num)
            model = persona.model or config.model

            messages = [
                {"role": "system", "content": persona.system_prompt},
                {"role": "user", "content": context},
            ]

            response_text, usage = call_llm(
                client=client,
                model=model,
                messages=messages,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
            )
            usage.persona = persona.key
            usage.round_num = round_num
            all_usages.append(usage)

            arg = DebateArgument(
                persona=persona,
                content=response_text,
                round_num=round_num,
            )
            all_arguments.append(arg)

            if verbose:
                print(f"{persona.display}:")
                print(f"{response_text}\n")

    # Judge phase
    if verbose:
        print(f"\n{'='*60}")
        print(f"  JUDGE'S CONCLUSION")
        print(f"{'='*60}\n")

    judge_context = _build_judge_context(topic, all_arguments, num_rounds)
    judge_messages = [
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": judge_context},
    ]

    conclusion, judge_usage = call_llm(
        client=client,
        model=config.model,
        messages=judge_messages,
        temperature=0.3,  # Lower temp for more focused conclusion
        max_tokens=1500,
    )
    judge_usage.persona = "judge"
    judge_usage.round_num = 0
    all_usages.append(judge_usage)

    return DebateResult(
        topic=topic,
        arguments=all_arguments,
        conclusion=conclusion,
        token_usages=all_usages,
        rounds=num_rounds,
        personas=personas,
    )


def _build_judge_context(
    topic: str,
    arguments: list[DebateArgument],
    num_rounds: int,
) -> str:
    """Build context for the judge agent."""
    parts = [f"TOPIC: {topic}\n"]
    parts.append("Full debate transcript:\n")

    for round_num in range(1, num_rounds + 1):
        parts.append(f"\n{'='*40}")
        parts.append(f"ROUND {round_num}")
        parts.append(f"{'='*40}\n")
        round_args = [a for a in arguments if a.round_num == round_num]
        for arg in round_args:
            parts.append(f"--- {arg.persona.display} ---")
            parts.append(arg.content)
            parts.append("")

    return "\n".join(parts)


JUDGE_PROMPT = """You are the Judge — a neutral, rigorous moderator of a multi-agent debate.

Your job:
1. Identify the KEY POINTS OF AGREEMENT across all participants
2. Identify the KEY POINTS OF DISAGREEMENT and what's at stake in each
3. Note any PERSPECTIVE SHIFTS — did any agent change their stance during the debate?
4. Produce a FINAL RECOMMENDATION that's actionable and specific

Format your response as:

## Points of Agreement
- ...

## Points of Disagreement
- ...

## Key Tradeoffs Identified
- ...

## Final Recommendation
[Your clear, actionable recommendation here — 2-4 paragraphs]

## Confidence Level
[High/Medium/Low] — [brief justification]

Be concise, decisive, and practical. The reader needs a usable conclusion, not a summary of a summary."""
