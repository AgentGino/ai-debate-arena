"""Output formatting — terminal, markdown, JSON."""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table

from .engine import DebateResult
from .cost import format_cost_report

console = Console()


def print_banner():
    console.print()
    console.print("[bold cyan]⚔️  AI DEBATE ARENA[/bold cyan]", justify="center")
    console.print("[dim]Multi-agent persona-driven debates[/dim]\n", justify="center")


def print_debate(result: DebateResult, show_cost: bool = True):
    """Print debate results to terminal with rich formatting."""
    print_banner()

    # Topic
    console.print(Panel(
        result.topic,
        title="[bold]Topic[/bold]",
        border_style="cyan",
    ))
    console.print()

    # Arguments by round
    for round_num in range(1, result.rounds + 1):
        console.print(f"[bold yellow]━━━ ROUND {round_num} ━━━[/bold yellow]\n")
        round_args = [a for a in result.arguments if a.round_num == round_num]
        for arg in round_args:
            console.print(Panel(
                arg.content,
                title=f"[bold]{arg.persona.display}[/bold]",
                border_style="white",
                padding=(1, 2),
            ))
            console.print()

    # Conclusion
    console.print("[bold green]━━━ JUDGE'S CONCLUSION ━━━[/bold green]\n")
    console.print(Panel(
        result.conclusion,
        title="[bold]⚖️  The Verdict[/bold]",
        border_style="green",
        padding=(1, 2),
    ))

    # Cost report
    if show_cost:
        console.print()
        report = format_cost_report(result.token_usages)
        console.print(Panel(
            report,
            title="[bold]💰 Cost Analysis[/bold]",
            border_style="yellow",
        ))


def save_markdown(result: DebateResult, path: str):
    """Save debate as markdown file."""
    lines = []
    lines.append(f"# Debate: {result.topic}\n")
    lines.append(f"**Personas:** {', '.join(p.display for p in result.personas)}\n")
    lines.append(f"**Rounds:** {result.rounds}\n")
    lines.append("---\n")

    for round_num in range(1, result.rounds + 1):
        lines.append(f"## Round {round_num}\n")
        round_args = [a for a in result.arguments if a.round_num == round_num]
        for arg in round_args:
            lines.append(f"### {arg.persona.display}\n")
            lines.append(f"{arg.content}\n")

    lines.append("## Conclusion\n")
    lines.append(f"{result.conclusion}\n")

    lines.append("---\n")
    lines.append("## Cost Analysis\n")
    lines.append(f"- **Total tokens:** {result.total_input_tokens:,} in / {result.total_output_tokens:,} out\n")
    lines.append(f"- **Total cost:** ${result.total_cost:.4f}\n")

    Path(path).write_text("\n".join(lines))


def save_json(result: DebateResult, path: str):
    """Save debate as JSON file."""
    data = {
        "topic": result.topic,
        "rounds": result.rounds,
        "personas": [{"key": p.key, "name": p.name, "emoji": p.emoji} for p in result.personas],
        "arguments": [
            {
                "persona": a.persona.key,
                "name": a.persona.display,
                "round": a.round_num,
                "content": a.content,
            }
            for a in result.arguments
        ],
        "conclusion": result.conclusion,
        "cost": {
            "total_input_tokens": result.total_input_tokens,
            "total_output_tokens": result.total_output_tokens,
            "total_cost_usd": round(result.total_cost, 4),
            "breakdown": [
                {
                    "persona": u.persona,
                    "model": u.model,
                    "round": u.round_num,
                    "input_tokens": u.input_tokens,
                    "output_tokens": u.output_tokens,
                    "cost_usd": round(u.cost, 6),
                }
                for u in result.token_usages
            ],
        },
    }
    Path(path).write_text(json.dumps(data, indent=2))
