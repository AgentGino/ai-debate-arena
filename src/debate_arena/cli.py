"""CLI entry point for AI Debate Arena."""

from __future__ import annotations

import click
import os
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .models import ModelConfig, BALANCED_MODEL, CHEAP_MODEL, SMART_MODEL
from .persona_loader import load_personas, list_available
from .engine import run_debate
from .cost import estimate_cost, model_comparison_table, format_cost_report
from .output import print_debate, save_markdown, save_json, print_banner, console


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """⚔️ AI Debate Arena — Multi-agent persona-driven debates."""
    pass


@cli.command()
@click.argument("topic")
@click.option(
    "--personas", "-p",
    default="optimist,pessimist,analyst,pragmatist",
    help="Comma-separated persona keys. Run `debate list` to see available.",
)
@click.option(
    "--rounds", "-r",
    default=3,
    type=int,
    help="Number of debate rounds (default: 3).",
)
@click.option(
    "--model", "-m",
    default=BALANCED_MODEL,
    help=f"Default model for all agents (default: {BALANCED_MODEL}).",
)
@click.option(
    "--model-optimist", default=None, help="Override model for The Optimist.",
)
@click.option(
    "--model-pessimist", default=None, help="Override model for The Pessimist.",
)
@click.option(
    "--model-analyst", default=None, help="Override model for The Analyst.",
)
@click.option(
    "--model-pragmatist", default=None, help="Override model for The Pragmatist.",
)
@click.option(
    "--base-url",
    default="https://openrouter.ai/api/v1",
    envvar="DEBATE_BASE_URL",
    help="OpenAI-compatible API base URL.",
)
@click.option(
    "--api-key",
    default=None,
    envvar="OPENROUTER_API_KEY",
    help="API key (or set OPENROUTER_API_KEY / OPENAI_API_KEY).",
)
@click.option(
    "--temperature", "-t",
    default=0.7,
    type=float,
    help="Sampling temperature (default: 0.7).",
)
@click.option(
    "--max-tokens",
    default=1024,
    type=int,
    help="Max tokens per response (default: 1024).",
)
@click.option("--save-md", default=None, help="Save debate as markdown file.")
@click.option("--save-json", default=None, help="Save debate as JSON file.")
@click.option("--no-cost", is_flag=True, help="Hide cost report.")
@click.option("--quiet", "-q", is_flag=True, help="Minimal output (conclusion only).")
@click.pass_context
def run(
    ctx, topic, personas, rounds, model, model_optimist, model_pessimist,
    model_analyst, model_pragmatist, base_url, api_key, temperature,
    max_tokens, save_md, save_json, no_cost, quiet,
):
    """Run a debate on a given TOPIC."""
    # Build model overrides dict
    model_overrides = {}
    if model_optimist:
        model_overrides["optimist"] = model_optimist
    if model_pessimist:
        model_overrides["pessimist"] = model_pessimist
    if model_analyst:
        model_overrides["analyst"] = model_analyst
    if model_pragmatist:
        model_overrides["pragmatist"] = model_pragmatist

    # Resolve API key
    resolved_key = api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
    if not resolved_key:
        console.print("[red]Error:[/red] No API key found.")
        console.print("Set OPENROUTER_API_KEY or OPENAI_API_KEY, or use --api-key.")
        sys.exit(1)

    # Parse persona list
    persona_keys = [p.strip() for p in personas.split(",")]
    available = list_available()
    for key in persona_keys:
        if key not in available:
            console.print(f"[red]Unknown persona:[/red] '{key}'")
            console.print(f"Available: {', '.join(available)}")
            sys.exit(1)

    # Load personas with model overrides
    loaded = load_personas(persona_keys, model_overrides)

    # Build config
    config = ModelConfig(
        model=model,
        base_url=base_url,
        api_key=resolved_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    if not quiet:
        print_banner()
        # Show setup info
        table = Table(title="Debate Setup", show_header=False, border_style="cyan")
        table.add_column("Key", style="bold")
        table.add_column("Value")
        table.add_row("Topic", topic)
        table.add_row("Rounds", str(rounds))
        table.add_row("Default Model", model)
        table.add_row("Personas", ", ".join(p.display for p in loaded))
        if model_overrides:
            table.add_row("Model Overrides", str(model_overrides))
        console.print(table)
        console.print()

        # Show cost estimate
        est = estimate_cost(len(loaded), rounds, model=model)
        console.print(f"[dim]Estimated cost: ~${est['est_cost_usd']:.4f} "
                      f"({est['total_calls']} LLM calls, "
                      f"~{est['est_input_tokens']:,}+{est['est_output_tokens']:,} tokens)[/dim]\n")

    # Run the debate
    result = run_debate(
        topic=topic,
        personas=loaded,
        config=config,
        num_rounds=rounds,
        verbose=not quiet,
    )

    # Output
    if quiet:
        console.print(Panel(result.conclusion, title="Conclusion", border_style="green"))
    else:
        print_debate(result, show_cost=not no_cost)

    # Save outputs
    if save_md:
        save_markdown(result, save_md)
        console.print(f"[green]Saved:[/green] {save_md}")
    if save_json:
        save_json(result, save_json)
        console.print(f"[green]Saved:[/green] {save_json}")


@cli.command("list")
def list_personas():
    """List all available personas."""
    available = list_available()
    print_banner()
    table = Table(title="Available Personas", border_style="cyan")
    table.add_column("Key", style="bold")
    table.add_column("Persona")

    from .persona_loader import load_persona
    for key in available:
        p = load_persona(key)
        table.add_row(key, p.display)

    console.print(table)
    console.print(f"\n[dim]Use comma-separated keys with --personas flag[/dim]")


@cli.command("models")
def show_models():
    """Show available models with pricing."""
    print_banner()
    console.print(model_comparison_table())
    console.print()
    console.print("[dim]Use --model to set default, --model-<persona> to override per agent.[/dim]")
    console.print("[dim]Examples:[/dim]")
    console.print("  debate run 'topic' --model openai/gpt-4o-mini")
    console.print("  debate run 'topic' --model-pessimist anthropic/claude-sonnet-4")


@cli.command("estimate")
@click.argument("topic")
@click.option("--personas", "-p", default="optimist,pessimist,analyst,pragmatist")
@click.option("--rounds", "-r", default=3, type=int)
@click.option("--model", "-m", default=BALANCED_MODEL)
def estimate(topic, personas, rounds, model):
    """Estimate cost without running a debate."""
    persona_keys = [p.strip() for p in personas.split(",")]
    est = estimate_cost(len(persona_keys), rounds, model=model)

    print_banner()
    table = Table(title="Cost Estimate", border_style="yellow")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Topic", topic)
    table.add_row("Personas", str(len(persona_keys)))
    table.add_row("Rounds", str(rounds))
    table.add_row("Model", model)
    table.add_row("Total LLM Calls", str(est["total_calls"]))
    table.add_row("Est. Input Tokens", f"{est['est_input_tokens']:,}")
    table.add_row("Est. Output Tokens", f"{est['est_output_tokens']:,}")
    table.add_row("Est. Cost", f"${est['est_cost_usd']:.4f}")
    console.print(table)


if __name__ == "__main__":
    cli()
