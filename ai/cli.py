"""
Main CLI Entry Point for AI Leverage Tools.

Unified command interface for both HASHBREAK and Curriculum tracks.
"""

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

app = typer.Typer(
    name="ai",
    help="AI Leverage Tools for Project HASHBREAK + Curriculum",
    add_completion=False,
)
console = Console()


# Import subcommands
from ai.hashbreak import differential, correlation, cuda_optimizer, reporter, verifier
from ai.curriculum import lesson_factory, tutor_generator, quiz_generator, consistency, pathway_expander


# Add subcommand groups
app.add_typer(differential.app, name="differential", help="Differential analysis experiments")
app.add_typer(correlation.app, name="correlation", help="Bit correlation studies")
app.add_typer(cuda_optimizer.app, name="cuda", help="CUDA kernel optimization")
app.add_typer(reporter.app, name="report", help="Experiment report generation")
app.add_typer(verifier.app, name="verify", help="CPU/GPU verification")

app.add_typer(lesson_factory.app, name="lesson", help="Lesson generation from pathway specs")
app.add_typer(tutor_generator.app, name="tutor", help="Tutor guide generation")
app.add_typer(quiz_generator.app, name="quiz", help="Quiz generation and validation")
app.add_typer(consistency.app, name="consistency", help="Cross-lesson consistency checking")
app.add_typer(pathway_expander.app, name="pathway", help="Pathway expansion and validation")


@app.command()
def version():
    """Show version information."""
    from ai import __version__
    console.print(f"AI Leverage Tools v{__version__}")


@app.command()
def cost():
    """Show API cost summary."""
    from ai.providers import get_cost_summary
    summary = get_cost_summary()
    
    table = Table(title="API Cost Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    
    table.add_row("Daily Cost", f"${summary['daily_cost']:.4f} / ${summary['daily_limit']:.2f}")
    table.add_row("Monthly Cost", f"${summary['monthly_cost']:.4f} / ${summary['monthly_limit']:.2f}")
    table.add_row("Total Requests", str(summary['total_requests']))
    
    console.print(table)


@app.command()
def models(
    provider: str = typer.Option("openrouter", "--provider", help="Provider to list models for"),
):
    """List available models for a provider."""
    from ai.providers import list_models
    
    models = list_models(provider)
    if models:
        table = Table(title=f"Models: {provider}")
        table.add_column("Model ID", style="cyan")
        for model in models[:50]:  # Limit display
            table.add_row(model)
        console.print(table)
        if len(models) > 50:
            console.print(f"[dim]... and {len(models) - 50} more[/dim]")
    else:
        console.print(f"[yellow]No model listing available for {provider}[/yellow]")


@app.command()
def init(
    force: bool = typer.Option(False, "--force", help="Overwrite existing config"),
):
    """Initialize AI tools configuration."""
    from pathlib import Path
    
    env_example = Path(".env.example")
    env_file = Path(".env")
    
    if env_file.exists() and not force:
        console.print("[yellow].env already exists. Use --force to overwrite.[/yellow]")
        return
    
    if env_example.exists():
        env_file.write_text(env_example.read_text())
        console.print("[green]✓ Created .env from .env.example[/green]")
        console.print("[dim]Edit .env to add your API keys[/dim]")
    else:
        console.print("[red].env.example not found[/red]")
    
    # Create directory structure
    dirs = [
        "experiments",
        "optimizations",
        "verification",
        "expanded_pathways",
        "reports",
    ]
    for d in dirs:
        Path(d).mkdir(exist_ok=True)
    
    console.print("[green]✓ Created output directories[/green]")
    console.print("\nNext steps:")
    console.print("  1. Edit .env with your API keys")
    console.print("  2. Run: python -m ai --help")
    console.print("  3. Try: python -m ai lesson generate --pathway scratch --module m01-foundations --lesson l02-variables")


@app.command()
def demo():
    """Run a quick demo of both tracks."""
    console.print(Panel(
        "[bold]AI Leverage Tools Demo[/bold]\n\n"
        "HASHBREAK Track:\n"
        "  ai differential generate --rounds 8 --dry-run\n"
        "  ai differential generate --rounds 8 --model nvidia/nemotron-3-ultra --dry-run\n"
        "  ai cuda analyze experiment01_cuda.py --dry-run\n"
        "  ai report generate experiments/*.json\n"
        "  ai verify quick-check --rounds 8\n\n"
        "Curriculum Track:\n"
        "  ai lesson list-pathways\n"
        "  ai lesson generate --pathway scratch --module m01-foundations --lesson l02-variables --dry-run\n"
        "  ai quiz generate Curriculum/pathways/scratch/m01-foundations/l01-what-is-scratch\n"
        "  ai consistency check Curriculum/pathways/scratch/m01-foundations\n"
        "  ai pathway expand scratch\n\n"
        "Providers:\n"
        "  --provider openrouter  (default, 100+ models)\n"
        "  --provider anthropic   (Claude models)\n"
        "  --provider openai      (GPT models)\n"
        "  --provider nvidia      (Nemotron models - free preview)\n"
        "  Model examples: nvidia/nemotron-3-ultra, nvidia/nemotron-4-340b\n",
        title="Available Commands",
    ))


if __name__ == "__main__":
    app()