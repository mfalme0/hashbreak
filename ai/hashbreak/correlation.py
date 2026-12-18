"""
Bit Correlation Study Generator.

Generates experiments for analyzing bit-level correlations in reduced-round SHA-256.
"""

import typer
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax

from ai.providers import complete_structured
from ai.prompts.shared import get_model_for_task
from ai.schema import ExperimentDesign
from ai.prompts.hashbreak import BIT_CORRELATION_PROMPT

app = typer.Typer(help="Generate bit correlation experiments")
console = Console()


def build_correlation_prompt(rounds: int) -> str:
    """Build prompt for correlation study generation."""
    return BIT_CORRELATION_PROMPT.format(rounds=rounds)


@app.command()
def generate(
    rounds: int = typer.Option(8, "--rounds", help="SHA-256 rounds (8, 16, 32, 64)"),
    output: Path = typer.Option(Path("experiments"), "--output", help="Output directory"),
    model: str = typer.Option(None, "--model", help="Model to use (default: auto-select)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show prompt without calling API"),
):
    """Generate bit correlation experiment module."""
    
    if rounds not in [8, 16, 32, 64]:
        console.print(f"[red]Error: rounds must be 8, 16, 32, or 64[/red]")
        raise typer.Exit(1)
    
    prompt = build_correlation_prompt(rounds)
    
    if dry_run:
        console.print(Panel(Syntax(prompt, "text"), title=f"Bit Correlation Prompt (rounds={rounds})"))
        return
    
    selected_model = model or get_model_for_task("bit_correlation")
    
    console.print(f"[cyan]Generating correlation study for {rounds} rounds using {selected_model}...[/cyan]")
    
    try:
        design = complete_structured(
            prompt=prompt,
            response_model=ExperimentDesign,
            model=selected_model,
            system="You are a cryptographic researcher. Output ONLY valid JSON matching the ExperimentDesign schema.",
        )
        
        output.mkdir(parents=True, exist_ok=True)
        module_name = f"experiment03_correlation_r{rounds}.py"
        module_path = output / module_name
        
        module_path.write_text(design.python_module)
        
        console.print(f"[green]✓ Generated: {module_path}[/green]")
        console.print(f"[dim]Experiment: {design.name}[/dim]")
        console.print(f"[dim]Estimated runtime: {design.estimated_runtime_hours}h[/dim]")
        
        meta_path = output / f"{module_name}.meta.json"
        meta_path.write_text(design.model_dump_json(indent=2))
        console.print(f"[dim]Metadata saved: {meta_path}[/dim]")
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()