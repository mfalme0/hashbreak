"""
Differential Analysis Experiment Generator.

Generates complete experiment modules for differential cryptanalysis of reduced-round SHA-256.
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
from ai.prompts.hashbreak import DIFFERENTIAL_ANALYSIS_PROMPT

app = typer.Typer(help="Generate differential analysis experiments")
console = Console()


def build_differential_prompt(rounds: int, diff_type: str = "single_bit", weight: int = 1, trials: int = 100) -> str:
    """Build prompt for differential analysis generation."""
    return DIFFERENTIAL_ANALYSIS_PROMPT.format(
        rounds=rounds,
        diff_type=diff_type,
        weight=weight,
        trials=trials,
    )


@app.command()
def generate(
    rounds: int = typer.Option(8, "--rounds", help="SHA-256 rounds (8, 16, 32, 64)"),
    diff_type: str = typer.Option("single_bit", "--diff-type", help="Difference type: single_bit, multi_bit, rotational"),
    weight: int = typer.Option(1, "--weight", help="Hamming weight for multi-bit differences"),
    output: Path = typer.Option(Path("experiments"), "--output", help="Output directory"),
    model: str = typer.Option(None, "--model", help="Model to use (default: auto-select)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show prompt without calling API"),
):
    """Generate differential analysis experiment module."""
    
    if rounds not in [8, 16, 32, 64]:
        console.print(f"[red]Error: rounds must be 8, 16, 32, or 64[/red]")
        raise typer.Exit(1)
    
    prompt = build_differential_prompt(rounds, diff_type, weight)
    
    if dry_run:
        console.print(Panel(Syntax(prompt, "text"), title=f"Differential Analysis Prompt (rounds={rounds})"))
        return
    
    selected_model = model or get_model_for_task("differential_analysis")
    
    console.print(f"[cyan]Generating differential analysis for {rounds} rounds using {selected_model}...[/cyan]")
    
    try:
        design = complete_structured(
            prompt=prompt,
            response_model=ExperimentDesign,
            model=selected_model,
            system="You are a cryptographic researcher. Output ONLY valid JSON matching the ExperimentDesign schema.",
        )
        
        # Save generated module
        output.mkdir(parents=True, exist_ok=True)
        module_name = f"experiment02_differential_r{rounds}_{diff_type}_w{weight}.py"
        module_path = output / module_name
        
        module_path.write_text(design.python_module)
        
        console.print(f"[green]✓ Generated: {module_path}[/green]")
        console.print(f"[dim]Experiment: {design.name}[/dim]")
        console.print(f"[dim]Hypothesis: {design.hypothesis[:100]}...[/dim]")
        console.print(f"[dim]Estimated runtime: {design.estimated_runtime_hours}h[/dim]")
        
        # Also save design metadata
        meta_path = output / f"{module_name}.meta.json"
        meta_path.write_text(design.model_dump_json(indent=2))
        console.print(f"[dim]Metadata saved: {meta_path}[/dim]")
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def list_templates():
    """List available differential analysis templates."""
    templates = [
        {"rounds": 8, "diff_type": "single_bit", "weight": 1, "desc": "Single-bit flip, fastest"},
        {"rounds": 8, "diff_type": "multi_bit", "weight": 2, "desc": "2-bit differences"},
        {"rounds": 8, "diff_type": "multi_bit", "weight": 3, "desc": "3-bit differences"},
        {"rounds": 8, "diff_type": "rotational", "weight": 1, "desc": "Rotational by 1 bit"},
        {"rounds": 16, "diff_type": "single_bit", "weight": 1, "desc": "16-round single-bit"},
        {"rounds": 16, "diff_type": "rotational", "weight": 7, "desc": "16-round rotational (7 bits)"},
        {"rounds": 32, "diff_type": "single_bit", "weight": 1, "desc": "32-round baseline"},
        {"rounds": 64, "diff_type": "single_bit", "weight": 1, "desc": "Full SHA-256 control"},
    ]
    
    console.print("\n[bold]Available Templates:[/bold]")
    for t in templates:
        console.print(f"  rounds={t['rounds']:2d}  diff_type={t['diff_type']:12s}  weight={t['weight']}  - {t['desc']}")


if __name__ == "__main__":
    app()