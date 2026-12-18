"""
Experiment Report Generator.

Generates publication-ready reports from experiment JSON logs.
"""

import typer
from pathlib import Path
from typing import Optional, List
import json
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table

from ai.providers import complete
from ai.prompts.shared import get_model_for_task
from ai.prompts.hashbreak import EXPERIMENT_REPORT_PROMPT

app = typer.Typer(help="Generate experiment reports")
console = Console()


def load_experiment_results(paths: List[Path]) -> List[dict]:
    """Load multiple experiment JSON files."""
    results = []
    for path in paths:
        if path.exists():
            with open(path) as f:
                data = json.load(f)
                data["_source_file"] = str(path)
                results.append(data)
    return results


def format_results_summary(results: List[dict]) -> str:
    """Format results for prompt context."""
    lines = []
    for r in results:
        lines.append(f"File: {r.get('_source_file', 'unknown')}")
        lines.append(f"  Rounds: {r.get('rounds')}")
        lines.append(f"  Prefix bits: {r.get('prefix_bits')}")
        lines.append(f"  Trials: {r.get('trials')}")
        lines.append(f"  Expected attempts: {r.get('expected_attempts'):,}")
        lines.append(f"  Avg attempts: {r.get('avg_attempts'):,.1f}")
        lines.append(f"  Ratio to expected: {r.get('ratio_to_expected'):.4f}")
        lines.append(f"  Hashes/sec: {r.get('hashes_per_second'):,.0f}")
        lines.append(f"  Total time: {r.get('total_time_seconds'):.2f}s")
        
        # Trial details
        trials = r.get('trial_results', [])
        if trials:
            attempts = [t['attempts'] for t in trials if t.get('success')]
            if attempts:
                lines.append(f"  Successful trials: {len(attempts)}/{len(trials)}")
                lines.append(f"  Min/Max attempts: {min(attempts):,}/{max(attempts):,}")
        lines.append("")
    return "\n".join(lines)


@app.command()
def generate(
    input_files: List[Path] = typer.Argument(..., help="Experiment JSON files"),
    format: str = typer.Option("markdown", "--format", help="Output format: markdown, latex, html"),
    output: Path = typer.Option(None, "--output", help="Output file"),
    model: str = typer.Option(None, "--model", help="Model to use"),
    include_raw: bool = typer.Option(False, "--include-raw", help="Include raw data tables"),
):
    """Generate report from experiment results."""
    
    if not input_files:
        console.print("[red]Error: No input files provided[/red]")
        raise typer.Exit(1)
    
    results = load_experiment_results(input_files)
    
    if not results:
        console.print("[red]Error: No valid experiment files found[/red]")
        raise typer.Exit(1)
    
    # Build prompt with results
    summary = format_results_summary(results)
    prompt = EXPERIMENT_REPORT_PROMPT + f"\n\nEXPERIMENT RESULTS:\n{summary}\n\nFORMAT: {format.upper()}"
    
    selected_model = model or get_model_for_task("experiment_report")
    
    console.print(f"[cyan]Generating {format} report from {len(results)} experiment(s) using {selected_model}...[/cyan]")
    
    try:
        report = complete(
            prompt=prompt,
            model=selected_model,
            system="You are a scientific technical writer. Output the report in the requested format only.",
            temperature=0.3,
        )
        
        # Determine output path
        if output is None:
            stem = input_files[0].stem.replace("hashbreak_exp01_", "report_")
            output = Path(f"{stem}.{format if format != 'markdown' else 'md'}")
        
        output.write_text(report.content)
        console.print(f"[green]✓ Report saved: {output}[/green]")
        console.print(f"[dim]Cost: ${report.cost_usd:.4f} | Tokens: {report.usage.get('total_tokens', 0)}[/dim]")
        
        # Display preview
        preview = report.content[:2000] + ("..." if len(report.content) > 2000 else "")
        console.print(Panel(Markdown(preview) if format == "markdown" else preview, title="Report Preview"))
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def compare(
    input_files: List[Path] = typer.Argument(..., help="Experiment JSON files to compare"),
    output: Path = typer.Option(None, "--output", help="Output file"),
):
    """Generate comparison table from multiple experiments."""
    
    results = load_experiment_results(input_files)
    
    table = Table(title="Experiment Comparison")
    table.add_column("Variant", style="cyan")
    table.add_column("Rounds", justify="right")
    table.add_column("Bits", justify="right")
    table.add_column("Trials", justify="right")
    table.add_column("Expected", justify="right")
    table.add_column("Avg Attempts", justify="right")
    table.add_column("Ratio", justify="right")
    table.add_column("H/s", justify="right")
    table.add_column("Time (s)", justify="right")
    table.add_column("Interpretation", style="green")
    
    for r in results:
        ratio = r.get('ratio_to_expected', 0)
        if ratio < 0.9:
            interp = "[!] Fewer than expected"
        elif ratio > 1.1:
            interp = "[!] More than expected"
        else:
            interp = "[OK] Consistent with random"
        
        table.add_row(
            Path(r.get('_source_file', '')).stem,
            str(r.get('rounds', '')),
            str(r.get('prefix_bits', '')),
            str(r.get('trials', '')),
            f"{r.get('expected_attempts', 0):,}",
            f"{r.get('avg_attempts', 0):,.1f}",
            f"{ratio:.4f}",
            f"{r.get('hashes_per_second', 0):,.0f}",
            f"{r.get('total_time_seconds', 0):.2f}",
            interp,
        )
    
    console.print(table)
    
    if output:
        # Save as CSV
        import csv
        with open(output, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["variant", "rounds", "bits", "trials", "expected", "avg_attempts", 
                           "ratio", "hashes_per_sec", "time_seconds", "interpretation"])
            for r in results:
                ratio = r.get('ratio_to_expected', 0)
                if ratio < 0.9:
                    interp = "fewer"
                elif ratio > 1.1:
                    interp = "more"
                else:
                    interp = "consistent"
                writer.writerow([
                    Path(r.get('_source_file', '')).stem,
                    r.get('rounds'), r.get('prefix_bits'), r.get('trials'),
                    r.get('expected_attempts'), r.get('avg_attempts'), ratio,
                    r.get('hashes_per_second'), r.get('total_time_seconds'), interp
                ])
        console.print(f"[green]CSV saved: {output}[/green]")


if __name__ == "__main__":
    app()