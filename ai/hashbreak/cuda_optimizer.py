"""
CUDA Kernel Optimizer.

Analyzes and optimizes SHA-256 search kernels for RTX 3050.
"""

import typer
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.markdown import Markdown

from ai.providers import complete_structured
from ai.prompts.shared import get_model_for_task
from ai.schema import KernelOptimization
from ai.prompts.hashbreak import CUDA_OPTIMIZATION_PROMPT

app = typer.Typer(help="Analyze and optimize CUDA kernels")
console = Console()


def load_kernel_source(path: Path) -> str:
    """Load CUDA kernel source from file."""
    if path.suffix == ".py":
        # Extract kernel string from Python file
        content = path.read_text()
        # Find SHA256_KERNEL string
        import re
        match = re.search(r'SHA256_KERNEL\s*=\s*r?\'\'\'(.*?)\'\'\'', content, re.DOTALL)
        if match:
            return match.group(1)
        # Try double quotes
        match = re.search(r'SHA256_KERNEL\s*=\s*r?"""(.*?)"""', content, re.DOTALL)
        if match:
            return match.group(1)
    return path.read_text()


@app.command()
def analyze(
    kernel_file: Path = typer.Argument(..., help="Path to CUDA kernel file (.cu or .py)"),
    target_throughput: float = typer.Option(500_000_000, "--target", help="Target hashes/sec"),
    output: Path = typer.Option(Path("optimizations"), "--output", help="Output directory"),
    model: str = typer.Option(None, "--model", help="Model to use"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show prompt without calling API"),
):
    """Analyze CUDA kernel and suggest optimizations."""
    
    if not kernel_file.exists():
        console.print(f"[red]Error: File not found: {kernel_file}[/red]")
        raise typer.Exit(1)
    
    kernel_source = load_kernel_source(kernel_file)
    
    prompt = CUDA_OPTIMIZATION_PROMPT + f"\n\nKERNEL SOURCE:\n```cuda\n{kernel_source}\n```\n\nTARGET THROUGHPUT: {target_throughput:,.0f} hashes/sec"
    
    if dry_run:
        console.print(Panel(Syntax(prompt[:3000] + "...", "text"), title="CUDA Optimization Prompt (truncated)"))
        return
    
    selected_model = model or get_model_for_task("cuda_optimization")
    
    console.print(f"[cyan]Analyzing kernel with {selected_model}...[/cyan]")
    
    try:
        optimization = complete_structured(
            prompt=prompt,
            response_model=KernelOptimization,
            model=selected_model,
            system="You are a CUDA optimization expert. Output ONLY valid JSON matching the KernelOptimization schema.",
        )
        
        output.mkdir(parents=True, exist_ok=True)
        
        # Save optimization report
        report_path = output / f"{kernel_file.stem}_optimization.md"
        report = f"""# CUDA Kernel Optimization Report

**Kernel:** {optimization.kernel_name}
**Current Throughput:** {optimization.current_throughput:,.0f} H/s
**Target Throughput:** {target_throughput:,.0f} H/s
**Expected Speedup:** {optimization.expected_speedup:.1f}x
**Projected Throughput:** {optimization.current_throughput * optimization.expected_speedup:,.0f} H/s

## Occupancy Analysis
{optimization.occupancy_analysis}

## Register Pressure
{optimization.register_pressure}

## Memory Coalescing
{optimization.memory_coalescing}

## Warp Divergence
{optimization.warp_divergence}

## Shared Memory Usage
{optimization.shared_memory_usage} bytes

## Suggested Changes
"""
        for i, change in enumerate(optimization.suggested_changes, 1):
            report += f"{i}. {change}\n"
        
        report += f"\n## Code Diff\n```diff\n{optimization.code_diff}\n```\n"
        
        report_path.write_text(report)
        console.print(f"[green]✓ Report saved: {report_path}[/green]")
        
        # Save structured data
        meta_path = output / f"{kernel_file.stem}_optimization.json"
        meta_path.write_text(optimization.model_dump_json(indent=2))
        console.print(f"[dim]Metadata: {meta_path}[/dim]")
        
        # Display summary
        console.print(Panel(Markdown(report[:2000] + "..."), title="Optimization Summary"))
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def apply(
    kernel_file: Path = typer.Argument(..., help="Path to kernel file"),
    optimization_file: Path = typer.Argument(..., help="Path to optimization JSON"),
    output: Path = typer.Option(None, "--output", help="Output file (default: overwrite)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show diff without applying"),
):
    """Apply optimization diff to kernel file."""
    import json
    import difflib
    
    optimization = KernelOptimization.model_validate_json(optimization_file.read_text())
    original = kernel_file.read_text()
    
    # Parse unified diff
    diff_lines = optimization.code_diff.splitlines(keepends=True)
    patched = list(difflib.unified_diff(original.splitlines(keepends=True), diff_lines))
    
    # Actually apply - simplified for demo
    console.print("[yellow]Diff application not fully implemented. Manual review recommended.[/yellow]")
    console.print(f"Would apply {len(optimization.suggested_changes)} changes to {kernel_file}")
    
    if not dry_run and output:
        output.write_text(original)  # Placeholder
        console.print(f"[green]Written to {output}[/green]")


if __name__ == "__main__":
    app()