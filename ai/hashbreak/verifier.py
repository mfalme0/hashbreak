"""
CPU↔GPU Verification Harness.

Creates comprehensive verification tests for HASHBREAK implementations.
"""

import typer
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ai.providers import complete_structured
from ai.prompts.shared import get_model_for_task
from ai.schema import VerificationReport
from ai.prompts.hashbreak import VERIFICATION_HARNESS_PROMPT

app = typer.Typer(help="Create and run verification harness")
console = Console()


@app.command()
def generate(
    cpu_file: Path = typer.Option(Path("experiment01.py"), "--cpu", help="CPU implementation file"),
    gpu_file: Path = typer.Option(Path("experiment01_cuda.py"), "--gpu", help="GPU implementation file"),
    output: Path = typer.Option(Path("verification"), "--output", help="Output directory"),
    model: str = typer.Option(None, "--model", help="Model to use"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show prompt without calling API"),
):
    """Generate verification harness code."""
    
    cpu_source = cpu_file.read_text() if cpu_file.exists() else "# File not found"
    gpu_source = gpu_file.read_text() if gpu_file.exists() else "# File not found"
    
    prompt = VERIFICATION_HARNESS_PROMPT + f"""

CPU IMPLEMENTATION (experiment01.py):
```python
{cpu_source[:5000]}
```

GPU IMPLEMENTATION (experiment01_cuda.py):
```python
{gpu_source[:5000]}
```
"""
    
    if dry_run:
        console.print(Panel(f"Prompt length: {len(prompt)} chars", title="Verification Harness Prompt"))
        return
    
    selected_model = model or get_model_for_task("verification_harness")
    
    console.print(f"[cyan]Generating verification harness with {selected_model}...[/cyan]")
    
    try:
        # We'll generate the test file directly since it's code
        from ai.providers import complete
        
        test_code = complete(
            prompt=prompt + "\n\nOUTPUT: Complete pytest test file (test_verification.py) with all verification levels.",
            model=selected_model,
            system="You are a software verification engineer. Output ONLY the Python test file code.",
            temperature=0.2,
        )
        
        output.mkdir(parents=True, exist_ok=True)
        test_path = output / "test_verification.py"
        test_path.write_text(test_code.content)
        
        console.print(f"[green]✓ Verification harness: {test_path}[/green]")
        console.print(f"[dim]Cost: ${test_code.cost_usd:.4f}[/dim]")
        
        # Also generate a runner script
        runner = '''#!/usr/bin/env python3
"""
Verification Test Runner for HASHBREAK.
Runs CPU↔GPU equivalence tests.
"""
import subprocess
import sys

def run_tests():
    """Run verification tests with pytest."""
    result = subprocess.run([
        sys.executable, "-m", "pytest",
        "test_verification.py",
        "-v",
        "--tb=short",
        "-x",  # Stop on first failure
    ], cwd=__import__("pathlib").Path(__file__).parent)
    return result.returncode

if __name__ == "__main__":
    sys.exit(run_tests())
'''
        runner_path = output / "run_verification.py"
        runner_path.write_text(runner)
        console.print(f"[dim]Runner: {runner_path}[/dim]")
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def run(
    test_file: Path = typer.Option(Path("verification/test_verification.py"), "--file", help="Test file to run"),
    verbose: bool = typer.Option(False, "--verbose", help="Verbose output"),
):
    """Run verification tests."""
    import subprocess
    import sys
    
    if not test_file.exists():
        console.print(f"[red]Test file not found: {test_file}[/red]")
        console.print("[yellow]Run 'generate' first to create the harness[/yellow]")
        raise typer.Exit(1)
    
    console.print(f"[cyan]Running verification tests from {test_file}...[/cyan]")
    
    cmd = [sys.executable, "-m", "pytest", str(test_file)]
    if verbose:
        cmd.append("-vv")
    else:
        cmd.append("-v")
    
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        console.print("[green]✓ All verification tests passed[/green]")
    else:
        console.print("[red]✗ Verification tests failed[/red]")
    
    raise typer.Exit(result.returncode)


@app.command()
def quick_check(
    rounds: int = typer.Option(8, "--rounds", help="SHA-256 rounds"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
):
    """Quick CPU↔GPU equivalence check for a single configuration."""
    import subprocess
    import json
    
    console.print(f"[cyan]Quick check: {rounds} rounds, seed={seed}[/cyan]")
    
    # Run CPU
    cpu_result = subprocess.run([
        "python", "experiment01.py",
        "--rounds", str(rounds),
        "--bits", "12",
        "--trials", "1",
        "--seed", str(seed),
        "--output-dir", "temp_cpu"
    ], capture_output=True, text=True, cwd=".")
    
    # Run GPU (sequential mode)
    gpu_result = subprocess.run([
        "python", "experiment01_cuda.py",
        "--rounds", str(rounds),
        "--bits", "12",
        "--trials", "1",
        "--seed", str(seed),
        "--mode", "sequential",
        "--output-dir", "temp_gpu"
    ], capture_output=True, text=True, cwd=".")
    
    # Parse results
    def parse_output(output: str) -> dict:
        import re
        attempts_match = re.search(r'Trial\s+1/\s*1:\s+(\d+)\s+attempts', output)
        hash_match = re.search(r'hash_hex":\s*"([^"]+)"', output)
        return {
            "attempts": int(attempts_match.group(1)) if attempts_match else None,
            "hash": hash_match.group(1) if hash_match else None,
        }
    
    cpu_data = parse_output(cpu_result.stdout)
    gpu_data = parse_output(gpu_result.stdout)
    
    table = Table(title="Quick Verification Check")
    table.add_column("Metric", style="cyan")
    table.add_column("CPU", justify="right")
    table.add_column("GPU", justify="right")
    table.add_column("Match", justify="center")
    
    for key in ["attempts", "hash"]:
        cpu_val = cpu_data.get(key)
        gpu_val = gpu_data.get(key)
        match = "✓" if cpu_val == gpu_val else "✗"
        table.add_row(key, str(cpu_val), str(gpu_val), match)
    
    console.print(table)
    
    if cpu_data["attempts"] == gpu_data["attempts"] and cpu_data["hash"] == gpu_data["hash"]:
        console.print("[green]✓ CPU and GPU outputs match[/green]")
    else:
        console.print("[red]✗ Mismatch detected[/red]")
        if cpu_result.stderr:
            console.print(f"[dim]CPU stderr: {cpu_result.stderr[:200]}[/dim]")
        if gpu_result.stderr:
            console.print(f"[dim]GPU stderr: {gpu_result.stderr[:200]}[/dim]")


if __name__ == "__main__":
    app()