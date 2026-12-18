"""
Pathway Expander.

Expands pathway.yaml into detailed session-by-session plans.
"""

import typer
from pathlib import Path
from typing import Optional
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree

from ai.providers import complete_structured
from ai.prompts.shared import get_model_for_task
from ai.schema import PathwayPlan, PathwayModule
from ai.prompts.curriculum import PATHWAY_EXPANDER_PROMPT, format_prompt

app = typer.Typer(help="Expand pathway.yaml to detailed session plans")
console = Console()


def load_pathway(pathway: str) -> dict:
    """Load pathway.yaml."""
    pathway_file = Path(f"Curriculum/pathways/{pathway}/pathway.yaml")
    if not pathway_file.exists():
        raise FileNotFoundError(f"Pathway file not found: {pathway_file}")
    
    with open(pathway_file) as f:
        return yaml.safe_load(f)


@app.command()
def expand(
    pathway: str = typer.Argument(..., help="Pathway name (e.g., scratch)"),
    module: str = typer.Option(None, "--module", help="Specific module to expand (default: all)"),
    output: Path = typer.Option(Path("expanded_pathways"), "--output", help="Output directory"),
    model: str = typer.Option(None, "--model", help="Model to use"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show prompt without calling API"),
):
    """Expand pathway.yaml into detailed session plans."""
    
    pathway_data = load_pathway(pathway)
    
    modules_to_expand = []
    if module:
        for m in pathway_data.get("modules", []):
            if m["id"] == module:
                modules_to_expand.append(m)
                break
        if not modules_to_expand:
            console.print(f"[red]Module not found: {module}[/red]")
            raise typer.Exit(1)
    else:
        modules_to_expand = pathway_data.get("modules", [])
    
    for mod in modules_to_expand:
        console.print(f"\n[cyan]Expanding {pathway}/{mod['id']}...[/cyan]")
        expand_module(pathway, mod, output, model, dry_run)


def expand_module(pathway: str, module: dict, output_dir: Path, model: str = None, dry_run: bool = False):
    """Expand a single module."""
    
    # Build prompt
    prompt = format_prompt(PATHWAY_EXPANDER_PROMPT, {
        "pathway": pathway,
        "module_id": module["id"],
        "module_title": module["title"],
        "module_description": module.get("description", ""),
        "duration_weeks": module.get("duration_weeks", 4),
        "sessions": module.get("sessions", 8),
        "learning_outcomes": "\n".join(f"- {o}" for o in module.get("learning_outcomes", [])),
        "prerequisites": "\n".join(f"- {p}" for p in module.get("prerequisites", [])),
    })
    
    if dry_run:
        console.print(Panel(f"Prompt length: {len(prompt)} chars", title=f"Pathway Expansion: {module['id']}"))
        return
    
    selected_model = model or get_model_for_task("pathway_expansion")
    
    console.print(f"[dim]Using {selected_model}...[/dim]")
    
    try:
        # Generate expanded plan
        from ai.providers import complete
        
        response = complete(
            prompt=prompt + "\n\nOUTPUT: Detailed session plan in markdown format with all sections.",
            model=selected_model,
            system="You are a curriculum architect. Output detailed session plans in markdown.",
            temperature=0.5,
        )
        
        # Save
        module_dir = output_dir / pathway / module["id"]
        module_dir.mkdir(parents=True, exist_ok=True)
        
        plan_path = module_dir / "session_plan.md"
        plan_path.write_text(response.content)
        
        console.print(f"[green]✓ Session plan: {plan_path}[/green]")
        console.print(f"[dim]Cost: ${response.cost_usd:.4f}[/dim]")
        
        # Also save as structured JSON for programmatic use
        json_path = module_dir / "session_plan.json"
        json_path.write_text(json.dumps({
            "pathway": pathway,
            "module": module["id"],
            "sessions": parse_sessions_from_markdown(response.content),
        }, indent=2))
        
    except Exception as e:
        console.print(f"[red]Error expanding {module['id']}: {e}[/red]")


def parse_sessions_from_markdown(markdown: str) -> List[dict]:
    """Parse session plan markdown into structured data (simplified)."""
    sessions = []
    current_session = None
    
    for line in markdown.split("\n"):
        if line.startswith("## Session ") or line.startswith("### Session "):
            if current_session:
                sessions.append(current_session)
            current_session = {
                "title": line.lstrip("# ").strip(),
                "objectives": [],
                "activities": [],
                "homework": "",
                "resources": [],
            }
        elif current_session and line.startswith("- **Objective**:"):
            current_session["objectives"].append(line.replace("- **Objective**:", "").strip())
        elif current_session and line.startswith("- **Activity**:"):
            current_session["activities"].append(line.replace("- **Activity**:", "").strip())
    
    if current_session:
        sessions.append(current_session)
    
    return sessions


@app.command()
def list_modules(pathway: str = typer.Argument(..., help="Pathway name")):
    """List modules in a pathway."""
    
    pathway_data = load_pathway(pathway)
    
    table = Table(title=f"Modules in {pathway}")
    table.add_column("Module ID", style="cyan")
    table.add_column("Title")
    table.add_column("Weeks", justify="right")
    table.add_column("Sessions", justify="right")
    table.add_column("Prerequisites")
    
    for module in pathway_data.get("modules", []):
        table.add_row(
            module["id"],
            module["title"],
            str(module.get("duration_weeks", "")),
            str(module.get("sessions", "")),
            ", ".join(module.get("prerequisites", [])) or "None",
        )
    
    console.print(table)


@app.command()
def validate(
    pathway: str = typer.Argument(..., help="Pathway name"),
):
    """Validate pathway.yaml structure."""
    
    pathway_data = load_pathway(pathway)
    
    # Check required fields
    required = ["pathway", "age_band", "title", "description", "duration_months", "total_sessions", "modules"]
    for field in required:
        if field not in pathway_data:
            console.print(f"[red]Missing required field: {field}[/red]")
        else:
            console.print(f"[green]✓ {field}: {pathway_data[field]}[/green]")
    
    # Validate modules
    console.print(f"\n[bold]Modules ({len(pathway_data.get('modules', []))}):[/bold]")
    for module in pathway_data.get("modules", []):
        console.print(f"  {module['id']}: {module['title']} ({module.get('sessions', '?')} sessions)")
        
        # Check lessons exist
        module_dir = Path(f"Curriculum/pathways/{pathway}/{module['id']}")
        if module_dir.exists():
            lessons = list(module_dir.glob("l*-*/lesson.md"))
            console.print(f"    [green]✓ {len(lessons)} lessons implemented[/green]")
        else:
            console.print(f"    [yellow]⚠ Module directory not found[/yellow]")
    
    # Check session count matches
    total_module_sessions = sum(m.get("sessions", 0) for m in pathway_data.get("modules", []))
    declared_total = pathway_data.get("total_sessions", 0)
    if total_module_sessions != declared_total:
        console.print(f"[yellow]⚠ Session count mismatch: modules sum to {total_module_sessions}, pathway declares {declared_total}[/yellow]")
    else:
        console.print(f"[green]✓ Session counts match: {total_module_sessions}[/green]")


if __name__ == "__main__":
    app()