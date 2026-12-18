"""
Consistency Checker.

Validates cross-lesson consistency for curriculum modules.
"""

import typer
from pathlib import Path
from typing import Optional, List
import yaml
import json
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree

from ai.providers import complete
from ai.prompts.shared import get_model_for_task
from ai.prompts.curriculum import CONSISTENCY_CHECKER_PROMPT, format_prompt
from ai.schema import LessonPlan, validate_curriculum_consistency

app = typer.Typer(help="Check curriculum consistency across lessons")
console = Console()


def load_module_lessons(module_dir: Path) -> List[dict]:
    """Load all lessons in a module."""
    lessons = []
    
    for lesson_dir in sorted(module_dir.iterdir()):
        if lesson_dir.is_dir() and lesson_dir.name.startswith("l"):
            lesson_data = {"id": lesson_dir.name, "path": lesson_dir}
            
            # Load lesson.md
            lesson_md = lesson_dir / "lesson.md"
            if lesson_md.exists():
                lesson_data["markdown"] = lesson_md.read_text()
            
            # Load activities.yaml
            activities_yaml = lesson_dir / "activities.yaml"
            if activities_yaml.exists():
                lesson_data["activities"] = yaml.safe_load(activities_yaml.read_text())
            
            # Load quiz.yaml
            quiz_yaml = lesson_dir / "quiz.yaml"
            if quiz_yaml.exists():
                lesson_data["quiz"] = yaml.safe_load(quiz_yaml.read_text())
            
            # Load tutor.md
            tutor_md = lesson_dir / "tutor.md"
            if tutor_md.exists():
                lesson_data["tutor"] = tutor_md.read_text()
            
            lessons.append(lesson_data)
    
    return lessons


def extract_lesson_metadata(lesson_data: dict) -> dict:
    """Extract structured metadata from lesson files."""
    meta = {
        "id": lesson_data["id"],
        "title": "",
        "objectives": [],
        "vocabulary": [],
        "prerequisites": [],
        "standards": [],
        "duration": 0,
        "activities": [],
        "quiz_questions": [],
    }
    
    # Parse markdown for metadata
    md = lesson_data.get("markdown", "")
    for line in md.split("\n"):
        line = line.strip()
        if line.startswith("# ") and not meta["title"]:
            meta["title"] = line[2:].strip()
        elif line.startswith("## Learning Objectives"):
            continue  # Next lines are objectives
        elif line and (line[0].isdigit() or line.startswith("- ")) and meta["title"]:
            # Could be objective
            if "objective" in md.lower().split("##")[1].split("##")[0] if "##" in md else False:
                meta["objectives"].append(line.lstrip("0123456789.- "))
        elif "**" in line and len(line) < 80:
            # Vocabulary
            import re
            terms = re.findall(r'\*\*(.+?)\*\*', line)
            meta["vocabulary"].extend(terms)
    
    # Activities
    acts = lesson_data.get("activities", {})
    for a in acts.get("activities", []):
        meta["activities"].append({
            "title": a.get("title", ""),
            "type": a.get("type", ""),
            "duration": a.get("duration_minutes", 0),
        })
    
    # Quiz
    quiz = lesson_data.get("quiz", {})
    for q in quiz.get("quiz", []):
        meta["quiz_questions"].append({
            "question": q.get("question", ""),
            "type": q.get("type", ""),
            "bloom": q.get("bloom_level", ""),
        })
    
    return meta


@app.command()
def check(
    module_dir: Path = typer.Argument(..., help="Path to module directory (e.g., Curriculum/pathways/scratch/m01-foundations)"),
    output: Path = typer.Option(None, "--output", help="Output report file"),
    use_ai: bool = typer.Option(True, "--ai/--no-ai", help="Use AI for deep consistency check"),
    model: str = typer.Option(None, "--model", help="Model for AI check"),
):
    """Check consistency across all lessons in a module."""
    
    if not module_dir.exists():
        console.print(f"[red]Module directory not found: {module_dir}[/red]")
        raise typer.Exit(1)
    
    lessons = load_module_lessons(module_dir)
    
    if not lessons:
        console.print(f"[yellow]No lessons found in {module_dir}[/yellow]")
        raise typer.Exit(0)
    
    console.print(f"[cyan]Checking {len(lessons)} lessons in {module_dir.name}...[/cyan]")
    
    # Extract metadata
    metadata = [extract_lesson_metadata(l) for l in lessons]
    
    # Run structural checks
    issues = run_structural_checks(metadata)
    
    # Run AI deep check if requested
    ai_issues = []
    if use_ai:
        console.print("[dim]Running AI consistency analysis...[/dim]")
        ai_issues = run_ai_consistency_check(metadata, model)
        issues.extend(ai_issues)
    
    # Display results
    display_results(module_dir.name, issues)
    
    # Save report
    if output:
        report = {
            "module": module_dir.name,
            "lessons_checked": len(lessons),
            "total_issues": len(issues),
            "issues": issues,
        }
        output.write_text(json.dumps(report, indent=2))
        console.print(f"[green]Report saved: {output}[/green]")


def run_structural_checks(metadata: List[dict]) -> List[dict]:
    """Run structural consistency checks."""
    issues = []
    
    # 1. Vocabulary progression
    all_vocab = set()
    for i, lesson in enumerate(metadata):
        new_vocab = set(lesson["vocabulary"]) - all_vocab
        if not new_vocab and i > 0:
            issues.append({
                "severity": "warning",
                "category": "vocabulary",
                "lesson": lesson["id"],
                "message": "No new vocabulary introduced in this lesson",
                "details": f"Lesson {i+1} of {len(metadata)}",
            })
        all_vocab.update(lesson["vocabulary"])
    
    # 2. Prerequisite chain
    covered_concepts = set()
    for i, lesson in enumerate(metadata):
        for prereq in lesson["prerequisites"]:
            if prereq not in covered_concepts:
                issues.append({
                    "severity": "error",
                    "category": "prerequisites",
                    "lesson": lesson["id"],
                    "message": f"Prerequisite '{prereq}' not covered in previous lessons",
                    "details": f"Needed by lesson {i+1}, not found in lessons 1-{i}",
                })
        # Add this lesson's objectives to covered
        covered_concepts.update(lesson["objectives"])
        covered_concepts.update(lesson["vocabulary"])
    
    # 3. Activity coverage
    for lesson in metadata:
        if not lesson["activities"]:
            issues.append({
                "severity": "warning",
                "category": "activities",
                "lesson": lesson["id"],
                "message": "No activities defined",
                "details": "Each lesson should have at least 1 activity",
            })
    
    # 4. Quiz alignment
    for lesson in metadata:
        if not lesson["quiz_questions"]:
            issues.append({
                "severity": "warning",
                "category": "assessment",
                "lesson": lesson["id"],
                "message": "No quiz questions defined",
                "details": "Each lesson should have formative assessment",
            })
        else:
            # Check bloom distribution
            bloom_counts = {}
            for q in lesson["quiz_questions"]:
                bloom_counts[q["bloom"]] = bloom_counts.get(q["bloom"], 0) + 1
            
            if "analyze" not in bloom_counts and "evaluate" not in bloom_counts and "create" not in bloom_counts:
                issues.append({
                    "severity": "info",
                    "category": "bloom_distribution",
                    "lesson": lesson["id"],
                    "message": "Quiz only tests lower-order thinking (remember/understand/apply)",
                    "details": f"Bloom levels present: {list(bloom_counts.keys())}",
                })
    
    # 5. Duration consistency
    total_time = sum(a["duration"] for lesson in metadata for a in lesson["activities"])
    if total_time > 480:  # 8 hours
        issues.append({
            "severity": "warning",
            "category": "duration",
            "lesson": "module",
            "message": f"Total activity time ({total_time} min) exceeds 8-hour module limit",
            "details": "Consider reducing activity durations or splitting module",
        })
    
    return issues


def run_ai_consistency_check(metadata: List[dict], model: str = None) -> List[dict]:
    """Run AI-powered deep consistency check."""
    from ai.providers import complete
    
    # Prepare summary for AI
    summary = "MODULE CONSISTENCY ANALYSIS\n\n"
    for i, lesson in enumerate(metadata):
        summary += f"Lesson {i+1}: {lesson['id']} - {lesson['title']}\n"
        summary += f"  Objectives: {len(lesson['objectives'])}\n"
        summary += f"  Vocabulary: {', '.join(lesson['vocabulary'][:10])}\n"
        summary += f"  Prerequisites: {lesson['prerequisites']}\n"
        summary += f"  Activities: {len(lesson['activities'])}\n"
        summary += f"  Quiz questions: {len(lesson['quiz_questions'])}\n\n"
    
    prompt = CONSISTENCY_CHECKER_PROMPT + f"\n\nLESSON METADATA:\n{summary}"
    
    selected_model = model or get_model_for_task("consistency_check")
    
    try:
        response = complete(
            prompt=prompt,
            model=selected_model,
            system="You are a curriculum QA specialist. Output JSON array of issues.",
            temperature=0.3,
        )
        
        # Parse AI response
        import re
        json_match = re.search(r'\[.*\]', response.content, re.DOTALL)
        if json_match:
            ai_issues = json.loads(json_match.group())
            for issue in ai_issues:
                issue["source"] = "ai"
            return ai_issues
    except Exception as e:
        console.print(f"[yellow]AI check failed: {e}[/yellow]")
    
    return []


def display_results(module_name: str, issues: List[dict]):
    """Display consistency check results."""
    
    # Group by severity
    by_severity = {"error": [], "warning": [], "info": []}
    for issue in issues:
        by_severity[issue.get("severity", "info")].append(issue)
    
    # Summary
    console.print(f"\n[bold]Consistency Check: {module_name}[/bold]")
    console.print(f"  Errors:   {len(by_severity['error'])}")
    console.print(f"  Warnings: {len(by_severity['warning'])}")
    console.print(f"  Info:     {len(by_severity['info'])}")
    
    # Detail tables
    for severity in ["error", "warning", "info"]:
        if by_severity[severity]:
            color = "red" if severity == "error" else ("yellow" if severity == "warning" else "blue")
            table = Table(title=f"[{color}]{severity.upper()}S[/{color}]")
            table.add_column("Lesson", style="cyan")
            table.add_column("Category", style="magenta")
            table.add_column("Message")
            table.add_column("Details", style="dim")
            
            for issue in by_severity[severity]:
                table.add_row(
                    issue.get("lesson", "N/A"),
                    issue.get("category", "general"),
                    issue.get("message", ""),
                    issue.get("details", ""),
                )
            
            console.print(table)


@app.command()
def check_pathway(
    pathway: str = typer.Argument(..., help="Pathway name (e.g., scratch)"),
    output: Path = typer.Option(None, "--output", help="Output report file"),
):
    """Check consistency across all modules in a pathway."""
    
    pathway_dir = Path(f"Curriculum/pathways/{pathway}")
    if not pathway_dir.exists():
        console.print(f"[red]Pathway not found: {pathway_dir}[/red]")
        raise typer.Exit(1)
    
    all_issues = []
    
    for module_dir in sorted(pathway_dir.iterdir()):
        if module_dir.is_dir() and module_dir.name.startswith("m"):
            console.print(f"\n[cyan]Checking {module_dir.name}...[/cyan]")
            lessons = load_module_lessons(module_dir)
            if lessons:
                metadata = [extract_lesson_metadata(l) for l in lessons]
                issues = run_structural_checks(metadata)
                for issue in issues:
                    issue["module"] = module_dir.name
                all_issues.extend(issues)
    
    # Summary
    console.print(f"\n[bold]Pathway Consistency: {pathway}[/bold]")
    console.print(f"Total issues: {len(all_issues)}")
    
    by_module = {}
    for issue in all_issues:
        mod = issue.get("module", "unknown")
        by_module[mod] = by_module.get(mod, 0) + 1
    
    for mod, count in sorted(by_module.items()):
        console.print(f"  {mod}: {count} issues")
    
    if output:
        report = {
            "pathway": pathway,
            "total_issues": len(all_issues),
            "issues": all_issues,
        }
        output.write_text(json.dumps(report, indent=2))
        console.print(f"[green]Report saved: {output}[/green]")


if __name__ == "__main__":
    app()