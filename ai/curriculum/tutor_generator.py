"""
Tutor Guide Generator.

Generates comprehensive tutor guides from existing lesson content.
"""

import typer
from pathlib import Path
from typing import Optional
import yaml
from rich.console import Console
from rich.panel import Panel

from ai.providers import complete_structured
from ai.prompts.shared import get_model_for_task
from ai.schema import LessonPlan, TutorGuide, Activity, QuizQuestion
from ai.prompts.curriculum import TUTOR_GUIDE_PROMPT, format_prompt, build_lesson_context

app = typer.Typer(help="Generate tutor guides from lesson content")
console = Console()


def load_lesson_files(lesson_dir: Path) -> dict:
    """Load all lesson files from directory."""
    files = {}
    for fname in ["lesson.md", "activities.yaml", "quiz.yaml"]:
        fpath = lesson_dir / fname
        if fpath.exists():
            files[fname] = fpath.read_text()
    return files


def parse_lesson_plan(files: dict) -> LessonPlan:
    """Parse lesson files into LessonPlan (simplified)."""
    # This is a simplified parser - in practice you'd parse markdown/YAML properly
    # For now, create a minimal plan from available data
    activities = []
    if "activities.yaml" in files:
        data = yaml.safe_load(files["activities.yaml"])
        for a in data.get("activities", []):
            activities.append(Activity(**a))
    
    quiz = []
    if "quiz.yaml" in files:
        data = yaml.safe_load(files["quiz.yaml"])
        for q in data.get("quiz", []):
            quiz.append(QuizQuestion(**q))
    
    # Extract basic info from lesson.md
    lesson_md = files.get("lesson.md", "")
    
    return LessonPlan(
        pathway="scratch",  # Would parse from path
        module="m01-foundations",
        lesson="l01-what-is-scratch",
        title="Generated Lesson",
        age_band="junior_coders",
        learning_objectives=["Objective 1", "Objective 2"],
        introduction=lesson_md[:1000] if lesson_md else "",
        teaching="",
        activities=activities,
        quiz=quiz,
    )


@app.command()
def generate(
    lesson_dir: Path = typer.Argument(..., help="Path to lesson directory (containing lesson.md, activities.yaml, quiz.yaml)"),
    output: Path = typer.Option(None, "--output", help="Output file (default: tutor.md in lesson dir)"),
    model: str = typer.Option(None, "--model", help="Model to use"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show prompt without calling API"),
):
    """Generate tutor.md from existing lesson files."""
    
    if not lesson_dir.exists():
        console.print(f"[red]Directory not found: {lesson_dir}[/red]")
        raise typer.Exit(1)
    
    files = load_lesson_files(lesson_dir)
    
    if not files:
        console.print(f"[red]No lesson files found in {lesson_dir}[/red]")
        raise typer.Exit(1)
    
    lesson_plan = parse_lesson_plan(files)
    
    prompt = format_prompt(TUTOR_GUIDE_PROMPT, {
        "lesson_plan_json": lesson_plan.model_dump_json(indent=2),
    })
    
    if dry_run:
        console.print(Panel(f"Prompt length: {len(prompt)} chars", title="Tutor Guide Generation"))
        return
    
    selected_model = model or get_model_for_task("tutor_guide")
    
    console.print(f"[cyan]Generating tutor guide with {selected_model}...[/cyan]")
    
    try:
        tutor_guide = complete_structured(
            prompt=prompt,
            response_model=TutorGuide,
            model=selected_model,
            system="You are an experienced tutor. Output ONLY valid JSON matching the TutorGuide schema.",
            temperature=0.5,
        )
        
        # Generate markdown
        tutor_md = generate_tutor_markdown(tutor_guide)
        
        if output is None:
            output = lesson_dir / "tutor.md"
        
        output.write_text(tutor_md)
        console.print(f"[green]✓ Tutor guide saved: {output}[/green]")
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


def generate_tutor_markdown(guide: TutorGuide) -> str:
    """Generate tutor.md from TutorGuide."""
    md = f"""# Tutor Guide: {guide.lesson_plan.title}

**Pathway:** {guide.lesson_plan.pathway.value} | **Module:** {guide.lesson_plan.module} | **Lesson:** {guide.lesson_plan.lesson}

---

## Lesson Overview

This lesson covers {', '.join(guide.lesson_plan.learning_objectives[:3])}...

### Timing Guide

| Section | Minutes | Notes |
|---------|---------|-------|
"""
    for section, minutes in guide.timing_guide.items():
        md += f"| {section.replace('_', ' ').title()} | {minutes} | |\n"
    
    # Answer keys
    md += """

## Answer Keys

### Quiz Answers

"""
    for i, q in enumerate(guide.lesson_plan.quiz, 1):
        answer = guide.answer_key.get(str(i), guide.answer_key.get(q.question[:50], "See explanation"))
        md += f"**Q{i}.** {q.question}\n\n**Answer:** {answer}\n\n**Explanation:** {q.explanation}\n\n"
    
    # Common misconceptions
    if guide.common_misconceptions:
        md += """

## Common Misconceptions

"""
    for i, misc in enumerate(guide.common_misconceptions, 1):
        md += f"{i}. **{misc}**\n   - *Diagnosis:* {guide.differentiation_strategies.get(f'diagnose_{i}', 'Observe student work')}\n   - *Remediation:* {guide.differentiation_strategies.get(f'remediate_{i}', 'Re-teach with concrete example')}\n\n"
    
    # Differentiation
    if guide.differentiation_strategies:
        md += """

## Differentiation Strategies

"""
    for key, strategy in guide.differentiation_strategies.items():
        if not key.startswith("diagnose_") and not key.startswith("remediate_"):
            md += f"- **{key.replace('_', ' ').title()}:** {strategy}\n"
    
    return md


if __name__ == "__main__":
    app()