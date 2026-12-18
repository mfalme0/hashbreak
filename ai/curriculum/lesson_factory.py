"""
Lesson Factory - Generate complete lessons from pathway specifications.

Creates all four lesson files: lesson.md, activities.yaml, quiz.yaml, tutor.md
"""

import typer
from pathlib import Path
from typing import Optional, List
import yaml
import json
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from ai.providers import complete_structured, complete
from ai.prompts.shared import get_model_for_task
from ai.schema import LessonPlan, LessonComponent, Activity, QuizQuestion, TutorGuide
from ai.prompts.curriculum import (
    LESSON_GENERATOR_PROMPT, TUTOR_GUIDE_PROMPT, QUIZ_GENERATOR_PROMPT,
    build_lesson_context, format_prompt, AGE_BAND_INFO, PATHWAY_INFO
)

app = typer.Typer(help="Generate complete lessons from pathway specs")
console = Console()


def load_pathway_context(pathway: str, module_id: str, lesson_id: str) -> dict:
    """Load context from pathway.yaml and existing lessons."""
    pathway_file = Path(f"Curriculum/pathways/{pathway}/pathway.yaml")
    context = {
        "pathway_yaml": "",
        "previous_lessons": [],
        "module_info": {},
    }
    
    if pathway_file.exists():
        with open(pathway_file) as f:
            pathway_data = yaml.safe_load(f)
        context["pathway_yaml"] = yaml.dump(pathway_data)
        
        # Find module info
        for module in pathway_data.get("modules", []):
            if module.get("id") == module_id:
                context["module_info"] = module
                break
    
    # Load previous lesson in same module
    module_dir = Path(f"Curriculum/pathways/{pathway}/{module_id}")
    if module_dir.exists():
        lessons = sorted(module_dir.glob("l*-*/lesson.md"))
        for lesson_file in lessons:
            lid = lesson_file.parent.name
            if lid < lesson_id:
                context["previous_lessons"].append({
                    "id": lid,
                    "content": lesson_file.read_text()[:2000],
                })
    
    return context


@app.command()
def generate(
    pathway: str = typer.Option(..., "--pathway", help="Pathway: scratch, python, web, game_dev_advanced, ai_foundations, mobile_apps, roblox"),
    module: str = typer.Option(..., "--module", help="Module ID (e.g., m01-foundations)"),
    lesson: str = typer.Option(..., "--lesson", help="Lesson ID (e.g., l02-variables)"),
    title: str = typer.Option("", "--title", help="Lesson title (optional, auto-generated if empty)"),
    age_band: str = typer.Option(None, "--age-band", help="Age band (auto-detected from pathway)"),
    output: Path = typer.Option(Path("Curriculum"), "--output", help="Output root directory"),
    model: str = typer.Option(None, "--model", help="Model to use"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show prompt without calling API"),
    force: bool = typer.Option(False, "--force", help="Overwrite existing files"),
):
    """Generate complete lesson (4 files) from pathway specification."""
    
    # Auto-detect age band from pathway
    if age_band is None:
        pathway_lower = pathway.lower()
        if pathway_lower in ["scratch"]:
            age_band = "junior_coders"
        elif pathway_lower in ["python", "web", "roblox"]:
            age_band = "future_developers"
        elif pathway_lower in ["game_dev_advanced", "ai_foundations", "mobile_apps"]:
            age_band = "tech_innovators"
        else:
            age_band = "future_developers"
    
    # Build context
    context = load_pathway_context(pathway, module, lesson)
    base_context = build_lesson_context(age_band, pathway, module, lesson)
    base_context.update({
        "pathway_yaml": context.get("pathway_yaml", ""),
        "previous_lessons": context.get("previous_lessons", []),
        "module_info": context.get("module_info", {}),
        "module_title": context.get("module_info", {}).get("title", module) if context.get("module_info") else module,
        "lesson_title": title or lesson.replace("l", "Lesson ").replace("-", " ").title(),
    })
    context = base_context
    
    # Format main prompt
    prompt = format_prompt(LESSON_GENERATOR_PROMPT, context)
    
    # Add pathway YAML context
    if context.get("pathway_yaml"):
        prompt += f"\n\nPATHWAY SPECIFICATION:\n```yaml\n{context['pathway_yaml']}\n```"
    
    if context.get("previous_lessons"):
        prompt += "\n\nPREVIOUS LESSONS (for continuity):\n"
        for pl in context["previous_lessons"][-2:]:  # Last 2 lessons
            prompt += f"\n--- {pl['id']} ---\n{pl['content']}\n"
    
    if dry_run:
        console.print(Panel(f"Prompt length: {len(prompt)} chars", title=f"Lesson Generation: {pathway}/{module}/{lesson}"))
        console.print(f"[dim]Context: age_band={age_band}, pathway={pathway}[/dim]")
        return
    
    selected_model = model or get_model_for_task("lesson_generation")
    
    console.print(f"[cyan]Generating lesson {lesson} for {pathway}/{module} using {selected_model}...[/cyan]")
    
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            # Step 1: Generate LessonPlan
            task1 = progress.add_task("Generating lesson plan...", total=None)
            lesson_plan = complete_structured(
                prompt=prompt,
                response_model=LessonPlan,
                model=selected_model,
                system="You are a curriculum designer. Output ONLY valid JSON matching the LessonPlan schema.",
                temperature=0.5,
            )
            progress.update(task1, completed=True)
            
            # Step 2: Generate quiz separately for better quality
            task2 = progress.add_task("Generating quiz questions...", total=None)
            quiz_prompt = format_prompt(
                QUIZ_GENERATOR_PROMPT,
                {**context, "learning_objectives": "\n".join(f"- {obj}" for obj in lesson_plan.learning_objectives)}
            )
            quiz_questions = complete_structured(
                prompt=quiz_prompt,
                response_model=List[QuizQuestion],
                model=get_model_for_task("quiz_generation"),
                system="You are an assessment designer. Output ONLY valid JSON array of QuizQuestion objects.",
                temperature=0.4,
            )
            lesson_plan.quiz = quiz_questions
            progress.update(task2, completed=True)
            
            # Step 3: Generate tutor guide
            task3 = progress.add_task("Generating tutor guide...", total=None)
            tutor_prompt = format_prompt(TUTOR_GUIDE_PROMPT, {
                **context,
                "lesson_plan_json": lesson_plan.model_dump_json(indent=2),
            })
            tutor_guide = complete_structured(
                prompt=tutor_prompt,
                response_model=TutorGuide,
                model=get_model_for_task("tutor_guide"),
                system="You are an experienced tutor. Output ONLY valid JSON matching the TutorGuide schema.",
                temperature=0.5,
            )
            progress.update(task3, completed=True)
        
        # Write files
        lesson_dir = output / "pathways" / pathway / module / lesson
        if lesson_dir.exists() and not force:
            console.print(f"[yellow]Directory exists: {lesson_dir}. Use --force to overwrite.[/yellow]")
            raise typer.Exit(1)
        
        lesson_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. lesson.md
        lesson_md = generate_lesson_markdown(lesson_plan)
        (lesson_dir / "lesson.md").write_text(lesson_md)
        
        # 2. activities.yaml
        activities_yaml = generate_activities_yaml(lesson_plan)
        (lesson_dir / "activities.yaml").write_text(activities_yaml)
        
        # 3. quiz.yaml
        quiz_yaml = generate_quiz_yaml(lesson_plan)
        (lesson_dir / "quiz.yaml").write_text(quiz_yaml)
        
        # 4. tutor.md
        tutor_md = generate_tutor_markdown(tutor_guide)
        (lesson_dir / "tutor.md").write_text(tutor_md)
        
        console.print(f"[green]✓ Lesson generated: {lesson_dir}[/green]")
        console.print(f"  [dim]lesson.md ({len(lesson_md)} chars)[/dim]")
        console.print(f"  [dim]activities.yaml ({len(activities_yaml)} chars)[/dim]")
        console.print(f"  [dim]quiz.yaml ({len(quiz_yaml)} chars)[/dim]")
        console.print(f"  [dim]tutor.md ({len(tutor_md)} chars)[/dim]")
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        import traceback
        traceback.print_exc()
        raise typer.Exit(1)


def generate_lesson_markdown(plan: LessonPlan) -> str:
    """Generate lesson.md from LessonPlan."""
    md = f"""# {plan.title}

**Pathway:** {plan.pathway.value} | **Module:** {plan.module} | **Lesson:** {plan.lesson}
**Age Band:** {plan.age_band.value} | **Duration:** {plan.duration_minutes} minutes
**Status:** {plan.status}

---

## Learning Objectives

"""
    for i, obj in enumerate(plan.learning_objectives, 1):
        md += f"{i}. {obj}\n"
    
    md += f"""

## Prerequisites

"""
    for prereq in plan.prerequisites:
        md += f"- {prereq}\n"
    
    if not plan.prerequisites:
        md += "None.\n"
    
    md += f"""

## Vocabulary

"""
    for term in plan.vocabulary:
        md += f"- **{term}**\n"
    
    if not plan.vocabulary:
        md += "No new vocabulary.\n"
    
    # Core sections
    for component in LessonComponent:
        content = getattr(plan, component.value, "")
        if content:
            md += f"""

## {component.value.replace('_', ' ').title()}

{content}

"""
    
    # Standards alignment
    if plan.standards_alignment:
        md += """

## Standards Alignment

"""
        for std in plan.standards_alignment:
            md += f"- {std}\n"
    
    return md


def generate_activities_yaml(plan: LessonPlan) -> str:
    """Generate activities.yaml from LessonPlan."""
    data = {
        "activities": [
            {
                "type": a.type.value,
                "title": a.title,
                "description": a.description,
                "duration_minutes": a.duration_minutes,
                "materials": a.materials,
                "differentiation": a.differentiation,
                "learning_objectives": a.learning_objectives,
            }
            for a in plan.activities
        ]
    }
    return yaml.dump(data, sort_keys=False, default_flow_style=False)


def generate_quiz_yaml(plan: LessonPlan) -> str:
    """Generate quiz.yaml from LessonPlan."""
    data = {
        "quiz": [
            {
                "question": q.question,
                "type": q.type.value,
                "options": q.options,
                "correct_answer": q.correct_answer,
                "explanation": q.explanation,
                "bloom_level": q.bloom_level.value,
                "difficulty": q.difficulty,
            }
            for q in plan.quiz
        ]
    }
    return yaml.dump(data, sort_keys=False, default_flow_style=False)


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
    
    md += f"""

### Prerequisites Check
"""
    for prereq in guide.lesson_plan.prerequisites:
        md += f"- [ ] {prereq}\n"
    
    # Answer keys
    md += """

## Answer Keys

### Quiz Answers

"""
    for i, q in enumerate(guide.lesson_plan.quiz, 1):
        answer = guide.answer_key.get(str(i), guide.answer_key.get(q.question[:50], "See explanation"))
        md += f"**Q{i}.** {q.question}\n\n**Answer:** {answer}\n\n**Explanation:** {q.explanation}\n\n"
    
    # Marking rubric
    if guide.marking_rubric:
        md += """

## Marking Rubrics

"""
        for activity, rubric in guide.marking_rubric.items():
            md += f"### {activity}\n\n"
            for criterion, levels in rubric.items():
                md += f"**{criterion}:**\n"
                for level, desc in levels.items():
                    md += f"- {level}: {desc}\n"
                md += "\n"
    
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
    
    # Troubleshooting
    if guide.troubleshooting:
        md += """

## Troubleshooting

"""
    for issue in guide.troubleshooting:
        md += f"- **{issue.get('issue', 'Issue')}:** {issue.get('solution', 'No solution documented')}\n"
    
    # Extensions
    if guide.extension_activities:
        md += """

## Extension Activities

"""
    for ext in guide.extension_activities:
        md += f"- {ext}\n"
    
    return md


@app.command()
def list_pathways():
    """List available pathways and their modules."""
    pathways_dir = Path("Curriculum/pathways")
    if not pathways_dir.exists():
        console.print("[red]Curriculum/pathways not found[/red]")
        return
    
    for pathway_dir in sorted(pathways_dir.iterdir()):
        if pathway_dir.is_dir():
            pathway_file = pathway_dir / "pathway.yaml"
            if pathway_file.exists():
                with open(pathway_file) as f:
                    data = yaml.safe_load(f)
                console.print(f"\n[bold]{data.get('pathway', pathway_dir.name)}[/bold] ({data.get('age_band', 'unknown')})")
                console.print(f"  {data.get('description', '')}")
                for module in data.get("modules", []):
                    console.print(f"  - {module['id']}: {module['title']} ({module.get('sessions', '?')} sessions)")


if __name__ == "__main__":
    app()