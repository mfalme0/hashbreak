"""
Quiz Generator.

Generates Bloom's taxonomy-aligned quiz questions from lesson content.
"""

import typer
from pathlib import Path
from typing import Optional, List
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ai.providers import complete_structured
from ai.prompts.shared import get_model_for_task
from ai.schema import QuizQuestion, LessonPlan
from ai.prompts.curriculum import QUIZ_GENERATOR_PROMPT, format_prompt, build_lesson_context

app = typer.Typer(help="Generate quiz questions from lesson content")
console = Console()


def load_lesson_content(lesson_dir: Path) -> dict:
    """Load lesson content for quiz generation."""
    content = {"objectives": [], "vocabulary": [], "key_concepts": []}
    
    # Load lesson.md
    lesson_md = lesson_dir / "lesson.md"
    if lesson_md.exists():
        text = lesson_md.read_text()
        # Extract objectives (simple heuristic)
        for line in text.split("\n"):
            if line.strip().startswith(("1.", "2.", "3.", "4.", "5.")) and "objective" in text.lower():
                content["objectives"].append(line.strip())
            if "**" in line and len(line) < 100:
                # Might be vocabulary
                import re
                terms = re.findall(r'\*\*(.+?)\*\*', line)
                content["vocabulary"].extend(terms)
        content["full_text"] = text[:5000]
    
    # Load activities
    activities_yaml = lesson_dir / "activities.yaml"
    if activities_yaml.exists():
        data = yaml.safe_load(activities_yaml.read_text())
        for a in data.get("activities", []):
            content["key_concepts"].append(a.get("title", ""))
    
    return content


@app.command()
def generate(
    lesson_dir: Path = typer.Argument(..., help="Path to lesson directory"),
    num_questions: int = typer.Option(8, "--num", help="Number of questions to generate"),
    bloom_distribution: str = typer.Option("20,20,30,15,10,5", "--bloom", help="Bloom %: remember,understand,apply,analyze,evaluate,create"),
    output: Path = typer.Option(None, "--output", help="Output file (default: quiz.yaml in lesson dir)"),
    model: str = typer.Option(None, "--model", help="Model to use"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show prompt without calling API"),
):
    """Generate quiz.yaml from lesson content."""
    
    if not lesson_dir.exists():
        console.print(f"[red]Directory not found: {lesson_dir}[/red]")
        raise typer.Exit(1)
    
    content = load_lesson_content(lesson_dir)
    
    # Parse bloom distribution
    bloom_pcts = [int(x) for x in bloom_distribution.split(",")]
    if len(bloom_pcts) != 6 or sum(bloom_pcts) != 100:
        console.print("[red]Bloom distribution must be 6 values summing to 100[/red]")
        raise typer.Exit(1)
    
    bloom_levels = ["remember", "understand", "apply", "analyze", "evaluate", "create"]
    bloom_targets = {level: max(1, round(num_questions * pct / 100)) for level, pct in zip(bloom_levels, bloom_pcts)}
    # Adjust to exact total
    total = sum(bloom_targets.values())
    diff = num_questions - total
    for level in bloom_levels:
        if diff > 0:
            bloom_targets[level] += 1
            diff -= 1
        elif diff < 0 and bloom_targets[level] > 1:
            bloom_targets[level] -= 1
            diff += 1
    
    prompt = format_prompt(QUIZ_GENERATOR_PROMPT, {
        "learning_objectives": "\n".join(f"- {obj}" for obj in content["objectives"]),
        "vocabulary": ", ".join(content["vocabulary"]),
        "key_concepts": "\n".join(f"- {c}" for c in content["key_concepts"]),
        "lesson_text": content.get("full_text", ""),
        "num_questions": num_questions,
        "bloom_targets": bloom_targets,
    })
    
    if dry_run:
        console.print(Panel(f"Prompt length: {len(prompt)} chars", title="Quiz Generation"))
        console.print(f"Bloom targets: {bloom_targets}")
        return
    
    selected_model = model or get_model_for_task("quiz_generation")
    
    console.print(f"[cyan]Generating {num_questions} quiz questions with {selected_model}...[/cyan]")
    
    try:
        questions = complete_structured(
            prompt=prompt,
            response_model=List[QuizQuestion],
            model=selected_model,
            system="You are an assessment designer. Output ONLY valid JSON array of QuizQuestion objects.",
            temperature=0.4,
        )
        
        # Validate bloom distribution
        actual_bloom = {}
        for q in questions:
            actual_bloom[q.bloom_level.value] = actual_bloom.get(q.bloom_level.value, 0) + 1
        
        # Write output
        if output is None:
            output = lesson_dir / "quiz.yaml"
        
        quiz_data = {"quiz": [q.model_dump() for q in questions]}
        output.write_text(yaml.dump(quiz_data, sort_keys=False, default_flow_style=False))
        
        console.print(f"[green]✓ Quiz saved: {output}[/green]")
        
        # Show distribution
        table = Table(title="Bloom's Taxonomy Distribution")
        table.add_column("Level", style="cyan")
        table.add_column("Target", justify="right")
        table.add_column("Actual", justify="right")
        table.add_column("Status", justify="center")
        
        for level in bloom_levels:
            target = bloom_targets.get(level, 0)
            actual = actual_bloom.get(level, 0)
            status = "✓" if actual == target else ("⚠" if actual > 0 else "✗")
            table.add_row(level.capitalize(), str(target), str(actual), status)
        
        console.print(table)
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def validate(
    quiz_file: Path = typer.Argument(..., help="Path to quiz.yaml"),
):
    """Validate quiz.yaml against schema."""
    
    if not quiz_file.exists():
        console.print(f"[red]File not found: {quiz_file}[/red]")
        raise typer.Exit(1)
    
    data = yaml.safe_load(quiz_file.read_text())
    questions = data.get("quiz", [])
    
    table = Table(title=f"Quiz Validation: {quiz_file}")
    table.add_column("#", justify="right")
    table.add_column("Question", style="cyan", max_width=50)
    table.add_column("Type", justify="center")
    table.add_column("Bloom", justify="center")
    table.add_column("Difficulty", justify="center")
    table.add_column("Options", justify="right")
    table.add_column("Valid", justify="center")
    
    for i, q in enumerate(questions, 1):
        valid = "✓"
        if q.get("type") == "multiple_choice" and len(q.get("options", [])) < 2:
            valid = "✗ (need 2+ options)"
        if not q.get("correct_answer"):
            valid = "✗ (no answer)"
        if not q.get("explanation"):
            valid = "⚠ (no explanation)"
        
        table.add_row(
            str(i),
            q.get("question", "")[:50],
            q.get("type", ""),
            q.get("bloom_level", ""),
            q.get("difficulty", ""),
            str(len(q.get("options", []))),
            valid,
        )
    
    console.print(table)
    console.print(f"\nTotal questions: {len(questions)}")
    
    # Bloom distribution
    bloom_counts = {}
    for q in questions:
        bloom_counts[q.get("bloom_level", "unknown")] = bloom_counts.get(q.get("bloom_level", "unknown"), 0) + 1
    
    console.print("\nBloom distribution:")
    for level, count in sorted(bloom_counts.items()):
        console.print(f"  {level}: {count}")


if __name__ == "__main__":
    app()