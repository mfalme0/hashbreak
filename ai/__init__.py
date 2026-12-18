"""
AI Leverage Package for Project HASHBREAK + Curriculum.

Provides unified LLM provider interface, structured output schemas,
prompt templates, and CLI tools for both research and curriculum tracks.
"""

from ai.providers import get_provider, Provider, CompletionResponse
from ai.schema import LessonPlan, ExperimentDesign, Activity, QuizQuestion

__all__ = [
    "get_provider",
    "Provider",
    "CompletionResponse",
    "LessonPlan",
    "ExperimentDesign",
    "Activity",
    "QuizQuestion",
]

__version__ = "0.1.0"


def main():
    """Main entry point for `python -m ai`."""
    from ai.cli import app
    app()


if __name__ == "__main__":
    main()