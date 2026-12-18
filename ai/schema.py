"""
Pydantic Models for Structured Output.

Provides validated schemas for curriculum content and experiment designs.
Used with AI structured output to ensure reliable parsing.
"""

from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Dict, Any, Literal
from enum import Enum
from datetime import datetime


# =============================================================================
# Enums
# =============================================================================

class LessonComponent(str, Enum):
    INTRODUCTION = "introduction"
    TEACHING = "teaching"
    ACTIVITIES = "activities"
    CODING_EXERCISE = "coding_exercise"
    QUIZ = "quiz"
    HOMEWORK = "homework"
    MINI_PROJECT = "mini_project"
    REFLECTION = "reflection"


class ActivityType(str, Enum):
    IN_CLASS = "in_class"
    HOMEWORK = "homework"
    CODING = "coding"
    DISCUSSION = "discussion"
    GROUP_WORK = "group_work"


class QuizType(str, Enum):
    MULTIPLE_CHOICE = "multiple_choice"
    SHORT_ANSWER = "short_answer"
    CODE_TRACE = "code_trace"
    DEBUGGING = "debugging"
    CONCEPT_MAP = "concept_map"


class BloomLevel(str, Enum):
    REMEMBER = "remember"
    UNDERSTAND = "understand"
    APPLY = "apply"
    ANALYZE = "analyze"
    EVALUATE = "evaluate"
    CREATE = "create"


class AgeBand(str, Enum):
    JUNIOR_CODERS = "junior_coders"      # 5-8
    FUTURE_DEVELOPERS = "future_developers"  # 9-12
    TECH_INNOVATORS = "tech_innovators"  # 13-15
    DIGITAL_PROFESSIONALS = "digital_professionals"  # 16-18


class Pathway(str, Enum):
    SCRATCH = "scratch"
    PYTHON = "python"
    WEB = "web"
    GAME_DEV_ADVANCED = "game_dev_advanced"
    AI_FOUNDATIONS = "ai_foundations"
    MOBILE_APPS = "mobile_apps"
    ROBLOX = "roblox"


# =============================================================================
# Curriculum Models
# =============================================================================

class Activity(BaseModel):
    """Single learning activity."""
    type: ActivityType
    title: str = Field(..., min_length=1, max_length=200)
    description: str = Field(..., min_length=1)
    duration_minutes: int = Field(..., ge=5, le=120)
    materials: List[str] = Field(default_factory=list)
    differentiation: Dict[str, str] = Field(default_factory=dict)
    learning_objectives: List[str] = Field(default_factory=list)


class QuizQuestion(BaseModel):
    """Single quiz question."""
    question: str = Field(..., min_length=1)
    type: QuizType
    options: List[str] = Field(default_factory=list)
    correct_answer: str = Field(..., min_length=1)
    explanation: str = Field(..., min_length=1)
    bloom_level: BloomLevel
    difficulty: Literal["easy", "medium", "hard"] = "medium"


class LessonPlan(BaseModel):
    """Complete lesson plan following Tech Talk Hub template."""
    pathway: Pathway
    module: str = Field(..., pattern=r"^m\d{2}-.+$")
    lesson: str = Field(..., pattern=r"^l\d{2}-.+$")
    title: str = Field(..., min_length=1, max_length=200)
    age_band: AgeBand
    duration_minutes: int = Field(default=90, ge=45, le=180)
    learning_objectives: List[str] = Field(..., min_length=1, max_length=10)
    
    # Core four components (required)
    introduction: str = Field(..., min_length=50)
    teaching: str = Field(..., min_length=100)
    activities: List[Activity] = Field(..., min_length=1)
    quiz: List[QuizQuestion] = Field(..., min_length=3, max_length=10)
    
    # Extended components
    coding_exercise: str = Field(default="")
    homework: str = Field(default="")
    mini_project: str = Field(default="")
    reflection: str = Field(default="")
    
    # Tutor-only content
    tutor_notes: Dict[str, Any] = Field(default_factory=dict)
    
    # Metadata
    prerequisites: List[str] = Field(default_factory=list)
    vocabulary: List[str] = Field(default_factory=list)
    standards_alignment: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    status: Literal["draft", "review", "approved"] = "draft"
    
    @field_validator("module", "lesson")
    @classmethod
    def validate_naming(cls, v: str) -> str:
        if not v[0].isdigit():
            raise ValueError("Must start with number (e.g., m01-foundations)")
        return v


class TutorGuide(BaseModel):
    """Tutor guide with answer keys and teaching notes."""
    lesson_plan: LessonPlan
    answer_key: Dict[str, str] = Field(default_factory=dict)
    marking_rubric: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    common_misconceptions: List[str] = Field(default_factory=list)
    differentiation_strategies: Dict[str, str] = Field(default_factory=dict)
    timing_guide: Dict[str, int] = Field(default_factory=dict)
    troubleshooting: List[Dict[str, str]] = Field(default_factory=list)
    extension_activities: List[str] = Field(default_factory=list)


class PathwayModule(BaseModel):
    """Module within a pathway."""
    id: str = Field(..., pattern=r"^m\d{2}-.+$")
    title: str
    description: str
    duration_weeks: int = Field(..., ge=1, le=12)
    sessions: int = Field(..., ge=4, le=16)
    prerequisites: List[str] = Field(default_factory=list)
    learning_outcomes: List[str] = Field(default_factory=list)
    lessons: List[str] = Field(default_factory=list)  # lesson IDs
    assessment: Dict[str, Any] = Field(default_factory=dict)


class PathwayPlan(BaseModel):
    """Complete pathway specification."""
    pathway: Pathway
    age_band: AgeBand
    title: str
    description: str
    duration_months: int = Field(..., ge=1, le=24)
    total_sessions: int = Field(..., ge=12, le=192)
    modules: List[PathwayModule] = Field(..., min_length=1)
    specializations: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    version: str = "1.0.0"


# =============================================================================
# HASHBREAK Models
# =============================================================================

class ExperimentType(str, Enum):
    PREFIX_COLLISION = "prefix_collision"
    DIFFERENTIAL_ANALYSIS = "differential_analysis"
    BIT_CORRELATION = "bit_correlation"
    PREIMAGE_RESISTANCE = "preimage_resistance"
    ROTATIONAL_CRYPTANALYSIS = "rotational_cryptanalysis"
    SLIDE_ATTACK = "slide_attack"


class ExperimentDesign(BaseModel):
    """Design for a new cryptographic experiment."""
    name: str = Field(..., min_length=1, max_length=100)
    type: ExperimentType
    description: str = Field(..., min_length=50)
    rounds: List[int] = Field(..., min_length=1)
    hypothesis: str = Field(..., min_length=50)
    methodology: str = Field(..., min_length=100)
    expected_metrics: List[str] = Field(default_factory=list)
    python_module: str = Field(..., min_length=100)  # Generated code
    validation_tests: List[str] = Field(default_factory=list)
    estimated_runtime_hours: float = Field(default=1.0, ge=0.1)
    statistical_power: float = Field(default=0.8, ge=0.5, le=0.99)
    multiple_comparison_correction: bool = True


class ExperimentResult(BaseModel):
    """Standardized experiment result."""
    experiment_name: str
    rounds: int
    prefix_bits: int
    trials: int
    expected_attempts: int
    avg_attempts: float
    ratio_to_expected: float
    hashes_per_second: float
    total_time_seconds: float
    trial_results: List[Dict[str, Any]]
    statistical_significance: Optional[Dict[str, float]] = None
    interpretation: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())


class KernelOptimization(BaseModel):
    """CUDA kernel optimization suggestion."""
    kernel_name: str
    current_throughput: float  # hashes/sec
    suggested_changes: List[str]
    expected_speedup: float
    occupancy_analysis: Dict[str, Any]
    register_pressure: str
    memory_coalescing: str
    warp_divergence: str
    shared_memory_usage: int
    code_diff: str


class VerificationReport(BaseModel):
    """CPU↔GPU verification report."""
    test_vectors: int
    passed: int
    failed: int
    mismatches: List[Dict[str, Any]]
    performance_comparison: Dict[str, float]
    verdict: Literal["PASS", "FAIL"]


# =============================================================================
# Utility Models
# =============================================================================

class PromptTemplate(BaseModel):
    """Reusable prompt template."""
    name: str
    description: str
    system_prompt: str
    user_template: str
    variables: List[str]
    model_preference: str = "openrouter/claude-3.5-sonnet"
    response_model: Optional[str] = None


class AIResponse(BaseModel):
    """Wrapper for AI responses with metadata."""
    content: str
    model: str
    provider: str
    usage: Dict[str, int]
    cost_usd: float
    latency_ms: float
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    parsed: Optional[Any] = None


# =============================================================================
# Validation Helpers
# =============================================================================

def validate_yaml_file(filepath: str, model: type[BaseModel]) -> BaseModel:
    """Validate YAML file against Pydantic model."""
    import yaml
    with open(filepath) as f:
        data = yaml.safe_load(f)
    return model(**data)


def validate_curriculum_consistency(lessons: List[LessonPlan]) -> List[str]:
    """Check consistency across lessons."""
    issues = []
    
    # Check vocabulary progression
    all_vocab = set()
    for lesson in lessons:
        new_vocab = set(lesson.vocabulary) - all_vocab
        if not new_vocab and lesson != lessons[0]:
            issues.append(f"Lesson {lesson.lesson}: No new vocabulary introduced")
        all_vocab.update(lesson.vocabulary)
    
    # Check prerequisites
    for i, lesson in enumerate(lessons):
        for prereq in lesson.prerequisites:
            if not any(prereq in l.learning_objectives for l in lessons[:i]):
                issues.append(f"Lesson {lesson.lesson}: Prerequisite '{prereq}' not covered earlier")
    
    # Check duration consistency
    total_time = sum(l.duration_minutes for l in lessons)
    if total_time > 480:  # 8 hours per module
        issues.append(f"Module exceeds 8 hours: {total_time} minutes")
    
    return issues