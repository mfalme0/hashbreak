"""
Curriculum Content Generation Prompts.

Prompt templates for lesson authoring, tutor guides, quizzes, and pathway planning.
Aligned with Tech Talk Hub curriculum standards.
"""

# =============================================================================
# Lesson Generation Prompts
# =============================================================================

LESSON_GENERATOR_PROMPT = """You are a curriculum designer for Tech Talk Hub, creating lessons for {age_band_display} ({pathway_display} pathway).

CONTEXT:
- Age band: {age_band_display} (ages {age_range})
- Pathway: {pathway_display}
- Module: {module_id} - {module_title}
- Lesson: {lesson_id} - {lesson_title}
- Duration: 60-90 minutes
- Template: Standard Tech Talk Hub lesson structure

LESSON STRUCTURE (all required):
1. INTRODUCTION (10-15 min)
   - Hook/engagement activity
   - Learning objectives (3-5, observable)
   - Connection to prior learning
   - Key vocabulary introduction

2. TEACHING (20-30 min)
   - Concept explanation with analogies
   - Live coding/demo walkthrough
   - Visual models/diagrams (describe for slides)
   - Check for understanding questions

3. ACTIVITIES (15-25 min)
   - 2-3 scaffolded activities
   - Mix of individual/pair/group
   - Clear success criteria
   - Differentiation notes (support/extend)

4. CODING EXERCISE (15-20 min)
   - Starter code template
   - Step-by-step instructions
   - Common pitfalls highlighted
   - Extension challenges

5. QUIZ (5-10 min)
   - 5-8 questions
   - Bloom's taxonomy distribution
   - Multiple formats (MC, short answer, code trace)
   - Answer key with explanations

6. HOMEWORK (5 min to assign)
   - Reinforcement/practice
   - Real-world connection
   - Estimated time
   - Submission format

7. MINI PROJECT (optional, for key lessons)
   - Multi-session scope
   - Clear rubric
   - Showcase opportunity

8. REFLECTION (5 min)
   - Metacognitive prompts
   - Exit ticket format
   - Self-assessment

AGE-APPROPRIATE GUIDELINES:
- Junior Coders (5-8): Visual, hands-on, minimal text, Scratch blocks
- Future Developers (9-12): More text, typed code intro, logic puzzles
- Tech Innovators (13-15): Abstract concepts, debugging, project planning
- Digital Professionals (16-18): Industry practices, architecture, deployment

OUTPUT: Four files as structured JSON:
1. lesson.md - Student-facing notes with all 8 sections
2. activities.yaml - Detailed activity specifications
3. quiz.yaml - Questions with answers and metadata
4. tutor.md - Tutor plan with answer keys, timing, differentiation

USE THE PROVIDED SCHEMA (LessonPlan, Activity, QuizQuestion) for validation."""

TUTOR_GUIDE_PROMPT = """You are an experienced tutor creating a comprehensive teaching guide.

INPUT: lesson.md + activities.yaml + quiz.yaml for a single lesson

TASK: Generate tutor.md with:

1. LESSON OVERVIEW
   - Big picture: where this fits in module
   - Prerequisite knowledge check
   - Common student backgrounds
   - Time allocation table

2. DETAILED TIMING GUIDE
   - Minute-by-minute breakdown
   - Buffer time for transitions
   - "If running short" cuts
   - "If running long" extensions

3. ANSWER KEYS
   - All quiz questions with correct answers
   - Explanations for distractors
   - Alternative acceptable answers
   - Code exercise solutions (multiple approaches)

4. MARKING RUBRICS
   - Coding exercise: functionality, style, creativity
   - Mini project: rubric with 4 levels
   - Participation/engagement criteria

5. COMMON MISCONCEPTIONS
   - 5-10 likely misconceptions
   - How to diagnose each
   - Targeted remediation strategies
   - Formative assessment probes

6. DIFFERENTIATION STRATEGIES
   - Support (scaffolding, hints, pair programming)
   - Extend (challenge problems, open-ended)
   - ELL/accessibility accommodations
   - Neurodiversity considerations

7. TROUBLESHOOTING GUIDE
   - Technical issues (environment, syntax)
   - Conceptual sticking points
   - Classroom management tips
   - FAQ from previous cohorts

8. EXTENSION ACTIVITIES
   - 3-5 optional deep-dives
   - Cross-curricular connections
   - Real-world applications
   - Competition/hackathon prep

FORMAT: Structured YAML matching TutorGuide schema"""

QUIZ_GENERATOR_PROMPT = """You are an assessment designer creating formative quizzes for Tech Talk Hub.

INPUT: Lesson content (learning objectives, key concepts, vocabulary)

TASK: Generate quiz.yaml with 5-8 questions following these principles:

BLOOM'S TAXONOMY DISTRIBUTION:
- Remember: 20% (vocabulary, syntax)
- Understand: 20% (explain concept, predict output)
- Apply: 30% (modify code, solve similar problem)
- Analyze: 15% (debug, compare approaches)
- Evaluate: 10% (critique solution, justify choice)
- Create: 5% (design variant, combine concepts)

QUESTION TYPES:
1. Multiple Choice (3-4 options, 1 correct)
   - Clear stem, plausible distractors
   - No "all/none of the above"
   - Randomized option order

2. Short Answer (1-3 sentences)
   - Specific, measurable criteria
   - Acceptable answer variations listed

3. Code Trace (predict output)
   - Short snippet (5-15 lines)
   - Focus on specific concept
   - Include common error variants

4. Debugging (fix the bug)
   - Single, realistic bug
   - Clear expected behavior
   - Multiple valid fixes possible

QUALITY CHECKS:
- Each question maps to learning objective
- No trick questions
- Age-appropriate language
- No cultural bias
- Code snippets use pathway language
- Answers include explanations

OUTPUT: Validated against QuizQuestion schema"""

CONSISTENCY_CHECKER_PROMPT = """You are a curriculum quality assurance specialist.

INPUT: Multiple lesson plans (lesson.md, activities.yaml, quiz.yaml) from same module

TASK: Analyze for consistency issues and produce a report.

CHECKLIST:

1. VOCABULARY PROGRESSION
   - New terms introduced before use
   - Consistent definitions across lessons
   - Glossary alignment
   - No undefined jargon

2. LEARNING OBJECTIVE ALIGNMENT
   - Objectives -> activities -> quiz questions
   - No orphan objectives (untested)
   - No orphan quiz items (unaligned)
   - Bloom level progression

3. PREREQUISITE CHAIN
   - Each lesson's prerequisites covered previously
   - No circular dependencies
   - Logical skill building

4. CODING CONVENTIONS
   - Consistent variable naming
   - Same library imports
   - Comment style uniformity
   - Error handling patterns

5. ASSESSMENT BALANCE
   - Quiz difficulty progression
   - Activity complexity ladder
   - Homework workload consistency

6. TEMPLATE COMPLIANCE
   - All 8 sections present
   - Required YAML fields populated
   - Tutor.md exists for each lesson
   - File naming conventions

OUTPUT: Structured report with:
- Pass/fail per check
- Specific issues with file/line references
- Severity (critical/warning/info)
- Suggested fixes
- Overall module readiness score"""

PATHWAY_EXPANDER_PROMPT = """You are a curriculum architect expanding a pathway.yaml into detailed session plans.

INPUT: pathway.yaml with modules, learning outcomes, assessments

TASK: Generate detailed session breakdown for each module.

FOR EACH MODULE:
1. WEEK-BY-WEEK BREAKDOWN
   - Session topics (1-2 per week)
   - Learning objectives per session
   - Activity types and durations
   - Homework assignments

2. ASSESSMENT MAP
   - Formative checks per session
   - Summative assessment design
   - Rubric criteria
   - Weighting justification

3. RESOURCE REQUIREMENTS
   - Hardware/software per session
   - Account setup (Scratch, Replit, GitHub)
   - Physical materials
   - Video/slide references

4. DIFFERENTIATION PLAN
   - Support strategies per session
   - Extension opportunities
   - Pacing adjustments
   - Catch-up provisions

5. TEACHER PREPARATION
   - Pre-session checklist
   - Demo rehearsal notes
   - Troubleshooting prep
   - Community resources

OUTPUT: Expanded pathway with session-level detail, suitable for tutor onboarding."""

# =============================================================================
# Context Builders
# =============================================================================

AGE_BAND_INFO = {
    "junior_coders": {
        "display": "Junior Coders",
        "ages": "5-8",
        "cognitive": "Concrete operational, visual learners, short attention",
        "languages": ["Scratch", "Block-based"],
        "concepts": ["Sequencing", "Loops", "Events", "Basic conditionals"],
    },
    "future_developers": {
        "display": "Future Developers",
        "ages": "9-12",
        "cognitive": "Transition to abstract, logical reasoning emerging",
        "languages": ["Scratch", "Python (intro)", "HTML/CSS"],
        "concepts": ["Variables", "Functions", "Lists", "Debugging", "Web basics"],
    },
    "tech_innovators": {
        "display": "Tech Innovators",
        "ages": "13-15",
        "cognitive": "Formal operational, abstract reasoning, project planning",
        "languages": ["Python", "JavaScript", "Unity/C#", "SQL"],
        "concepts": ["OOP", "APIs", "Databases", "Game loops", "ML basics"],
    },
    "digital_professionals": {
        "display": "Digital Professionals",
        "ages": "16-18",
        "cognitive": "Advanced abstract, systems thinking, career preparation",
        "languages": ["Python", "TypeScript", "Rust/Go", "Cloud"],
        "concepts": ["Architecture", "DevOps", "Security", "AI/ML", "Scaling"],
    },
}

PATHWAY_INFO = {
    "scratch": {"display": "Scratch", "focus": "Creative coding, storytelling, games"},
    "python": {"display": "Python", "focus": "General programming, data, automation"},
    "web": {"display": "Web Development", "focus": "HTML/CSS/JS, frontend, backend"},
    "game_dev_advanced": {"display": "Game Dev Advanced", "focus": "Unity, Godot, game systems"},
    "ai_foundations": {"display": "AI Foundations", "focus": "ML concepts, data, ethics, projects"},
    "mobile_apps": {"display": "Mobile Apps", "focus": "React Native, Flutter, app lifecycle"},
    "roblox": {"display": "Roblox", "focus": "Luau, 3D, multiplayer, economy"},
}

def build_lesson_context(age_band: str, pathway: str, module_id: str, lesson_id: str, 
                         module_title: str = "", lesson_title: str = "") -> Dict[str, str]:
    """Build context dictionary for lesson generation prompts."""
    age_info = AGE_BAND_INFO.get(age_band, {})
    path_info = PATHWAY_INFO.get(pathway, {})
    
    return {
        "age_band": age_band,
        "age_band_display": age_info.get("display", age_band),
        "age_range": age_info.get("ages", ""),
        "cognitive_profile": age_info.get("cognitive", ""),
        "pathway": pathway,
        "pathway_display": path_info.get("display", pathway),
        "pathway_focus": path_info.get("focus", ""),
        "module_id": module_id,
        "module_title": module_title,
        "lesson_id": lesson_id,
        "lesson_title": lesson_title,
    }


def format_prompt(template: str, context: Dict[str, str]) -> str:
    """Format prompt template with context."""
    return template.format(**context)