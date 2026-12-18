"""
Prompt Templates Package.

Centralized prompt management for HASHBREAK research and Curriculum content generation.
"""

from ai.prompts.hashbreak import *
from ai.prompts.curriculum import *
from ai.prompts.shared import *

__all__ = [
    # hashbreak
    "DIFFERENTIAL_ANALYSIS_PROMPT",
    "BIT_CORRELATION_PROMPT",
    "PREIMAGE_RESISTANCE_PROMPT",
    "CUDA_OPTIMIZATION_PROMPT",
    "EXPERIMENT_REPORT_PROMPT",
    "VERIFICATION_HARNESS_PROMPT",
    # curriculum
    "LESSON_GENERATOR_PROMPT",
    "TUTOR_GUIDE_PROMPT",
    "QUIZ_GENERATOR_PROMPT",
    "CONSISTENCY_CHECKER_PROMPT",
    "PATHWAY_EXPANDER_PROMPT",
    # shared
    "STRUCTURED_OUTPUT_SYSTEM",
    "CODE_GENERATION_SYSTEM",
    "ANALYSIS_SYSTEM",
]