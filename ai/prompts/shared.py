"""
Shared Prompt Utilities.

Common system prompts, formatting helpers, and prompt composition utilities.
"""

from typing import Dict, Any, Optional, List
from ai.prompts.hashbreak import STRUCTURED_OUTPUT_SYSTEM, CODE_GENERATION_SYSTEM, ANALYSIS_SYSTEM
from ai.prompts.curriculum import AGE_BAND_INFO, PATHWAY_INFO, build_lesson_context, format_prompt


# =============================================================================
# Prompt Composition
# =============================================================================

def compose_prompt(
    system: str,
    user: str,
    context: Optional[Dict[str, Any]] = None,
    examples: Optional[List[Dict[str, str]]] = None,
    constraints: Optional[List[str]] = None,
) -> List[Dict[str, str]]:
    """Compose a complete chat prompt with system, examples, and user message."""
    messages = [{"role": "system", "content": system}]
    
    if examples:
        for ex in examples:
            messages.append({"role": "user", "content": ex["input"]})
            messages.append({"role": "assistant", "content": ex["output"]})
    
    if constraints:
        constraint_text = "\n".join(f"- {c}" for c in constraints)
        user = f"{user}\n\nCONSTRAINTS:\n{constraint_text}"
    
    if context:
        context_text = "\n".join(f"- {k}: {v}" for k, v in context.items())
        user = f"CONTEXT:\n{context_text}\n\n{user}"
    
    messages.append({"role": "user", "content": user})
    return messages


def build_few_shot_examples(task_type: str) -> List[Dict[str, str]]:
    """Get few-shot examples for a task type."""
    examples = {
        "lesson_generation": [
            {
                "input": "Create a lesson for Junior Coders Scratch m01-l01: 'What is Scratch?'",
                "output": """{
  "pathway": "scratch",
  "module": "m01-foundations",
  "lesson": "l01-what-is-scratch",
  "title": "What is Scratch?",
  "age_band": "junior_coders",
  "duration_minutes": 60,
  "learning_objectives": [
    "Identify Scratch interface elements",
    "Create a simple sprite animation",
    "Use motion and looks blocks"
  ],
  "introduction": "Welcome to Scratch! Today we'll explore...",
  "teaching": "Scratch is a visual programming language...",
  "activities": [...],
  "quiz": [...]
}"""
            }
        ],
        "cuda_optimization": [
            {
                "input": "Optimize this kernel for RTX 3050: [kernel code]",
                "output": """{
  "kernel_name": "sha256_search_kernel",
  "current_throughput": 67000000,
  "suggested_changes": [
    "Cache K constants in shared memory (64 uint32 = 256 bytes)",
    "Unroll rounds loop for known round counts (8, 16, 32, 64)",
    "Use 128 threads/block, 80 blocks for 100% occupancy",
    "Vectorize RNG with uint4 loads"
  ],
  "expected_speedup": 3.5,
  "occupancy_analysis": {"achieved": 0.45, "theoretical": 1.0},
  "register_pressure": "Reduce from 48 to 32 via loop fusion",
  "memory_coalescing": "Coalesced global reads for target prefix",
  "warp_divergence": "Low - uniform loop structure",
  "shared_memory_usage": 512,
  "code_diff": "..."
}"""
            }
        ],
    }
    return examples.get(task_type, [])


# =============================================================================
# Model Selection Helpers
# =============================================================================

TASK_MODEL_MAP = {
    # HASHBREAK tasks
    "differential_analysis": "openrouter/claude-3.5-sonnet",
    "bit_correlation": "openrouter/claude-3.5-sonnet",
    "preimage_resistance": "openrouter/claude-3.5-sonnet",
    "cuda_optimization": "openrouter/deepseek-coder",
    "experiment_report": "openrouter/claude-3.5-sonnet",
    "verification_harness": "openrouter/gpt-4o",
    
    # Curriculum tasks
    "lesson_generation": "openrouter/claude-3.5-sonnet",
    "tutor_guide": "openrouter/claude-3.5-sonnet",
    "quiz_generation": "openrouter/gpt-4o",
    "consistency_check": "openrouter/claude-3.5-sonnet",
    "pathway_expansion": "openrouter/claude-3.5-sonnet",
    
    # General
    "code_generation": "openrouter/gpt-4o",
    "analysis": "openrouter/claude-3.5-sonnet",
    "quick_draft": "openrouter/gpt-4o-mini",
    "embedding": "openrouter/text-embedding-3-small",
    
    # Nvidia direct (Nemotron models - free during preview)
    "nvidia_differential_analysis": "nvidia/nemotron-3-ultra",
    "nvidia_bit_correlation": "nvidia/nemotron-3-ultra",
    "nvidia_cuda_optimization": "nvidia/nemotron-4-340b",
    "nvidia_code_generation": "nvidia/nemotron-3-ultra",
}


def get_model_for_task(task: str, prefer_cost: bool = False) -> str:
    """Get recommended model for a task."""
    model = TASK_MODEL_MAP.get(task, "openrouter/claude-3.5-sonnet")
    if prefer_cost and "sonnet" in model:
        return model.replace("claude-3.5-sonnet", "gpt-4o-mini")
    return model


# =============================================================================
# Output Parsing
# =============================================================================

import json
import re
from typing import Type, TypeVar
from pydantic import BaseModel

T = TypeVar('T', bound=BaseModel)


def parse_json_output(content: str, model: Type[T]) -> T:
    """Parse JSON from AI output, handling markdown code blocks."""
    # Strip markdown code fences
    content = content.strip()
    if content.startswith("```"):
        lines = content.split("\n")
        # Find first non-fence line
        start = 1 if lines[0].startswith("```") else 0
        end = len(lines)
        for i in range(len(lines) - 1, -1, -1):
            if lines[i].startswith("```"):
                end = i
                break
        content = "\n".join(lines[start:end])
    
    # Parse JSON
    data = json.loads(content)
    return model(**data)


def extract_json_block(text: str) -> Optional[Dict]:
    """Extract first valid JSON object from text."""
    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # Try finding JSON in code blocks
    pattern = r'```(?:json)?\s*(\{.*?\})\s*```'
    matches = re.findall(pattern, text, re.DOTALL)
    for match in matches:
        try:
            return json.loads(match)
        except json.JSONDecodeError:
            continue
    
    # Try finding any JSON-like structure
    pattern = r'\{[^{}]*\}'
    matches = re.findall(pattern, text)
    for match in matches:
        try:
            return json.loads(match)
        except json.JSONDecodeError:
            continue
    
    return None


# =============================================================================
# Prompt Registry
# =============================================================================

class PromptRegistry:
    """Registry of all available prompts with metadata."""
    
    def __init__(self):
        self._prompts: Dict[str, Dict] = {}
        self._register_defaults()
    
    def _register_defaults(self):
        from ai.prompts.hashbreak import (
            DIFFERENTIAL_ANALYSIS_PROMPT,
            BIT_CORRELATION_PROMPT,
            PREIMAGE_RESISTANCE_PROMPT,
            CUDA_OPTIMIZATION_PROMPT,
            EXPERIMENT_REPORT_PROMPT,
            VERIFICATION_HARNESS_PROMPT,
        )
        from ai.prompts.curriculum import (
            LESSON_GENERATOR_PROMPT,
            TUTOR_GUIDE_PROMPT,
            QUIZ_GENERATOR_PROMPT,
            CONSISTENCY_CHECKER_PROMPT,
            PATHWAY_EXPANDER_PROMPT,
        )
        
        self.register("differential_analysis", DIFFERENTIAL_ANALYSIS_PROMPT, 
                     "Generate differential analysis experiment for reduced-round SHA-256",
                     "hashbreak", ExperimentDesign)
        self.register("bit_correlation", BIT_CORRELATION_PROMPT,
                     "Generate bit correlation study experiment",
                     "hashbreak", ExperimentDesign)
        self.register("preimage_resistance", PREIMAGE_RESISTANCE_PROMPT,
                     "Generate preimage resistance experiment",
                     "hashbreak", ExperimentDesign)
        self.register("cuda_optimization", CUDA_OPTIMIZATION_PROMPT,
                     "Analyze and optimize CUDA kernel for RTX 3050",
                     "hashbreak", KernelOptimization)
        self.register("experiment_report", EXPERIMENT_REPORT_PROMPT,
                     "Generate publication-ready experiment report",
                     "hashbreak", None)
        self.register("verification_harness", VERIFICATION_HARNESS_PROMPT,
                     "Create CPU<->GPU verification harness",
                     "hashbreak", VerificationReport)
        
        self.register("lesson_generation", LESSON_GENERATOR_PROMPT,
                     "Generate complete lesson (4 files) from pathway spec",
                     "curriculum", LessonPlan)
        self.register("tutor_guide", TUTOR_GUIDE_PROMPT,
                     "Generate tutor guide with answer keys",
                     "curriculum", TutorGuide)
        self.register("quiz_generation", QUIZ_GENERATOR_PROMPT,
                     "Generate Bloom's taxonomy-aligned quiz",
                     "curriculum", List[QuizQuestion])
        self.register("consistency_check", CONSISTENCY_CHECKER_PROMPT,
                     "Check cross-lesson consistency",
                     "curriculum", None)
        self.register("pathway_expansion", PATHWAY_EXPANDER_PROMPT,
                     "Expand pathway.yaml to session-level detail",
                     "curriculum", PathwayPlan)
    
    def register(self, name: str, template: str, description: str, 
                 category: str, response_model: Optional[type] = None):
        self._prompts[name] = {
            "name": name,
            "template": template,
            "description": description,
            "category": category,
            "response_model": response_model,
            "recommended_model": get_model_for_task(name),
        }
    
    def get(self, name: str) -> Dict:
        return self._prompts.get(name)
    
    def list(self, category: Optional[str] = None) -> List[Dict]:
        prompts = list(self._prompts.values())
        if category:
            prompts = [p for p in prompts if p["category"] == category]
        return prompts


# Global registry instance
_registry: Optional[PromptRegistry] = None


def get_prompt_registry() -> PromptRegistry:
    global _registry
    if _registry is None:
        _registry = PromptRegistry()
    return _registry