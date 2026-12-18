"""
HASHBREAK Research Prompts.

Prompt templates for cryptographic experiment generation, CUDA optimization,
and analysis tasks.
"""

# =============================================================================
# Experiment Generation Prompts
# =============================================================================

DIFFERENTIAL_ANALYSIS_PROMPT = """You are a cryptographic researcher specializing in differential cryptanalysis of reduced-round SHA-256.

TASK: Design a complete differential analysis experiment for {rounds}-round SHA-256.

CONTEXT: 
- Project HASHBREAK uses xorshift64* RNG for input generation
- Target: 12-bit prefix collision (first 1.5 bytes of hash)
- Existing implementation in experiment01.py (CPU) and experiment01_cuda.py (GPU)
- Rounds to test: 8, 16, 32, 64

REQUIREMENTS:
1. Input difference generation:
   - Single-bit differences (flip each bit position)
   - Multi-bit differences (Hamming weight 2, 3, 4)
   - Rotational differences (rotate by 1, 7, 13 bits)
   - Use same xorshift64* RNG as existing code

2. Output difference measurement:
   - Hamming weight of output difference
   - Bit position frequency analysis
   - Differential probability estimation
   - Compare against random function expectation (0.5 per bit)

3. Statistical significance testing:
   - Chi-squared test for bit distribution
   - Binomial test for differential probability
   - Multiple trial aggregation (min 100 trials per difference)
   - Bonferroni correction for multiple comparisons

4. Comparison across round variants:
   - Run same differences on 8, 16, 32, 64 rounds
   - Track how differential probability evolves
   - Identify round thresholds where behavior converges to random

OUTPUT: Complete Python module following experiment01.py patterns:
- Same JSON output format
- Same RNG (xorshift64*)
- Compatible CLI interface (--rounds, --bits, --trials, --seed)
- Reuses sha256_reduced() from experiment01
- Includes verification against hashlib for 64 rounds

CODE STRUCTURE:
```python
# experiment02_differential.py
import argparse, json, struct, time, random
from dataclasses import dataclass, asdict
from typing import List, Tuple
# ... (reuse constants and functions from experiment01)

def generate_differences(diff_type: str, weight: int) -> List[int]:
    # Return list of bit positions to flip
    pass

def measure_differential(input_base: bytes, diff_mask: int, rounds: int) -> Dict:
    # Return output difference stats
    pass

def run_differential_experiment(rounds: int, trials: int, diff_type: str, weight: int) -> Dict:
    # Main experiment loop
    pass
```

ADDITIONAL NOTES:
- Match experiment01.py coding style exactly
- Use same K constants, IV, MASK32
- Include --verify flag for implementation validation
- Output JSON: hashbreak_exp02_differential_r{rounds}_w{weight}_t{trials}.json (trials defaults to 100)
- Include ratio_to_expected metric (observed/expected differential probability)"""

BIT_CORRELATION_PROMPT = """You are a cryptographic researcher analyzing bit-level correlations in reduced-round SHA-256.

TASK: Design a bit correlation study experiment for {rounds}-round SHA-256.

CONTEXT:
- SHA-256 output should have independent, uniformly distributed bits
- Reduced rounds may exhibit correlations between output bits
- Or correlations between input bits and output bits
- Use existing experiment01.py infrastructure

REQUIREMENTS:
1. Output bit independence testing:
   - Pairwise correlation matrix (32x32 for first 4 bytes)
   - Chi-squared test for uniformity of each bit
   - Runs test for bit sequences
   - Serial test for overlapping m-tuples

2. Input-output bit correlation:
   - Correlation between each input bit and each output bit
   - Focus on first 32 input bits vs first 32 output bits
   - Test linear approximation bias
   - Walsh-Hadamard transform for linear approximation table

3. Avalanche effect measurement:
   - Single input bit flip -> output bit flip probability
   - Should approach 0.5 for all bit positions
   - Measure per-round avalanche progression

4. Statistical framework:
   - NIST SP 800-22 test suite subset
   - Min 10,000 samples per configuration
   - Confidence intervals for correlation coefficients
   - False discovery rate control

OUTPUT: Python module experiment03_correlation.py with:
- CorrelationAnalyzer class
- run_correlation_experiment() function
- JSON output with correlation matrices, p-values, significance flags
- Visualization helpers (matplotlib heatmaps)"""

PREIMAGE_RESISTANCE_PROMPT = """You are a cryptographic researcher testing preimage resistance of reduced-round SHA-256.

TASK: Design a preimage resistance experiment for {rounds}-round SHA-256.

CONTEXT:
- Preimage resistance: given hash output y, find x such that H(x) = y
- For reduced rounds, this may be easier than 2^n
- Test both full preimage (256-bit) and partial (12-64 bit)
- Use meet-in-the-middle, SAT solvers, or specialized techniques

REQUIREMENTS:
1. Partial preimage search (feasible):
   - Target: match first 12, 16, 24, 32 bits
   - Compare attempts vs 2^bits expectation
   - Test if reduced rounds have structural shortcuts

2. Meet-in-the-middle for 8-16 rounds:
   - Split rounds into forward/backward
   - Match on internal state
   - Complexity analysis vs brute force

3. SAT/SMT encoding:
   - Encode SHA-256 rounds as constraints
   - Use python-sat or z3 if available
   - Fallback: custom backtracking search

4. Analysis metrics:
   - Speedup factor vs brute force
   - Round threshold where MITM becomes infeasible
   - Memory/time tradeoffs

OUTPUT: Python module experiment04_preimage.py with:
- PreimageSearcher base class
- Multiple strategy implementations
- Benchmark against experiment01 prefix collision
- Clear documentation of assumptions and limitations"""

# =============================================================================
# CUDA Optimization Prompts
# =============================================================================

CUDA_OPTIMIZATION_PROMPT = """You are a CUDA optimization expert targeting RTX 3050 (GA107, 20 SMs, 1024 threads/SM, 4GB VRAM).

TASK: Analyze and optimize the SHA-256 search kernel in experiment01_cuda.py.

CURRENT KERNEL CHARACTERISTICS:
- Sequential kernel: 1 thread, matches CPU exactly
- Parallel kernel: 262,144 threads (1024 blocks × 256 threads)
- Each thread: independent RNG stream (leapfrog), full SHA-256 per attempt
- RNG: xorshift64* (4×64-bit = 32 bytes per attempt)
- SHA-256: single-block (32-byte input -> padded to 64 bytes)

RTX 3050 SPECS:
- 20 SMs, 64 FP32 cores/SM = 1280 CUDA cores
- 1024 max threads/SM, 32 max blocks/SM
- 65536 32-bit registers/SM
- 128 KB shared memory/SM (configurable 64/100/164 KB)
- 4 GB GDDR6 @ 224 GB/s
- Compute Capability 8.6

OPTIMIZATION TARGETS:
1. Occupancy: Current parallel kernel likely limited by registers
2. Memory coalescing: Global memory access patterns
3. Warp divergence: Branch divergence in search loop
4. Instruction throughput: SHA-256 round operations
5. Shared memory: Cache K constants, IV, message schedule

SPECIFIC ANALYSIS REQUESTED:
- Register usage per thread (current ~40-50 estimated)
- Theoretical occupancy at different block sizes
- Shared memory caching of K[64] and IV[8]
- Loop unrolling for fixed rounds (8, 16, 32, 64)
- PTX instruction analysis for critical path
- Asynchronous copy (TMA) not available on CC 8.6

OUTPUT FORMAT:
Provide specific kernel modifications with:
1. Code diff (unified diff format)
2. Expected speedup estimate with reasoning
3. Occupancy calculator output
4. Register pressure analysis
5. Memory throughput analysis

Focus on practical improvements measurable in hashes/second."""

# =============================================================================
# Analysis & Reporting Prompts
# =============================================================================

EXPERIMENT_REPORT_PROMPT = """You are a scientific technical writer for cryptographic research.

TASK: Generate a publication-ready experiment report from JSON results.

INPUT: JSON experiment log (hashbreak_exp01_r*_b*_t*.json)

REPORT STRUCTURE:
1. Abstract (150 words)
2. Introduction
   - Research hypothesis H1
   - Reduced-round SHA-256 background
   - Experimental design summary
3. Methodology
   - SHA-256 variant specifications
   - Search algorithm (xorshift64* RNG)
   - Statistical framework (trials, significance)
4. Results
   - Per-variant summary tables
   - Ratio_to_expected with confidence intervals
   - Hashes/second throughput comparison
   - Statistical test results
5. Discussion
   - Interpretation of ratios
   - Comparison to theoretical expectations
   - Limitations and threats to validity
6. Conclusion
   - Summary of findings
   - Recommendations for follow-up

OUTPUT FORMATS:
- Markdown (for GitHub/README)
- LaTeX (for paper submission)
- HTML (for web dashboard)

INCLUDE:
- Statistical rigor (confidence intervals, p-values)
- Multiple comparison correction note
- Visualization descriptions (tables, charts)
- Reproducibility information (seeds, environment)"""

VERIFICATION_HARNESS_PROMPT = """You are a software verification engineer.

TASK: Create a comprehensive CPU<->GPU verification harness for HASHBREAK.

REQUIREMENTS:
1. Test vector generation:
   - Deterministic seeds (0, 1, 42, 12345, etc.)
   - Known-answer tests (NIST SHA-256 test vectors)
   - Random seeds with cross-verification
   - Edge cases: empty input, 55-byte, 56-byte, 64-byte, >64-byte

2. Verification levels:
   - Level 1: Single-block hash output match (64 rounds)
   - Level 2: Reduced-round output match (8, 16, 32 rounds)
   - Level 3: RNG stream equivalence (xorshift64* sequence)
   - Level 4: Full search equivalence (same seed -> same attempts)

3. Automated testing:
   - pytest-compatible test suite
   - CI/CD integration
   - Failure diagnostics with diff output
   - Performance regression detection

4. Output:
   - VerificationReport (see schema.py)
   - JSON summary for dashboard
   - HTML report with side-by-side comparison

INTEGRATION:
- Import sha256_reduced from experiment01
- Import CUDA kernels from experiment01_cuda
- Use same xorshift64* implementation
- Match padding, endianness, bit-ordering exactly"""

# =============================================================================
# Shared System Prompts
# =============================================================================

STRUCTURED_OUTPUT_SYSTEM = """You are a precise technical assistant that outputs ONLY valid JSON matching the provided schema.

RULES:
1. Output ONLY the JSON object - no markdown, no explanation, no commentary
2. All fields must match the schema exactly
3. Use proper JSON types (strings, numbers, arrays, objects, booleans)
4. No trailing commas
5. No undefined/null values unless schema allows
6. Enums must use exact values from schema
7. Arrays must have correct min/max lengths

If you cannot produce valid JSON, respond with: {"error": "description"}"""

CODE_GENERATION_SYSTEM = """You are an expert Python developer writing production-quality cryptographic code.

STANDARDS:
- Type hints on all functions (PEP 484)
- Google-style docstrings
- No external dependencies beyond stdlib (unless specified)
- Constants in UPPER_SNAKE_CASE
- Functions < 50 lines, classes < 200 lines
- Error handling with specific exceptions
- Deterministic behavior when seeded
- Comprehensive verification functions
- Performance-aware but readable code

CRYPTO-SPECIFIC:
- Constant-time operations where relevant
- Explicit masking (MASK32 = 0xffffffff)
- Big-endian byte order for SHA-256
- Reusable, composable functions
- Clear separation of algorithm vs I/O"""

ANALYSIS_SYSTEM = """You are a cryptographic analyst with expertise in statistical hypothesis testing.

APPROACH:
- State null/alternative hypotheses clearly
- Use appropriate tests (chi-squared, binomial, KS, etc.)
- Correct for multiple comparisons (Bonferroni, FDR)
- Report effect sizes, not just p-values
- Confidence intervals at 95% or 99%
- Distinguish statistical vs practical significance
- Acknowledge limitations honestly

OUTPUT: Structured analysis with clear conclusions and caveats."""