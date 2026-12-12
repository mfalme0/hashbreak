# Project HASHBREAK — Experiment 01

**Reduced-round SHA-256 collision search for 12-bit prefix matches**

---

## Research Hypothesis

**H1**: Reduced-round SHA-256 variants may exhibit structural weaknesses that make finding matching outputs easier than the ideal random-function expectation.

We compare four variants:
| Variant | Compression Rounds |
|---------|-------------------|
| Test A  | 8                 |
| Test B  | 16                |
| Test C  | 32                |
| Test D  | 64 (standard)     |

**Target**: Matching 12-bit output prefix (first 1.5 bytes of hash)

**Theoretical expectation** for an ideal random function:
```
E[attempts] = 2^12 = 4,096
```

> **Important**: A single unusually successful search is **not** evidence of a cryptographic weakness. Statistical significance requires repeated observation across multiple independent trials.

---

## Installation

### Requirements
- Python 3.10 or newer
- No external dependencies (uses only standard library)

### Verify Python version
```powershell
python --version
# Python 3.10.0 or newer
```

---

## Usage

### Run experiments
```powershell
# Test A: 8 rounds
python experiment01.py --rounds 8 --bits 12 --trials 20

# Test B: 16 rounds
python experiment01.py --rounds 16 --bits 12 --trials 20

# Test C: 32 rounds
python experiment01.py --rounds 32 --bits 12 --trials 20

# Test D: 64 rounds (standard SHA-256)
python experiment01.py --rounds 64 --bits 12 --trials 20
```

### Command-line options
| Option | Description | Default |
|--------|-------------|---------|
| `--rounds` | Compression rounds (8, 16, 32, 64) | *required* |
| `--bits` | Target prefix bits (multiple of 8) | 12 |
| `--trials` | Independent trials | 20 |
| `--seed` | Random seed for reproducibility | None |
| `--verify` | Verify implementation against hashlib | False |
| `--output-dir` | JSON output directory | Current |

### Verify implementation
```powershell
python experiment01.py --verify
```
Compares 64-round implementation against Python's `hashlib.sha256` on multiple test inputs.

---

## Output

Each run produces a JSON research log:
```
hashbreak_exp01_r{rounds}_b{bits}_t{trials}.json
```

### JSON structure
```json
{
  "rounds": 8,
  "prefix_bits": 12,
  "trials": 20,
  "expected_attempts": 4096,
  "trial_results": [
    {"trial": 1, "attempts": 3842, "success": true, "hash_hex": "..."},
    ...
  ],
  "total_time_seconds": 12.345,
  "avg_attempts": 4102.3,
  "hashes_per_second": 67234.5,
  "ratio_to_expected": 1.0015
}
```

### Key metrics
| Metric | Meaning |
|--------|---------|
| `avg_attempts` | Mean attempts across trials |
| `ratio_to_expected` | `avg_attempts / 4096` — **primary indicator** |
| `hashes_per_second` | Computational throughput |
| `total_time_seconds` | Wall-clock time |

---

## Research Methodology

### 1. Experimental Design
- Each trial uses a **fresh random target prefix** (same prefix across all trials in one experiment)
- Each trial searches with **fresh random inputs** until match found
- Maximum 10,000,000 attempts per trial (timeout)
- 20 trials per variant provides statistical power

### 2. Interpretation Framework

| Ratio Range | Interpretation |
|-------------|----------------|
| 0.90 – 1.10 | Consistent with random function |
| < 0.90 | **Potential structural weakness** — investigate further |
| > 1.10 | Possible implementation issue or statistical fluctuation |

### 3. Statistical Rigor
- **Single experiment ≠ evidence**: Requires replication
- **Multiple comparison correction**: 4 variants × 20 trials = 80 trials; expect ~4 false positives at p=0.05 by chance
- **Follow-up**: Any variant with ratio < 0.90 should be re-run with:
  - More trials (100+)
  - Different random seeds
  - Different prefix bit lengths (8, 16, 24 bits)

### 4. What This Does NOT Test
- Full collision resistance (birthday bound)
- Preimage resistance on full output
- Side-channel or implementation vulnerabilities
- Any claim about standard 64-round SHA-256 security

---

## Next Steps: RTX 3050 CUDA Implementation

Once CPU baseline is established, we'll implement a CUDA version to measure:

1. **Computational efficiency**: Hashes/second on GPU
2. **Cryptographic efficiency**: Attempts needed (independent of hardware)

Only the second can reveal a mathematical shortcut.

### Planned investigations
- Differential patterns: how input bit changes affect internal state
- Bit correlations: statistical dependence between output bits
- Reduced-round preimage resistance
- Effect persistence when rounds are added back

---

## License

Research code for cryptographic analysis. Not for production use.

---

## References

- FIPS PUB 180-4: Secure Hash Standard (SHA-256 specification)
- NIST Cybersecurity Framework
- Bitcoin: Double SHA-256 on 80-byte block headers