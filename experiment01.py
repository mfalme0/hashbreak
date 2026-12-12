#!/usr/bin/env python3
"""
Project HASHBREAK — Experiment 01
Reduced-round SHA-256 collision search for 12-bit prefix matches.

Research hypothesis H1: Reduced-round SHA-256 variants may exhibit structural
weaknesses that make finding matching outputs easier than the ideal random-function
expectation of 2^12 = 4096 attempts.
"""

import argparse
import hashlib
import json
import os
import random
import struct
import sys
import time
from dataclasses import dataclass, asdict
from typing import List, Tuple


# SHA-256 constants (first 64 prime cube roots fractional parts)
K = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
    0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
    0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
]

# Initial hash values (first 8 prime square roots fractional parts)
IV = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
]

MASK32 = 0xffffffff


def rotr(x: int, n: int) -> int:
    """Rotate right 32-bit integer."""
    return ((x >> n) | (x << (32 - n))) & MASK32


def sigma0(x: int) -> int:
    return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22)


def sigma1(x: int) -> int:
    return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25)


def gamma0(x: int) -> int:
    return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)


def gamma1(x: int) -> int:
    return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10)


def ch(x: int, y: int, z: int) -> int:
    return (x & y) ^ (~x & z)


def maj(x: int, y: int, z: int) -> int:
    return (x & y) ^ (x & z) ^ (y & z)


def compress(block: bytes, state: List[int], rounds: int = 64) -> List[int]:
    """
    SHA-256 compression function with configurable rounds.
    
    Args:
        block: 64-byte message block
        state: 8-word current hash state
        rounds: Number of compression rounds (8, 16, 32, or 64)
    
    Returns:
        New 8-word hash state
    """
    # Prepare message schedule
    w = [0] * 64
    for i in range(16):
        w[i] = struct.unpack('>I', block[i*4:(i+1)*4])[0]
    
    for i in range(16, 64):
        w[i] = (gamma1(w[i-2]) + w[i-7] + gamma0(w[i-15]) + w[i-16]) & MASK32
    
    # Working variables
    a, b, c, d, e, f, g, h = state
    
    # Main compression loop
    for i in range(rounds):
        t1 = (h + sigma1(e) + ch(e, f, g) + K[i] + w[i]) & MASK32
        t2 = (sigma0(a) + maj(a, b, c)) & MASK32
        h = g
        g = f
        f = e
        e = (d + t1) & MASK32
        d = c
        c = b
        b = a
        a = (t1 + t2) & MASK32
    
    # Add compressed chunk to current hash value
    return [
        (state[0] + a) & MASK32,
        (state[1] + b) & MASK32,
        (state[2] + c) & MASK32,
        (state[3] + d) & MASK32,
        (state[4] + e) & MASK32,
        (state[5] + f) & MASK32,
        (state[6] + g) & MASK32,
        (state[7] + h) & MASK32,
    ]


def sha256_reduced(data: bytes, rounds: int = 64) -> bytes:
    """
    Compute SHA-256 with reduced rounds.
    
    Args:
        data: Input message
        rounds: Number of compression rounds per block
    
    Returns:
        32-byte hash digest
    """
    # Pre-processing: padding
    msg_len = len(data) * 8  # bits
    data += b'\x80'
    data += b'\x00' * ((56 - len(data) % 64) % 64)
    data += struct.pack('>Q', msg_len)
    
    # Initialize hash state
    state = IV[:]
    
    # Process each 64-byte block
    for i in range(0, len(data), 64):
        block = data[i:i+64]
        state = compress(block, state, rounds)
    
    # Produce final hash
    return struct.pack('>8I', *state)


def xorshift64star(state: int) -> Tuple[int, int]:
    """Xorshift64* RNG - returns (next_state, random_64bits)."""
    mask64 = 0xFFFFFFFFFFFFFFFF
    state ^= (state << 13) & mask64
    state &= mask64
    state ^= (state >> 7) & mask64
    state &= mask64
    state ^= (state << 17) & mask64
    state &= mask64
    # Standard xorshift64* multiplier
    return state, (state * 0x2545F4914F6CDD1D) & mask64


def find_prefix_match(target_prefix: bytes, prefix_bits: int, rounds: int, 
                      max_attempts: int = 10_000_000, seed: int = None) -> Tuple[int, bytes]:
    """
    Search for an input that produces a hash with matching prefix.
    
    Args:
        target_prefix: Target prefix bytes to match (at least prefix_bits bits)
        prefix_bits: Number of bits in prefix (any value 1-256)
        rounds: Number of SHA-256 compression rounds
        max_attempts: Maximum attempts before giving up
        seed: Optional seed for deterministic RNG (xorshift64*)
    
    Returns:
        Tuple of (attempts, matching_hash)
    """
    # Prepare target: high bits of first word (big-endian, matches GPU)
    # Place prefix bytes at high bytes of first 32-bit word
    target_int = int.from_bytes(target_prefix, 'big')
    # Shift prefix to high bits of 32-bit word (match GPU big-endian padding)
    target_int <<= (32 - len(target_prefix) * 8)
    if prefix_bits < 32:
        # Mask to high bits of 32-bit word
        target_int &= (0xFFFFFFFF << (32 - prefix_bits))
    else:
        target_int &= 0xFFFFFFFF
    
    # Initialize RNG state
    if seed is not None:
        rng_state = seed
        use_deterministic = True
    else:
        use_deterministic = False
    
    for attempt in range(1, max_attempts + 1):
        # Generate 32-byte input
        if use_deterministic:
            # Generate 4 x 64-bit values = 32 bytes
            input_bytes = bytearray(32)
            for i in range(4):
                rng_state, rand64 = xorshift64star(rng_state)
                input_bytes[i*8:(i+1)*8] = rand64.to_bytes(8, 'big')
            candidate = bytes(input_bytes)
        else:
            candidate = os.urandom(32)
        
        hash_result = sha256_reduced(candidate, rounds)
        
        # Compare high bits of first word (big-endian, matches GPU)
        first_word = struct.unpack('>I', hash_result[:4])[0]
        if prefix_bits < 32:
            mask = 0xFFFFFFFF << (32 - prefix_bits)
        else:
            mask = 0xFFFFFFFF
        
        if (first_word & mask) == (target_int & mask):
            return attempt, hash_result
    
    return max_attempts, b''


@dataclass
class TrialResult:
    trial: int
    attempts: int
    success: bool
    hash_hex: str


@dataclass
class ExperimentResult:
    rounds: int
    prefix_bits: int
    trials: int
    expected_attempts: int
    trial_results: List[TrialResult]
    total_time_seconds: float
    avg_attempts: float
    hashes_per_second: float
    ratio_to_expected: float


def run_experiment(rounds: int, prefix_bits: int, trials: int, 
                   seed: int = None) -> ExperimentResult:
    """
    Run a full experiment with multiple trials.
    
    Args:
        rounds: SHA-256 compression rounds
        prefix_bits: Target prefix bits to match
        trials: Number of independent trials
        seed: Random seed for reproducibility
    
    Returns:
        ExperimentResult with all statistics
    """
    if seed is not None:
        random.seed(seed)
    
    # Generate a fixed target prefix for all trials (deterministic from seed)
    if seed is not None:
        rng_state = seed
        mask64 = 0xFFFFFFFFFFFFFFFF
        target_bytes = bytearray()
        target_len = (prefix_bits + 7) // 8
        while len(target_bytes) < target_len:
            rng_state ^= (rng_state << 13) & mask64
            rng_state &= mask64
            rng_state ^= (rng_state >> 7) & mask64
            rng_state &= mask64
            rng_state ^= (rng_state << 17) & mask64
            rng_state &= mask64
            rand64 = (rng_state * 0x2545F4914F6CDD1D) & mask64
            target_bytes.extend(rand64.to_bytes(8, 'big'))
        target_prefix = bytes(target_bytes[:target_len])
        print(f"Target prefix (deterministic): {target_prefix.hex()}")
    else:
        target_prefix = os.urandom((prefix_bits + 7) // 8)
    
    trial_results = []
    total_attempts = 0
    start_time = time.perf_counter()
    
    for trial in range(1, trials + 1):
        trial_start = time.perf_counter()
        # Use deterministic RNG with trial-specific seed if main seed provided
        trial_seed = seed + trial if seed is not None else None
        attempts, match_hash = find_prefix_match(target_prefix, prefix_bits, rounds, seed=trial_seed)
        trial_time = time.perf_counter() - trial_start
        
        success = attempts < 10_000_000
        total_attempts += attempts
        
        trial_results.append(TrialResult(
            trial=trial,
            attempts=attempts,
            success=success,
            hash_hex=match_hash.hex() if success else ''
        ))
        
        print(f"  Trial {trial:2d}/{trials}: {attempts:8d} attempts "
              f"({'OK' if success else 'TIMEOUT'})  {trial_time:.3f}s")
    
    total_time = time.perf_counter() - start_time
    expected = 2 ** prefix_bits
    avg_attempts = total_attempts / trials
    hashes_per_sec = total_attempts / total_time if total_time > 0 else 0
    ratio = avg_attempts / expected if expected > 0 else 0
    
    return ExperimentResult(
        rounds=rounds,
        prefix_bits=prefix_bits,
        trials=trials,
        expected_attempts=expected,
        trial_results=trial_results,
        total_time_seconds=total_time,
        avg_attempts=avg_attempts,
        hashes_per_second=hashes_per_sec,
        ratio_to_expected=ratio
    )


def verify_implementation():
    """Verify reduced-round implementation against hashlib for 64 rounds."""
    print("Verifying 64-round implementation against hashlib...")
    
    test_inputs = [
        b"",
        b"abc",
        b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
        os.urandom(32),
        os.urandom(64),
        os.urandom(100),
    ]
    
    all_pass = True
    for data in test_inputs:
        expected = hashlib.sha256(data).digest()
        actual = sha256_reduced(data, rounds=64)
        if expected != actual:
            print(f"  FAIL: {data[:20].hex()}... expected {expected.hex()}, got {actual.hex()}")
            all_pass = False
        else:
            print(f"  PASS: {data[:20].hex()}...")
    
    if all_pass:
        print("  All verification tests PASSED.")
    else:
        print("  Some verification tests FAILED.")
        sys.exit(1)
    
    return all_pass


def save_results(result: ExperimentResult, output_dir: str = "."):
    """Save experiment results to JSON log file."""
    os.makedirs(output_dir, exist_ok=True)
    
    filename = f"hashbreak_exp01_r{result.rounds}_b{result.prefix_bits}_t{result.trials}.json"
    filepath = os.path.join(output_dir, filename)
    
    # Convert to serializable dict
    data = asdict(result)
    data['trial_results'] = [asdict(tr) for tr in result.trial_results]
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"Results saved to: {filepath}")


def print_summary(result: ExperimentResult):
    """Print experiment summary."""
    print(f"\n{'='*60}")
    print(f"EXPERIMENT SUMMARY")
    print(f"{'='*60}")
    print(f"Rounds:              {result.rounds}")
    print(f"Prefix bits:         {result.prefix_bits}")
    print(f"Trials:              {result.trials}")
    print(f"Expected attempts:   {result.expected_attempts:,}")
    print(f"Average attempts:    {result.avg_attempts:,.1f}")
    print(f"Ratio to expected:   {result.ratio_to_expected:.4f}")
    print(f"Total time:          {result.total_time_seconds:.3f}s")
    print(f"Hashes/second:       {result.hashes_per_second:,.0f}")
    print(f"{'='*60}")
    
    if result.ratio_to_expected < 0.9:
        print(">>> OBSERVED: Fewer attempts than expected (ratio < 0.9)")
    elif result.ratio_to_expected > 1.1:
        print(">>> OBSERVED: More attempts than expected (ratio > 1.1)")
    else:
        print(">>> OBSERVED: Consistent with random function expectation")


def main():
    parser = argparse.ArgumentParser(
        description="Project HASHBREAK — Experiment 01: Reduced-round SHA-256 prefix search"
    )
    parser.add_argument('--rounds', type=int, choices=[8, 16, 32, 64],
                        help='Number of SHA-256 compression rounds (required unless --verify)')
    parser.add_argument('--bits', type=int, default=12,
                        help='Target prefix bits to match (default: 12)')
    parser.add_argument('--trials', type=int, default=20,
                        help='Number of independent trials (default: 20)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    parser.add_argument('--verify', action='store_true',
                        help='Verify implementation against hashlib and exit')
    parser.add_argument('--output-dir', type=str, default='.',
                        help='Directory for JSON output (default: current)')
    
    args = parser.parse_args()
    
    if args.verify:
        verify_implementation()
        return
    
    if args.rounds is None:
        parser.error("--rounds is required unless --verify is used")
    
    # Validate bits
    if args.bits < 1 or args.bits > 256:
        print("Error: --bits must be between 1 and 256")
        sys.exit(1)
    
    print(f"\nProject HASHBREAK — Experiment 01")
    print(f"Configuration: {args.rounds} rounds, {args.bits}-bit prefix, {args.trials} trials")
    if args.seed:
        print(f"Random seed: {args.seed}")
    print(f"{'-'*60}")
    
    result = run_experiment(args.rounds, args.bits, args.trials, args.seed)
    print_summary(result)
    save_results(result, args.output_dir)


if __name__ == '__main__':
    main()