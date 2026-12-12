#!/usr/bin/env python3
"""
Project HASHBREAK — Experiment 01 CUDA
Reduced-round SHA-256 collision search for 12-bit prefix matches on RTX 3050.

Uses CuPy for GPU acceleration without requiring nvcc installation.
"""

import argparse
import json
import os
import struct
import sys
import time
from dataclasses import dataclass, asdict
from typing import List, Tuple

import cupy as cp
import numpy as np

# SHA-256 constants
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

IV = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
]

# CUDA Kernel for reduced-round SHA-256
# Using only CUDA built-in types (no standard library headers)
SHA256_KERNEL = r'''
#define ROTR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
#define SIGMA0(x) (ROTR(x, 2) ^ ROTR(x, 13) ^ ROTR(x, 22))
#define SIGMA1(x) (ROTR(x, 6) ^ ROTR(x, 11) ^ ROTR(x, 25))
#define GAMMA0(x) (ROTR(x, 7) ^ ROTR(x, 18) ^ ((x) >> 3))
#define GAMMA1(x) (ROTR(x, 17) ^ ROTR(x, 19) ^ ((x) >> 10))
#define CH(x, y, z) (((x) & (y)) ^ (~(x) & (z)))
#define MAJ(x, y, z) (((x) & (y)) ^ ((x) & (z)) ^ ((y) & (z)))

typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned char uint8_t;

__device__ void sha256_compress(const uint32_t* block, uint32_t* state, int rounds) {
    uint32_t w[64];
    
    // Load message schedule
    for (int i = 0; i < 16; i++) {
        w[i] = block[i];
    }
    
    for (int i = 16; i < 64; i++) {
        w[i] = GAMMA1(w[i-2]) + w[i-7] + GAMMA0(w[i-15]) + w[i-16];
    }
    
    // Working variables
    uint32_t a = state[0];
    uint32_t b = state[1];
    uint32_t c = state[2];
    uint32_t d = state[3];
    uint32_t e = state[4];
    uint32_t f = state[5];
    uint32_t g = state[6];
    uint32_t h = state[7];
    
    // K constants
    const uint32_t K[64] = {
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
    };
    
    // Main compression loop
    for (int i = 0; i < rounds; i++) {
        uint32_t t1 = h + SIGMA1(e) + CH(e, f, g) + K[i] + w[i];
        uint32_t t2 = SIGMA0(a) + MAJ(a, b, c);
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

__device__ void sha256_pad_and_hash(const uint8_t* input, int input_len, uint32_t* output, int rounds) {
    // Pre-processing: padding (single block for 32-byte input)
    uint8_t block[64];
    for (int i = 0; i < 64; i++) block[i] = 0;
    for (int i = 0; i < input_len; i++) block[i] = input[i];
    block[input_len] = 0x80;
    // Length in bits at the end
    uint64_t bit_len = (uint64_t)input_len * 8;
    block[56] = (bit_len >> 56) & 0xFF;
    block[57] = (bit_len >> 48) & 0xFF;
    block[58] = (bit_len >> 40) & 0xFF;
    block[59] = (bit_len >> 32) & 0xFF;
    block[60] = (bit_len >> 24) & 0xFF;
    block[61] = (bit_len >> 16) & 0xFF;
    block[62] = (bit_len >> 8) & 0xFF;
    block[63] = bit_len & 0xFF;
    
    // Initialize hash state
    uint32_t state[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
    };
    
    // Convert block to uint32_t array (big endian)
    uint32_t block_u32[16];
    for (int i = 0; i < 16; i++) {
        block_u32[i] = (block[i*4] << 24) | (block[i*4+1] << 16) | (block[i*4+2] << 8) | block[i*4+3];
    }
    
    // Compress
    sha256_compress(block_u32, state, rounds);
    
    // Output
    for (int i = 0; i < 8; i++) {
        output[i] = state[i];
    }
}

extern "C" __global__ void search_kernel(
    const uint32_t* target_prefix,
    int prefix_bits,
    int rounds,
    int max_attempts,
    uint32_t* found_hash,
    volatile int* found_flag,
    unsigned long long* attempts_counter,
    unsigned long long seed
) {
    // Each thread searches independently
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    
    // Simple XORSHIFT RNG per thread
    unsigned long long rng_state = seed ^ ((unsigned long long)(tid + 1) * 0x9e3779b97f4a7c15ULL);
    
    // Target prefix as 128-bit value
    uint32_t target[4] = {target_prefix[0], target_prefix[1], target_prefix[2], target_prefix[3]};
    
    // Mask for prefix bits (HIGH bits of first word for big-endian SHA-256)
    uint32_t mask;
    if (prefix_bits >= 32) {
        mask = 0xFFFFFFFFu;
    } else {
        mask = (0xFFFFFFFFu << (32 - prefix_bits)) & 0xFFFFFFFFu;
    }
    
    unsigned long long local_attempts = 0;
    
    for (int attempt = 0; attempt < max_attempts; attempt += stride) {
        // Volatile read forces global memory access for immediate visibility
        if (found_flag[0]) break;
        
        // XORSHIFT RNG - generate 8 uint32 for 32 bytes
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        uint32_t r0 = (uint32_t)rng_state;
        
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        uint32_t r1 = (uint32_t)rng_state;
        
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        uint32_t r2 = (uint32_t)rng_state;
        
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        uint32_t r3 = (uint32_t)rng_state;
        
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        uint32_t r4 = (uint32_t)rng_state;
        
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        uint32_t r5 = (uint32_t)rng_state;
        
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        uint32_t r6 = (uint32_t)rng_state;
        
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        uint32_t r7 = (uint32_t)rng_state;
        
        // Generate random 32-byte input
        uint8_t input[32];
        input[0] = (r0 >> 24) & 0xFF; input[1] = (r0 >> 16) & 0xFF; input[2] = (r0 >> 8) & 0xFF; input[3] = r0 & 0xFF;
        input[4] = (r1 >> 24) & 0xFF; input[5] = (r1 >> 16) & 0xFF; input[6] = (r1 >> 8) & 0xFF; input[7] = r1 & 0xFF;
        input[8] = (r2 >> 24) & 0xFF; input[9] = (r2 >> 16) & 0xFF; input[10] = (r2 >> 8) & 0xFF; input[11] = r2 & 0xFF;
        input[12] = (r3 >> 24) & 0xFF; input[13] = (r3 >> 16) & 0xFF; input[14] = (r3 >> 8) & 0xFF; input[15] = r3 & 0xFF;
        input[16] = (r4 >> 24) & 0xFF; input[17] = (r4 >> 16) & 0xFF; input[18] = (r4 >> 8) & 0xFF; input[19] = r4 & 0xFF;
        input[20] = (r5 >> 24) & 0xFF; input[21] = (r5 >> 16) & 0xFF; input[22] = (r5 >> 8) & 0xFF; input[23] = r5 & 0xFF;
        input[24] = (r6 >> 24) & 0xFF; input[25] = (r6 >> 16) & 0xFF; input[26] = (r6 >> 8) & 0xFF; input[27] = r6 & 0xFF;
        input[28] = (r7 >> 24) & 0xFF; input[29] = (r7 >> 16) & 0xFF; input[30] = (r7 >> 8) & 0xFF; input[31] = r7 & 0xFF;
        
        uint32_t hash[8];
        sha256_pad_and_hash(input, 32, hash, rounds);
        
        local_attempts++;
        
        // Check prefix match
        if ((hash[0] & mask) == (target[0] & mask)) {
            // Atomic check to see if another thread already found it
            if (atomicCAS((int*)found_flag, 0, 1) == 0) {
                // We won the race - copy result
                for (int i = 0; i < 8; i++) {
                    found_hash[i] = hash[i];
                }
            }
            __threadfence(); // Ensure write is visible to other threads
            break;
        }
    }
    
    // Add local attempts to global counter
    atomicAdd(attempts_counter, local_attempts);
}
'''


def compile_kernel():
    """Compile the CUDA kernel using CuPy's NVRTC (runtime compilation)."""
    print("Compiling CUDA kernel with NVRTC...")
    module = cp.RawModule(code=SHA256_KERNEL, backend='nvrtc')
    return module.get_function('search_kernel')


@dataclass
class TrialResult:
    trial: int
    attempts: int
    success: bool
    hash_hex: str
    time_seconds: float
    hashes_per_second: float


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


def run_cuda_trial(kernel, target_prefix: bytes, prefix_bits: int, rounds: int,
                   max_attempts: int, seed: int, block_size: int = 256,
                   grid_size: int = 1024) -> TrialResult:
    """Run a single trial on GPU."""
    
    # Prepare target prefix (128 bits = 4 uint32)
    target_np = np.frombuffer(target_prefix[:16], dtype='>u4')
    if len(target_np) < 4:
        target_np = np.pad(target_np, (0, 4 - len(target_np)), constant_values=0)
    target_gpu = cp.asarray(target_np, dtype=cp.uint32)
    
    # Output buffers
    found_hash = cp.zeros(8, dtype=cp.uint32)
    found_flag = cp.zeros(1, dtype=cp.int32)
    attempts_counter = cp.zeros(1, dtype=cp.uint64)
    
    # Launch kernel
    start_time = time.perf_counter()
    kernel(
        (grid_size,), (block_size,),
        (target_gpu, np.int32(prefix_bits), np.int32(rounds),
         np.int32(max_attempts), found_hash, found_flag,
         attempts_counter, np.uint64(seed))
    )
    cp.cuda.Stream.null.synchronize()
    elapsed = time.perf_counter() - start_time
    
    # Get results
    found = int(found_flag[0])
    total_attempts = int(attempts_counter[0])
    
    if found:
        hash_result = found_hash.get()
        hash_hex = ''.join(f'{h:08x}' for h in hash_result)
        success = True
    else:
        hash_hex = ''
        success = False
    
    hashes_per_sec = total_attempts / elapsed if elapsed > 0 else 0
    
    return TrialResult(
        trial=1,
        attempts=total_attempts,
        success=success,
        hash_hex=hash_hex,
        time_seconds=elapsed,
        hashes_per_second=hashes_per_sec
    )


def run_cuda_experiment(rounds: int, prefix_bits: int, trials: int, seed: int = None,
                        block_size: int = 256, grid_size: int = 1024,
                        max_attempts: int = 10_000_000) -> ExperimentResult:
    """Run full experiment on GPU."""
    
    if seed is not None:
        np.random.seed(seed)
    
    # Compile kernel
    kernel = compile_kernel()
    
    # Generate fixed target prefix for all trials
    target_prefix = os.urandom(16)  # 128 bits
    
    trial_results = []
    total_attempts = 0
    total_time = 0.0
    
    print(f"  GPU Config: {grid_size} blocks x {block_size} threads = {grid_size * block_size} parallel workers")
    
    for trial in range(1, trials + 1):
        trial_seed = seed + trial if seed is not None else None
        print(f"  Trial {trial:2d}/{trials}...", end=' ', flush=True)
        
        result = run_cuda_trial(
            kernel, target_prefix, prefix_bits, rounds,
            max_attempts, trial_seed or np.random.randint(0, 2**31),
            block_size, grid_size
        )
        
        # Update trial number
        result.trial = trial
        trial_results.append(result)
        total_attempts += result.attempts
        total_time += result.time_seconds
        
        status = 'OK' if result.success else 'TIMEOUT'
        print(f"{result.attempts:10d} attempts ({status})  {result.time_seconds:.3f}s  {result.hashes_per_second:,.0f} H/s")
    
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


def save_results(result: ExperimentResult, output_dir: str = "."):
    """Save experiment results to JSON log file."""
    os.makedirs(output_dir, exist_ok=True)
    
    filename = f"hashbreak_exp01_cuda_r{result.rounds}_b{result.prefix_bits}_t{result.trials}.json"
    filepath = os.path.join(output_dir, filename)
    
    data = asdict(result)
    data['trial_results'] = [asdict(tr) for tr in result.trial_results]
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"Results saved to: {filepath}")


def print_summary(result: ExperimentResult):
    """Print experiment summary."""
    print(f"\n{'='*60}")
    print(f"CUDA EXPERIMENT SUMMARY")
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
        description="Project HASHBREAK — Experiment 01 CUDA: Reduced-round SHA-256 prefix search on GPU"
    )
    parser.add_argument('--rounds', type=int, required=True,
                        choices=[8, 16, 32, 64],
                        help='Number of SHA-256 compression rounds')
    parser.add_argument('--bits', type=int, default=12,
                        help='Target prefix bits to match (default: 12)')
    parser.add_argument('--trials', type=int, default=20,
                        help='Number of independent trials (default: 20)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    parser.add_argument('--block-size', type=int, default=256,
                        help='CUDA block size (default: 256)')
    parser.add_argument('--grid-size', type=int, default=1024,
                        help='CUDA grid size (default: 1024)')
    parser.add_argument('--max-attempts', type=int, default=10_000_000,
                        help='Max attempts per trial (default: 10M)')
    parser.add_argument('--output-dir', type=str, default='.',
                        help='Directory for JSON output (default: current)')
    
    args = parser.parse_args()
    
    if args.bits < 1 or args.bits > 256:
        print("Error: --bits must be between 1 and 256")
        sys.exit(1)
    
    print(f"\nProject HASHBREAK — Experiment 01 CUDA")
    print(f"Configuration: {args.rounds} rounds, {args.bits}-bit prefix, {args.trials} trials")
    print(f"GPU: RTX 3050 (4GB) | CuPy {cp.__version__} | CUDA {cp.cuda.runtime.runtimeGetVersion()}")
    if args.seed:
        print(f"Random seed: {args.seed}")
    print(f"{'-'*60}")
    
    result = run_cuda_experiment(
        args.rounds, args.bits, args.trials, args.seed,
        args.block_size, args.grid_size, args.max_attempts
    )
    print_summary(result)
    save_results(result, args.output_dir)


if __name__ == '__main__':
    main()