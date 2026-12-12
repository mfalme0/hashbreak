#!/usr/bin/env python3
"""
Project HASHBREAK — Experiment 01 CUDA
Reduced-round SHA-256 collision search for 12-bit prefix matches on RTX 3050.

Uses CuPy for GPU acceleration without requiring nvcc installation.
RNG: xorshift64* to match CPU implementation exactly.
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from typing import List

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


# CUDA Kernel for reduced-round SHA-256 with xorshift64* RNG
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

// xorshift64* RNG - matches CPU implementation exactly
__device__ __forceinline__ uint64_t xorshift64star(uint64_t* state) {
    uint64_t s = *state;
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    *state = s;
    return s * 0x2545F4914F6CDD1DULL;  // xorshift64* multiplier
}

__device__ void sha256_compress(const uint32_t* block, uint32_t* state, int rounds) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) w[i] = block[i];
    for (int i = 16; i < 64; i++) w[i] = GAMMA1(w[i-2]) + w[i-7] + GAMMA0(w[i-15]) + w[i-16];
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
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
    for (int i = 0; i < rounds; i++) {
        uint32_t t1 = h + SIGMA1(e) + CH(e, f, g) + K[i] + w[i];
        uint32_t t2 = SIGMA0(a) + MAJ(a, b, c);
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

__device__ void sha256_pad_and_hash(const uint8_t* input, int input_len, uint32_t* output, int rounds) {
    uint8_t block[64];
    for (int i = 0; i < 64; i++) block[i] = 0;
    for (int i = 0; i < input_len; i++) block[i] = input[i];
    block[input_len] = 0x80;
    uint64_t bit_len = (uint64_t)input_len * 8;
    block[56] = (bit_len >> 56) & 0xFF; block[57] = (bit_len >> 48) & 0xFF;
    block[58] = (bit_len >> 40) & 0xFF; block[59] = (bit_len >> 32) & 0xFF;
    block[60] = (bit_len >> 24) & 0xFF; block[61] = (bit_len >> 16) & 0xFF;
    block[62] = (bit_len >> 8) & 0xFF; block[63] = bit_len & 0xFF;
    uint32_t state[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
    };
    uint32_t block_u32[16];
    for (int i = 0; i < 16; i++) {
        block_u32[i] = (block[i*4] << 24) | (block[i*4+1] << 16) | (block[i*4+2] << 8) | block[i*4+3];
    }
    sha256_compress(block_u32, state, rounds);
    for (int i = 0; i < 8; i++) output[i] = state[i];
}

// Sequential search kernel - single thread, matches CPU exactly
extern "C" __global__ void search_kernel_sequential(
    const uint32_t* target_prefix,
    int prefix_bits,
    int rounds,
    int max_attempts,
    uint32_t* found_hash,
    int* found_flag,
    unsigned long long* attempts_counter,
    unsigned long long seed
) {
    uint64_t rng_state = seed;
    
    uint32_t target[4] = {target_prefix[0], target_prefix[1], target_prefix[2], target_prefix[3]};
    uint32_t mask = (prefix_bits >= 32) ? 0xFFFFFFFFu : ((0xFFFFFFFFu << (32 - prefix_bits)) & 0xFFFFFFFFu);
    
    unsigned long long local_attempts = 0;
    
    for (int attempt = 0; attempt < max_attempts; attempt++) {
        // xorshift64* generates 64 bits; need 4 for 32 bytes
        uint64_t r0 = xorshift64star(&rng_state);
        uint64_t r1 = xorshift64star(&rng_state);
        uint64_t r2 = xorshift64star(&rng_state);
        uint64_t r3 = xorshift64star(&rng_state);
        
        uint8_t input[32];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            input[i] = (r0 >> (56 - i*8)) & 0xFF;
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            input[8+i] = (r1 >> (56 - i*8)) & 0xFF;
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            input[16+i] = (r2 >> (56 - i*8)) & 0xFF;
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            input[24+i] = (r3 >> (56 - i*8)) & 0xFF;
        }
        
        uint32_t hash[8];
        sha256_pad_and_hash(input, 32, hash, rounds);
        
        local_attempts++;
        
        if ((hash[0] & mask) == (target[0] & mask)) {
            for (int i = 0; i < 8; i++) found_hash[i] = hash[i];
            *found_flag = 1;
            break;
        }
    }
    *attempts_counter = local_attempts;
}

// Parallel search with proper work distribution (no race inflation)
extern "C" __global__ void search_kernel_parallel(
    const uint32_t* target_prefix,
    int prefix_bits,
    int rounds,
    int max_attempts,
    uint32_t* found_hash,
    volatile int* found_flag,
    unsigned long long* attempts_counter,
    unsigned long long seed
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int num_threads = gridDim.x * blockDim.x;
    
    // Each thread gets a unique RNG stream (leapfrog / block split)
    uint64_t rng_state = seed + (uint64_t)tid * 0x9e3779b97f4a7c15ULL;
    
    uint32_t target[4] = {target_prefix[0], target_prefix[1], target_prefix[2], target_prefix[3]};
    uint32_t mask = (prefix_bits >= 32) ? 0xFFFFFFFFu : ((0xFFFFFFFFu << (32 - prefix_bits)) & 0xFFFFFFFFu);
    
    unsigned long long local_attempts = 0;
    
    for (int attempt = 0; attempt < max_attempts; attempt += num_threads) {
        if (found_flag[0]) break;
        
        // 4 x 64-bit = 32 bytes per attempt
        uint64_t r0 = xorshift64star(&rng_state);
        uint64_t r1 = xorshift64star(&rng_state);
        uint64_t r2 = xorshift64star(&rng_state);
        uint64_t r3 = xorshift64star(&rng_state);
        
        uint8_t input[32];
        #pragma unroll
        for (int i = 0; i < 8; i++) input[i] = (r0 >> (56 - i*8)) & 0xFF;
        #pragma unroll
        for (int i = 0; i < 8; i++) input[8+i] = (r1 >> (56 - i*8)) & 0xFF;
        #pragma unroll
        for (int i = 0; i < 8; i++) input[16+i] = (r2 >> (56 - i*8)) & 0xFF;
        #pragma unroll
        for (int i = 0; i < 8; i++) input[24+i] = (r3 >> (56 - i*8)) & 0xFF;
        
        uint32_t hash[8];
        sha256_pad_and_hash(input, 32, hash, rounds);
        
        local_attempts++;
        
        if ((hash[0] & mask) == (target[0] & mask)) {
            if (atomicCAS((int*)found_flag, 0, 1) == 0) {
                for (int i = 0; i < 8; i++) found_hash[i] = hash[i];
            }
            __threadfence();
            break;
        }
    }
    atomicAdd(attempts_counter, local_attempts);
}
'''


def compile_kernels():
    """Compile the CUDA kernels using CuPy's NVRTC."""
    print("Compiling CUDA kernels with NVRTC...")
    module = cp.RawModule(code=SHA256_KERNEL, backend='nvrtc')
    return {
        'sequential': module.get_function('search_kernel_sequential'),
        'parallel': module.get_function('search_kernel_parallel')
    }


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
    mode: str  # 'sequential' or 'parallel'
    trial_results: List[TrialResult]
    total_time_seconds: float
    avg_attempts: float
    hashes_per_second: float
    ratio_to_expected: float


def run_cuda_trial(kernel, target_prefix: bytes, prefix_bits: int, rounds: int,
                   max_attempts: int, seed: int, mode: str = 'sequential') -> TrialResult:
    """Run a single trial on GPU."""
    
    # Prepare target prefix - pad to 16 bytes for 4 uint32
    target_padded = target_prefix.ljust(16, b'\x00')
    target_np = np.frombuffer(target_padded, dtype='>u4')
    target_gpu = cp.asarray(target_np, dtype=cp.uint32)
    
    # Output buffers
    found_hash = cp.zeros(8, dtype=cp.uint32)
    found_flag = cp.zeros(1, dtype=cp.int32)
    attempts_counter = cp.zeros(1, dtype=cp.uint64)
    
    # Launch kernel
    start_time = time.perf_counter()
    if mode == 'sequential':
        kernel((1,), (1,), (target_gpu, np.int32(prefix_bits), np.int32(rounds),
                 np.int32(max_attempts), found_hash, found_flag,
                 attempts_counter, np.uint64(seed)))
    else:  # parallel
        kernel((1024,), (256,), (target_gpu, np.int32(prefix_bits), np.int32(rounds),
                  np.int32(max_attempts), found_hash, found_flag,
                  attempts_counter, np.uint64(seed)))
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
                        mode: str = 'sequential', max_attempts: int = 10_000_000,
                        target_prefix: bytes = None) -> ExperimentResult:
    """Run full experiment on GPU."""
    
    if seed is not None:
        np.random.seed(seed)
    
    kernels = compile_kernels()
    kernel = kernels[mode]
    
    # Generate fixed target prefix for all trials (match CPU: prefix_bits // 8 bytes)
    if target_prefix is None:
        target_prefix = os.urandom((prefix_bits + 7) // 8)
    elif len(target_prefix) < (prefix_bits + 7) // 8:
        target_prefix = target_prefix + os.urandom(((prefix_bits + 7) // 8) - len(target_prefix))
    
    trial_results = []
    total_attempts = 0
    total_time = 0.0
    
    mode_str = 'sequential (1 thread)' if mode == 'sequential' else 'parallel (262144 threads)'
    print(f"  GPU Mode: {mode_str}")
    
    for trial in range(1, trials + 1):
        trial_seed = seed + trial if seed is not None else None
        print(f"  Trial {trial:2d}/{trials}...", end=' ', flush=True)
        
        result = run_cuda_trial(
            kernel, target_prefix, prefix_bits, rounds,
            max_attempts, trial_seed or np.random.randint(0, 2**31),
            mode
        )
        
        result.trial = trial
        trial_results.append(result)
        total_attempts += result.attempts
        total_time += result.time_seconds
        
        status = 'OK' if result.success else 'TIMEOUT'
        print(f"{result.attempts:10d} attempts ({status})  {result.time_seconds:.4f}s  {result.hashes_per_second:,.0f} H/s")
    
    expected = 2 ** prefix_bits
    avg_attempts = total_attempts / trials
    hashes_per_sec = total_attempts / total_time if total_time > 0 else 0
    ratio = avg_attempts / expected if expected > 0 else 0
    
    return ExperimentResult(
        rounds=rounds,
        prefix_bits=prefix_bits,
        trials=trials,
        expected_attempts=expected,
        mode=mode,
        trial_results=trial_results,
        total_time_seconds=total_time,
        avg_attempts=avg_attempts,
        hashes_per_second=hashes_per_sec,
        ratio_to_expected=ratio
    )


def save_results(result: ExperimentResult, output_dir: str = "."):
    """Save experiment results to JSON log file."""
    os.makedirs(output_dir, exist_ok=True)
    
    filename = f"hashbreak_exp01_cuda_r{result.rounds}_b{result.prefix_bits}_t{result.trials}_{result.mode}.json"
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
    print(f"Mode:                {result.mode}")
    print(f"Expected attempts:   {result.expected_attempts:,}")
    print(f"Average attempts:    {result.avg_attempts:,.1f}")
    print(f"Ratio to expected:   {result.ratio_to_expected:.4f}")
    print(f"Total time:          {result.total_time_seconds:.4f}s")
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
    parser.add_argument('--mode', type=str, default='sequential',
                        choices=['sequential', 'parallel'],
                        help='Search mode: sequential (1 thread, matches CPU) or parallel (262K threads, throughput)')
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
    
    # Generate target prefix deterministically from seed (match CPU)
    target_prefix = None
    if args.seed is not None:
        # Use xorshift64* to generate target prefix from seed
        rng_state = args.seed
        mask64 = 0xFFFFFFFFFFFFFFFF
        target_bytes = bytearray()
        target_len = (args.bits + 7) // 8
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
    
    result = run_cuda_experiment(
        args.rounds, args.bits, args.trials, args.seed,
        args.mode, args.max_attempts, target_prefix
    )
    print_summary(result)
    save_results(result, args.output_dir)


if __name__ == '__main__':
    main()