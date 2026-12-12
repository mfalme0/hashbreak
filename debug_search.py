import cupy as cp
import numpy as np
import os

# Debug kernel that prints first few hashes
DEBUG_KERNEL = r'''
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

extern "C" __global__ void debug_search_kernel(
    const uint32_t* target_prefix,
    int prefix_bits,
    int rounds,
    int max_attempts,
    uint32_t* found_hash,
    int* found_flag,
    unsigned long long* attempts_counter,
    unsigned long long seed,
    uint32_t* debug_hashes,
    int* debug_count
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    
    unsigned long long rng_state = seed ^ ((unsigned long long)(tid + 1) * 0x9e3779b97f4a7c15ULL);
    
    uint32_t target[4] = {target_prefix[0], target_prefix[1], target_prefix[2], target_prefix[3]};
    uint32_t mask = (prefix_bits >= 32) ? 0xFFFFFFFFu : ((0xFFFFFFFFu << (32 - prefix_bits)) & 0xFFFFFFFFu);
    
    unsigned long long local_attempts = 0;
    
    for (int attempt = 0; attempt < max_attempts; attempt += stride) {
        if (found_flag[0]) break;
        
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
        
        // Debug: store first few hashes from thread 0
        if (tid == 0 && local_attempts <= 4) {
            int idx = atomicAdd(debug_count, 1);
            if (idx < 4) {
                debug_hashes[idx * 8 + 0] = hash[0];
                debug_hashes[idx * 8 + 1] = hash[1];
            }
        }
        
        if ((hash[0] & mask) == (target[0] & mask)) {
            if (atomicCAS(found_flag, 0, 1) == 0) {
                for (int i = 0; i < 8; i++) found_hash[i] = hash[i];
            }
            break;
        }
    }
    atomicAdd(attempts_counter, local_attempts);
}
'''

# Test with a known target
module = cp.RawModule(code=DEBUG_KERNEL, backend='nvrtc')
kernel = module.get_function('debug_search_kernel')

# Use a simple target: first 12 bits = 0
target = np.array([0x00000000, 0, 0, 0], dtype=np.uint32)
target_gpu = cp.asarray(target)

found_hash = cp.zeros(8, dtype=cp.uint32)
found_flag = cp.zeros(1, dtype=cp.int32)
attempts_counter = cp.zeros(1, dtype=cp.uint64)
debug_hashes = cp.zeros(32, dtype=cp.uint32)  # 4 hashes * 8 words
debug_count = cp.zeros(1, dtype=cp.int32)

seed = 12345
kernel((1,), (256,), (target_gpu, np.int32(12), np.int32(8), np.int32(10000),
         found_hash, found_flag, attempts_counter, np.uint64(seed),
         debug_hashes, debug_count))
cp.cuda.Stream.null.synchronize()

print("Found:", int(found_flag[0]))
print("Attempts:", int(attempts_counter[0]))
print("Debug count:", int(debug_count[0]))

if int(debug_count[0]) > 0:
    h = debug_hashes.get()
    print("\nFirst few hashes from thread 0:")
    for i in range(min(4, int(debug_count[0]))):
        print(f"  Hash {i}: {h[i*8]:08x} {h[i*8+1]:08x} ...")
        print(f"    hash[0] & 0xFFF00000 = {h[i*8] & 0xFFF00000:08x}")
        print(f"    target[0] & 0xFFF00000 = {target[0] & 0xFFF00000:08x}")
        print(f"    Match: {(h[i*8] & 0xFFF00000) == (target[0] & 0xFFF00000)}")

# Also check CPU for same seed
print("\n--- CPU verification with same seed ---")
import random
random.seed(seed)
# Generate same first random input as thread 0
# Mask to 64 bits after each operation to match CUDA unsigned long long
MASK64 = (1 << 64) - 1
rng_state = (seed ^ (1 * 0x9e3779b97f4a7c15)) & MASK64
for _ in range(1):
    rng_state = (rng_state ^ (rng_state << 13)) & MASK64
    rng_state = (rng_state ^ (rng_state >> 7)) & MASK64
    rng_state = (rng_state ^ (rng_state << 17)) & MASK64
    r0 = rng_state & 0xFFFFFFFF
    rng_state = (rng_state ^ (rng_state << 13)) & MASK64
    rng_state = (rng_state ^ (rng_state >> 7)) & MASK64
    rng_state = (rng_state ^ (rng_state << 17)) & MASK64
    r1 = rng_state & 0xFFFFFFFF
    rng_state = (rng_state ^ (rng_state << 13)) & MASK64
    rng_state = (rng_state ^ (rng_state >> 7)) & MASK64
    rng_state = (rng_state ^ (rng_state << 17)) & MASK64
    r2 = rng_state & 0xFFFFFFFF
    rng_state = (rng_state ^ (rng_state << 13)) & MASK64
    rng_state = (rng_state ^ (rng_state >> 7)) & MASK64
    rng_state = (rng_state ^ (rng_state << 17)) & MASK64
    r3 = rng_state & 0xFFFFFFFF
    rng_state = (rng_state ^ (rng_state << 13)) & MASK64
    rng_state = (rng_state ^ (rng_state >> 7)) & MASK64
    rng_state = (rng_state ^ (rng_state << 17)) & MASK64
    r4 = rng_state & 0xFFFFFFFF
    rng_state = (rng_state ^ (rng_state << 13)) & MASK64
    rng_state = (rng_state ^ (rng_state >> 7)) & MASK64
    rng_state = (rng_state ^ (rng_state << 17)) & MASK64
    r5 = rng_state & 0xFFFFFFFF
    rng_state = (rng_state ^ (rng_state << 13)) & MASK64
    rng_state = (rng_state ^ (rng_state >> 7)) & MASK64
    rng_state = (rng_state ^ (rng_state << 17)) & MASK64
    r6 = rng_state & 0xFFFFFFFF
    rng_state = (rng_state ^ (rng_state << 13)) & MASK64
    rng_state = (rng_state ^ (rng_state >> 7)) & MASK64
    rng_state = (rng_state ^ (rng_state << 17)) & MASK64
    r7 = rng_state & 0xFFFFFFFF

input_bytes = bytes([
    (r0 >> 24) & 0xFF, (r0 >> 16) & 0xFF, (r0 >> 8) & 0xFF, r0 & 0xFF,
    (r1 >> 24) & 0xFF, (r1 >> 16) & 0xFF, (r1 >> 8) & 0xFF, r1 & 0xFF,
    (r2 >> 24) & 0xFF, (r2 >> 16) & 0xFF, (r2 >> 8) & 0xFF, r2 & 0xFF,
    (r3 >> 24) & 0xFF, (r3 >> 16) & 0xFF, (r3 >> 8) & 0xFF, r3 & 0xFF,
    (r4 >> 24) & 0xFF, (r4 >> 16) & 0xFF, (r4 >> 8) & 0xFF, r4 & 0xFF,
    (r5 >> 24) & 0xFF, (r5 >> 16) & 0xFF, (r5 >> 8) & 0xFF, r5 & 0xFF,
    (r6 >> 24) & 0xFF, (r6 >> 16) & 0xFF, (r6 >> 8) & 0xFF, r6 & 0xFF,
    (r7 >> 24) & 0xFF, (r7 >> 16) & 0xFF, (r7 >> 8) & 0xFF, r7 & 0xFF,
])

from experiment01 import sha256_reduced
cpu_hash = sha256_reduced(input_bytes, rounds=8)
cpu_words = list(__import__('struct').unpack('>8I', cpu_hash))
print(f"CPU hash[0]: {cpu_words[0]:08x}")
print(f"CPU hash[0] & 0xFFF00000: {cpu_words[0] & 0xFFF00000:08x}")