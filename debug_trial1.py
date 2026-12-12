"""Debug trial 1 for CPU vs GPU"""

import struct

# CPU xorshift64*
def xorshift64star_cpu(state):
    mask64 = 0xFFFFFFFFFFFFFFFF
    state ^= (state << 13) & mask64
    state &= mask64
    state ^= (state >> 7) & mask64
    state &= mask64
    state ^= (state << 17) & mask64
    state &= mask64
    return state, (state * 0x2545F4914F6CDD1D) & mask64

# GPU sha256
from experiment01 import sha256_reduced

# Trial 1 seed
seed = 12346
target_prefix = bytes.fromhex('248f')
print(f"Seed: {seed}, Target: {target_prefix.hex()}")

# CPU: first 3 attempts
rng_state = seed
for attempt in range(1, 4):
    input_bytes = bytearray(32)
    for i in range(4):
        rng_state, rand64 = xorshift64star_cpu(rng_state)
        input_bytes[i*8:(i+1)*8] = rand64.to_bytes(8, 'big')
    
    candidate = bytes(input_bytes)
    hash_result = sha256_reduced(candidate, rounds=8)
    first_word = struct.unpack('>I', hash_result[:4])[0]
    target_int = 0x248f & 0xFFF00000
    match = (first_word & 0xFFF00000) == target_int
    
    print(f"CPU Attempt {attempt}:")
    print(f"  Input:  {candidate.hex()}")
    print(f"  Hash:   {hash_result.hex()}")
    print(f"  Word0:  {first_word:08x}")
    print(f"  Target: {target_int:08x}")
    print(f"  Match:  {match}")
    if match:
        print(f"  *** FOUND AT ATTEMPT {attempt} ***")
        break

print()

# GPU simulation (using same RNG)
rng_state = seed
for attempt in range(1, 4):
    # GPU xorshift64star
    s = rng_state
    s ^= (s << 13) & 0xFFFFFFFFFFFFFFFF
    s &= 0xFFFFFFFFFFFFFFFF
    s ^= (s >> 7) & 0xFFFFFFFFFFFFFFFF
    s &= 0xFFFFFFFFFFFFFFFF
    s ^= (s << 17) & 0xFFFFFFFFFFFFFFFF
    s &= 0xFFFFFFFFFFFFFFFF
    r0 = (s * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF
    rng_state = s
    
    s ^= (s << 13) & 0xFFFFFFFFFFFFFFFF
    s &= 0xFFFFFFFFFFFFFFFF
    s ^= (s >> 7) & 0xFFFFFFFFFFFFFFFF
    s &= 0xFFFFFFFFFFFFFFFF
    s ^= (s << 17) & 0xFFFFFFFFFFFFFFFF
    s &= 0xFFFFFFFFFFFFFFFF
    r1 = (s * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF
    rng_state = s
    
    s ^= (s << 13) & 0xFFFFFFFFFFFFFFFF
    s &= 0xFFFFFFFFFFFFFFFF
    s ^= (s >> 7) & 0xFFFFFFFFFFFFFFFF
    s &= 0xFFFFFFFFFFFFFFFF
    s ^= (s << 17) & 0xFFFFFFFFFFFFFFFF
    s &= 0xFFFFFFFFFFFFFFFF
    r2 = (s * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF
    rng_state = s
    
    s ^= (s << 13) & 0xFFFFFFFFFFFFFFFF
    s &= 0xFFFFFFFFFFFFFFFF
    s ^= (s >> 7) & 0xFFFFFFFFFFFFFFFF
    s &= 0xFFFFFFFFFFFFFFFF
    s ^= (s << 17) & 0xFFFFFFFFFFFFFFFF
    s &= 0xFFFFFFFFFFFFFFFF
    r3 = (s * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF
    rng_state = s
    
    input_bytes = bytearray(32)
    input_bytes[0:8] = r0.to_bytes(8, 'big')
    input_bytes[8:16] = r1.to_bytes(8, 'big')
    input_bytes[16:24] = r2.to_bytes(8, 'big')
    input_bytes[24:32] = r3.to_bytes(8, 'big')
    
    candidate = bytes(input_bytes)
    hash_result = sha256_reduced(candidate, rounds=8)
    first_word = struct.unpack('>I', hash_result[:4])[0]
    target_int = 0x248f & 0xFFF00000
    match = (first_word & 0xFFF00000) == target_int
    
    print(f"GPU Attempt {attempt}:")
    print(f"  Input:  {candidate.hex()}")
    print(f"  Hash:   {hash_result.hex()}")
    print(f"  Word0:  {first_word:08x}")
    print(f"  Target: {target_int:08x}")
    print(f"  Match:  {match}")
    if match:
        print(f"  *** FOUND AT ATTEMPT {attempt} ***")
        break