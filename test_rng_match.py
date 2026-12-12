"""Test RNG match between CPU and GPU"""

# CPU xorshift64*
def xorshift64star_cpu(state: int):
    state ^= (state << 13) & 0xFFFFFFFFFFFFFFFF
    state ^= (state >> 7) & 0xFFFFFFFFFFFFFFFF
    state ^= (state << 17) & 0xFFFFFFFFFFFFFFFF
    return state, (state * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF

# GPU-style xorshift64* (Python implementation) - matches CUDA kernel
def xorshift64star_gpu(state):
    mask64 = 0xFFFFFFFFFFFFFFFF
    s = state
    s ^= (s << 13) & mask64
    s &= mask64
    s ^= (s >> 7) & mask64
    s &= mask64
    s ^= (s << 17) & mask64
    s &= mask64
    return s * 0x2545F4914F6CDD1D & mask64, s

# Test with seed
seed = 12346  # trial 1 seed (12345 + 1)

print(f"Seed: {seed}")
print()

# CPU sequence
state_cpu = seed
print("CPU sequence:")
for i in range(4):
    state_cpu, rand64 = xorshift64star_cpu(state_cpu)
    print(f"  r{i}: {rand64:016x}  state={state_cpu:016x}")
    # Extract bytes big-endian
    for j in range(8):
        byte = (rand64 >> (56 - j*8)) & 0xFF
        print(f"    byte[{j}] = {byte:02x}")

print()

# GPU sequence
state_gpu = seed
print("GPU sequence:")
for i in range(4):
    rand64, state_gpu = xorshift64star_gpu(state_gpu)
    print(f"  r{i}: {rand64:016x}  state={state_gpu:016x}")
    # Extract bytes
    for j in range(8):
        byte = (rand64 >> (56 - j*8)) & 0xFF
        print(f"    byte[{j}] = {byte:02x}")

print()
print("Match:", 
      xorshift64star_cpu(seed)[1] == xorshift64star_gpu(seed)[0])