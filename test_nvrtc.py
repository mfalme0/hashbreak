import cupy as cp

source = r'''
extern "C" __global__ void test_kernel(int* out) {
    *out = 42;
}
'''

ptx = cp.cuda.compiler.compile_using_nvrtc(source, options=('-arch=sm_86',))
print('PTX length:', len(ptx))
print('First 200 chars:', ptx[:200])

# Now load it
module = cp.RawModule(backend='nvrtc', code=source)
kernel = module.get_function('test_kernel')
print('Kernel loaded:', kernel)

# Test it
out = cp.zeros(1, dtype=cp.int32)
kernel((1,), (1,), (out,))
cp.cuda.Stream.null.synchronize()
print('Result:', out[0])