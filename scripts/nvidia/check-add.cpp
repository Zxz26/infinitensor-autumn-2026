// Both executables use the same primary context, inputs and bitwise check.
#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>

#ifdef EMITTER
extern "C" int launch_stage1_add(const void *, const void *, void *,
                                 int64_t, int64_t, int64_t, int64_t,
                                 int64_t, int64_t, CUstream);
#endif

#define CHECK(call) do { \
    const auto status = (call); \
    if (status != 0) { \
        std::fprintf(stderr, "%s returned %d\n", #call, int(status)); \
        return 1; \
    } \
} while (false)

int main() {
    int64_t n = 1027;
    const size_t bytes = n * sizeof(uint16_t);
    std::vector<uint16_t> x(n), y(n), out(n + 256);
    // Exact BF16 values in {1,2,3,4}, including a nonperiodic final group.
    for (int i = 0; i < n; ++i) {
        x[i] = (i % 3 == 0) ? 0x4000 : 0x3f80;
        y[i] = (i % 7 == 0) ? 0x4000 : 0x3f80;
    }
    CUdevice device;
    CUcontext ctx;
    CHECK(cuInit(0));
    CHECK(cuDeviceGet(&device, 0));
    CHECK(cuDevicePrimaryCtxRetain(&ctx, device));
    CHECK(cuCtxSetCurrent(ctx));
    CUdeviceptr a, b, c;
    CHECK(cuMemAlloc(&a, bytes));
    CHECK(cuMemAlloc(&b, bytes));
    CHECK(cuMemAlloc(&c, out.size() * 2));
    CHECK(cuMemcpyHtoD(a, x.data(), bytes));
    CHECK(cuMemcpyHtoD(b, y.data(), bytes));
    CHECK(cuMemsetD16(c, 0xffff, out.size()));
#ifdef EMITTER
    CHECK(launch_stage1_add(reinterpret_cast<void *>(a), reinterpret_cast<void *>(b),
                            reinterpret_cast<void *>(c), n, 1, n, 1, n, 1, nullptr));
#else
    std::ifstream file("stage1_add.cubin", std::ios::binary);
    std::vector<char> image((std::istreambuf_iterator<char>(file)), {});
    if (image.empty() || file.bad()) return 1;
    CUmodule module;
    CUfunction kernel;
    CHECK(cuModuleLoadData(&module, image.data()));
    CHECK(cuModuleGetFunction(&kernel, module, "stage1_add_kernel"));
    // The two hidden pointers are still ABI arguments when scratch sizes are zero.
    CUdeviceptr global_scratch = 0, profile_scratch = 0;
    void *args[] = {&a, &b, &c, &n, &n, &n, &global_scratch, &profile_scratch};
    CHECK(cuLaunchKernel(kernel, (n + 255) / 256, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
#endif
    CHECK(cuCtxSynchronize());
    CHECK(cuMemcpyDtoH(out.data(), c, out.size() * 2));
#ifndef EMITTER
    CHECK(cuModuleUnload(module));
#endif
    CHECK(cuMemFree(c));
    CHECK(cuMemFree(b));
    CHECK(cuMemFree(a));
    CHECK(cuDevicePrimaryCtxRelease(device));
    for (size_t i = 0; i < out.size(); ++i) {
        int expected = i >= size_t(n) ? 0xffff : 0x4000 + 0x40 * ((i % 3 == 0) + (i % 7 == 0));
        if (out[i] != expected) {
            std::fprintf(stderr, "Mismatch at %zu, got %04x, expected %04x\n", i, out[i], expected);
            return 2;
        }
    }
    std::puts("BF16 bitwise PASS 1027/1027, guard PASS 256/256");
}
