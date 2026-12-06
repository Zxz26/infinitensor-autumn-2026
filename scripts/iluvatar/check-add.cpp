#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

extern "C" int launch_stage1_add(const void *, const void *, void *,
                                 int64_t, int64_t, int64_t, int64_t,
                                 int64_t, int64_t, cudaStream_t);

#define CHECK(call) do { \
    const auto status = (call); \
    if (status != 0) { \
        std::fprintf(stderr, "%s returned %d\n", #call, int(status)); \
        return 1; \
    } \
} while (false)

int main() {
    constexpr int n = 1027;
    constexpr auto bytes = n * sizeof(uint16_t);
    // Exact BF16 encodings. Alternating 1 and 2, plus a constant 2.
    std::vector<uint16_t> x(n), y(n, 0x4000), out(n);
    for (int i = 0; i < n; ++i) x[i] = (i % 2 ? 0x3f80 : 0x4000);
    void *a, *b, *c;
    CHECK(cudaMalloc(&a, bytes));
    CHECK(cudaMalloc(&b, bytes));
    CHECK(cudaMalloc(&c, bytes));
    CHECK(cudaMemcpy(a, x.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b, y.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(c, 0, bytes));
    CHECK(launch_stage1_add(a, b, c, n, 1, n, 1, n, 1, nullptr));
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(out.data(), c, bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        if (out[i] != (i % 2 ? 0x4040 : 0x4080)) {
            std::fprintf(stderr, "Mismatch at element %d\n", i);
            return 2;
        }
    }
    CHECK(cudaFree(c));
    CHECK(cudaFree(b));
    CHECK(cudaFree(a));
    std::puts("C++ BF16 add: PASS 1027/1027");
}
