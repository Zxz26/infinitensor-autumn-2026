#include <musa_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

extern "C" int launch_stage1_add(const void *, const void *, void *,
                                 int64_t, int64_t, int64_t, int64_t,
                                 int64_t, int64_t, musaStream_t);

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
    // Exact BF16 encodings. Alternating 1.0 (0x3f80) and 2.0 (0x4000), plus constant 2.0 (0x4000).
    std::vector<uint16_t> x(n), y(n, 0x4000), out(n);
    for (int i = 0; i < n; ++i) x[i] = (i % 2 ? 0x3f80 : 0x4000);
    void *a, *b, *c;
    CHECK(musaMalloc(&a, bytes));
    CHECK(musaMalloc(&b, bytes));
    CHECK(musaMalloc(&c, bytes));
    CHECK(musaMemcpy(a, x.data(), bytes, musaMemcpyHostToDevice));
    CHECK(musaMemcpy(b, y.data(), bytes, musaMemcpyHostToDevice));
    CHECK(musaMemset(c, 0, bytes));
    CHECK(launch_stage1_add(a, b, c, n, 1, n, 1, n, 1, nullptr));
    CHECK(musaDeviceSynchronize());
    CHECK(musaMemcpy(out.data(), c, bytes, musaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        if (out[i] != (i % 2 ? 0x4040 : 0x4080)) {
            std::fprintf(stderr, "Mismatch at element %d: got 0x%04x\n", i, out[i]);
            return 2;
        }
    }
    CHECK(musaFree(c));
    CHECK(musaFree(b));
    CHECK(musaFree(a));
    std::puts("C++ BF16 add: PASS 1027/1027");
}
