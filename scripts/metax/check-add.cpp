#include <mc_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

extern "C" int launch_stage1_add(const void *, const void *, void *,
                                 int64_t, int64_t, int64_t, int64_t,
                                 int64_t, int64_t, mcStream_t);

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
    CHECK(mcMalloc(&a, bytes));
    CHECK(mcMalloc(&b, bytes));
    CHECK(mcMalloc(&c, bytes));
    CHECK(mcMemcpy(a, x.data(), bytes, mcMemcpyHostToDevice));
    CHECK(mcMemcpy(b, y.data(), bytes, mcMemcpyHostToDevice));
    CHECK(mcMemset(c, 0, bytes));
    CHECK(launch_stage1_add(a, b, c, n, 1, n, 1, n, 1, nullptr));
    CHECK(mcDeviceSynchronize());
    CHECK(mcMemcpy(out.data(), c, bytes, mcMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        if (out[i] != (i % 2 ? 0x4040 : 0x4080)) {
            std::fprintf(stderr, "Mismatch at element %d\n", i);
            return 2;
        }
    }
    CHECK(mcFree(c));
    CHECK(mcFree(b));
    CHECK(mcFree(a));
    std::puts("C++ BF16 add: PASS 1027/1027");
}
