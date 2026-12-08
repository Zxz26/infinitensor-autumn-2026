#include <musa.h>

#include <cstdint>
#include <fstream>
#include <iterator>
#include <vector>

// Standalone MUSA Driver API launcher for Triton 3.2 (mtgpu) .mubin specialization.
// TTIR has three BF16 pointers and three i32 lengths (unit strides are constexpr);
// target is musa arch 22, warp_size 128, num_warps 4 (blockDim.x = 512).
extern "C" int launch_stage1_add(const void *x, const void *y, void *out,
                                 int64_t nx, int64_t sx, int64_t ny, int64_t sy,
                                 int64_t nz, int64_t sz, MUstream stream) {
    if (nx != 1027 || ny != nx || nz != nx || sx != 1 || sy != 1 || sz != 1)
        return MUSA_ERROR_INVALID_VALUE;
    std::ifstream file("stage1_add_kernel.mubin", std::ios::binary);
    if (!file) return MUSA_ERROR_FILE_NOT_FOUND;
    std::vector<char> binary((std::istreambuf_iterator<char>(file)), {});
    MUmodule module;
    MUfunction kernel;
    auto status = muModuleLoadData(&module, binary.data());
    if (status != MUSA_SUCCESS) return status;
    status = muModuleGetFunction(&kernel, module, "stage1_add_kernel");
    int n = static_cast<int>(nx);
    void *args[] = {&x, &y, &out, &n, &n, &n};
    if (status == MUSA_SUCCESS)
        status = muLaunchKernel(kernel, (n + 255) / 256, 1, 1, 512, 1, 1, 0, stream, args, nullptr);
    if (status == MUSA_SUCCESS) status = muStreamSynchronize(stream);
    auto unload = muModuleUnload(module);
    return status == MUSA_SUCCESS ? unload : status;
}
