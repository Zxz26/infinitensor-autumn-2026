#include <cuda.h>

#include <cstdint>
#include <fstream>
#include <iterator>
#include <vector>

// Standalone driver for the probe's Triton 3.2 specialization.
// Its TTIR has three pointers and three i32 lengths (stride 1 is constexpr).
extern "C" int launch_stage1_add(const void *x, const void *y, void *out,
                                 int64_t nx, int64_t sx, int64_t ny, int64_t sy,
                                 int64_t nz, int64_t sz, CUstream stream) {
    if (nx != 1027 || ny != nx || nz != nx || sx != 1 || sy != 1 || sz != 1)
        return CUDA_ERROR_INVALID_VALUE;
    std::ifstream file("stage1_add_kernel.cubin", std::ios::binary);
    if (!file) return CUDA_ERROR_FILE_NOT_FOUND;
    std::vector<char> binary((std::istreambuf_iterator<char>(file)), {});
    CUmodule module;
    CUfunction kernel;
    auto status = cuModuleLoadData(&module, binary.data());
    if (status != CUDA_SUCCESS) return status;
    status = cuModuleGetFunction(&kernel, module, "stage1_add_kernel");
    int n = static_cast<int>(nx);
    void *args[] = {&x, &y, &out, &n, &n, &n};
    if (status == CUDA_SUCCESS)
        status = cuLaunchKernel(kernel, (n + 255) / 256, 1, 1, 256, 1, 1, 0, stream, args, nullptr);
    if (status == CUDA_SUCCESS) status = cuStreamSynchronize(stream);
    auto unload = cuModuleUnload(module);
    return status == CUDA_SUCCESS ? unload : status;
}
