// Count successful launches during memcheck, which owns the CUPTI subscription.
// NineToothed uses the Driver API. Native flash calls use the Runtime API.
#include <atomic>
#include <cstdint>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

namespace {
std::atomic<uint64_t> nt_count{0};
std::atomic<uint64_t> flash_count{0};
std::atomic<uint64_t> combine_count{0};
}  // namespace

extern "C" void read_launch_counts(uint64_t* totals) {
  totals[0] = nt_count.load();
  totals[1] = flash_count.load();
  totals[2] = combine_count.load();
}

extern "C" CUresult CUDAAPI cuLaunchKernel(
    CUfunction function, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
    unsigned by, unsigned bz, unsigned shared, CUstream stream, void** args,
    void** extra) {
  static const auto launch = reinterpret_cast<decltype(&cuLaunchKernel)>(
      dlsym(RTLD_NEXT, "cuLaunchKernel"));
  if (!launch) return CUDA_ERROR_NOT_FOUND;
  const CUresult status =
      launch(function, gx, gy, gz, bx, by, bz, shared, stream, args, extra);
  if (status != CUDA_SUCCESS) return status;
  const char* name = nullptr;
  const CUresult lookup = cuFuncGetName(&name, function);
  if (lookup != CUDA_SUCCESS) return lookup;
  if (std::strstr(name, "nt_nvidia_")) ++nt_count;
  return status;
}

extern "C" cudaError_t CUDARTAPI cudaLaunchKernel(
    const void* function, dim3 grid, dim3 block, void** args, size_t shared,
    cudaStream_t stream) {
  static const auto launch = reinterpret_cast<decltype(&cudaLaunchKernel)>(
      dlsym(RTLD_NEXT, "cudaLaunchKernel"));
  if (!launch) return cudaErrorSharedObjectSymbolNotFound;
  const cudaError_t status = launch(function, grid, block, args, shared, stream);
  if (status != cudaSuccess) return status;
  const char* name = nullptr;
  const cudaError_t lookup = cudaFuncGetName(&name, function);
  if (lookup != cudaSuccess) return lookup;
  if (std::strstr(name, "flash_fwd_splitkv_kernel")) ++flash_count;
  if (std::strstr(name, "flash_fwd_splitkv_combine_kernel")) ++combine_count;
  return status;
}
