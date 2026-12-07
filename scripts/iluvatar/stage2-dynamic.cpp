#include <cstdint>
#include <cstdio>
#include <cuda.h>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

void check(CUresult status) {
  if (status != CUDA_SUCCESS) {
    const char *message = nullptr;
    cuGetErrorString(status, &message);
    throw std::runtime_error(message ? message : "Corex driver error");
  }
}
int main(int argc, char **argv) {
  bool aligned = argc == 2 && std::string(argv[1]) == "aligned";
  check(cuInit(0));
  CUdevice dev;
  CUcontext ctx;
  check(cuDeviceGet(&dev, 0));
  check(cuCtxCreate(&ctx, 0, dev));
  std::ifstream file(aligned ? "build/2a/aligned.cubin"
                             : "build/2a/dynamic.cubin",
                     std::ios::binary);
  if (!file)
    return 1;
  std::vector<char> image((std::istreambuf_iterator<char>(file)), {});
  CUmodule mod;
  CUfunction kernel;
  check(cuModuleLoadData(&mod, image.data()));
  check(cuModuleGetFunction(&kernel, mod, "iv_dynamic_kernel"));
  CUdeviceptr allocations[2][3];
  for (auto &set : allocations)
    for (auto &ptr : set) {
      check(cuMemAlloc(&ptr, 2 * 4096));
      if (ptr % 16)
        return 2;
    }
  for (int group = 0; group < 2; ++group) {
    auto &p = allocations[group];
    for (int64_t n : {aligned ? 1040 : 1027, aligned ? 2080 : 2053}) {
      std::vector<uint16_t> x(n), y(n, 0x4040), out(n);
      for (int i = 0; i < n; ++i)
        x[i] = (i % 2) ? 0x3f80 : 0x4000;
      y[0] = group ? 0x3f80 : 0x4000;
      check(cuMemcpyHtoD(p[0], x.data(), n * 2));
      check(cuMemcpyHtoD(p[1], y.data(), n * 2));
      check(cuMemsetD8(p[2], 0xff, 8192));
      void *args[] = {&p[0], &p[1], &p[2], &n, &n, &n};
      check(cuLaunchKernel(kernel, (n + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr,
                           args, nullptr));
      check(cuMemcpyDtoH(out.data(), p[2], 2 * n));
      for (int i = 0; i < n; ++i)
        if (out[i] !=
            (group ? (i % 2 ? 0x4000 : 0x4040) : (i % 2 ? 0x4040 : 0x4080)))
          return 3;
      uint16_t guard;
      check(cuMemcpyDtoH(&guard, p[2] + 2 * n, 2));
      if (guard != 0xffff)
        return 4;
      std::printf("allocation=%d length=%lld PASS\n", group, (long long)n);
    }
  }
  for (auto &set : allocations)
    for (auto ptr : set)
      check(cuMemFree(ptr));
  check(cuModuleUnload(mod));
  check(cuCtxDestroy(ctx));
}
