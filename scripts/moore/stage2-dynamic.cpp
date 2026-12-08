#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <musa.h>
#include <stdexcept>
#include <string>
#include <vector>

static void check(MUresult status, const char *op) {
  if (status != MUSA_SUCCESS) {
    const char *message = nullptr;
    muGetErrorString(status, &message);
    throw std::runtime_error(std::string(op) + ": " +
                             (message ? message : std::to_string(status)));
  }
}

int main(int argc, char **argv) {
  const bool aligned = argc == 2 && std::string(argv[1]) == "aligned";
  check(muInit(0), "muInit");
  MUdevice dev;
  MUcontext ctx;
  check(muDeviceGet(&dev, 0), "muDeviceGet");
  check(muCtxCreate(&ctx, 0, dev), "muCtxCreate");
  std::ifstream file(aligned ? "build/2a/aligned.mubin"
                             : "build/2a/dynamic.mubin",
                     std::ios::binary);
  if (!file) return 1;
  std::vector<char> image((std::istreambuf_iterator<char>(file)), {});
  MUmodule mod;
  MUfunction kernel;
  check(muModuleLoadData(&mod, image.data()), "muModuleLoadData");
  check(muModuleGetFunction(&kernel, mod, "mt_dynamic_kernel"),
        "muModuleGetFunction");

  // Keep two independent sets of device buffers simultaneously alive.
  MUdeviceptr allocations[2][3];
  for (auto &set : allocations) {
    for (auto &ptr : set) {
      check(muMemAlloc(&ptr, 2 * 4096), "muMemAlloc");
      if (ptr % 16 != 0) return 2;
    }
  }
  if (allocations[0][0] == allocations[1][0] ||
      allocations[0][2] == allocations[1][2])
    return 5;

  // num_warps=2 * warp_size=128 = 256 threads per block.
  for (int group = 0; group < 2; ++group) {
    auto &p = allocations[group];
    for (int64_t n : {aligned ? 1040 : 1027, aligned ? 2080 : 2053}) {
      std::vector<uint16_t> x(n), y(n, 0x4040), out(n);
      for (int i = 0; i < n; ++i) x[i] = (i % 2) ? 0x3f80 : 0x4000;
      y[0] = group ? 0x3f80 : 0x4000;
      check(muMemcpyHtoD(p[0], x.data(), static_cast<size_t>(n) * 2),
            "muMemcpyHtoD x");
      check(muMemcpyHtoD(p[1], y.data(), static_cast<size_t>(n) * 2),
            "muMemcpyHtoD y");
      check(muMemsetD8(p[2], 0xff, 8192), "muMemsetD8");
      void *args[] = {&p[0], &p[1], &p[2], &n, &n, &n};
      check(muLaunchKernel(kernel, static_cast<unsigned>((n + 255) / 256), 1, 1,
                           256, 1, 1, 0, nullptr, args, nullptr),
            "muLaunchKernel");
      check(muCtxSynchronize(), "muCtxSynchronize");
      check(muMemcpyDtoH(out.data(), p[2], static_cast<size_t>(n) * 2),
            "muMemcpyDtoH out");
      for (int i = 0; i < n; ++i) {
        const uint16_t expected =
            group ? (i % 2 ? 0x4000 : 0x4040) : (i % 2 ? 0x4040 : 0x4080);
        if (out[i] != expected) return 3;
      }
      uint16_t guard = 0;
      check(muMemcpyDtoH(&guard, p[2] + static_cast<size_t>(n) * 2, 2),
            "muMemcpyDtoH guard");
      if (guard != 0xffff) return 4;
      std::printf("mode=%s allocation=%d length=%lld PASS\n",
                  aligned ? "aligned" : "dynamic", group,
                  static_cast<long long>(n));
    }
  }
  for (auto &set : allocations)
    for (auto ptr : set) check(muMemFree(ptr), "muMemFree");
  check(muModuleUnload(mod), "muModuleUnload");
  check(muCtxDestroy(ctx), "muCtxDestroy");
  return 0;
}
