#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>

#include "driver.hpp"

int main() {
  CUDA_CHECK(cuInit(0));
  CUdevice device;
  CUcontext context;
  CUDA_CHECK(cuDeviceGet(&device, 0));
  CUDA_CHECK(cuDevicePrimaryCtxRetain(&context, device));
  CUDA_CHECK(cuCtxSetCurrent(context));

  constexpr int capacity = 4608;
  CUdeviceptr buffers[2][3];
  for (auto& group : buffers) {
    for (auto& address : group) {
      CUDA_CHECK(cuMemAlloc(&address, capacity * sizeof(uint16_t)));
      if (address % 16) throw std::runtime_error("Unaligned device pointer");
    }
  }
  for (bool specialized : {false, true}) {
    const char* mode = specialized ? "div16" : "dynamic";
    unsigned shared;
    std::ifstream metadata(std::string(mode) + ".smem");
    if (!(metadata >> shared)) throw std::runtime_error("Missing shared size");
    std::ifstream file(std::string(mode) + ".cubin", std::ios::binary);
    std::vector<char> image((std::istreambuf_iterator<char>(file)), {});
    if (image.empty() || file.bad())
      throw std::runtime_error("Cannot read cubin");
    CUmodule module;
    CUfunction kernel;
    CUDA_CHECK(cuModuleLoadData(&module, image.data()));
    CUDA_CHECK(cuModuleGetFunction(&kernel, module, "contract_kernel"));
    for (int group = 0; group < 2; ++group) {
      auto& ptr = buffers[group];
      int64_t stride = specialized ? 1 : 1 + group;
      int64_t zero = 0, one = 1;
      CUdeviceptr scratch = 0;
      for (int64_t length :
           {specialized ? 1040 : 1027, specialized ? 2080 : 2053}) {
        std::vector<uint16_t> lhs(capacity, 0xffff), out(capacity);
        const uint16_t rhs = group ? 0x4000 : 0x3f80;
        for (int i = 0; i < length; ++i)
          lhs[i * stride] = (i % 3) ? 0x3f80 : 0x4000;
        CUDA_CHECK(
            cuMemcpyHtoD(ptr[0], lhs.data(), capacity * sizeof(uint16_t)));
        CUDA_CHECK(cuMemsetD16(ptr[1], 0xffff, capacity));
        CUDA_CHECK(cuMemcpyHtoD(ptr[1], &rhs, sizeof(rhs)));
        CUDA_CHECK(cuMemsetD16(ptr[2], 0xffff, capacity));
        std::vector<void*> args{&ptr[0], &ptr[1], &ptr[2]};
        for (auto step : {&stride, &zero, &one}) {
          args.push_back(&length);
          if (!specialized) args.push_back(step);
        }
        args.insert(args.end(), {&scratch, &scratch});
        CUDA_CHECK(cuLaunchKernel(kernel, (length + 255) / 256, 1, 1, 128, 1, 1,
                                  shared, nullptr, args.data(), nullptr));
        CUDA_CHECK(cuCtxSynchronize());
        CUDA_CHECK(
            cuMemcpyDtoH(out.data(), ptr[2], capacity * sizeof(uint16_t)));
        for (int i = 0; i < capacity; ++i) {
          int expected =
              i < length ? 0x4000 + 0x40 * (group + (i % 3 == 0)) : 0xffff;
          if (out[i] != expected)
            throw std::runtime_error("BF16 or guard mismatch");
        }
        std::printf("%s group=%d n=%ld stride=%ld guard=%ld PASS\n", mode,
                    group, length, stride, capacity - length);
      }
    }
    CUDA_CHECK(cuModuleUnload(module));
  }
  for (auto& group : buffers)
    for (auto address : group) CUDA_CHECK(cuMemFree(address));
  CUDA_CHECK(cuDevicePrimaryCtxRelease(device));
}
