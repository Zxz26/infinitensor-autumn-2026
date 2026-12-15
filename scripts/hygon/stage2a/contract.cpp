// Pure C++ HIP AOT contract verification on two live device address groups.
// Checks 8/8 bitwise BF16 matches + trailing 0xffff sentinels for both
// dynamic (n=1027, 2053) and div16-specialized (n=1040, 2080) .hsaco kernels.
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "driver.hpp"

int main() {
  HIP_CHECK(hipSetDevice(0));

  constexpr int kCapacity = 4608;
  constexpr size_t kBytes = kCapacity * sizeof(uint16_t);
  void* buffers[2][3] = {};
  for (auto& group : buffers) {
    for (auto& ptr : group) {
      HIP_CHECK(hipMalloc(&ptr, kBytes));
      if (reinterpret_cast<uintptr_t>(ptr) % 16 != 0) {
        throw std::runtime_error("Unaligned device pointer");
      }
    }
  }

  for (bool specialized : {false, true}) {
    const char* mode = specialized ? "div16" : "dynamic";
    unsigned shared_bytes = 0;
    std::ifstream meta_file(std::string(mode) + ".smem");
    if (!(meta_file >> shared_bytes)) {
      throw std::runtime_error("Missing shared memory metadata");
    }
    std::ifstream bin_file(std::string(mode) + ".hsaco", std::ios::binary);
    std::vector<char> image((std::istreambuf_iterator<char>(bin_file)), {});
    if (image.empty() || bin_file.bad()) {
      throw std::runtime_error("Cannot read hsaco binary");
    }

    hipModule_t module = nullptr;
    hipFunction_t kernel = nullptr;
    HIP_CHECK(hipModuleLoadData(&module, image.data()));
    HIP_CHECK(hipModuleGetFunction(&kernel, module, "contract_kernel"));

    for (int group = 0; group < 2; ++group) {
      auto& ptr = buffers[group];
      int64_t stride = specialized ? 1 : (1 + group);
      int64_t zero = 0;
      int64_t one = 1;
      for (int64_t length :
           {specialized ? int64_t{1040} : int64_t{1027},
            specialized ? int64_t{2080} : int64_t{2053}}) {
        std::vector<uint16_t> lhs(kCapacity, 0xffff);
        std::vector<uint16_t> rhs_buf(kCapacity, 0xffff);
        std::vector<uint16_t> out(kCapacity, 0xffff);
        rhs_buf[0] = group ? 0x4000 : 0x3f80;
        for (int64_t idx = 0; idx < length; ++idx) {
          lhs[static_cast<size_t>(idx * stride)] = (idx % 3) ? 0x3f80 : 0x4000;
        }
        HIP_CHECK(hipMemcpy(ptr[0], lhs.data(), kBytes, hipMemcpyHostToDevice));
        HIP_CHECK(
            hipMemcpy(ptr[1], rhs_buf.data(), kBytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(ptr[2], out.data(), kBytes, hipMemcpyHostToDevice));

        // Triton 3.1.0 AMDGPU ABI has 0 hidden scratch pointers.
        std::vector<void*> args = {&ptr[0], &ptr[1], &ptr[2]};
        for (int64_t* step : {&stride, &zero, &one}) {
          args.push_back(&length);
          if (!specialized) {
            args.push_back(step);
          }
        }

        const unsigned grid_x = static_cast<unsigned>((length + 255) / 256);
        HIP_CHECK(hipModuleLaunchKernel(kernel, grid_x, 1, 1, 256, 1, 1,
                                        shared_bytes, nullptr, args.data(),
                                        nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(out.data(), ptr[2], kBytes, hipMemcpyDeviceToHost));

        for (int idx = 0; idx < kCapacity; ++idx) {
          const uint16_t expected =
              idx < length
                  ? static_cast<uint16_t>(0x4000 +
                                          0x40 * (group + (idx % 3 == 0)))
                  : 0xffff;
          if (out[idx] != expected) {
            std::fprintf(stderr,
                         "%s group=%d n=%ld mismatch at %d: got %04x exp %04x\n",
                         mode, group, static_cast<long>(length), idx, out[idx],
                         expected);
            return 2;
          }
        }
        std::printf("%s group=%d n=%ld stride=%ld guard=%ld PASS\n", mode,
                    group, static_cast<long>(length), static_cast<long>(stride),
                    static_cast<long>(kCapacity - length));
      }
    }
    HIP_CHECK(hipModuleUnload(module));
  }

  for (auto& group : buffers) {
    for (auto& ptr : group) {
      HIP_CHECK(hipFree(ptr));
    }
  }
  return 0;
}
