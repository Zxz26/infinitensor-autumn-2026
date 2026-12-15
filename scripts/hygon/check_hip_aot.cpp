// Pure C++ HIP AOT loader for Triton-compiled .hsaco code objects.
// Verifies bitwise BF16 addition on n=1027 (tail-masked) plus 256 guard words.
#define __HIP_PLATFORM_AMD__
#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

#define HIP_CHECK(call)                                                      \
  do {                                                                       \
    const hipError_t status = (call);                                        \
    if (status != hipSuccess) {                                              \
      std::fprintf(stderr, "%s failed: %d (%s)\n", #call, int(status),       \
                   hipGetErrorString(status));                               \
      return 1;                                                              \
    }                                                                        \
  } while (false)

int main(int argc, char** argv) {
  const char* hsaco_path = argc > 1 ? argv[1] : "stage1_add.hsaco";
  const char* kernel_name = argc > 2 ? argv[2] : "stage1_add_kernel";
  const int block_elems = argc > 3 ? std::atoi(argv[3]) : 256;
  const int threads_per_block = argc > 4 ? std::atoi(argv[4]) : 256;
  const int hidden_ptrs = argc > 5 ? std::atoi(argv[5]) : 0;

  int64_t num_elems = 1027;
  constexpr size_t kGuardElems = 256;
  const size_t data_bytes = static_cast<size_t>(num_elems) * sizeof(uint16_t);
  const size_t total_elems = static_cast<size_t>(num_elems) + kGuardElems;
  const size_t total_bytes = total_elems * sizeof(uint16_t);

  std::vector<uint16_t> host_x(num_elems);
  std::vector<uint16_t> host_y(num_elems);
  std::vector<uint16_t> host_out(total_elems, 0xffff);
  for (int64_t idx = 0; idx < num_elems; ++idx) {
    host_x[idx] = (idx % 3 == 0) ? 0x4000 : 0x3f80;
    host_y[idx] = (idx % 7 == 0) ? 0x4000 : 0x3f80;
  }

  HIP_CHECK(hipSetDevice(0));

  void* dev_x = nullptr;
  void* dev_y = nullptr;
  void* dev_out = nullptr;
  HIP_CHECK(hipMalloc(&dev_x, data_bytes));
  HIP_CHECK(hipMalloc(&dev_y, data_bytes));
  HIP_CHECK(hipMalloc(&dev_out, total_bytes));
  HIP_CHECK(hipMemcpy(dev_x, host_x.data(), data_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dev_y, host_y.data(), data_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(
      hipMemcpy(dev_out, host_out.data(), total_bytes, hipMemcpyHostToDevice));

  std::ifstream file(hsaco_path, std::ios::binary);
  std::vector<char> image((std::istreambuf_iterator<char>(file)), {});
  if (image.empty() || file.bad()) {
    std::fprintf(stderr, "Failed to read code object: %s\n", hsaco_path);
    return 1;
  }

  hipModule_t module = nullptr;
  hipFunction_t kernel = nullptr;
  HIP_CHECK(hipModuleLoadData(&module, image.data()));
  HIP_CHECK(hipModuleGetFunction(&kernel, module, kernel_name));

  std::vector<void*> scratch_ptrs(static_cast<size_t>(hidden_ptrs), nullptr);
  std::vector<void*> kernel_args = {&dev_x, &dev_y, &dev_out,
                                    &num_elems, &num_elems, &num_elems};
  for (int idx = 0; idx < hidden_ptrs; ++idx) {
    kernel_args.push_back(&scratch_ptrs[idx]);
  }

  const unsigned grid_x =
      static_cast<unsigned>((num_elems + block_elems - 1) / block_elems);
  HIP_CHECK(hipModuleLaunchKernel(
      kernel, grid_x, 1, 1, static_cast<unsigned>(threads_per_block), 1, 1, 0,
      nullptr, kernel_args.data(), nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(
      hipMemcpy(host_out.data(), dev_out, total_bytes, hipMemcpyDeviceToHost));

  HIP_CHECK(hipModuleUnload(module));
  HIP_CHECK(hipFree(dev_out));
  HIP_CHECK(hipFree(dev_y));
  HIP_CHECK(hipFree(dev_x));

  for (size_t idx = 0; idx < total_elems; ++idx) {
    const uint16_t expected =
        idx >= static_cast<size_t>(num_elems)
            ? 0xffff
            : static_cast<uint16_t>(
                  0x4000 + 0x40 * ((idx % 3 == 0) + (idx % 7 == 0)));
    if (host_out[idx] != expected) {
      std::fprintf(stderr, "Mismatch at %zu: got 0x%04x, expected 0x%04x\n",
                   idx, host_out[idx], expected);
      return 2;
    }
  }

  std::printf("BF16 bitwise PASS %lld/%lld, guard PASS %zu/%zu\n",
              static_cast<long long>(num_elems),
              static_cast<long long>(num_elems), kGuardElems, kGuardElems);
  return 0;
}
