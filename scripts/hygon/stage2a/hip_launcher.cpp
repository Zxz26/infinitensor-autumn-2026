// Separate HIP translation unit for .hsaco loading/launching to avoid DTK
// cuda_runtime.h vs hip_runtime_api.h vector-type header collisions.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "driver.hpp"

struct HipLaunch {
  hipModule_t module = nullptr;
  hipFunction_t kernel = nullptr;
  std::vector<uint64_t> storage;
  std::vector<void*> params;

  ~HipLaunch() {
    if (module && hipModuleUnload(module) != hipSuccess) {
      std::terminate();
    }
  }
};

std::function<void()> make_hsaco_launcher(const std::string& image,
                                          const std::string& symbol, int blocks,
                                          int threads, int shared,
                                          uintptr_t stream,
                                          std::vector<uint64_t> values) {
  auto launch = std::make_shared<HipLaunch>();
  HIP_CHECK(hipModuleLoadData(&launch->module, image.data()));
  HIP_CHECK(
      hipModuleGetFunction(&launch->kernel, launch->module, symbol.c_str()));
  // Triton 3.1.0 AMDGPU kernels take exact runtime args (0 hidden scratch ptrs).
  launch->storage = std::move(values);
  launch->params.reserve(launch->storage.size());
  for (auto& value : launch->storage) {
    launch->params.push_back(&value);
  }
  return [launch, blocks, threads, shared, stream]() {
    HIP_CHECK(hipModuleLaunchKernel(
        launch->kernel, static_cast<unsigned>(blocks), 1, 1,
        static_cast<unsigned>(threads), 1, 1, static_cast<unsigned>(shared),
        reinterpret_cast<hipStream_t>(stream), launch->params.data(), nullptr));
  };
}
