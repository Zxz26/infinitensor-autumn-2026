#include <cmath>
#include <cstdint>
#include <infini/ops.h>
#include <memory>
#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>
#include <vector>

#include "driver.hpp"

namespace py = pybind11;
using namespace infini::ops;

struct Launch {
  CUmodule module{};
  CUfunction kernel{};
  std::vector<uint64_t> storage;
  std::vector<void*> params;

  ~Launch() {
    if (module && cuModuleUnload(module) != CUDA_SUCCESS) std::terminate();
  }
};

py::object cubin(py::bytes binary, std::string symbol, int blocks, int threads,
                 int shared, uintptr_t stream, py::list owners,
                 std::vector<uint64_t> values) {
  auto launch = std::make_shared<Launch>();
  std::string image = binary;
  CUDA_CHECK(cuModuleLoadData(&launch->module, image.data()));
  CUDA_CHECK(
      cuModuleGetFunction(&launch->kernel, launch->module, symbol.c_str()));
  if (shared > 48 * 1024)
    CUDA_CHECK(cuFuncSetAttribute(
        launch->kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        shared));
  // All user arguments are device pointers or i64. Global/profile scratch are
  // empty.
  values.insert(values.end(), {0, 0});
  launch->storage = std::move(values);
  for (auto& value : launch->storage) launch->params.push_back(&value);
  return py::cpp_function([=]() {
    (void)owners;
    CUDA_CHECK(cuLaunchKernel(launch->kernel, blocks, 1, 1, threads, 1, 1,
                              shared, reinterpret_cast<CUstream>(stream),
                              launch->params.data(), nullptr));
  });
}

py::object native(std::string op, py::list owners, uintptr_t stream) {
  std::vector<Tensor> tensors;
  for (auto obj : owners) {
    auto name = py::str(obj.attr("dtype")).cast<std::string>();
    if (name != "torch.bfloat16" && name != "torch.int64")
      throw std::invalid_argument(name);
    auto dtype =
        name == "torch.bfloat16" ? DataType::kBFloat16 : DataType::kInt64;
    tensors.emplace_back(
        reinterpret_cast<void*>(obj.attr("data_ptr")().cast<uintptr_t>()),
        obj.attr("shape").cast<std::vector<size_t>>(), dtype,
        Device{Device::Type::kNvidia, 0},
        obj.attr("stride")().cast<std::vector<ptrdiff_t>>());
  }
  Handle handle;
  handle.set_stream(reinterpret_cast<void*>(stream));
  Config config;
  config.set_implementation_index(0);
  return py::cpp_function([=]() {
    (void)owners;
    const auto& t = tensors;
    const std::optional<Tensor> none;
    if (op == "conv") {
      std::vector<int64_t> step{int64_t(t[1].size(2)), int64_t(t[1].size(3))};
      const std::vector<int64_t> zero{0, 0}, one{1, 1};
      return Convolution::Call(handle, config, t[0], t[1],
                               std::optional<Tensor>{t[2]}, step, zero, one,
                               false, zero, int64_t{1}, t[3]);
    }
    if (op == "copy") return Copy::Call(handle, config, t[0], false, t[1]);
    if (op == "gemm" || op == "qk") {
      float alpha = op == "qk" ? 1.f / std::sqrt(float(t[0].size(2))) : 1.f;
      return Gemm::Call(handle, config, t[0], t[1], none,
                        std::optional<float>{alpha}, std::optional<float>{0.f},
                        std::optional<int>{}, std::optional<int>{}, t[2]);
    }
    if (op == "softmax")
      return Softmax::Call(handle, config, t[0], int64_t{-1},
                           std::optional<DataType>{}, t[0]);
    if (op == "dense_support") {
      auto descriptor = FlashAttnWithKvcache::Make(
          config, t[0], t[1], t[2], none, none, none, none, none, none, none,
          none, none, std::optional<double>{1.0 / std::sqrt(t[0].size(3))},
          false, std::vector<int64_t>{-1, -1}, 0., true, int64_t{0}, false,
          t[3], none);
      if (!descriptor) throw std::runtime_error("Missing dense descriptor");
      return;
    }
    if (op == "add") return Add::Call(handle, config, t[0], t[1], 1.0, t[2]);
    if (op == "gelu")
      return Gelu::Call(handle, config, t[0], std::string("none"), t[1]);
    if (op == "silu") return SiluAndMul::Call(handle, config, t[0], t[1]);
    if (op == "layer")
      return LayerNorm::Call(handle, config, t[0], t[1],
                             std::optional<Tensor>{t[2]}, 1e-5f, t[3]);
    if (op == "rms")
      return FusedAddRmsNorm::Call(handle, config, t[0], t[1],
                                   std::optional<Tensor>{t[2]}, 1e-6f);
    if (op == "rope")
      return RotaryEmbedding::Call(
          handle, config, t[0], t[1],
          t[1].size(1) == 32 ? none : std::optional<Tensor>{t[2]}, t[3],
          int64_t{128}, true, int64_t{0}, false);
    throw std::invalid_argument(op);
  });
}

PYBIND11_MODULE(a100_native, module) {
  module.def("native", &native);
  module.def("cubin", &cubin);
}
