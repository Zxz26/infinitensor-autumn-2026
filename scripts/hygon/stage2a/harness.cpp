// Lightweight pybind11 harness delegating .hsaco launches to hip_launcher.cpp
// and invoking installed production libinfiniops.so Hygon slot 0/16 baselines.
#include <infini/ops.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace infini::ops;

std::function<void()> make_hsaco_launcher(const std::string& image,
                                          const std::string& symbol, int blocks,
                                          int threads, int shared,
                                          uintptr_t stream,
                                          std::vector<uint64_t> values);

py::object hsaco(py::bytes binary, std::string symbol, int blocks, int threads,
                 int shared, uintptr_t stream, py::list owners,
                 std::vector<uint64_t> values) {
  auto runner = make_hsaco_launcher(std::string(binary), symbol, blocks,
                                    threads, shared, stream, std::move(values));
  return py::cpp_function([runner = std::move(runner), owners]() {
    (void)owners;
    runner();
  });
}

static DataType parse_dtype(const std::string& name) {
  if (name == "torch.bfloat16") return DataType::kBFloat16;
  if (name == "torch.float16") return DataType::kFloat16;
  if (name == "torch.float32") return DataType::kFloat32;
  if (name == "torch.int32") return DataType::kInt32;
  if (name == "torch.int64") return DataType::kInt64;
  throw std::invalid_argument("Unsupported dtype: " + name);
}

py::object native(std::string op, py::list owners, uintptr_t stream,
                  int64_t kv_bound = 0) {
  std::vector<Tensor> tensors;
  tensors.reserve(owners.size());
  for (auto obj : owners) {
    const auto dtype_name = py::str(obj.attr("dtype")).cast<std::string>();
    tensors.emplace_back(
        reinterpret_cast<void*>(obj.attr("data_ptr")().cast<uintptr_t>()),
        obj.attr("shape").cast<std::vector<size_t>>(), parse_dtype(dtype_name),
        Device{Device::Type::kHygon, 0},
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
      const std::vector<int64_t> step{static_cast<int64_t>(t[1].size(2)),
                                      static_cast<int64_t>(t[1].size(3))};
      const std::vector<int64_t> zero{0, 0};
      const std::vector<int64_t> one{1, 1};
      return Convolution::Call(handle, config, t[0], t[1],
                               std::optional<Tensor>{t[2]}, step, zero, one,
                               false, zero, int64_t{1}, t[3]);
    }
    if (op == "copy") {
      return Copy::Call(handle, config, t[0], false, t[1]);
    }
    if (op == "gemm" || op == "qk") {
      const float alpha =
          op == "qk" ? 1.0f / std::sqrt(static_cast<float>(t[0].size(2)))
                     : 1.0f;
      return Gemm::Call(handle, config, t[0], t[1], none,
                        std::optional<float>{alpha}, std::optional<float>{0.0f},
                        std::optional<int>{}, std::optional<int>{}, t[2]);
    }
    if (op == "softmax") {
      return Softmax::Call(handle, config, t[0], int64_t{-1},
                           std::optional<DataType>{}, t[0]);
    }
    if (op == "dense_support") {
      Config fa_cfg;
      fa_cfg.set_implementation_index(16);
      auto descriptor = FlashAttnWithKvcache::Make(
          fa_cfg, t[0], t[1], t[2], none, none, none, none, none, none, none,
          none, none,
          std::optional<double>{1.0 / std::sqrt(static_cast<double>(t[0].size(3)))},
          false, std::vector<int64_t>{-1, -1}, 0.0, true, int64_t{0}, false,
          t[3], none);
      if (!descriptor) {
        throw std::runtime_error("Missing slot-16 dense descriptor");
      }
      return;
    }
    if (op == "paged_decode") {
      FlashAttnWithKvcacheConfig fa_cfg(static_cast<size_t>(kv_bound));
      fa_cfg.set_implementation_index(16);
      const double scale =
          1.0 / std::sqrt(static_cast<double>(t[0].size(3)));
      return FlashAttnWithKvcache::Call(
          handle, fa_cfg, t[0], t[1], t[2], none, none, none, none,
          std::optional<Tensor>{t[3]}, none, none, std::optional<Tensor>{t[4]},
          none, std::optional<double>{scale}, true,
          std::vector<int64_t>{-1, -1}, 0.0, true, int64_t{0}, false, t[5],
          none);
    }
    if (op == "add") {
      return Add::Call(handle, config, t[0], t[1], 1.0, t[2]);
    }
    if (op == "gelu") {
      return Gelu::Call(handle, config, t[0], std::string("none"), t[1]);
    }
    if (op == "silu") {
      return SiluAndMul::Call(handle, config, t[0], t[1]);
    }
    if (op == "layer") {
      return LayerNorm::Call(handle, config, t[0], t[1],
                             std::optional<Tensor>{t[2]}, 1e-5f, t[3]);
    }
    if (op == "rms") {
      return FusedAddRmsNorm::Call(handle, config, t[0], t[1],
                                   std::optional<Tensor>{t[2]}, 1e-6f);
    }
    if (op == "rope") {
      return RotaryEmbedding::Call(
          handle, config, t[0], t[1],
          t[1].size(1) == 32 ? none : std::optional<Tensor>{t[2]}, t[3],
          int64_t{128}, true, int64_t{0}, false);
    }
    throw std::invalid_argument("Unknown native op: " + op);
  });
}

PYBIND11_MODULE(hygon_native, module) {
  module.def("native", &native, py::arg("op"), py::arg("owners"),
             py::arg("stream"), py::arg("kv_bound") = 0);
  module.def("hsaco", &hsaco);
}
