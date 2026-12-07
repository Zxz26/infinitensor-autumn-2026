#include <cmath>
#include <infini/ops.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <typeinfo>
namespace py = pybind11;
using namespace infini::ops;

py::object bind(std::string op, py::list owners, int slot, uintptr_t stream,
                bool bias, std::string mode, bool inspect) {
  std::vector<Tensor> t;
  for (auto obj : owners) {
    auto name = py::str(obj.attr("dtype")).cast<std::string>();
    DataType dtype;
    if (name == "torch.bfloat16")
      dtype = DataType::kBFloat16;
    else if (name == "torch.float16")
      dtype = DataType::kFloat16;
    else if (name == "torch.int32")
      dtype = DataType::kInt32;
    else if (name == "torch.int64")
      dtype = DataType::kInt64;
    else
      throw std::invalid_argument("unsupported probe dtype");
    t.emplace_back(
        reinterpret_cast<void *>(obj.attr("data_ptr")().cast<uintptr_t>()),
        obj.attr("shape").cast<std::vector<size_t>>(), dtype,
        Device{Device::Type::kIluvatar, 0},
        obj.attr("stride")().cast<std::vector<ptrdiff_t>>());
  }
  Handle h;
  h.set_stream(reinterpret_cast<void *>(stream));
  Config c = Config::Automatic();
  if (slot >= 0)
    c.set_implementation_index(slot);
  return py::cpp_function([=]() -> std::string {
    (void)owners; // Keep captured tensor storage alive for the callable.
    auto call = [&](auto *tag, const auto &...args) -> std::string {
      using Op = std::remove_pointer_t<decltype(tag)>;
      if (inspect)
        return typeid(*Op::Make(c, args...)).name();
      Op::Call(h, c, args...);
      return {};
    };
    const std::optional<Tensor> none;
    if (op == "decode")
      return call(static_cast<FlashAttnWithKvcache *>(nullptr), t[0], t[1],
                  t[2], none, none, none, none, std::optional<Tensor>{t[3]},
                  none, none, std::optional<Tensor>{t[4]}, none,
                  std::optional<double>{1 / std::sqrt(128.)}, true,
                  std::vector<int64_t>{-1, -1}, 0., true, int64_t{0}, false,
                  t[5], none);
    if (op == "prefill")
      return call(static_cast<FlashAttnVarlenFunc *>(nullptr), t[0], t[1], t[2],
                  t[3], t[3], none, std::optional<Tensor>{t[4]}, int64_t{702},
                  int64_t{768}, 0., std::optional<double>{1 / std::sqrt(128.)},
                  true, std::vector<int64_t>{-1, -1}, 0., false, false, t[5],
                  none, none);
    if (op == "softmax")
      return call(static_cast<Softmax *>(nullptr), t[0], int64_t{-1},
                  std::optional<DataType>{}, t[0]);
    if (op == "gemm")
      return call(static_cast<Gemm *>(nullptr), t[0], t[1], none,
                  std::optional<float>{
                      mode == "scaled" ? float(1 / std::sqrt(72.)) : 1.f},
                  std::optional<float>{0.f}, std::optional<int>{},
                  std::optional<int>{}, t[2]);
    if (op == "add")
      return call(static_cast<Add *>(nullptr), t[0], t[1], 1.0, t[2]);
    else if (op == "gelu")
      return call(static_cast<Gelu *>(nullptr), t[0], mode, t[1]);
    else if (op == "silu")
      return call(static_cast<SiluAndMul *>(nullptr), t[0], t[1]);
    else if (op == "layer")
      return call(static_cast<LayerNorm *>(nullptr), t[0], t[1],
                  std::optional<Tensor>{t[2]}, 1e-5f, t[3]);
    else if (op == "rms")
      return call(static_cast<FusedAddRmsNorm *>(nullptr), t[0], t[1],
                  std::optional<Tensor>{t[2]}, 1e-6f);
    else if (op == "rope")
      return call(static_cast<RotaryEmbedding *>(nullptr), t[0], t[1],
                  std::optional<Tensor>{t[2]}, t[3], int64_t{128}, true,
                  int64_t{0}, false);
    else if (op == "conv") {
      std::vector<int64_t> step{static_cast<int64_t>(t[1].size(2)),
                                static_cast<int64_t>(t[1].size(3))};
      const std::vector<int64_t> zero{0, 0}, one{1, 1};
      return call(static_cast<Convolution *>(nullptr), t[0], t[1],
                  bias ? std::optional<Tensor>{t[2]} : std::nullopt, step, zero,
                  one, false, zero, int64_t{1}, t.back());
    } else
      throw std::invalid_argument("unknown probe");
  });
}
PYBIND11_MODULE(iv_native, m) { m.def("bind", &bind); }
