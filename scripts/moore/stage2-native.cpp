#include <cmath>
#include <cstdint>
#include <cstring>
#include <infini/ops.h>
#include <memory>
#include <musa.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

namespace py = pybind11;
using namespace infini::ops;

static void check_mu(MUresult st, const char *op) {
  if (st == MUSA_SUCCESS) return;
  const char *msg = nullptr;
  muGetErrorString(st, &msg);
  throw std::runtime_error(std::string(op) + ": " +
                           (msg ? msg : std::to_string(st)));
}

struct MubinModule {
  MUmodule mod{};
  MUfunction fn{};
  unsigned threads{};
  unsigned shared{};
  ~MubinModule() {
    if (mod) (void)muModuleUnload(mod);
  }
};

py::object bind_mubin(py::bytes image, std::string symbol, unsigned grid,
                      unsigned threads, unsigned shared, uintptr_t stream,
                      py::list owners, std::vector<std::string> kinds,
                      std::vector<uint64_t> values) {
  if (kinds.size() != values.size())
    throw std::invalid_argument("kinds/values size mismatch");
  std::string buf = image;
  auto holder = std::make_shared<MubinModule>();
  holder->threads = threads;
  holder->shared = shared;
  check_mu(muModuleLoadData(&holder->mod, buf.data()), "muModuleLoadData");
  check_mu(muModuleGetFunction(&holder->fn, holder->mod, symbol.c_str()),
           "muModuleGetFunction");

  const size_t nargs = values.size();
  auto storage = std::make_shared<std::vector<uint64_t>>(values);
  auto storage32 = std::make_shared<std::vector<uint32_t>>(nargs, 0);
  auto ptrs = std::make_shared<std::vector<void *>>(nargs, nullptr);
  for (size_t i = 0; i < nargs; ++i) {
    if (kinds[i] == "ptr" || kinds[i] == "i64") {
      (*ptrs)[i] = &(*storage)[i];
    } else if (kinds[i] == "i32" || kinds[i] == "f32") {
      (*storage32)[i] = static_cast<uint32_t>((*storage)[i]);
      (*ptrs)[i] = &(*storage32)[i];
    } else {
      throw std::invalid_argument("unsupported arg kind: " + kinds[i]);
    }
  }
  return py::cpp_function([holder, storage, storage32, ptrs, owners, grid,
                           stream]() {
    (void)owners;
    (void)storage;
    (void)storage32;
    if (!grid) return;
    check_mu(muLaunchKernel(holder->fn, grid, 1, 1, holder->threads, 1, 1,
                            holder->shared, reinterpret_cast<MUstream>(stream),
                            ptrs->data(), nullptr),
             "muLaunchKernel");
  });
}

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
    else if (name == "torch.float32")
      dtype = DataType::kFloat32;
    else if (name == "torch.int32")
      dtype = DataType::kInt32;
    else if (name == "torch.int64")
      dtype = DataType::kInt64;
    else
      throw std::invalid_argument("unsupported probe dtype: " + name);
    t.emplace_back(
        reinterpret_cast<void *>(obj.attr("data_ptr")().cast<uintptr_t>()),
        obj.attr("shape").cast<std::vector<size_t>>(), dtype,
        Device{Device::Type::kMoore, 0},
        obj.attr("stride")().cast<std::vector<ptrdiff_t>>());
  }
  Handle h;
  h.set_stream(reinterpret_cast<void *>(stream));
  Config c = Config::Automatic();
  if (slot >= 0) c.set_implementation_index(slot);
  return py::cpp_function([=]() -> std::string {
    (void)owners;
    auto call = [&](auto *tag, const auto &...args) -> std::string {
      using Op = std::remove_pointer_t<decltype(tag)>;
      if (inspect) return typeid(*Op::Make(c, args...)).name();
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
                  t[3], t[3], none, std::optional<Tensor>{t[4]},
                  static_cast<int64_t>(t[0].size(0)),
                  static_cast<int64_t>(t[4].size(1) * 256), 0.,
                  std::optional<double>{1 / std::sqrt(128.)}, true,
                  std::vector<int64_t>{-1, -1}, 0., false, false, t[5], none,
                  none);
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
    if (op == "gelu")
      return call(static_cast<Gelu *>(nullptr), t[0], mode, t[1]);
    if (op == "silu")
      return call(static_cast<SiluAndMul *>(nullptr), t[0], t[1]);
    if (op == "layer")
      return call(static_cast<LayerNorm *>(nullptr), t[0], t[1],
                  std::optional<Tensor>{t[2]}, 1e-5f, t[3]);
    if (op == "rms")
      return call(static_cast<FusedAddRmsNorm *>(nullptr), t[0], t[1],
                  std::optional<Tensor>{t[2]}, 1e-6f);
    if (op == "rope")
      return call(static_cast<RotaryEmbedding *>(nullptr), t[0], t[1],
                  (t[1].size(1) == 32 ? none : std::optional<Tensor>{t[2]}),
                  t[3], int64_t{128}, true, int64_t{0}, false);
    if (op == "conv") {
      std::vector<int64_t> step{static_cast<int64_t>(t[1].size(2)),
                                static_cast<int64_t>(t[1].size(3))};
      const std::vector<int64_t> zero{0, 0}, one{1, 1};
      return call(static_cast<Convolution *>(nullptr), t[0], t[1],
                  bias ? std::optional<Tensor>{t[2]} : std::nullopt, step, zero,
                  one, false, zero, int64_t{1}, t.back());
    }
    throw std::invalid_argument("unknown probe: " + op);
  });
}

PYBIND11_MODULE(mt_native, m) {
  m.def("bind", &bind);
  m.def("bind_mubin", &bind_mubin);
}
