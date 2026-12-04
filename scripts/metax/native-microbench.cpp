// Bind only the frozen providers exercised by the C500 microbenchmark.
#include <infini/ops.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cmath>
namespace py = pybind11;
using namespace infini::ops;

py::object prepare(std::string op, py::list owners, uintptr_t stream) {
    std::vector<Tensor> t;
    for (auto obj : owners) {
        if (py::str(obj.attr("dtype")).cast<std::string>() != "torch.bfloat16" ||
            !obj.attr("is_cuda").cast<bool>() || obj.attr("get_device")().cast<int>() != 0)
            throw std::invalid_argument("expected BF16 on C500 device 0");
        auto ptr = obj.attr("data_ptr")().cast<uintptr_t>();
        t.emplace_back(reinterpret_cast<void*>(ptr), obj.attr("shape").cast<std::vector<size_t>>(),
                       DataType::kBFloat16, Device{Device::Type::kMetax, 0},
                       obj.attr("stride")().cast<std::vector<ptrdiff_t>>());
    }
    Handle h;
    h.set_stream(reinterpret_cast<void*>(stream));
    Config c;
    c.set_implementation_index(op == "vision" ? 16 : 0);
    return py::cpp_function([op, t, h, c, owners]() {
        const std::optional<Tensor> none;
        if (op == "conv") {
            const std::vector<int64_t> stride{14,14}, zero{0,0}, one{1,1};
            Convolution::Call(h,c,t.at(0),t.at(1),std::optional<Tensor>{t.at(2)},
                              stride,zero,one,false,zero,int64_t{1},t.at(3));
        } else if (op == "norm") {
            FusedAddRmsNorm::Call(h,c,t.at(0),t.at(1),std::optional<Tensor>{t.at(2)},1e-6f);
        } else if (op == "add") {
            Add::Call(h,c,t.at(0),t.at(1),1.0,t.at(2));
        } else if (op == "vision") {
            FlashAttnWithKvcache::Call(h,c,t.at(0),t.at(1),t.at(2),none,none,none,none,
                none,none,none,none,none,std::optional<double>{1/std::sqrt(72.)},false,
                std::vector<int64_t>{-1,-1},0.,true,int64_t{0},false,t.at(3),none);
        } else throw std::invalid_argument("unknown probe");
    });
}

PYBIND11_MODULE(metax_native_probe, m) { m.def("prepare", &prepare); }
