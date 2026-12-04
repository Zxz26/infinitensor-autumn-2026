#include <infini/ops.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cmath>
namespace py = pybind11;
using namespace infini::ops;

py::object prepare(py::list owners, uintptr_t stream, int64_t splits) {
    if (owners.size()!=6) throw std::invalid_argument("expected q,k,v,lengths,table,out");
    std::vector<Tensor> ts;
    for (size_t i=0; i<owners.size(); ++i) {
        auto obj=owners[i];
        bool index=i==3 || i==4;
        auto dtype=py::str(obj.attr("dtype")).cast<std::string>();
        if (dtype!=(index?"torch.int32":"torch.bfloat16") || !obj.attr("is_cuda").cast<bool>()
            || obj.attr("get_device")().cast<int>()!=0)
            throw std::invalid_argument("unexpected probe tensor");
        ts.emplace_back(reinterpret_cast<void*>(obj.attr("data_ptr")().cast<uintptr_t>()),
                        obj.attr("shape").cast<std::vector<size_t>>(),
                        index?DataType::kInt32:DataType::kBFloat16,Device{Device::Type::kMetax,0},
                        obj.attr("stride")().cast<std::vector<ptrdiff_t>>());
    }
    Handle handle;
    handle.set_stream(reinterpret_cast<void*>(stream));
    Config config;
    config.set_implementation_index(16);
    return py::cpp_function([owners,ts,handle,config,splits] {
        const std::optional<Tensor> none;
        FlashAttnWithKvcache::Call(handle,config,ts[0],ts[1],ts[2],none,none,none,none,
            std::optional<Tensor>{ts[3]},none,none,std::optional<Tensor>{ts[4]},none,
            std::optional<double>{1/std::sqrt(128.)},true,std::vector<int64_t>{-1,-1},
            0.,true,splits,false,ts[5],none);
    });
}
PYBIND11_MODULE(metax_paged_probe,m) { m.def("prepare",&prepare); }
