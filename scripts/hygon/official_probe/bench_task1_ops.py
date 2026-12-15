"""Task 1 BF16 + FP16 HIP Event A/B microbenchmarks for Hygon BW1000."""

import argparse
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import sysconfig
from pathlib import Path

import ninetoothed as nt
from ninetoothed.backends.materializers import hygon_aot
from ninetoothed.compiler import lower
import pybind11
import torch

ROOT_DIR = Path("/public/home/zxz1234/infinitensor-hygon")
INFINI_ROOT = ROOT_DIR / "install"
DTK_ROOT = Path(os.environ.get("DTK_ROOT", "/opt/dtk"))
CUDA_ROOT = Path(os.environ.get("CUDA_HOME", str(DTK_ROOT / "cuda/cuda")))
HYGON_RECIPES = ROOT_DIR / "src/InfiniOps/src/ninetoothed/hygon/recipes"

_SILU_TEMPLATE = """
import ninetoothed.language as ntl


def silu_mul_layout(gate, up, out):
    return gate.tile((1, {block})), up.tile((1, {block})), out.tile((1, {block}))


def silu_mul_app(gate, up, out):
    g = gate.to(ntl.float32)
    out = (g / (1.0 + ntl.exp(-g))) * up.to(ntl.float32)
"""

_RMS_TEMPLATE = """
import ninetoothed.language as ntl


def rms_layout(src, residual, weight, width, eps, out, summed):
    return (
        src.tile((1, {block})),
        residual.tile((1, {block})),
        weight.tile((1, {block})),
        width,
        eps,
        out.tile((1, {block})),
        summed.tile((1, {block})),
    )


def rms_app(src, residual, weight, width, eps, out, summed):
    residual_sum = (src.to(ntl.float32) + residual.to(ntl.float32)).to(ntl.{ntl_dtype})
    values = residual_sum.to(ntl.float32)
    inv = ntl.rsqrt(ntl.sum(values * values, axis=1) / width + eps)
    out = values * inv[:, None] * weight.to(ntl.float32)
    summed = residual_sum
"""


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _materialize_temp(out_dir: Path, name: str, source: str):
    path = out_dir / f"_{name}.py"
    path.write_text(source, encoding="utf-8")
    return _load_module(path, path.stem)


def _export_kernels(build_dir: Path):
    build_dir.mkdir(parents=True, exist_ok=True)
    if str(HYGON_RECIPES.parent) not in sys.path:
        sys.path.insert(0, str(HYGON_RECIPES.parent))
    from recipes import attention, rotary

    dtypes = ((nt.bfloat16, "bf16"), (nt.float16, "fp16"))
    exported = []

    # 1. SiluAndMul 2D div16 candidates
    silu_configs = [
        (1024, 4, "b1024_w4"),
        (2048, 4, "b2048_w4"),
        (2048, 8, "b2048_w8"),
        (4096, 8, "b4096_w8"),
    ]
    for nt_dtype, suffix in dtypes:
        for block, nw, tag in silu_configs:
            mod = _materialize_temp(
                build_dir,
                f"silu_{tag}_{suffix}",
                _SILU_TEMPLATE.format(block=block),
            )
            name = f"t1_silu_{tag}_{suffix}"
            mat2 = lambda d=nt_dtype: nt.Tensor(2, dtype=d, other=0)
            art = lower(
                mod.silu_mul_layout,
                mod.silu_mul_app,
                [mat2(), mat2(), mat2()],
                backend="triton",
                kernel_name=name,
                max_num_configs=1,
            )
            hygon_aot.export_hygon(
                art,
                build_dir,
                block=block,
                num_warps=nw,
                num_stages=1,
                const_strides={(0, 1): 1, (1, 1): 1, (2, 1): 1},
                aligned_inputs=(0, 1, 2),
                divisible_by={
                    (0, "sizes", 1): 16,
                    (0, "strides", 0): 16,
                    (1, "sizes", 1): 16,
                    (1, "strides", 0): 16,
                    (2, "sizes", 1): 16,
                    (2, "strides", 0): 16,
                },
            )
            exported.append(name)

    # 2. FusedAddRmsNorm nw=4 and nw=8
    for nt_dtype, suffix in dtypes:
        ntl_dtype = "bfloat16" if suffix == "bf16" else "float16"
        mod = _materialize_temp(
            build_dir,
            f"rms_{suffix}",
            _RMS_TEMPLATE.format(block=4096, ntl_dtype=ntl_dtype),
        )
        for nw in (4, 8):
            name = f"t1_rms_w{nw}_{suffix}"
            mat2 = lambda d=nt_dtype: nt.Tensor(2, dtype=d, other=0)
            specs = [
                mat2(),
                mat2(),
                mat2(),
                nt.Tensor(0, dtype=nt.int64),
                nt.Tensor(0, dtype=nt.float32),
                mat2(),
                mat2(),
            ]
            art = lower(
                mod.rms_layout,
                mod.rms_app,
                specs,
                backend="triton",
                kernel_name=name,
                max_num_configs=1,
            )
            hygon_aot.export_hygon(
                art,
                build_dir,
                block=4096,
                num_warps=nw,
                num_stages=1,
                const_strides={
                    (0, 1): 1,
                    (1, 1): 1,
                    (2, 0): 0,
                    (2, 1): 1,
                    (5, 1): 1,
                    (6, 1): 1,
                },
                aligned_inputs=(0, 1, 2, 5, 6),
                divisible_by={
                    (0, "sizes", 1): 16,
                    (0, "strides", 0): 16,
                    (1, "sizes", 1): 16,
                    (1, "strides", 0): 16,
                    (2, "sizes", 1): 16,
                    (5, "sizes", 1): 16,
                    (5, "strides", 0): 16,
                    (6, "sizes", 1): 16,
                    (6, "strides", 0): 16,
                },
            )
            exported.append(name)

    # 3. RoPE (existing recipe, nw=1)
    exported.extend(rotary.emit(build_dir, dtypes))

    # 4. Split-KV Paged Decode: S4, S8, S16
    shared_dim = nt.Tensor(1).shape[0]
    make_t = lambda shape, dtype: nt.Tensor(shape=shape, dtype=dtype, other=0)
    for splits in (4, 8, 16):
        merge_mod = _materialize_temp(
            build_dir,
            f"decode_merge_s{splits}",
            attention._MERGE_TEMPLATE.format(num_splits=splits),
        )
        for nt_dtype, suffix in dtypes:
            ntl_dtype = "bfloat16" if suffix == "bf16" else "float16"
            split_mod = _materialize_temp(
                build_dir,
                f"decode_split_s{splits}_{suffix}",
                attention._SPLIT_TEMPLATE.format(
                    num_splits=splits,
                    programs_per_batch=4 * splits,
                    num_splits_minus_1=splits - 1,
                    ntl_dtype=ntl_dtype,
                ),
            )
            split_name = f"t1_decode_split_s{splits}_{suffix}"
            merge_name = f"t1_decode_merge_s{splits}_{suffix}"
            split_specs = [
                make_t((shared_dim, 1, 1), dt)
                for dt in (nt_dtype, nt_dtype, nt_dtype, nt.int32, nt.int32)
            ] + [
                make_t((), nt.int64),
                make_t((), nt.int64),
                make_t((shared_dim, 7, 128), nt.float32),
                make_t((shared_dim, 7, 1), nt.float32),
            ]
            split_const_strides = {(i, axis): 0 for i in range(5) for axis in range(3)}
            split_const_strides.update({(7, 2): 1, (8, 1): 1, (8, 2): 1})
            split_art = lower(
                split_mod.split_layout,
                split_mod.split_decode,
                split_specs,
                backend="triton",
                kernel_name=split_name,
                max_num_configs=1,
            )
            hygon_aot.export_hygon(
                split_art,
                build_dir,
                num_warps=2,
                num_stages=1,
                const_strides=split_const_strides,
                aligned_inputs=(0, 1, 2, 7, 8),
            )
            merge_specs = [
                make_t((shared_dim, 128), dt)
                for dt in (nt.float32, nt.float32, nt_dtype)
            ]
            merge_art = lower(
                merge_mod.merge_layout,
                merge_mod.merge_splits,
                merge_specs,
                backend="triton",
                kernel_name=merge_name,
                max_num_configs=1,
            )
            hygon_aot.export_hygon(
                merge_art,
                build_dir,
                block=128,
                num_warps=2,
                num_stages=1,
                const_strides={(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0, (2, 1): 1},
                aligned_inputs=(0, 1, 2),
            )
            exported.extend([split_name, merge_name])

    return exported


def _build_extension(build_dir: Path, kernels: list[str]):
    # 1. Pure HIP AOT TU (no cuda_runtime.h), matching build.py exactly
    k_hpp = build_dir / "t1_kernels.hpp"
    k_cpp = build_dir / "t1_kernels.cpp"
    decls = [
        f"void {k}(const View* views, uint64_t grid, void* stream);"
        for k in kernels
    ]
    inc_lines = [f'#include "{k}.inc"' for k in kernels]

    k_hpp.write_text(
        "#pragma once\n#include <cstddef>\n#include <cstdint>\n"
        "namespace ninetoothed::hygon {\n"
        "#ifndef NINETOOTHED_HYGON_VIEW_DEFINED\n"
        "#define NINETOOTHED_HYGON_VIEW_DEFINED\n"
        "struct View {\n"
        "  const void* data;\n"
        "  const int64_t* sizes;\n"
        "  const int64_t* strides;\n"
        "};\n"
        "#endif\n"
        + "\n".join(decls)
        + "\n}  // namespace ninetoothed::hygon\n",
        encoding="utf-8",
    )

    aot_hdr = (
        ROOT_DIR
        / "src/NineToothed/src/ninetoothed/backends/materializers/hygon_aot.hpp"
    )
    k_cpp.write_text(
        '#include "t1_kernels.hpp"\n'
        f'#include "{aot_hdr}"\n'
        "namespace ninetoothed::hygon {\n"
        + "\n".join(inc_lines)
        + "\n}  // namespace ninetoothed::hygon\n",
        encoding="utf-8",
    )

    # 2. Pybind11 wrapper TU (links InfiniOps + t1_kernels)
    wrap_cpp = build_dir / "t1_bench_mod.cpp"
    silu_dispatch = []
    for tag, block in [
        ("b1024_w4", 1024),
        ("b2048_w4", 2048),
        ("b2048_w8", 2048),
        ("b4096_w8", 4096),
    ]:
        silu_dispatch.append(
            f'  if (tag == "{tag}") {{\n'
            f"    const uint64_t gx = static_cast<uint64_t>(rows) * ((width + {block} - 1) / {block});\n"
            f"    if (bf16) call_views(t1_silu_{tag}_bf16, gx, {{g, u, o}});\n"
            f"    else call_views(t1_silu_{tag}_fp16, gx, {{g, u, o}});\n"
            f"    return;\n  }}"
        )

    wrap_cpp.write_text(
        """#include <infini/ops.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "t1_kernels.hpp"

namespace py = pybind11;
using namespace infini::ops;
using namespace ::ninetoothed::hygon;

namespace {

struct Arg {
  const void* data;
  std::array<int64_t, 8> sizes{};
  std::array<int64_t, 8> strides{};
  explicit Arg(const void* ptr) : data(ptr) {}
  Arg(const void* ptr, std::initializer_list<int64_t> sz,
      std::initializer_list<int64_t> st) : data(ptr) {
    int i = 0; for (auto v : sz) sizes[i++] = v;
    i = 0; for (auto v : st) strides[i++] = v;
  }
};

using KernelFn = void (*)(const View*, uint64_t, void*);

void call_views(KernelFn fn, uint64_t grid, std::initializer_list<Arg> args) {
  std::vector<View> views;
  views.reserve(args.size());
  for (const auto& a : args) {
    views.push_back(View{a.data, a.sizes.data(), a.strides.data()});
  }
  fn(views.data(), grid, nullptr);
}

DataType parse_dtype(const std::string& name) {
  if (name == "torch.bfloat16") return DataType::kBFloat16;
  if (name == "torch.float16") return DataType::kFloat16;
  if (name == "torch.float32") return DataType::kFloat32;
  if (name == "torch.int32") return DataType::kInt32;
  if (name == "torch.int64") return DataType::kInt64;
  throw std::invalid_argument("unsupported dtype: " + name);
}

Tensor wrap_tensor(py::object obj) {
  const auto data_ptr = obj.attr("data_ptr")().cast<uintptr_t>();
  const auto shape = obj.attr("shape").cast<std::vector<std::size_t>>();
  const auto strides = obj.attr("stride")().cast<std::vector<std::ptrdiff_t>>();
  const auto dtype = parse_dtype(py::str(obj.attr("dtype")).cast<std::string>());
  return Tensor(reinterpret_cast<void*>(data_ptr), shape, dtype,
                Device(Device::Type::kHygon, 0), strides);
}

void native_silu(py::object inp, py::object out) {
  Handle h; h.set_stream(nullptr);
  Config cfg; cfg.set_implementation_index(0);
  SiluAndMul::Call(h, cfg, wrap_tensor(inp), wrap_tensor(out));
}

void native_rms(py::object inp, py::object res, py::object w, float eps) {
  Handle h; h.set_stream(nullptr);
  Config cfg; cfg.set_implementation_index(0);
  FusedAddRmsNorm::Call(h, cfg, wrap_tensor(inp), wrap_tensor(res),
                        std::optional<Tensor>{wrap_tensor(w)}, eps);
}

void native_rope(py::object pos, py::object q, py::object k, py::object cs) {
  Handle h; h.set_stream(nullptr);
  Config cfg; cfg.set_implementation_index(0);
  RotaryEmbedding::Call(h, cfg, wrap_tensor(pos), wrap_tensor(q),
                        std::optional<Tensor>{wrap_tensor(k)}, wrap_tensor(cs),
                        int64_t{128}, true, int64_t{0}, false);
}

void native_paged_decode(py::object q, py::object kc, py::object vc,
                         py::object seqlens, py::object bt, py::object out) {
  Handle h; h.set_stream(nullptr);
  FlashAttnWithKvcacheConfig cfg(0);
  cfg.set_implementation_index(16);
  const std::optional<Tensor> none;
  FlashAttnWithKvcache::Call(
      h, cfg, wrap_tensor(q), wrap_tensor(kc), wrap_tensor(vc), none, none,
      none, none, std::optional<Tensor>{wrap_tensor(seqlens)}, none, none,
      std::optional<Tensor>{wrap_tensor(bt)}, none, std::optional<double>{},
      true, std::vector<int64_t>{-1, -1}, 0.0, true, int64_t{0}, false,
      wrap_tensor(out), none);
}

void nt_silu(const std::string& tag, py::object inp, py::object out) {
  const auto in_t = wrap_tensor(inp);
  const auto out_t = wrap_tensor(out);
  const int64_t width = static_cast<int64_t>(out_t.size(-1));
  const int64_t rows = static_cast<int64_t>(out_t.numel()) / width;
  const bool bf16 = (in_t.dtype() == DataType::kBFloat16);
  const auto* base = static_cast<const uint8_t*>(in_t.data());
  const Arg g{base, {rows, width}, {2 * width, 1}};
  const Arg u{base + width * 2, {rows, width}, {2 * width, 1}};
  const Arg o{out_t.data(), {rows, width}, {width, 1}};
"""
        + "\n".join(silu_dispatch)
        + """
  throw std::invalid_argument("unknown silu tag: " + tag);
}

void nt_rms(int nw, py::object inp, py::object res, py::object w, float eps) {
  const auto in_t = wrap_tensor(inp);
  const auto res_t = wrap_tensor(res);
  const auto w_t = wrap_tensor(w);
  const int64_t width = static_cast<int64_t>(in_t.size(-1));
  const int64_t rows = static_cast<int64_t>(in_t.numel()) / width;
  const bool bf16 = (in_t.dtype() == DataType::kBFloat16);
  const Arg row_in{in_t.data(), {rows, width}, {width, 1}};
  const Arg row_res{res_t.data(), {rows, width}, {width, 1}};
  const Arg row_w{w_t.data(), {rows, width}, {0, 1}};
  KernelFn fn = (nw == 4)
      ? (bf16 ? t1_rms_w4_bf16 : t1_rms_w4_fp16)
      : (bf16 ? t1_rms_w8_bf16 : t1_rms_w8_fp16);
  call_views(fn, static_cast<uint64_t>(rows),
             {row_in, row_res, row_w, Arg{&width}, Arg{&eps}, row_in, row_res});
}

void nt_rope_fused(py::object pos, py::object q, int64_t heads, int64_t token_stride, py::object cs) {
  const auto q_t = wrap_tensor(q);
  const auto pos_t = wrap_tensor(pos);
  const auto cs_t = wrap_tensor(cs);
  const int64_t tokens = static_cast<int64_t>(pos_t.numel());
  const bool bf16 = (q_t.dtype() == DataType::kBFloat16);
  const auto* base = static_cast<const uint8_t*>(q_t.data());
  const Arg f{base, {tokens, heads, 64}, {token_stride, 128, 1}};
  const Arg s{base + 64 * 2, {tokens, heads, 64}, {token_stride, 128, 1}};
  const Arg c{cs_t.data(), {tokens, heads, 64}, {0, 0, 0}};
  const Arg p{pos_t.data(), {tokens, heads, 64}, {0, 0, 0}};
  call_views(bf16 ? nt_hygon_rope_neox_128_bf16 : nt_hygon_rope_neox_128_fp16,
             static_cast<uint64_t>(tokens * heads),
             {f, s, c, p, Arg{&heads}, f, s});
}

void nt_paged_decode(int splits, py::object q, py::object kc, py::object vc,
                     py::object seqlens, py::object bt, py::object scratch,
                     py::object out) {
  const auto q_t = wrap_tensor(q);
  const auto kc_t = wrap_tensor(kc);
  const auto vc_t = wrap_tensor(vc);
  const auto sl_t = wrap_tensor(seqlens);
  const auto bt_t = wrap_tensor(bt);
  const auto sc_t = wrap_tensor(scratch);
  const auto out_t = wrap_tensor(out);
  const int64_t batch = static_cast<int64_t>(q_t.size(0));
  const int64_t table_pitch = static_cast<int64_t>(bt_t.size(1));
  const int64_t q_pitch = static_cast<int64_t>(q_t.stride(0));
  const int64_t programs = batch * 4 * splits;
  const bool bf16 = (q_t.dtype() == DataType::kBFloat16);
  const float* partial = static_cast<const float*>(sc_t.data());
  const float* stats = partial + programs * 7 * 128;
  auto pslot = [&](const Tensor& t) -> Arg { return {t.data(), {programs, 1, 1}, {0, 0, 0}}; };
  KernelFn sfn = nullptr;
  KernelFn mfn = nullptr;
  if (splits == 4) {
    sfn = bf16 ? t1_decode_split_s4_bf16 : t1_decode_split_s4_fp16;
    mfn = bf16 ? t1_decode_merge_s4_bf16 : t1_decode_merge_s4_fp16;
  } else if (splits == 8) {
    sfn = bf16 ? t1_decode_split_s8_bf16 : t1_decode_split_s8_fp16;
    mfn = bf16 ? t1_decode_merge_s8_bf16 : t1_decode_merge_s8_fp16;
  } else {
    sfn = bf16 ? t1_decode_split_s16_bf16 : t1_decode_split_s16_fp16;
    mfn = bf16 ? t1_decode_merge_s16_bf16 : t1_decode_merge_s16_fp16;
  }
  call_views(sfn, static_cast<uint64_t>(programs),
             {pslot(q_t), pslot(kc_t), pslot(vc_t), pslot(bt_t), pslot(sl_t),
              Arg{&table_pitch}, Arg{&q_pitch},
              Arg{partial, {programs, 7, 128}, {896, 128, 1}},
              Arg{stats, {programs, 7, 1}, {7, 1, 1}}});
  call_views(mfn, static_cast<uint64_t>(batch * 28),
             {Arg{partial, {batch * 28, 128}, {0, 0}},
              Arg{stats, {batch * 28, 128}, {0, 0}},
              Arg{out_t.data(), {batch * 28, 128}, {128, 1}}});
}

}  // namespace

PYBIND11_MODULE(t1_bench_mod, m) {
  m.def("native_silu", &native_silu);
  m.def("native_rms", &native_rms);
  m.def("native_rope", &native_rope);
  m.def("native_paged_decode", &native_paged_decode);
  m.def("nt_silu", &nt_silu);
  m.def("nt_rms", &nt_rms);
  m.def("nt_rope_fused", &nt_rope_fused);
  m.def("nt_paged_decode", &nt_paged_decode);
}
""",
        encoding="utf-8",
    )

    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX")
    py_inc = sysconfig.get_path("include")
    pb_inc = pybind11.get_include()
    k_obj = build_dir / "t1_kernels.o"
    ext_so = build_dir / f"t1_bench_mod{ext_suffix}"

    subprocess.run(
        [
            "g++", "-std=c++17", "-O2", "-fPIC", "-DNDEBUG",
            "-D_GLIBCXX_USE_CXX11_ABI=1",
            f"-I{DTK_ROOT}/include", f"-I{build_dir}",
            "-c", str(k_cpp), "-o", str(k_obj),
        ],
        check=True,
    )
    subprocess.run(
        [
            "g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-DNDEBUG",
            "-D_GLIBCXX_USE_CXX11_ABI=1",
            f"-I{py_inc}", f"-I{pb_inc}",
            f"-I{INFINI_ROOT}/include", f"-I{CUDA_ROOT}/include",
            f"-I{build_dir}",
            str(wrap_cpp), str(k_obj),
            f"-L{INFINI_ROOT}/lib", f"-L{DTK_ROOT}/lib", f"-L{CUDA_ROOT}/lib64",
            f"-Wl,-rpath,{INFINI_ROOT}/lib:{DTK_ROOT}/lib:{CUDA_ROOT}/lib64",
            "-linfiniops", "-linfinirt", "-lamdhip64",
            "-o", str(ext_so),
        ],
        check=True,
    )
    return ext_so


def _bench_ms(fn, warmup=3, repeats=7, inner=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(inner):
            fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / inner)
    return round(statistics.median(times), 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    print("=== Exporting Task 1 candidate kernels ===", flush=True)
    kernels = _export_kernels(args.build_dir)
    print(f"Exported {len(kernels)} kernels; compiling pybind11 harness...", flush=True)
    _build_extension(args.build_dir, kernels)
    sys.path.insert(0, str(args.build_dir))
    import t1_bench_mod as mod

    torch.manual_seed(0)
    results = {"silu_and_mul": [], "fused_add_rms_norm": [], "rotary_embedding": [], "split_kv_decode": []}

    for dt_name, dt in [("bf16", torch.bfloat16), ("fp16", torch.float16)]:
        print(f"\n================ {dt_name.upper()} ================", flush=True)

        # 1. SiluAndMul
        print("-- SiluAndMul (width=18944) --", flush=True)
        for rows in (1, 16, 32, 64, 512, 1024, 16384):
            inner = 5 if rows >= 4096 else 20
            x = torch.randn((rows, 37888), device="cuda", dtype=dt) * 0.5
            out_nat = torch.empty((rows, 18944), device="cuda", dtype=dt)
            out_nt = torch.empty_like(out_nat)
            ref = (
                torch.nn.functional.silu(x[:, :18944].float()) * x[:, 18944:].float()
            ).to(dt)
            t_nat = _bench_ms(lambda: mod.native_silu(x, out_nat), inner=inner)
            row_entry = {"dtype": dt_name, "rows": rows, "width": 18944, "native_ms": t_nat, "candidates": {}}
            parts = [f"rows={rows:5d} native={t_nat:7.4f}ms"]
            for tag in ("b1024_w4", "b2048_w4", "b2048_w8", "b4096_w8"):
                mod.nt_silu(tag, x, out_nt)
                torch.cuda.synchronize()
                max_err = (out_nt.float() - ref.float()).abs().max().item()
                t_nt = _bench_ms(lambda tg=tag: mod.nt_silu(tg, x, out_nt), inner=inner)
                sp = t_nat / t_nt
                row_entry["candidates"][tag] = {"ms": t_nt, "speedup": round(sp, 3), "max_err": round(max_err, 6)}
                parts.append(f"{tag}={t_nt:7.4f}ms({sp:5.2f}x,e={max_err:.4f})")
            print("  " + " | ".join(parts), flush=True)
            results["silu_and_mul"].append(row_entry)

        # 2. FusedAddRmsNorm
        print("-- FusedAddRmsNorm (width=3584) --", flush=True)
        for rows in (1, 4, 8, 16, 32, 64, 512, 1024, 16384):
            inner = 5 if rows >= 4096 else 20
            x0 = torch.randn((rows, 3584), device="cuda", dtype=dt) * 0.5
            r0 = torch.randn((rows, 3584), device="cuda", dtype=dt) * 0.5
            w = torch.randn((3584,), device="cuda", dtype=dt) * 0.5 + 1.0
            x_nat, r_nat = x0.clone(), r0.clone()
            mod.native_rms(x_nat, r_nat, w, 1e-6)
            torch.cuda.synchronize()

            # Benchmark copies (in-place mutation doesn't change shape/mem traffic; keep finite via small vals)
            xb, rb = x0.clone(), r0.clone()
            def run_nat():
                xb.copy_(x0); rb.copy_(r0)
                mod.native_rms(xb, rb, w, 1e-6)
            # Measure pure kernel without copy overhead using stable finite tensors
            x_bench = torch.full((rows, 3584), 0.01, device="cuda", dtype=dt)
            r_bench = torch.zeros((rows, 3584), device="cuda", dtype=dt)
            t_nat = _bench_ms(lambda: mod.native_rms(x_bench, r_bench, w, 1e-6), inner=inner)
            entry = {"dtype": dt_name, "rows": rows, "width": 3584, "native_ms": t_nat, "candidates": {}}
            parts = [f"rows={rows:5d} native={t_nat:7.4f}ms"]
            for nw in (4, 8):
                xn, rn = x0.clone(), r0.clone()
                mod.nt_rms(nw, xn, rn, w, 1e-6)
                torch.cuda.synchronize()
                out_err = (xn.float() - x_nat.float()).abs().max().item()
                res_err = (rn.float() - r_nat.float()).abs().max().item()
                x_b2 = torch.full((rows, 3584), 0.01, device="cuda", dtype=dt)
                r_b2 = torch.zeros((rows, 3584), device="cuda", dtype=dt)
                t_nt = _bench_ms(lambda n=nw: mod.nt_rms(n, x_b2, r_b2, w, 1e-6), inner=inner)
                sp = t_nat / t_nt
                entry["candidates"][f"w{nw}"] = {
                    "ms": t_nt, "speedup": round(sp, 3),
                    "out_err": round(out_err, 6), "res_err": round(res_err, 6),
                }
                parts.append(f"w{nw}={t_nt:7.4f}ms({sp:5.2f}x,oe={out_err:.4f},re={res_err:.4f})")
            print("  " + " | ".join(parts), flush=True)
            results["fused_add_rms_norm"].append(entry)

        # 3. RotaryEmbedding (packed Q+K 28+4, token_stride=4608)
        print("-- RotaryEmbedding (packed Q+K 28+4, stride=4608) --", flush=True)
        cs = torch.randn((4096, 128), device="cuda", dtype=dt)
        for tokens in (1, 4, 8, 16, 32, 1024, 16384):
            inner = 5 if tokens >= 4096 else 20
            pos = torch.arange(tokens, device="cuda", dtype=torch.int64) % 2048
            qkv0 = torch.randn((tokens, 4608), device="cuda", dtype=dt)
            qkv_nat = qkv0.clone()
            mod.native_rope(pos, qkv_nat[:, :3584], qkv_nat[:, 3584:4096], cs)
            qkv_nt = qkv0.clone()
            mod.nt_rope_fused(pos, qkv_nt[:, :3584], 32, 4608, cs)
            torch.cuda.synchronize()
            qk_err = (qkv_nt[:, :4096].float() - qkv_nat[:, :4096].float()).abs().max().item()
            v_err = (qkv_nt[:, 4096:].float() - qkv0[:, 4096:].float()).abs().max().item()

            qkv_b = qkv0.clone()
            q_v, k_v = qkv_b[:, :3584], qkv_b[:, 3584:4096]
            t_nat = _bench_ms(lambda: mod.native_rope(pos, q_v, k_v, cs), inner=inner)
            t_nt = _bench_ms(lambda: mod.nt_rope_fused(pos, q_v, 32, 4608, cs), inner=inner)
            sp = t_nat / t_nt
            print(
                f"  tokens={tokens:5d} native={t_nat:7.4f}ms | nt={t_nt:7.4f}ms ({sp:5.2f}x, qk_err={qk_err:.4f}, v_err={v_err:.4f})",
                flush=True,
            )
            results["rotary_embedding"].append({
                "dtype": dt_name, "tokens": tokens, "native_ms": t_nat,
                "nt_ms": t_nt, "speedup": round(sp, 3),
                "qk_err": round(qk_err, 6), "v_err": round(v_err, 6),
            })

        # 4. Split-KV Paged Decode (B=1, 16 x S=32, 512, 1024, 2048)
        print("-- Split-KV Paged Decode (28Q/4KV, D=128, bs=256) --", flush=True)
        for batch in (1, 16):
            for seqlen in (32, 512, 1024, 2048):
                max_blocks = (seqlen + 255) // 256
                total_blocks = max(batch * max_blocks, 16)
                q = torch.randn((batch, 1, 28, 128), device="cuda", dtype=dt) * 0.2
                kc = torch.randn((total_blocks, 256, 4, 128), device="cuda", dtype=dt) * 0.2
                vc = torch.randn((total_blocks, 256, 4, 128), device="cuda", dtype=dt) * 0.2
                seqlens = torch.full((batch,), seqlen, device="cuda", dtype=torch.int32)
                bt = torch.arange(batch * max_blocks, device="cuda", dtype=torch.int32).view(batch, max_blocks)
                out_nat = torch.empty_like(q)
                out_nt = torch.empty_like(q)
                scratch = torch.empty((batch * 4 * 16 * 7 * 129,), device="cuda", dtype=torch.float32)

                mod.native_paged_decode(q, kc, vc, seqlens, bt, out_nat)
                torch.cuda.synchronize()
                t_nat = _bench_ms(lambda: mod.native_paged_decode(q, kc, vc, seqlens, bt, out_nat), inner=20)
                entry = {"dtype": dt_name, "batch": batch, "seqlen": seqlen, "native_ms": t_nat, "splits": {}}
                parts = [f"B={batch:2d} S={seqlen:4d} nat={t_nat:7.4f}ms"]
                for sp_k in (4, 8, 16):
                    mod.nt_paged_decode(sp_k, q, kc, vc, seqlens, bt, scratch, out_nt)
                    torch.cuda.synchronize()
                    err = (out_nt.float() - out_nat.float()).abs().max().item()
                    t_nt = _bench_ms(
                        lambda s=sp_k: mod.nt_paged_decode(s, q, kc, vc, seqlens, bt, scratch, out_nt),
                        inner=20,
                    )
                    ratio = t_nat / t_nt
                    entry["splits"][f"s{sp_k}"] = {"ms": t_nt, "speedup": round(ratio, 3), "max_err": round(err, 6)}
                    parts.append(f"s{sp_k}={t_nt:7.4f}ms({ratio:5.2f}x,e={err:.4f})")
                print("  " + " | ".join(parts), flush=True)
                results["split_kv_decode"].append(entry)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
