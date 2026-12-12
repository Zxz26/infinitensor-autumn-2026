"""NineToothed SSA to sm_80 cubin, with an explicit Triton 3.6 launch contract."""

import importlib.util
import json
import re
from pathlib import Path

import ninetoothed as nt
import triton
from ninetoothed.compiler import lower
from triton.compiler import ASTSource

OUT = Path("build/stage2a").resolve()
OUT.mkdir(parents=True, exist_ok=True)


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def emit(name, layout, app, specs):
    artifact = lower(layout, app, specs, backend="triton", kernel_name=name, max_num_configs=1)
    path = OUT / f"{name}.py"
    path.write_text(artifact.primary_source)
    return getattr(load_module(path), name + "_kernel"), artifact.metadata["ssa"]["inputs"]


def compile_kernel(fn, signature, constants, aligned, warps, stages):
    types = {arg: "constexpr" if arg in constants else signature[arg] for arg in fn.arg_names}
    attrs = {(fn.arg_names.index(arg),): [["tt.divisibility", 16]] for arg in aligned}
    source = ASTSource(fn, types, constexprs=constants, attrs=attrs)
    kernel = triton.compile(source, options={"num_warps": warps, "num_stages": stages})
    meta = kernel.metadata
    if (meta.target.backend, meta.target.arch, meta.target.warp_size) != ("cuda", 80, 32):
        raise ValueError(meta.target)
    if meta.global_scratch_size or meta.profile_scratch_size:
        raise ValueError("Unexpected scratch allocation")
    return kernel


def check_entry(kernel, runtime_types, aligned_indices):
    """Check parameter positions, including attributes after erasing constexpr arguments."""
    asm = kernel.asm
    name = kernel.metadata.name
    ttir = next(line for line in asm["ttir"].splitlines() if "tt.func public" in line)
    args = ttir.split(f"@{name}(", 1)[1].split(") attributes")[0].split(", ")
    hits = [idx for idx, arg in enumerate(args) if "tt.divisibility = 16" in arg]
    if hits != aligned_indices or ttir.count("tt.divisibility = 16") != len(hits):
        raise ValueError(ttir)
    llir = next(
        line for line in asm["llir"].splitlines() if f"define ptx_kernel void @{name}" in line
    )
    ptx = re.search(rf"\.entry {name}\s*\(.*?\)", asm["ptx"], re.S).group()
    params = re.findall(r"\.param\s+([^,\n]+)", ptx)
    llvm_args = re.findall(r"(ptr addrspace\(1\)|i64) [^,%]*%\d+", llir)
    expected = [kind.startswith("*") for kind in runtime_types] + [True, True]
    if (
        [".ptr" in arg for arg in params] != expected
        or not all(arg.startswith(".u64") for arg in params)
        or [arg.startswith("ptr") for arg in llvm_args] != expected
        or llir.count("%") != len(expected)
    ):
        raise ValueError((llir, ptx))
    return dict(ttir=ttir, ptx=ptx, llir=llir, div16_indices=hits, hidden_pointers=2)


def add_layout(lhs, rhs, out):
    return tuple(tensor.tile((256,)) for tensor in (lhs, rhs, out))


# Strided BF16 vectors, out[i] = lhs[i] + rhs[i], including zero-stride rhs.
def add_app(lhs, rhs, out):
    out = lhs + rhs


def probe():
    specs = [nt.Tensor(1, dtype=nt.bfloat16) for _ in range(3)]
    fn, inputs = emit("contract", add_layout, add_app, specs)
    report = {}
    for mode in ("dynamic", "div16"):
        signature = {arg: "i64" for arg in fn.arg_names}
        constexpr_params = {"BLOCK": 256}
        const_strides = {}
        aligned = []
        for index, item in enumerate(inputs):
            signature[item["name"]] = "*bf16"
            aligned.append(item["name"])
            if mode == "div16":
                attrs = item["type"]["attrs"]
                aligned.extend(attrs["source_shape"])
                const_strides[attrs["source_strides"][0]] = (1, 0, 1)[index]
        constants = {**const_strides, **constexpr_params}
        runtime = [arg for arg in fn.arg_names if arg not in constants]
        kernel = compile_kernel(fn, signature, constants, aligned, 4, 1)
        abi = check_entry(
            kernel, [signature[arg] for arg in runtime], sorted(runtime.index(a) for a in aligned)
        )
        if len(runtime) != (9 if mode == "dynamic" else 6):
            raise ValueError(runtime)
        (OUT / f"{mode}.smem").write_text(str(kernel.metadata.shared))
        (OUT / f"{mode}.cubin").write_bytes(kernel.asm["cubin"])
        report[mode] = dict(
            runtime={arg: signature[arg] for arg in runtime},
            constexpr_params=constexpr_params,
            const_strides=const_strides,
            global_scratch_bytes=kernel.metadata.global_scratch_size,
            profile_scratch_bytes=kernel.metadata.profile_scratch_size,
            shared_bytes=kernel.metadata.shared,
            cubin_bytes=len(kernel.asm["cubin"]),
            **abi,
        )
    (OUT / "contract.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    probe()
