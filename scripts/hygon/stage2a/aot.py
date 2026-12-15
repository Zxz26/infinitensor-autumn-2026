"""NineToothed SSA to gfx936 .hsaco with Triton 3.1.0 dynamic HIP AOT contract."""

import importlib.util
import json
import re
from pathlib import Path

import ninetoothed as nt
import triton
from ninetoothed.compiler import lower
from triton.compiler import ASTSource
from triton.compiler.compiler import AttrsDescriptor

OUT = Path("build/stage2a").resolve()
OUT.mkdir(parents=True, exist_ok=True)


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def emit(name, layout, app, specs):
    artifact = lower(
        layout, app, specs, backend="triton", kernel_name=name, max_num_configs=1
    )
    path = OUT / f"{name}.py"
    path.write_text(artifact.primary_source, encoding="utf-8")
    return getattr(load_module(path), name + "_kernel"), artifact.metadata["ssa"]["inputs"]


def compile_kernel(fn, signature, constants, aligned, warps, stages, equal_to_1=()):
    types = {
        arg: "constexpr" if arg in constants else signature[arg]
        for arg in fn.arg_names
    }
    div16_indices = {fn.arg_names.index(arg) for arg in aligned}
    eq1_indices = {fn.arg_names.index(arg) for arg in equal_to_1}
    attrs = AttrsDescriptor(divisible_by_16=div16_indices, equal_to_1=eq1_indices)
    source = ASTSource(fn, types, constants=constants, attrs=attrs)
    kernel = triton.compile(
        source, options={"num_warps": warps, "num_stages": stages}
    )
    meta = kernel.metadata
    if (meta.target.backend, meta.target.arch, meta.target.warp_size) != (
        "hip",
        "gfx936",
        64,
    ):
        raise ValueError(f"Unexpected target: {meta.target}")
    if getattr(meta, "global_scratch_size", 0) or getattr(
        meta, "profile_scratch_size", 0
    ):
        raise ValueError("Unexpected scratch allocation")
    if not kernel.asm["hsaco"].startswith(b"\x7fELF\x02"):
        raise ValueError("Compiled hsaco is not ELF64")
    return kernel


def check_entry(kernel, runtime_types, aligned_runtime_indices):
    """Verify TTIR divisibility positions and LLIR/AMDGCN 0-hidden-pointer ABI."""
    asm = kernel.asm
    name = kernel.metadata.name
    ttir = next(
        line for line in asm["ttir"].splitlines() if "tt.func public" in line
    )
    arg_block = ttir.split(f"@{name}(", 1)[1].split(") attributes")[0]
    ttir_args = [part.strip() for part in arg_block.split(", ")]
    hits = [idx for idx, arg in enumerate(ttir_args) if "tt.divisibility = 16" in arg]
    if hits != aligned_runtime_indices or ttir.count("tt.divisibility = 16") != len(hits):
        raise ValueError(f"TTIR divisibility mismatch: hits={hits}, expected={aligned_runtime_indices}\n{ttir}")

    llir = next(
        line
        for line in asm["llir"].splitlines()
        if line.startswith("define ") and f"@{name}(" in line
    )
    llir_args = re.findall(r"(ptr addrspace\(1\)|i64|i32) [^,%]*%\d+", llir)
    expected_is_ptr = [kind.startswith("*") for kind in runtime_types]
    actual_is_ptr = [arg.startswith("ptr") for arg in llir_args]
    if actual_is_ptr != expected_is_ptr:
        raise ValueError(f"LLIR signature mismatch: {llir}")
    hidden_ptrs = len(llir_args) - len(runtime_types)
    if hidden_ptrs != 0:
        raise ValueError(f"Expected 0 hidden scratch ptrs, got {hidden_ptrs}: {llir}")

    return {
        "ttir": ttir,
        "llir": llir,
        "div16_indices": hits,
        "llir_param_count": len(llir_args),
        "hidden_pointers": hidden_ptrs,
    }


def add_layout(lhs, rhs, out):
    return tuple(tensor.tile((256,)) for tensor in (lhs, rhs, out))


# Strided BF16 vectors: out[i] = lhs[i] + rhs[i], including 0-stride broadcast rhs.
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
        for idx, item in enumerate(inputs):
            signature[item["name"]] = "*bf16"
            aligned.append(item["name"])
            if mode == "div16":
                attrs = item["type"]["attrs"]
                aligned.extend(attrs["source_shape"])
                const_strides[attrs["source_strides"][0]] = (1, 0, 1)[idx]
        constants = {**const_strides, **constexpr_params}
        runtime = [arg for arg in fn.arg_names if arg not in constants]
        kernel = compile_kernel(fn, signature, constants, aligned, 4, 1)
        abi = check_entry(
            kernel,
            [signature[arg] for arg in runtime],
            sorted(runtime.index(arg) for arg in aligned),
        )
        expected_len = 9 if mode == "dynamic" else 6
        if len(runtime) != expected_len:
            raise ValueError(f"Unexpected runtime arg count: {runtime}")

        (OUT / f"{mode}.smem").write_text(str(kernel.metadata.shared), encoding="utf-8")
        (OUT / f"{mode}.hsaco").write_bytes(kernel.asm["hsaco"])
        report[mode] = {
            "runtime": {arg: signature[arg] for arg in runtime},
            "constexpr_params": constexpr_params,
            "const_strides": const_strides,
            "global_scratch_bytes": getattr(kernel.metadata, "global_scratch_size", None),
            "profile_scratch_bytes": getattr(kernel.metadata, "profile_scratch_size", None),
            "shared_bytes": kernel.metadata.shared,
            "hsaco_bytes": len(kernel.asm["hsaco"]),
            "format": "ELF64 AMDGPU hsaco",
            **abi,
        }
    (OUT / "contract.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("AOT contract compiled:", list(report.keys()), flush=True)


if __name__ == "__main__":
    probe()
