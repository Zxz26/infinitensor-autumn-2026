"""NineToothed HIP/Triton AOT pure C++ probe for Hygon DCU (gfx936).

Emits a tail-masked BF16 add via NineToothed, compiles to an AMDGPU ELF64
.hsaco code object with Triton ASTSource, inspects TTIR/LLIR/AMDGCN ABI
(including hidden scratch pointers), checks _EXP_INPUT float compatibility,
and launches the code object from pure C++ HIP API with zero Python/Torch deps.
"""

import importlib.util
import inspect
import json
import os
import re
import subprocess
from pathlib import Path

import ninetoothed as nt
import triton
from ninetoothed.backends.emitters.triton import _CAST_LIKE, _EXP_INPUT
from ninetoothed.compiler import lower
from ninetoothed.targets import default_platform_registry
from triton.compiler import ASTSource
from triton.compiler.compiler import AttrsDescriptor

OUT_DIR = Path("build/probe").resolve()
SCRIPT_DIR = Path(__file__).resolve().parent


def arrange(lhs, rhs, out):
    return tuple(tensor.tile((128,)) for tensor in (lhs, rhs, out))


def add_app(lhs, rhs, out):
    out = lhs + rhs


def check_exp_input():
    """Verify upstream _EXP_INPUT helper compiles across bf16/fp16/fp32."""
    exp_path = OUT_DIR / "exp_check.py"
    source = (
        "import triton\n"
        "import triton.language as tl\n"
        + _CAST_LIKE
        + _EXP_INPUT
        + "\n@triton.jit\n"
        "def exp_check(x, out):\n"
        "    offs = tl.arange(0, 128)\n"
        "    tl.store(out + offs, tl.exp(_nt_exp_input(tl.load(x + offs))))\n"
    )
    exp_path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("exp_check", exp_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    results = {}
    for dtype in ("bf16", "fp16", "fp32"):
        try:
            triton.compile(
                ASTSource(module.exp_check, {"x": "*" + dtype, "out": "*fp32"})
            )
            results[dtype] = "compiled"
        except Exception as exc:
            results[dtype] = str(exc.__cause__ or exc)
    return results


def inspect_targets_registry():
    registry = default_platform_registry()
    hygon_profiles = []
    for prof in registry.profiles():
        if "hygon" in prof.name.lower():
            hygon_profiles.append(
                {
                    "name": prof.name,
                    "vendor": prof.accelerator_vendor,
                    "accelerator": prof.accelerator_name,
                    "compute_arch": prof.compute_arch,
                    "device_types": list(prof.device_types),
                    "backend_modes": {
                        k: sorted(v) for k, v in prof.backend_modes.items()
                    },
                    "metadata": {
                        k: dict(v) if hasattr(v, "items") else v
                        for k, v in prof.metadata.items()
                    },
                }
            )
    return hygon_profiles


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kernel_base = "stage1_add"
    lower(
        arrange,
        add_app,
        tuple(nt.Tensor(1, dtype=nt.bfloat16) for _ in range(3)),
        backend="triton",
        kernel_name=kernel_base,
        write=True,
        output_dir=OUT_DIR,
    )

    triton_py = OUT_DIR / f"{kernel_base}.triton.py"
    spec = importlib.util.spec_from_file_location(kernel_base, triton_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    kernel_fn = getattr(mod, f"{kernel_base}_kernel")

    signature = {}
    constants = {}
    block_elems = 256
    for arg_name in kernel_fn.arg_names:
        if arg_name in ("lhs", "rhs", "out"):
            signature[arg_name] = "*bf16"
        elif arg_name.endswith("size_0"):
            signature[arg_name] = "i64"
        elif arg_name.endswith("stride_0") or arg_name == "BLOCK":
            signature[arg_name] = "constexpr"
            constants[arg_name] = block_elems if arg_name == "BLOCK" else 1
        else:
            raise ValueError(f"Unexpected kernel parameter: {arg_name}")

    attrs = AttrsDescriptor(divisible_by_16={0, 1, 2}, equal_to_1=set())
    compiled = triton.compile(
        ASTSource(kernel_fn, signature, constants=constants, attrs=attrs),
        options={"num_warps": 4, "num_stages": 1},
    )
    asm = compiled.asm
    meta = compiled.metadata

    binary_key = next(
        (key for key in ("hsaco", "cubin") if key in asm and asm[key]), None
    )
    if binary_key is None:
        raise RuntimeError(f"No binary artifact in asm keys: {list(asm.keys())}")
    binary_bytes = asm[binary_key]
    if not binary_bytes.startswith(b"\x7fELF\x02"):
        raise RuntimeError(f"Artifact {binary_key} is not ELF64")

    hsaco_path = OUT_DIR / f"{kernel_base}.hsaco"
    hsaco_path.write_bytes(binary_bytes)

    ttir_line = next(
        line for line in asm["ttir"].splitlines() if "tt.func public" in line
    )
    llir_line = next(
        line
        for line in asm["llir"].splitlines()
        if line.startswith("define ") and f"@{kernel_base}_kernel(" in line
    )
    llir_params_str = llir_line.split("(", 1)[1].rsplit(")", 1)[0]
    llir_params = [
        item.strip() for item in llir_params_str.split(",") if item.strip()
    ]
    explicit_count = 6
    hidden_ptrs = len(llir_params) - explicit_count

    amdgcn_args = []
    if "amdgcn" in asm:
        in_args = False
        for line in asm["amdgcn"].splitlines():
            if ".args:" in line:
                in_args = True
                continue
            if in_args:
                if line.strip().startswith(".") and not line.strip().startswith("-"):
                    break
                amdgcn_args.append(line.strip())

    div16_count = ttir_line.count("tt.divisibility = 16")
    if div16_count != 3:
        raise RuntimeError(f"Expected 3 tt.divisibility=16 hints, got {div16_count}: {ttir_line}")

    warp_size = meta.target.warp_size
    threads_per_block = meta.num_warps * warp_size

    dtk_root = Path(os.environ.get("DTK_ROOT", "/opt/dtk"))
    exe_path = OUT_DIR / "check_hip_aot"
    compile_cmd = [
        "g++",
        "-std=c++17",
        "-O2",
        "-D_GLIBCXX_USE_CXX11_ABI=1",
        f"-I{dtk_root}/include",
        f"-I{dtk_root}/hip/include",
        str(SCRIPT_DIR / "check_hip_aot.cpp"),
        f"-L{dtk_root}/hip/lib",
        f"-Wl,-rpath,{dtk_root}/hip/lib",
        "-lamdhip64",
        "-o",
        str(exe_path),
    ]
    subprocess.run(compile_cmd, check=True)

    ldd_out = subprocess.check_output(["ldd", str(exe_path)], text=True)
    if re.search(r"libpython|libtorch|not found", ldd_out):
        raise RuntimeError(f"Unexpected ldd output:\n{ldd_out}")

    run_cmd = [
        str(exe_path),
        str(hsaco_path),
        f"{kernel_base}_kernel",
        str(block_elems),
        str(threads_per_block),
        str(hidden_ptrs),
    ]
    run_out = subprocess.check_output(run_cmd, text=True).strip()
    print("HIP AOT C++:", run_out, flush=True)

    report = {
        "triton_version": triton.__version__,
        "ast_source_signature": str(inspect.signature(ASTSource)),
        "attrs_descriptor": attrs.to_dict(),
        "signature": signature,
        "constants": constants,
        "target": {
            "backend": meta.target.backend,
            "arch": meta.target.arch,
            "warp_size": warp_size,
        },
        "asm_keys": sorted(asm.keys()),
        "binary_field": binary_key,
        "binary_format": "ELF64 AMDGPU hsaco",
        "binary_bytes": len(binary_bytes),
        "ttir_entry": ttir_line,
        "ttir_div16_count": div16_count,
        "llir_entry": llir_line,
        "llir_param_count": len(llir_params),
        "hidden_scratch_ptrs": hidden_ptrs,
        "amdgcn_kernarg_metadata": amdgcn_args[:40],
        "global_scratch_size": getattr(meta, "global_scratch_size", None),
        "profile_scratch_size": getattr(meta, "profile_scratch_size", None),
        "shared_bytes": meta.shared,
        "num_warps": meta.num_warps,
        "threads_per_block": threads_per_block,
        "block_elems": block_elems,
        "exp_input_compile": check_exp_input(),
        "targets_py_hygon": inspect_targets_registry(),
        "cpp_hip_aot": {
            "compile_cmd": compile_cmd,
            "run_cmd": run_cmd,
            "ldd": [line.split()[0] for line in ldd_out.splitlines() if line.strip()],
            "zero_python_torch_deps": True,
            "result": run_out,
        },
    }
    out_json = OUT_DIR / "probe-hygon.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved", out_json, flush=True)


if __name__ == "__main__":
    main()
