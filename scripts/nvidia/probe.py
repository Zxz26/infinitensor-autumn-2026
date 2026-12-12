"""Emit the same tail-masked NineToothed BF16 add twice, inspect the AOT ABI."""
import importlib.util
import inspect
import json
import os
import re
import subprocess
from pathlib import Path

import ninetoothed as nt
import triton
from ninetoothed.compiler import lower
from ninetoothed.backends.emitters.triton import _CAST_LIKE, _EXP_INPUT
from triton.compiler import ASTSource

OUT = Path("build/probe").resolve()
SRC = Path(__file__).resolve().parent


def arrange(x, y, out):
    return tuple(t.tile((128,)) for t in (x, y, out))


def add(x, y, out):
    out = x + y


def check_exp():
    # Exercise the upstream helper verbatim, independent of the SSA frontend.
    path = OUT / "exp_check.py"
    path.write_text("import triton\nimport triton.language as tl\n" + _CAST_LIKE + _EXP_INPUT + """
@triton.jit
def exp_check(x, out):
    i = tl.arange(0, 128)
    tl.store(out + i, tl.exp(_nt_exp_input(tl.load(x + i))))
""")
    spec = importlib.util.spec_from_file_location("exp_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    results = {}
    for dtype in ("bf16", "fp16", "fp32"):
        try:
            triton.compile(ASTSource(mod.exp_check, {"x": "*" + dtype, "out": "*fp32"}))
            results[dtype] = "compiled"
        except triton.compiler.errors.CompilationError as err:
            results[dtype] = str(err.__cause__ or err)
    return results


def emit(name, op, backend):
    lower(arrange, op, tuple(nt.Tensor(1, dtype=nt.bfloat16) for _ in range(3)),
          backend=backend, kernel_name=name, write=True, output_dir=OUT)


def compile_op(name):
    spec = importlib.util.spec_from_file_location(name, OUT / f"{name}.triton.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, name + "_kernel")
    sig, constexprs = {}, {}
    for arg in fn.arg_names:
        if arg in ("x", "y", "out"):
            sig[arg] = "*bf16"
        elif arg.endswith("size_0"):
            sig[arg] = "i64"
        elif arg.endswith("stride_0") or arg == "BLOCK":
            sig[arg] = "constexpr"
            constexprs[arg] = 256 if arg == "BLOCK" else 1
        else:
            raise ValueError(arg)
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(3)}
    kernel = triton.compile(ASTSource(fn, sig, constexprs=constexprs, attrs=attrs),
                            options={"num_warps": 4, "num_stages": 1})
    return kernel, dict(signature=sig, constexprs=constexprs, attrs={str(k): v for k, v in attrs.items()})


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    emit("stage1_add", add, "cuda")
    emit("stage1_add", add, "triton")
    kernel, report = compile_op("stage1_add")
    asm = kernel.asm
    meta = kernel.metadata
    entry = next(line for line in asm["llir"].splitlines() if line.startswith("define ") and "@stage1_add_kernel(" in line)
    ptx = re.search(r"\.entry stage1_add_kernel\s*\(.*?\)", asm["ptx"], re.S).group()
    ttir = next(line for line in asm["ttir"].splitlines() if "tt.func public" in line)
    params = re.findall(r"\.param\s+\.u64([^,\n]*)", ptx)
    types = re.findall(r"(ptr addrspace\(1\)|i64) [^,%]*%\d+", entry)
    expected = [True] * 3 + [False] * 3 + [True] * 2
    if (not asm["cubin"].startswith(b"\x7fELF\x02")
            or [".ptr" in p for p in params] != expected
            or [t.startswith("ptr") for t in types] != expected
            or ttir.count("tt.divisibility = 16") != 3
            or meta.global_scratch_size or meta.profile_scratch_size or meta.shared
            or (meta.target.arch, meta.target.warp_size, meta.num_warps) != (80, 32, 4)):
        raise RuntimeError((entry, ptx, ttir, meta))
    (OUT / "stage1_add.cubin").write_bytes(asm["cubin"])
    report.update(ast_source=str(inspect.signature(ASTSource)), target=str(meta.target),
                  ttir=ttir, ptx=ptx, llir=entry, format="ELF64 cubin", bytes=len(asm["cubin"]),
                  hidden_pointers=len(params) - 6, global_scratch_bytes=meta.global_scratch_size,
                  profile_scratch_bytes=meta.profile_scratch_size, shared_bytes=meta.shared,
                  num_warps=meta.num_warps, block=256, exp_input_compile=check_exp())
    cuda = Path(os.getenv("CUDA_HOME", "/usr/local/cuda"))
    flags = ["-std=c++17", "-O2", "-D_GLIBCXX_USE_CXX11_ABI=1"]
    subprocess.run(["nvcc", *flags, "-arch=sm_80", "-c", "stage1_add.cu", "-o", "add.o"],
                   cwd=OUT, check=True)
    for route, extra in (("triton", []), ("cuda", ["-DEMITTER", "add.o", "-lcudart"])):
        cmd = ["g++", *flags, f"-I{cuda}/include", f"-L{cuda}/lib64", str(SRC / "check-add.cpp"),
               *extra, "-lcuda", "-o", route]
        subprocess.run(cmd, cwd=OUT, check=True)
        libs = subprocess.check_output(["ldd", "./" + route], cwd=OUT, text=True)
        if re.search(r"libpython|libtorch|not found", libs):
            raise RuntimeError(libs)
        result = subprocess.check_output(["./" + route], cwd=OUT, text=True).strip()
        report[route] = dict(link=cmd, ldd=[s.split()[0] for s in libs.splitlines()], result=result)
        print(route, result)
    (OUT / "probe.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
