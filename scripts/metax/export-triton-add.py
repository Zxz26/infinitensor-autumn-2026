"""Build-time only: specialize a NineToothed Triton Add for the standalone C500 probe."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import ninetoothed as nt
from ninetoothed.compiler import CompileRequest, DEFAULT_COMPILER, lower
import triton
from triton.compiler import ASTSource

N = 1027
TILE = 256


def arrangement(x, y, out):
    return tuple(t.tile((TILE,)) for t in (x,y,out))


def application(x, y, out):
    out = x + y


def export(directory):
    directory.mkdir(parents=True, exist_ok=True)
    tensors = tuple(nt.Tensor(1, dtype=nt.bfloat16) for _ in range(3))
    options = dict(backend="triton", caller="cuda", kernel_name="c500_aot_add", num_warps=4,
                   max_num_configs=1)
    request = CompileRequest(arrangement=arrangement, application=application,
                             tensors=tensors, **options)
    try:
        DEFAULT_COMPILER.materialize(request, output_dir=directory / "upstream", mode="aot")
        upstream = "built"
    except Exception as exc:
        upstream = f"{type(exc).__name__}: {exc}"
    artifact = lower(arrangement, application, tensors, write=True, output_dir=directory, **options)
    source = directory / "emitted_add.py"
    source.write_text(artifact.primary_source)
    spec = importlib.util.spec_from_file_location("emitted_add", source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = mod.c500_aot_add_kernel
    signature = {}
    constants = {}
    for name in fn.arg_names:
        if name in ("x", "y", "out"):
            signature[name] = "*bf16"
        else:
            if name == "BLOCK":
                value = TILE
            elif name.endswith("size_0"):
                value = N
            elif name.endswith("stride_0"):
                value = 1
            else:
                raise ValueError(f"Unexpected ABI argument {name}")
            signature[name] = "constexpr"
            constants[name] = value
    compiled = triton.compile(ASTSource(fn=fn, signature=signature, constexprs=constants),
                              options={"num_warps": 4})
    meta = compiled.metadata
    blob = compiled.asm["mcfatbin"]
    if meta.global_scratch_size or meta.profile_scratch_size:
        raise ValueError("Scratch allocation required")
    (directory / "add_image.h").write_text(
        "alignas(16) static const unsigned char image[] = {" +
        ",".join(map(str, blob)) + "};\n" +
        f'constexpr char entry[] = "{meta.name}";\n' +
        f"constexpr int threads={meta.num_warps * meta.target.warp_size}, shared_bytes={meta.shared}, "
        f"elements={N}, tile={TILE};\n")
    data = dict(upstream_aot=upstream, binary_format="mcfatbin", bytes=len(blob),
                sha256=hashlib.sha256(blob).hexdigest(), entry=meta.name, shared=meta.shared,
                num_warps=meta.num_warps, warp_size=meta.target.warp_size, signature=signature,
                constants=constants, target=str(meta.target), runtime_args=["x","y","out","global_scratch","profile_scratch"])
    (directory / "export.json").write_text(json.dumps(data, indent=2))
    print(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    export(p.parse_args().directory)
