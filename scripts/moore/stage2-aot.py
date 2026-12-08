"""Export a dynamic broadcast Add .mubin for MTT S4000 (musa/22, warp_size=128) without CC."""
import importlib.util
import json
import os
import runpy
from pathlib import Path

import ninetoothed as nt
from ninetoothed.compiler import lower
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import AttrsDescriptor

# Ensure pure AOT compile does not rely on CC=g++
os.environ.pop("CC", None)

out = Path("build/2a")
out.mkdir(parents=True, exist_ok=True)
probe = runpy.run_path(str(Path(__file__).with_name("probe-add.py")))
lower(
    probe["arrange"],
    probe["add"],
    tuple(nt.Tensor(1, dtype=nt.bfloat16) for _ in range(3)),
    backend="triton",
    kernel_name="mt_dynamic",
    output_dir=out,
    write=True,
)
source = out / "mt_dynamic.triton.py"
spec = importlib.util.spec_from_file_location("emitted_mt", source)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
fn = mod.mt_dynamic_kernel

sig, constants = {}, {}
for name in fn.arg_names:
    if name in ("x", "y", "out"):
        sig[name] = "*bf16"
    elif name.endswith("size_0"):
        sig[name] = "i64"
    elif name.endswith("stride_0"):
        constants[name] = int("tensor_1_" not in name)
    elif name == "BLOCK":
        constants[name] = 256
    else:
        raise ValueError(name)

for aligned, tag in [(False, "dynamic"), (True, "aligned")]:
    attrs = AttrsDescriptor()
    attrs.property_values["tt.divisibility"] = 16
    attrs.arg_properties["tt.divisibility"] = [0, 1, 2] + (
        [i for i, n in enumerate(fn.arg_names) if n.endswith("size_0")] if aligned else []
    )
    attrs._init_slots()
    kernel = triton.compile(
        ASTSource(fn, sig, constants=constants, attrs=attrs),
        options={"num_warps": 2, "num_stages": 1},
    )
    llir_lines = kernel.asm["llir"].splitlines()
    entry = next(
        s for s in llir_lines if s.startswith("define ") and "@mt_dynamic_kernel(" in s
    )
    params = entry.split("@mt_dynamic_kernel(", 1)[1].split(") local", 1)[0]
    param_list = [p.strip() for p in params.split(",") if p.strip()]
    ptr_count = sum("ptr" in p for p in param_list)
    i64_count = sum("i64" in p for p in param_list)
    hidden = len(param_list) - len(sig)
    ttir = next(line for line in kernel.asm["ttir"].splitlines() if "tt.func public" in line)
    div_count = ttir.count("tt.divisibility = 16")
    assert div_count == (6 if aligned else 3), (aligned, div_count, ttir)
    assert ptr_count == 3 and i64_count == 3 and hidden == 0, (entry, param_list)
    mubin = kernel.asm["mubin"]
    assert mubin.startswith(b"\x7fELF\x02"), "expected ELF64 mubin"
    (out / (tag + ".mubin")).write_bytes(mubin)
    info = dict(
        signature=sig,
        constants=constants,
        entry_ir=entry,
        ttir_header=ttir,
        divisibility_16_count=div_count,
        attrs=attrs.get_fn_attrs(),
        num_warps=kernel.metadata.num_warps,
        warp_size=kernel.metadata.target.warp_size,
        threads_per_block=kernel.metadata.num_warps * kernel.metadata.target.warp_size,
        shared=kernel.metadata.shared,
        mubin_bytes=len(mubin),
        hidden_pointer_count=hidden,
        cc_unset=True,
    )
    (out / (tag + ".json")).write_text(json.dumps(info, indent=2) + "\n")
    print(f"[{tag}] mubin={len(mubin)}B warps={info['num_warps']}x{info['warp_size']} div16={div_count} hidden={hidden}")
    print("  entry:", entry)
