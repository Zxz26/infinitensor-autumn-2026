"""Export a dynamic broadcast Add. Run from the Stage 1 workspace."""
import importlib.util
import json
import runpy
from pathlib import Path

import ninetoothed as nt
from ninetoothed.compiler import lower
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import AttrsDescriptor

out = Path("build/2a")
probe = runpy.run_path(str(Path(__file__).with_name("probe-add.py")))
lower(probe["arrange"], probe["add"], tuple(nt.Tensor(1, dtype=nt.bfloat16) for _ in range(3)),
                 backend="triton", kernel_name="iv_dynamic", output_dir=out, write=True)
source = out / "iv_dynamic.triton.py"
spec = importlib.util.spec_from_file_location("emitted", source)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
fn = mod.iv_dynamic_kernel
sig, constants = {}, {}
for name in fn.arg_names:
    if name in ("x","y","out"):
        sig[name] = "*bf16"
    elif name.endswith("size_0"):
        sig[name] = "i64"
    elif name.endswith("stride_0"):
        constants[name] = int("tensor_1_" not in name)
    elif name == "BLOCK":
        constants[name] = 256
    else:
        raise ValueError(name)
for aligned,tag in [(False,"dynamic"),(True,"aligned")]:
    attrs = AttrsDescriptor()
    attrs.property_values["tt.divisibility"] = 16
    attrs.arg_properties["tt.divisibility"] = [0,1,2] + ([i for i,n in enumerate(fn.arg_names) if n.endswith("size_0")] if aligned else [])
    attrs._init_slots()
    kernel = triton.compile(ASTSource(fn, sig, constants=constants, attrs=attrs), options={"num_warps":4})
    entry = next(s for s in kernel.asm["llir"].splitlines() if s.startswith("define ") and "@iv_dynamic_kernel(" in s)
    params = entry.split("@iv_dynamic_kernel(",1)[1].split(") local",1)[0]
    if params.count("ptr addrspace(1)") != 3 or params.count("i64") != 3:
        raise ValueError(entry)
    ttir = next(line for line in kernel.asm["ttir"].splitlines() if "tt.func public" in line)
    assert ttir.count("tt.divisibility = 16") == (6 if aligned else 3)
    (out/(tag+".cubin")).write_bytes(kernel.asm["cubin"])
    (out/(tag+".json")).write_text(json.dumps(dict(signature=sig,constants=constants,entry_ir=entry,
        attrs=attrs.get_fn_attrs(),num_warps=kernel.metadata.num_warps,warp_size=kernel.metadata.target.warp_size,
        shared=kernel.metadata.shared,hidden_pointer_count=0),indent=2))
