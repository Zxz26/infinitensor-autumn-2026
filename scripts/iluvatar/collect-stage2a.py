"""Validate the raw Stage 2A samples and assemble the portable measurement report."""
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import torch
import triton
import iv_native

work = Path("build/2a")
def read(name):
    return json.loads((work / (name+".json")).read_text())

def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify_samples(row):
    values = row["samples_ms"]
    assert len(values)==9 and min(values)>0 and all(map(math.isfinite,values))
    assert median(values)==row["ms"]

def compare(native, candidate, layers=1):
    verify_samples(candidate)
    candidate["speedup_vs_slot0"] = native["ms"]/candidate["ms"]
    if layers>1:
        candidate["equivalent_ms"]=layers*candidate["ms"]

ops,vision,paged=read("ops"),read("vision"),read("paged")
assert len(ops)==14 and len(paged)==5
for row in ops:
    op=row["op"]
    tolerance={"conv":0.0625,"add":0.0,"rms":0.0078125,"silu":0.001,"layer":0.0078125,"gelu":0.00390625,"rope":0.00390625}[op]
    row["max_abs_limit"]=tolerance
    verify_samples(row["native"])
    verify_samples(row["pytorch"])
    for impl in [row["native"],*row["nt"].values()]:
        assert all(0<=err<=tolerance for err in impl["max_abs"]), (op,impl)
        if op=="rms":assert impl["max_abs"][1]==0
    for value in row["nt"].values():compare(row["native"],value)
    row["best_nt"]=min(row["nt"],key=lambda name:row["nt"][name]["ms"])
    if op=="conv":assert len(row["nt"])==3
for row in [vision,*paged]:
    is_vision=row is vision
    layers=27 if is_vision else 28
    row["layers"]=layers
    row["native"]["equivalent_ms"]=layers*row["native"]["ms"]
    for value in (row["native"],row["pytorch"]):
        verify_samples(value)
        assert value["max_abs"][0]<=0.004
    candidates=row["tiles"] if is_vision else row["nt"]
    for key,value in candidates.items():
        compare(row["native"],value,layers)
        error=value["max_abs"][0] if is_vision else value["max_abs"]
        assert error <= 0.004 and value["max_abs_vs_sdpa"]<=0.004
        if not is_vision and not row["prefill"]:
            assert value["changed_length_max_abs"]<=0.004 and value["native_changed_length_max_abs"]<=0.004
    row["best_nt"]=min(candidates,key=lambda key:candidates[key]["ms"])
    if is_vision:row["nt"]=candidates[row["best_nt"]]
for row in paged:
    assert sorted(sum(row["table"],[]))==list(range(sum(map(len,row["table"]))))
    assert sum(row["table"],[])!=sorted(sum(row["table"],[]))
    if not row["prefill"]:assert set(row["nt"])=={"single","split"}

aot={}
for tag,lengths in [("dynamic",[1027,2053]),("aligned",[1040,2080])]:
    details=read(tag)
    lines=(work/(tag+".log")).read_text().splitlines()
    assert lines==[f"allocation={i} length={n} PASS" for i in range(2) for n in lengths]
    aot[tag]=dict(**details,blob_sha256=fingerprint(work/(tag+".cubin")),cases=lines)
deps=subprocess.check_output(["ldd",work/"dynamic"],text=True)
assert not any(dep in deps for dep in ("libpython","libtorch","libc10"))
mapped={s.split()[-1] for s in Path("/proc/self/maps").read_text().splitlines() if s.endswith("/libinfiniops.so")}
assert len(mapped)==1
sha=fingerprint(mapped.pop())
assert sha=="fd709f77f89deb3f3d45524e8b1ba40c9e1a1e486b77bf0ff44dc27d7e199258"
summary=dict(device=torch.cuda.get_device_name(),SM=16,target=str(triton.runtime.driver.active.get_current_target()),
    torch=torch.__version__,triton=triton.__version__,ninetoothed=importlib.metadata.version("ninetoothed"),slot0_sha256=sha,
    measurement=dict(dtype="BF16",warmup=3,repeats=9,timing="Same-stream GPU Events, one call per interval, reset in-place inputs before start event. Milliseconds.",
    references="Conv/add vs BF16 PyTorch; other vectors vs eager FP32 operations rounded to BF16 (residual sum rounded before RMS). Attention vs full CPU FP32 SDPA and on-device BF16 SDPA.",
    scope="Independent shape-specialized probes. Prepared descriptors and static offset maps outside the timer. Paged primary times include making the model output layout; kernels_only excludes reordering. CPU reference and JIT compilation excluded."),
    aot=dict(api="ASTSource(fn, signature, constants=constants, attrs=attrs); string keys, specialized strides and BLOCK omitted from runtime signature",
    alignment="Corex AttrsDescriptor defaults to divisibility=4. Override property_values['tt.divisibility']=16 and arg_properties['tt.divisibility'] with original function argument indices, then _init_slots(). TTIR checked. 16-byte pointers required; the second variant additionally requires lengths divisible by 16.",
    driver_dependencies=[s.split()[0] for s in deps.splitlines() if s.strip()],guard="First BF16 past each logical output unchanged; allocations live concurrently.",variants=aot),
    convolution_and_vectors=ops,vision=vision,paged_attention=paged,
    implementation_notes=["Vision uses packed [10,1026,16,72] BF16, strides [3545856,3456,72,1]. Native includes layout copies, slot-0 GEMM/Softmax/GEMM and output copy.",
    "Prefill Q=702 uses a permuted physical block table and causal online softmax. Decode groups seven Q heads per KV head. Four-way split writes one float LSE per tile lane and physical page, masked to one channel. 16 lanes pad seven valid heads; no head_dim replication in LSE storage.",
    "Decode lengths decreased in place by 73 + batch index. CPU reference re-gathers the same physical cache. 28-layer equivalents are extrapolations from independent calls; the Stage 1 6.97 ms belongs to a model trace and is not the denominator for operator speedups.",
    "Compatibility shim local to benchmark process rewrites the emitted dtype test in _nt_exp_input into equivalent if/elif for Corex Triton 3.2. No production library changes."])
dest=Path("results/stage2a-proto-iluvatar.json")
dest.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
print(dest, fingerprint(dest))
