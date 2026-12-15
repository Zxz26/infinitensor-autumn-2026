"""Compile parameterized NineToothed recipes and time prebound HIP launches."""

import functools
import hashlib
import re
import statistics
from pathlib import Path

import hygon_native
import intrinsics
import ninetoothed as nt
import torch
from aot import OUT, compile_kernel, emit, load_module
from triton.runtime.errors import OutOfResources

intrinsics.install()
DTYPE = torch.bfloat16
WARP_SIZE = 64
LDS_LIMIT_BYTES = 65536
_SLEEP_SCRATCH = None


def rand(*shape):
    return torch.randn(shape, device="cuda", dtype=DTYPE) * 0.25


def native(op, *args, kv_bound=0):
    return hygon_native.native(
        op, list(args), torch.cuda.current_stream().cuda_stream, kv_bound
    )


def ceil_div(size, block):
    return (size + block - 1) // block


def _queue_delay():
    """Insert a brief GPU op before the start event so loops queue back-to-back."""
    global _SLEEP_SCRATCH
    if hasattr(torch.cuda, "_sleep"):
        try:
            torch.cuda._sleep(2_000_000)
            return
        except Exception:
            pass
    if _SLEEP_SCRATCH is None:
        _SLEEP_SCRATCH = torch.ones((256, 256), device="cuda", dtype=torch.bfloat16)
    _ = _SLEEP_SCRATCH @ _SLEEP_SCRATCH


@functools.cache
def recipe(domain, name, layout, app, ranks, tiles):
    """Substitute tile constants so NineToothed SSA sees literal arange extents."""
    source = Path(__file__).with_name(domain + ".py").read_text(encoding="utf-8")
    source = re.sub(r"^[A-Z_]+: int = [0-9]+\n", "", source, flags=re.M)
    params = dict(zip(("BLOCK_M", "BLOCK_N", "BLOCK_K"), tiles))
    if tiles:
        params.update(BLOCK=tiles[0], LAST=tiles[0] - 1)
    if len(tiles) > 1:
        params.update(LAST_M=tiles[0] - 1, LAST_N=tiles[1] - 1)
    for key, value in params.items():
        source = re.sub(rf"\b{key}\b", str(value), source)
    tag = "_".join([name, *map(str, tiles)])
    path = OUT / f"recipe_{tag}.py"
    path.write_text(source, encoding="utf-8")
    module = load_module(path)

    specs = []
    batch = nt.Tensor(1).shape[0]
    length = nt.Tensor(1).shape[0]
    for rank in ranks:
        if not rank:
            specs.append(nt.Tensor(0, dtype=nt.int64))
            continue
        dtype = nt.int64 if rank < 0 else nt.bfloat16
        if name == "vision":
            spec = nt.Tensor(shape=(batch, 16, length, 72), dtype=dtype, other=0)
        elif name == "rope":
            spec = nt.Tensor(shape=(batch, length, 64), dtype=dtype, other=0)
        else:
            spec = nt.Tensor(rank, dtype=dtype, other=0)
        specs.append(spec)
    return emit("nt_" + tag, getattr(module, layout), getattr(module, app), specs)


def _torch_to_triton_ptr(dtype):
    if dtype == torch.bfloat16:
        return "*bf16"
    if dtype == torch.float16:
        return "*fp16"
    if dtype == torch.float32:
        return "*fp32"
    if dtype == torch.int32:
        return "*i32"
    if dtype == torch.int64:
        return "*i64"
    raise ValueError(f"Unsupported tensor dtype: {dtype}")


def bind(code, args, grid, warps, stages=1, block=256, fixed=None, div16=()):
    fn, inputs = code
    signature = {}
    values = {}
    constants = {}
    aligned = set()
    if "BLOCK" in fn.arg_names:
        constants["BLOCK"] = block

    for idx, (item, arg) in enumerate(zip(inputs, args, strict=True)):
        key = item["name"]
        if isinstance(arg, int):
            signature[key] = "i64"
            values[key] = arg
            continue
        signature[key] = _torch_to_triton_ptr(arg.dtype)
        values[key] = arg.data_ptr()
        if values[key] % 16 != 0:
            raise ValueError(f"{key} requires a 16-byte aligned pointer")
        aligned.add(key)
        attrs = item["type"]["attrs"]
        for field, dims in (("shape", arg.shape), ("strides", arg.stride())):
            for axis, symbol in enumerate(attrs["source_" + field]):
                if symbol not in fn.arg_names:
                    continue
                val = dims[axis]
                slot = (idx, field, axis)
                if fixed and slot in fixed:
                    if val != fixed[slot]:
                        raise ValueError(f"Fixed mismatch at {slot}: {val} != {fixed[slot]}")
                    constants[symbol] = val
                elif slot in div16:
                    if val % 16 != 0:
                        raise ValueError(f"div16 mismatch at {slot}: {val}")
                    aligned.add(symbol)
                signature[symbol] = "i64"
                values[symbol] = val

    kernel = compile_kernel(fn, signature, constants, sorted(aligned), warps, stages)
    meta = kernel.metadata
    if meta.shared > LDS_LIMIT_BYTES:
        raise OutOfResources(meta.shared, LDS_LIMIT_BYTES, "shared memory")

    threads = warps * WARP_SIZE
    if threads > 1024:
        raise OutOfResources(threads, 1024, "threads per workgroup")

    hsaco_bytes = kernel.asm["hsaco"]
    amdgcn_text = kernel.asm.get("amdgcn", "")
    launch = hygon_native.hsaco(
        hsaco_bytes,
        meta.name,
        grid,
        threads,
        meta.shared,
        torch.cuda.current_stream().cuda_stream,
        args,
        [values[name] for name in fn.arg_names if name not in constants],
    )
    info = {
        "hsaco_sha256": hashlib.sha256(hsaco_bytes).hexdigest(),
        "hsaco_bytes": len(hsaco_bytes),
        "shared_bytes": meta.shared,
        "has_mfma": ("v_mmac_" in amdgcn_text) or ("v_mfma_" in amdgcn_text),
        "grid": grid,
        "warps": warps,
        "threads": threads,
        "stages": stages,
    }
    return launch, info


def time_ms(fn, loops, reset=None):
    for _ in range(3):
        if reset:
            reset()
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(7):
        if reset:
            reset()
        if loops >= 10:
            _queue_delay()
        start.record()
        for _ in range(loops):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / loops)
    return {"ms": round(statistics.median(samples), 6), "samples_ms": [round(s, 6) for s in samples]}


def max_abs_error(out, ref):
    diff = (out.float() - ref.float()).abs().max().item()
    if not diff < float("inf"):
        raise ValueError("Non-finite output detected")
    return round(diff, 6)


class Case:
    def __init__(self, op, shape, reference, pytorch, slot_fn, native_out, loops, reset=None):
        self.ref = reference
        self.loops = loops
        if reset:
            reset()
        slot_fn()
        torch.cuda.synchronize()
        self.native_value = native_out.clone()
        self.torch_value = pytorch()
        torch.cuda.synchronize()
        self.row = {
            "op": op,
            "shape": shape,
            "loops": loops,
            "native": {
                "max_abs": max_abs_error(self.native_value, reference),
                "vs_pytorch": max_abs_error(self.native_value, self.torch_value),
                **time_ms(slot_fn, loops, reset),
            },
            "pytorch": {
                "max_abs": max_abs_error(self.torch_value, reference),
                **time_ms(pytorch, loops),
            },
            "trials": {},
        }

    def trial(self, tag, factory, out, tolerance, reset=None, check=None):
        try:
            launch, info = factory()
        except (OutOfResources, Exception) as exc:
            self.row["trials"][tag] = {"error": str(exc)}
            return
        if reset:
            reset()
        else:
            out.fill_(float("nan"))
        launch()
        torch.cuda.synchronize()
        if check:
            info.update(check())
        diff = max_abs_error(out, self.ref)
        info.update(
            max_abs=diff,
            vs_native=max_abs_error(out, self.native_value),
            vs_pytorch=max_abs_error(out, self.torch_value),
        )
        info.update(time_ms(launch, self.loops, reset))
        info["speedup"] = round(self.row["native"]["ms"] / info["ms"], 3)
        info["valid"] = diff < tolerance
        self.row["trials"][tag] = info

    def finish(self):
        trials = self.row["trials"]
        valid = [tag for tag, data in trials.items() if data.get("valid")]
        if not valid:
            raise RuntimeError(f"No valid trial for {self.row['op']} {self.row['shape']}: {trials}")
        best = min(valid, key=lambda tag: trials[tag]["ms"])
        self.row["best"] = best
        best_row = trials[best]
        print(
            f"{self.row['op']:12s} {str(self.row['shape']):24s} "
            f"native={self.row['native']['ms']:.4f}ms best={best} "
            f"nt={best_row['ms']:.4f}ms speedup={best_row['speedup']:.2f}x "
            f"err={best_row['max_abs']}",
            flush=True,
        )
        return self.row
