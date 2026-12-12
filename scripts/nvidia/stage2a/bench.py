"""Compile a parameterized recipe once and time prebound CUDA launches."""

import functools
import hashlib
import re
import statistics
from pathlib import Path

import a100_native
import intrinsics
import ninetoothed as nt
import torch
from aot import OUT, compile_kernel, emit, load_module
from triton.runtime.errors import OutOfResources

intrinsics.install()
DTYPE = torch.bfloat16


def rand(*shape):
    return torch.randn(shape, device="cuda", dtype=DTYPE) * 0.25


def native(op, *args):
    return a100_native.native(op, list(args), torch.cuda.current_stream().cuda_stream)


def ceil_div(size, block):
    return (size + block - 1) // block


@functools.cache
def recipe(domain, name, layout, app, ranks, tiles):
    """Substitute only tile parameters so the frontend sees literal arange endpoints."""
    source = Path(__file__).with_name(domain + ".py").read_text()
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
    path.write_text(source)
    module = load_module(path)
    specs = []
    batch, length = nt.Tensor(1).shape[0], nt.Tensor(1).shape[0]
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


def bind(code, args, grid, warps, stages=1, block=256, fixed=None, div16=()):
    fn, inputs = code
    signature, values, constants = {}, {}, {}
    aligned = set()
    if "BLOCK" in fn.arg_names:
        constants["BLOCK"] = block
    for index, (item, arg) in enumerate(zip(inputs, args, strict=True)):
        key = item["name"]
        if isinstance(arg, int):
            signature[key] = "i64"
            values[key] = arg
            continue
        signature[key] = "*i64" if arg.dtype == torch.int64 else "*bf16"
        values[key] = arg.data_ptr()
        if values[key] % 16:
            raise ValueError(f"{key} requires a 16-byte aligned pointer")
        aligned.add(key)
        attrs = item["type"]["attrs"]
        for field, dims in (("shape", arg.shape), ("strides", arg.stride())):
            for axis, symbol in enumerate(attrs["source_" + field]):
                if symbol not in fn.arg_names:
                    continue
                value = dims[axis]
                slot = (index, field, axis)
                if fixed and slot in fixed:
                    if value != fixed[slot]:
                        raise ValueError((slot, value, fixed[slot]))
                    constants[symbol] = value
                elif slot in div16:
                    if value % 16:
                        raise ValueError(slot)
                    aligned.add(symbol)
                signature[symbol] = "i64"
                values[symbol] = value
    kernel = compile_kernel(fn, signature, constants, sorted(aligned), warps, stages)
    meta = kernel.metadata
    limit = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
    if meta.shared > limit:
        raise OutOfResources(meta.shared, limit, "shared memory")
    launch = a100_native.cubin(
        kernel.asm["cubin"],
        meta.name,
        grid,
        warps * 32,
        meta.shared,
        torch.cuda.current_stream().cuda_stream,
        args,
        [values[name] for name in fn.arg_names if name not in constants],
    )
    info = dict(
        cubin_sha256=hashlib.sha256(kernel.asm["cubin"]).hexdigest(),
        shared_bytes=meta.shared,
        has_cp_async="cp.async." in kernel.asm["ptx"],
        has_mma="mma.sync" in kernel.asm["ptx"],
        grid=grid,
        warps=warps,
        stages=stages,
    )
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
        if loops == 50:
            # Queue the timed region ahead of the GPU. The delay precedes the start event.
            torch.cuda._sleep(4_000_000)
        start.record()
        for _ in range(loops):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / loops)
    return dict(ms=statistics.median(samples), samples_ms=samples)


def error(out, ref):
    diff = (out.float() - ref.float()).abs().max().item()
    if not diff < float("inf"):
        raise ValueError("Non-finite result")
    return diff


class Case:
    def __init__(self, op, shape, reference, pytorch, slot0, native_out, loops, reset=None):
        self.ref = reference
        self.loops = loops
        if reset:
            reset()
        slot0()
        self.native_value = native_out.clone()
        self.torch_value = pytorch()
        self.row = dict(
            op=op,
            shape=shape,
            loops=loops,
            native=dict(
                max_abs=error(native_out, reference),
                vs_pytorch=error(native_out, self.torch_value),
                **time_ms(slot0, loops, reset),
            ),
            pytorch=dict(max_abs=error(self.torch_value, reference), **time_ms(pytorch, loops)),
            trials={},
        )

    def trial(self, tag, factory, out, tolerance, reset=None, check=None):
        try:
            launch, info = factory()
        except OutOfResources as exc:
            self.row["trials"][tag] = {"resource_limit": str(exc)}
            return
        if reset:
            reset()
        else:
            out.fill_(float("nan"))
        launch()
        if check:
            info.update(check())
        diff = error(out, self.ref)
        info.update(max_abs=diff, vs_native=error(out, self.native_value))
        info.update(vs_pytorch=error(out, self.torch_value))
        info.update(time_ms(launch, self.loops, reset))
        info.update(speedup=self.row["native"]["ms"] / info["ms"], valid=diff < tolerance)
        self.row["trials"][tag] = info

    def finish(self):
        trials = self.row["trials"]
        valid = [tag for tag, data in trials.items() if data.get("valid")]
        if not valid:
            raise RuntimeError(self.row)
        best = min(valid, key=lambda tag: trials[tag]["ms"])
        self.row["best"] = best
        print(self.row["op"], self.row["shape"], best, trials[best]["speedup"], flush=True)
        return self.row
