"""Run one isolated C500 BF16 case; place compiled probe modules in PYTHONPATH."""
import argparse
import ctypes
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

BF = torch.bfloat16


def rand(*shape):
    return torch.randn(shape, dtype=BF, device="cuda")


def measure(run, reset):
    # A short queue before the first event lets small kernels be submitted before
    # the GPU reaches the start marker. The queue and input restore are untimed.
    a = rand(1536, 1536)
    scratch = torch.empty_like(a)
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    stop.record()
    stop.synchronize()
    samples = []
    for i in range(12):
        reset()
        for _ in range(4):
            torch.mm(a, a, out=scratch)
        start.record()
        run()
        stop.record()
        stop.synchronize()
        if i >= 3:
            samples.append(start.elapsed_time(stop))
    return {"warmup": 3, "samples_ms": samples, "median_ms": statistics.median(samples)}


def compare(actual, expected, atol, rtol):
    actual, expected = actual.float(), expected.float()
    err = (actual - expected).abs()
    passed = torch.isclose(actual, expected, atol=atol, rtol=rtol) & torch.isfinite(err)
    return {"max_abs": err.max().item(), "atol": atol, "rtol": rtol,
            "mismatches": (~passed).sum().item(), "elements": actual.numel()}


def bench(case, backend, build):
    import metax_native_probe
    torch.manual_seed(421)
    stream = torch.cuda.current_stream().cuda_stream

    def native(op, *tensors):
        return metax_native_probe.prepare(op, list(tensors), stream)

    def nt(op, *args):
        from stage2a2_nt import prepare
        return prepare(op, backend, build, *args)

    def reset():
        pass

    info = {"case": case, "backend": backend, "seed": 421, "dtype": "bfloat16"}
    if case == "vision":
        packed = rand(10, 1026, 48, 72)
        q, k, v = packed.split(16, dim=2)
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        run = native("vision", q, k, v, out)
        run()
        torch.cuda.synchronize()
        probe = ctypes.CDLL(None).metax_probe_region
        probe(1)
        try:
            run()
        finally:
            info["stream_sync_calls_one_warm_call"] = probe(0)
        torch.cuda.synchronize()
        sdpa = F.scaled_dot_product_attention(*(x.transpose(1, 2) for x in (q,k,v))).transpose(1, 2)
        cpu = []
        for qb, kb, vb in zip(q.cpu().float(), k.cpu().float(), v.cpu().float()):
            qh, kh, vh = (x.transpose(0, 1) for x in (qb, kb, vb))
            prob = (qh @ kh.transpose(-1,-2) * (72 ** -0.5)).softmax(-1)
            cpu.append((prob @ vh).transpose(0, 1))
        info.update(shape=list(q.shape), stride=list(q.stride()), slot=16, causal=False,
                    sdpa=compare(out, sdpa, 0.003, 0.02),
                    cpu_fp32=compare(out.cpu(), torch.stack(cpu), 0.003, 0.02))
    elif case == "conv":
        x, w, bias = rand(10,3,448,448), rand(1152,3,14,14) * 0.04, rand(1152) * 0.04
        out = torch.empty((10,1152,32,32), dtype=BF, device="cuda")
        expected = F.conv2d(x, w, bias, stride=14)
        if backend == "native":
            run = native("conv", x, w, bias, out)
        elif backend == "torch":
            def run():
                return F.conv2d(x, w, bias, stride=14)
        else:
            run = nt("conv", x, w, bias, out)
        returned = run()
        actual = returned if backend == "torch" else out
        # Independent FP32 accumulation reference also checks the torch row.
        fp32 = F.conv2d(x.float(), w.float(), bias.float(), stride=14)
        info.update(shape=list(x.shape), weight=list(w.shape), bias=list(bias.shape),
                    stride=[14,14], padding=[0,0], pytorch_bf16=compare(actual, expected, 0.016, 0.012),
                    pytorch_fp32=compare(actual, fp32, 0.016, 0.012))
    elif case.startswith("norm"):
        shape = (1,1,3584) if case == "norm-decode" else (702,3584)
        x, residual, weight = rand(*shape), rand(*shape), rand(3584)
        x0, r0 = x.clone(), residual.clone()
        rounded = (x.float() + residual.float()).to(BF)
        scale = (rounded.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        expected = (rounded.float() * scale * weight.float()).to(BF)
        if backend == "native":
            run = native("norm", x, residual, weight)
            out, summed = x, residual
        else:
            out, summed = torch.empty_like(x), torch.empty_like(residual)
            run = nt("norm", x, residual, weight, out, summed)

        def reset():
            x.copy_(x0)
            residual.copy_(r0)

        run()
        info.update(shape=list(shape), epsilon=1e-6, normalized=compare(out, expected, 0.01, 0.02),
                    residual=compare(summed, rounded, 0, 0))
    else:
        width = 4304 if case == "add-bias" else 1152
        x = rand(10,1026,width)
        y = rand(width) if case == "add-bias" else rand(*x.shape)
        out = torch.empty_like(x)
        run = native("add", x, y, out) if backend == "native" else nt("add", x, y, out)
        run()
        info.update(shape=list(x.shape), other_shape=list(y.shape), sum=compare(out, x+y, 0, 0))

    info.update(measure(run, reset))
    if case == "vision":
        info["equivalent_27_ms"] = 27 * info["median_ms"]
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("vision","conv","norm-prefill","norm-decode","add-bias","add-residual"))
    parser.add_argument("backend", choices=("native","torch","cuda","triton"))
    parser.add_argument("--build", required=True, type=Path)
    args = parser.parse_args()
    with torch.inference_mode():
        result = bench(args.case, args.backend, args.build)
    path = args.build / f"{args.case}-{args.backend}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(path, result["median_ms"], flush=True)
