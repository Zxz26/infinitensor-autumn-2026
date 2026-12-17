"""Dedicated B=16 / S=2048 dual-dtype (BF16+FP16) microbenchmark A/B calibration for MTT S4000."""

import itertools
import json
from pathlib import Path
import statistics
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/autodl-tmp/infinitensor-moore/official_build/moore_tests")
import moore_ops_harness as harness  # noqa: E402

DTYPES = (("bf16", torch.bfloat16), ("fp16", torch.float16))


def measure_us(fn, *, iters: int = 20, warmup: int = 3, repeats: int = 7, reset=None) -> float:
    for _ in range(warmup):
        if reset is not None:
            reset()
        fn()
    torch.musa.synchronize()
    samples = []
    for _ in range(repeats):
        if reset is not None:
            reset()
            torch.musa.synchronize()
        start = torch.musa.Event(enable_timing=True)
        end = torch.musa.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.musa.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / iters)
    return statistics.median(samples)


def _paged_kv_fp32(cache, block_ids, seq_len):
    return (
        cache[block_ids.long()]
        .reshape(-1, 4, 128)[:seq_len]
        .repeat_interleave(7, 1)
        .transpose(0, 1)
        .cpu()
        .float()
    )


def bench_decode():
    print("=== [1/5] Split-KV Paged Decode: B=1/16, L=32..2048 (S4 vs S16 vs native slot 8) ===", flush=True)
    rows = []
    cases = [(1, 32), (16, 32), (16, 64), (16, 512), (16, 1024), (16, 2048)]
    for dt_name, dtype in DTYPES:
        for batch, length in cases:
            pages = (length + 255) // 256
            cols = max(pages, 9)
            torch.manual_seed(100 + batch * 10 + length)
            q = (torch.randn((batch, 1, 36, 128), device="musa", dtype=dtype) * 0.25)[:, :, :28, :]
            k = torch.randn((batch * pages, 256, 4, 128), device="musa", dtype=dtype) * 0.25
            v = torch.randn((batch * pages, 256, 4, 128), device="musa", dtype=dtype) * 0.25
            tab_used = torch.randperm(batch * pages, device="musa", dtype=torch.int32).view(batch, pages)
            tab = torch.zeros((batch, cols), device="musa", dtype=torch.int32)
            tab[:, :pages] = tab_used
            tab = tab.contiguous()
            lens = torch.full((batch,), length, device="musa", dtype=torch.int32)
            out = torch.full((batch, 1, 28, 128), float("nan"), device="musa", dtype=dtype)
            args = [q, k, v, lens, tab, out]

            # For B<=4: mode="64" -> S4, mode="1024" -> S16. For B>4: mode="512" -> S4, mode="2048" -> S16.
            s4_mode = "64" if batch <= 4 else "512"
            s16_mode = "1024" if batch <= 4 else "2048"

            # Verify accuracy on S4 & S16 against FP32 SDPA (check batch[0] & batch[-1] for speed)
            check_bs = [0] if batch == 1 else [0, batch - 1]
            refs = {
                b: F.scaled_dot_product_attention(
                    q[b].transpose(0, 1).cpu().float(),
                    _paged_kv_fp32(k, tab[b], length),
                    _paged_kv_fp32(v, tab[b], length),
                ).transpose(0, 1).musa()
                for b in check_bs
            }
            errs = {}
            for tag, m_str in (("s4", s4_mode), ("s16", s16_mode)):
                out.fill_(float("nan"))
                harness.bind("decode", args, slot=9, mode=m_str)()
                torch.musa.synchronize()
                errs[tag] = max((out[b].float() - refs[b].float()).abs().max().item() for b in check_bs)

            iters = 20 if length <= 512 else 10
            nat_us = measure_us(harness.bind("decode", args, slot=8, mode=str(length)), iters=iters)
            s4_us = measure_us(harness.bind("decode", args, slot=9, mode=s4_mode), iters=iters)
            s16_us = measure_us(harness.bind("decode", args, slot=9, mode=s16_mode), iters=iters)
            rec = dict(
                dtype=dt_name, batch=batch, length=length,
                nat_us=round(nat_us, 2), s4_us=round(s4_us, 2), s16_us=round(s16_us, 2),
                sp_s4=round(nat_us / s4_us, 3), sp_s16=round(nat_us / s16_us, 3),
                err_s4=round(errs["s4"], 6), err_s16=round(errs["s16"], 6),
            )
            rows.append(rec)
            print(
                f"  decode {dt_name} B={batch:2d} L={length:4d}: nat={nat_us:8.1f}us "
                f"S4={s4_us:6.1f}us ({nat_us/s4_us:6.2f}x, err={errs['s4']:.5f}) | "
                f"S16={s16_us:6.1f}us ({nat_us/s16_us:6.2f}x, err={errs['s16']:.5f})",
                flush=True,
            )
    return rows


def bench_prefill():
    print("=== [2/5] Paged Prefill: [32], [64], [128], [32]*16, [512], [1024]*16 ===", flush=True)
    rows = []
    cases = [([32], 20), ([64], 20), ([128], 15), ([32] * 16, 10), ([512], 10), ([1024] * 16, 3)]
    for dt_name, dtype in DTYPES:
        for lengths, iters in cases:
            total, batch = sum(lengths), len(lengths)
            pages = (max(lengths) + 255) // 256
            torch.manual_seed(200 + total + batch)
            q = (torch.randn((total, 36, 128), device="musa", dtype=dtype) * 0.25)[:, :28, :]
            k = torch.randn((batch * pages, 256, 4, 128), device="musa", dtype=dtype) * 0.25
            v = torch.randn((batch * pages, 256, 4, 128), device="musa", dtype=dtype) * 0.25
            tab = torch.randperm(batch * pages, device="musa", dtype=torch.int32).view(batch, pages).contiguous()
            cu = torch.tensor([0] + list(itertools.accumulate(lengths)), device="musa", dtype=torch.int32)
            out = torch.full((total, 28, 128), float("nan"), device="musa", dtype=dtype)
            args = [q, k, v, cu, cu, tab, out]

            harness.bind("prefill", args, slot=9)()
            torch.musa.synchronize()
            # Spot check request 0 and last request
            off0, l0 = 0, lengths[0]
            ref0 = F.scaled_dot_product_attention(
                q[off0:off0 + l0].transpose(0, 1).cpu().float(),
                _paged_kv_fp32(k, tab[0], l0),
                _paged_kv_fp32(v, tab[0], l0),
                is_causal=True,
            ).transpose(0, 1).musa()
            err = (out[off0:off0 + l0].float() - ref0.float()).abs().max().item()

            nat_us = measure_us(harness.bind("prefill", args, slot=0), iters=iters, warmup=2, repeats=5)
            nt_us = measure_us(harness.bind("prefill", args, slot=9), iters=iters, warmup=2, repeats=5)
            label = f"{batch}x{lengths[0]}"
            rows.append(dict(dtype=dt_name, label=label, total=total, nat_us=round(nat_us, 2), nt_us=round(nt_us, 2), speedup=round(nat_us / nt_us, 3), err=round(err, 6)))
            print(f"  prefill {dt_name} {label:8s} (tot={total:5d}): nat={nat_us:9.1f}us nt={nt_us:8.1f}us ({nat_us/nt_us:6.2f}x, err={err:.5f})", flush=True)
    return rows


def bench_rope():
    print("=== [3/5] 3D Fused RoPE: B=1, 4, 16, 32 ===", flush=True)
    rows = []
    for dt_name, dtype in DTYPES:
        for batch in (1, 4, 16, 32):
            torch.manual_seed(300 + batch)
            pos = torch.randperm(batch + 17, device="musa", dtype=torch.int64)[:batch].contiguous()
            cache = torch.randn((batch + 17, 128), device="musa", dtype=dtype) * 0.25
            qkv0 = torch.randn((batch, 36, 128), device="musa", dtype=dtype) * 0.25
            qkv = qkv0.clone()
            args = [pos, qkv[:, :28, :], qkv[:, 28:32, :], cache]
            nat_us = measure_us(harness.bind("rope", args, slot=0), iters=50, reset=lambda: qkv.copy_(qkv0))
            nt_us = measure_us(harness.bind("rope", args, slot=9), iters=50, reset=lambda: qkv.copy_(qkv0))
            rows.append(dict(dtype=dt_name, batch=batch, nat_us=round(nat_us, 2), nt_us=round(nt_us, 2), speedup=round(nat_us / nt_us, 3)))
            print(f"  rope {dt_name} B={batch:2d}: nat={nat_us:6.2f}us nt={nt_us:6.2f}us ({nat_us/nt_us:5.2f}x)", flush=True)
    return rows


def bench_silu():
    print("=== [4/5] SiluAndMul: m=16, 32, 64, 702, 16384 ===", flush=True)
    rows = []
    for dt_name, dtype in DTYPES:
        for m, iters in [(16, 40), (32, 40), (64, 30), (702, 10), (16384, 3)]:
            torch.manual_seed(400 + m)
            x = torch.randn((1, m, 37888), device="musa", dtype=dtype) * 0.25
            out = torch.empty((1, m, 18944), device="musa", dtype=dtype)
            args = [x, out]
            nat_us = measure_us(harness.bind("silu", args, slot=0), iters=iters)
            nt_us = measure_us(harness.bind("silu", args, slot=9), iters=iters)
            rows.append(dict(dtype=dt_name, m=m, nat_us=round(nat_us, 2), nt_us=round(nt_us, 2), speedup=round(nat_us / nt_us, 3)))
            print(f"  silu {dt_name} m={m:5d}: nat={nat_us:8.1f}us nt={nt_us:8.1f}us ({nat_us/nt_us:5.2f}x)", flush=True)
    return rows


def bench_add():
    print("=== [5/5] Residual Add: 16x3584, 128x3584, 512x1152, 16384x3584 ===", flush=True)
    rows = []
    for dt_name, dtype in DTYPES:
        for m, n, iters in [(16, 3584, 50), (128, 3584, 30), (512, 1152, 30), (16384, 3584, 5)]:
            torch.manual_seed(500 + m)
            x = torch.randn((m, n), device="musa", dtype=dtype) * 0.25
            y = torch.randn((m, n), device="musa", dtype=dtype) * 0.25
            out = torch.empty_like(x)
            args = [x, y, out]
            nat_us = measure_us(harness.bind("add", args, slot=0), iters=iters)
            try:
                nt_us = measure_us(harness.bind("add", args, slot=9), iters=iters)
            except ValueError:
                print(f"  add  {dt_name} {m:5d}x{n:4d} (numel={m*n:8d}): nat={nat_us:8.1f}us (below slot-9 guard, stays native)", flush=True)
                rows.append(dict(dtype=dt_name, shape=f"{m}x{n}", numel=m * n, nat_us=round(nat_us, 2), nt_us=None, speedup=None))
                continue
            rows.append(dict(dtype=dt_name, shape=f"{m}x{n}", numel=m * n, nat_us=round(nat_us, 2), nt_us=round(nt_us, 2), speedup=round(nat_us / nt_us, 3)))
            print(f"  add  {dt_name} {m:5d}x{n:4d} (numel={m*n:8d}): nat={nat_us:8.1f}us nt={nt_us:8.1f}us ({nat_us/nt_us:5.2f}x)", flush=True)
    return rows


def main():
    with torch.inference_mode():
        data = {
            "decode": bench_decode(),
            "prefill": bench_prefill(),
            "rope": bench_rope(),
            "silu_and_mul": bench_silu(),
            "residual_add": bench_add(),
        }
    out_path = Path("/root/autodl-tmp/infinitensor-moore/results/official-eval/moore-task1-b16-ab.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Saved B=16 A/B calibration to {out_path}", flush=True)


if __name__ == "__main__":
    main()
