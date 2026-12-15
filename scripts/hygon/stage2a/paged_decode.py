"""Optional Task 2.5: NineToothed Split-KV Paged Decode vs linked slot 16."""

import itertools
import math

import ninetoothed as nt
import torch
import torch.nn.functional as functional
from aot import OUT, emit, load_module
from bench import bind, max_abs_error, native, rand, time_ms


def _build_splitkv_pair(q, k_cache, v_cache, block_table, seqlens, out, num_splits, nw_split):
    batch = q.shape[0]
    pages_pitch = block_table.shape[1]
    programs = batch * 4 * num_splits
    part = torch.empty((programs, 7, 128), device="cuda", dtype=torch.float32)
    stats = torch.empty((programs, 7, 1), device="cuda", dtype=torch.float32)

    source = f"""
import ninetoothed.language as ntl


def split_layout(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    def tiled(tensor):
        tiled_t = tensor.tile((1, 16, 128))
        tiled_t.dtype = tiled_t.dtype.squeeze(0)
        return tiled_t
    return (
        tiled(q), tiled(k), tiled(v), tiled(tab), tiled(lens),
        pitch, q_pitch, tiled(part), tiled(lse),
    )


def split_app(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    pid = ntl.program_id(0)
    batch_idx = pid // {4 * num_splits}
    head = (pid // {num_splits}) % 4
    split = pid % {num_splits}
    rows = ntl.arange(0, 16)
    ds = ntl.arange(0, 128)
    cols = ntl.arange(0, 32)
    length = ntl.load(lens.source.data_ptr() + batch_idx)
    query = ntl.load(
        q.source.data_ptr()
        + (batch_idx * q_pitch + (head * 7 + ntl.minimum(rows, 6))[:, None] * 128 + ds[None, :])
    )
    peak = ntl.full((16,), -1e20, dtype=ntl.float32)
    den = ntl.zeros((16,), dtype=ntl.float32)
    acc = ntl.zeros((16, 128), dtype=ntl.float32)
    total_tiles = (length + 31) // 32
    steps = ntl.maximum(0, (total_tiles + {num_splits - 1} - split) // {num_splits})
    for step in range(0, steps):
        tile_idx = split + step * {num_splits}
        pos = tile_idx * 32
        page_id = ntl.load(tab.source.data_ptr() + batch_idx * pitch + pos // 256)
        base = (page_id * 256 * 4 + head) * 128
        offsets = (pos % 256) + cols
        kt = ntl.load(k.source.data_ptr() + base + ds[:, None] + offsets[None, :] * 512)
        val = ntl.load(v.source.data_ptr() + base + offsets[:, None] * 512 + ds[None, :])
        score = ntl.dot(query, kt) * 0.08838834764831845
        valid = (pos + cols[None, :]) < length
        score = ntl.where(valid, score, -1e20)
        maximum = ntl.maximum(peak, ntl.max(score, 1))
        prob = ntl.where(valid, ntl.exp2((score - maximum[:, None]) * 1.44269504089), 0.0)
        alpha = ntl.exp2((peak - maximum) * 1.44269504089)
        acc = acc * alpha[:, None] + ntl.dot(prob.to(ntl.bfloat16), val)
        den = den * alpha + ntl.sum(prob, 1)
        peak = maximum
    part = ntl.where(den[:, None] > 0.0, acc / ntl.maximum(den, 1e-20)[:, None], 0.0)
    lse_vec = ntl.where(
        den > 0.0,
        peak + ntl.log2(ntl.maximum(den, 1e-20)) * 0.6931471805599453,
        -1e20,
    )
    lse = lse_vec[:, None] + ntl.zeros((16, 128), dtype=ntl.float32)


def merge_layout(part, stats, out):
    def tiled(tensor):
        tiled_t = tensor.tile((1, 128))
        tiled_t.dtype = tiled_t.dtype.squeeze(0)
        return tiled_t
    return tiled(part), tiled(stats), tiled(out)


def merge_app(part, stats, out):
    head_idx = ntl.program_id(0)
    kv_group = head_idx // 7
    q_in_group = head_idx % 7
    ds = ntl.arange(0, 128)
    peak = ntl.full((), -1e20, dtype=ntl.float32)
    den = ntl.full((), 0.0, dtype=ntl.float32)
    acc = ntl.zeros((128,), dtype=ntl.float32)
    for sp in range(0, {num_splits}):
        row = (kv_group * {num_splits} + sp) * 7 + q_in_group
        ls = ntl.load(stats.source.data_ptr() + row)
        ys = ntl.load(part.source.data_ptr() + row * 128 + ds)
        new_peak = ntl.maximum(peak, ls)
        a_old = ntl.where(den > 0.0, ntl.exp2((peak - new_peak) * 1.44269504089), 0.0)
        a_new = ntl.where(ls > -1e19, ntl.exp2((ls - new_peak) * 1.44269504089), 0.0)
        acc = acc * a_old + ys * a_new
        den = den * a_old + a_new
        peak = new_peak
    out = acc / ntl.maximum(den, 1e-20)
"""
    mod_path = OUT / f"paged_decode_s{num_splits}_recipe.py"
    mod_path.write_text(source, encoding="utf-8")
    rmod = load_module(mod_path)

    shared = nt.Tensor(1).shape[0]
    split_specs = [
        nt.Tensor(shape=(shared, 1, 1), dtype=dt, other=0)
        for dt in (nt.bfloat16, nt.bfloat16, nt.bfloat16, nt.int32, nt.int32)
    ] + [
        nt.Tensor(0, dtype=nt.int64),
        nt.Tensor(0, dtype=nt.int64),
        nt.Tensor(shape=(shared, 7, 128), dtype=nt.float32, other=0),
        nt.Tensor(shape=(shared, 7, 1), dtype=nt.float32, other=0),
    ]
    split_code = emit(
        f"nt_paged_split_s{num_splits}", rmod.split_layout, rmod.split_app, split_specs
    )

    def ptr_view(tensor):
        return tensor.as_strided((programs, 1, 1), (0, 0, 0))

    split_args = [
        ptr_view(q),
        ptr_view(k_cache),
        ptr_view(v_cache),
        ptr_view(block_table),
        ptr_view(seqlens),
        pages_pitch,
        q.stride(0),
        part,
        stats,
    ]
    split_fixed = {(i, "strides", j): 0 for i in range(5) for j in range(3)}
    split_fixed.update({(7, "strides", 2): 1, (8, "strides", 1): 1, (8, "strides", 2): 1})
    f_split, m_split = bind(
        split_code, split_args, programs, nw_split, stages=1, fixed=split_fixed
    )

    merge_specs = [
        nt.Tensor(shape=(shared, 128), dtype=dt, other=0)
        for dt in (nt.float32, nt.float32, nt.bfloat16)
    ]
    merge_code = emit(
        f"nt_paged_merge_s{num_splits}", rmod.merge_layout, rmod.merge_app, merge_specs
    )
    merge_args = [
        part.as_strided((batch * 28, 128), (0, 0)),
        stats.as_strided((batch * 28, 128), (0, 0)),
        out.view(batch * 28, 128),
    ]
    merge_fixed = {
        (0, "strides", 0): 0,
        (0, "strides", 1): 0,
        (1, "strides", 0): 0,
        (1, "strides", 1): 0,
        (2, "strides", 1): 1,
    }
    f_merge, m_merge = bind(
        merge_code, merge_args, batch * 28, 2, stages=1, block=128, fixed=merge_fixed
    )

    def run():
        f_split()
        f_merge()

    return run, {"split": m_split, "merge": m_merge}


def benchmark_paged_decode():
    results = []
    torch.manual_seed(421)
    num_blocks = 64
    k_cache = rand(num_blocks, 256, 4, 128)
    v_cache = rand(num_blocks, 256, 4, 128)

    for seqlen in (64, 512, 1024):
        pages = (seqlen + 255) // 256
        q = rand(1, 1, 28, 128)
        # Non-trivial shuffled physical block table.
        block_table = (
            torch.randperm(num_blocks, device="cuda", dtype=torch.int32)[:pages]
            .view(1, pages)
            .contiguous()
        )
        seqlens = torch.tensor([seqlen], device="cuda", dtype=torch.int32)

        # CPU FP32 reference SDPA.
        k_ref = (
            k_cache[block_table[0].long()]
            .reshape(-1, 4, 128)[:seqlen]
            .repeat_interleave(7, dim=1)
            .transpose(0, 1)
            .cpu()
            .float()
        )
        v_ref = (
            v_cache[block_table[0].long()]
            .reshape(-1, 4, 128)[:seqlen]
            .repeat_interleave(7, dim=1)
            .transpose(0, 1)
            .cpu()
            .float()
        )
        q_ref = q[0].transpose(0, 1).cpu().float()
        ref = (
            functional.scaled_dot_product_attention(q_ref, k_ref, v_ref)
            .transpose(0, 1)
            .unsqueeze(0)
            .cuda()
        )

        native_out = torch.empty_like(q)
        slot16 = native(
            "paged_decode", q, k_cache, v_cache, seqlens, block_table, native_out, kv_bound=seqlen
        )
        slot16()
        torch.cuda.synchronize()
        native_timing = time_ms(slot16, 50)
        native_err = max_abs_error(native_out, ref)

        trials = {}
        nt_out = torch.empty_like(q)
        for num_splits, nw_split in itertools.product((1, 4, 8, 16), (2, 4)):
            tag = f"s{num_splits}_w{nw_split}"
            try:
                fn, meta = _build_splitkv_pair(
                    q, k_cache, v_cache, block_table, seqlens, nt_out, num_splits, nw_split
                )
                nt_out.fill_(float("nan"))
                fn()
                torch.cuda.synchronize()
                err = max_abs_error(nt_out, ref)
                timing = time_ms(fn, 50)
                trials[tag] = {
                    **timing,
                    "max_abs": err,
                    "vs_slot16": max_abs_error(nt_out, native_out),
                    "speedup": round(native_timing["ms"] / timing["ms"], 3),
                    "valid": err < 0.005,
                    "has_mfma": meta["split"]["has_mfma"],
                    "shared_bytes": meta["split"]["shared_bytes"],
                }
            except Exception as exc:
                trials[tag] = {"error": str(exc)}

        valid = [k for k, v in trials.items() if v.get("valid")]
        best = min(valid, key=lambda k: trials[k]["ms"]) if valid else None
        row = {
            "op": "paged_decode",
            "shape": [1, seqlen, 28, 4, 128],
            "loops": 50,
            "native_slot16": {**native_timing, "max_abs": native_err},
            "trials": trials,
            "best": best,
        }
        if best:
            print(
                f"paged_decode S={seqlen:<4d} slot16={native_timing['ms']:.4f}ms "
                f"best={best} nt={trials[best]['ms']:.4f}ms "
                f"speedup={trials[best]['speedup']:.2f}x err={trials[best]['max_abs']}",
                flush=True,
            )
        results.append(row)
    return results
