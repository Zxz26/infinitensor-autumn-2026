"""Goldmine 3: SigLIP Vision Dense Non-Causal FA (direct-ptr pad128 & NT-tiled pad128) + LLM Paged Causal Prefill FA."""
import importlib.util
import itertools
import json
import torch
import torch.nn.functional as F
import ninetoothed as nt
import ninetoothed.language as ntl

from stage2_common import OUT, compile_and_bind, native, timing


def run_vision():
    print("=== GOLDMINE 3A: SigLIP Vision Dense Non-Causal FA ([10, 1026, 16, 72]) ===", flush=True)
    torch.manual_seed(421)
    B, S, H, D = 10, 1026, 16, 72
    packed = torch.randn((B, S, 3, H, D), device="musa", dtype=torch.bfloat16) * 0.25
    q, k, v = packed.unbind(2)
    assert q.stride() == (3545856, 3456, 72, 1), q.stride()

    ref = torch.cat([
        F.scaled_dot_product_attention(
            *(a[b:b + 1].transpose(1, 2).cpu().float() for a in (q, k, v))
        ).transpose(1, 2)
        for b in range(B)
    ]).musa()

    def pt_sdpa():
        return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    pt_out = pt_sdpa(); torch.musa.synchronize()
    pt_err = (pt_out.float() - ref).abs().max().item()
    pt_t = timing(pt_sdpa)

    qt, kt, vt = [a.transpose(1, 2).contiguous().view(B * H, S, D) for a in (q, k, v)]
    logits = torch.empty((B * H, S, S), device="musa", dtype=torch.bfloat16)
    res_buf = torch.empty_like(qt)
    nat_out = torch.empty(q.shape, device="musa", dtype=torch.bfloat16)
    f_qk = native("gemm", [qt, kt.transpose(-1, -2), logits], slot=0, mode="scaled")
    f_sm = native("softmax", [logits], slot=0)
    f_pv = native("gemm", [logits, vt, res_buf], slot=0)

    def unfused():
        for src, dst in zip((q, k, v), (qt, kt, vt)):
            dst.view(B, H, S, D).copy_(src.transpose(1, 2))
        f_qk()
        f_sm()
        f_pv()
        nat_out.copy_(res_buf.view(B, H, S, D).transpose(1, 2))

    nat_out.fill_(float("nan")); unfused(); torch.musa.synchronize()
    nat_err = (nat_out.float() - ref).abs().max().item()
    nat_t = timing(unfused)
    print(f"[Vision] native_unfused={nat_t['ms']:.3f}ms ({nat_t['ms']*27:.1f}ms/27L, err={nat_err:.6f}) | "
          f"PyTorch SDPA={pt_t['ms']:.3f}ms ({pt_t['ms']*27:.1f}ms/27L, err={pt_err:.6f})", flush=True)

    tiles_out = {}
    out = torch.empty(q.shape, device="musa", dtype=torch.bfloat16)

    # Fast Direct-Pointer Vision FA (zero 4D div/mod masks, direct transposed K load, no tl.trans!)
    for bm, bn in [(64, 32), (64, 64), (128, 32), (128, 64)]:
        code = f"""
import ninetoothed.language as ntl

def layout(q, k, v, length, q_s0, o):
    def row(t):
        a = t.tile((1, 1, {bm}, 128))
        a.dtype = a.dtype.squeeze((0, 1))
        return a
    return row(q), row(k), row(v), length, q_s0, row(o)

def dense_direct(q, k, v, length, q_s0, o):
    pid = ntl.program_id(0)
    chunks = (length + {bm - 1}) // {bm}
    qb = pid % chunks
    bh = pid // chunks
    batch = bh // 16
    head = bh % 16
    rows = qb * {bm} + ntl.arange(0, {bm})
    safe_rows = ntl.minimum(rows, length - 1)
    d = ntl.arange(0, 128)
    d_ok = d < 72
    safe_d = ntl.minimum(d, 71)

    q_base = q.source.data_ptr() + batch * q_s0 + head * 72
    k_base = k.source.data_ptr() + batch * q_s0 + head * 72
    v_base = v.source.data_ptr() + batch * q_s0 + head * 72

    qv = ntl.where(d_ok[None, :], ntl.load(q_base + safe_rows[:, None] * 3456 + safe_d[None, :]), 0.0).to(ntl.bfloat16)
    acc = ntl.zeros(({bm}, 128), dtype=ntl.float32)
    den = ntl.full(({bm},), 0.0, dtype=ntl.float32)
    peak = ntl.full(({bm},), -1e20, dtype=ntl.float32)
    cols_off = ntl.arange(0, {bn})
    k_tiles = (length + {bn - 1}) // {bn}
    for j in range(0, k_tiles):
        cols = j * {bn} + cols_off
        col_ok = cols < length
        safe_cols = ntl.minimum(cols, length - 1)
        kt = ntl.where(d_ok[:, None], ntl.load(k_base + safe_cols[None, :] * 3456 + safe_d[:, None]), 0.0).to(ntl.bfloat16)
        score = ntl.dot(qv, kt) * 0.11785113019775792
        score = ntl.where(col_ok[None, :], score, -1e20)
        maximum = ntl.maximum(peak, ntl.max(score, 1))
        prob = ntl.where(col_ok[None, :], ntl.exp2((score - maximum[:, None]) * 1.44269504089), 0.0)
        alpha = ntl.exp2((peak - maximum) * 1.44269504089)
        vv = ntl.where(d_ok[None, :], ntl.load(v_base + safe_cols[:, None] * 3456 + safe_d[None, :]), 0.0).to(ntl.bfloat16)
        acc = acc * alpha[:, None] + ntl.dot(prob.to(ntl.bfloat16), vv)
        den = den * alpha + ntl.sum(prob, 1)
        peak = maximum
    o = acc / den[:, None]
"""
        mp = OUT / f"vis_dir_{bm}_{bn}_recipe.py"
        mp.write_text(code)
        spec = importlib.util.spec_from_file_location(f"vis_dir_{bm}_{bn}", mp)
        rmod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rmod)

        shared_s = nt.Tensor(1).shape[0]
        t_s4 = lambda: nt.Tensor(shape=(B, 16, shared_s, 72), dtype=nt.bfloat16, other=0)
        i64 = lambda: nt.Tensor(0, dtype=nt.int64)
        specs = [t_s4(), t_s4(), t_s4(), i64(), i64(), t_s4()]
        pv = lambda t: (t.data_ptr(), [B, H, S, D], [0, 0, 0, 0], t)
        ov = (out.data_ptr(), [B, H, S, D], [out.stride(0), 72, 1152, 1], out)
        grid = B * H * ((S + bm - 1) // bm)
        const_s = {(i, ax): 0 for i in range(3) for ax in range(4)}
        const_s[(5, 3)] = 1
        fixed = {(5, "strides", 1): 72, (5, "strides", 2): 1152}

        for nw in (2, 4):
            for ns in (1, 2):
                key = f"direct128_{bm}x{bn}_nw{nw}_ns{ns}"
                try:
                    fn, meta = compile_and_bind(
                        rmod.layout, rmod.dense_direct, specs,
                        [pv(q), pv(k), pv(v), S, q.stride(0), ov], grid,
                        f"mt_vis_{key}",
                        block=256, num_warps=nw, num_stages=ns, en_wmma=True,
                        const_strides=const_s, constexpr_params=fixed,
                    )
                    out.fill_(float("nan")); fn(); torch.musa.synchronize()
                    err = (out.float() - ref).abs().max().item()
                    t = timing(fn)
                    tiles_out[key] = dict(ms=t["ms"], ms_27l=t["ms"]*27, speedup=nat_t["ms"]/t["ms"],
                                          max_abs=err, samples_ms=t["samples_ms"], meta=meta)
                    print(f"  {key:24s}: {t['ms']:6.3f}ms ({t['ms']*27:5.1f}ms/27L, {nat_t['ms']/t['ms']:5.2f}x) err={err:.6f} sh={meta['shared']}B", flush=True)
                except Exception as ex:
                    tiles_out[key] = dict(error=str(ex)[:200])
                    print(f"  {key:24s}: FAIL {str(ex).splitlines()[0][:100]}", flush=True)

    # Also test split 64+8 via two separate 64-wide & 16-wide outputs ONLY if same grid, OR 64+8 using two 128-wide views?
    # Better: split 64+8 in QK^T (saves 37.5% QK^T) + PV using single 128-wide output or two identical-domain 64-wide outputs (second has 8 valid cols, padded 56 cols masked by runtime size=8)!
    # Let's test two identical-domain (B, 16, S, 64) views where o1's runtime size_3=8 (auto-masked by NineToothed!):
    for bm, bn in [(64, 64), (128, 64)]:
        code = f"""
import ninetoothed.language as ntl

def layout(q, k, v, length, q_s0, o0, o1):
    def row(t):
        a = t.tile((1, 1, {bm}, 64))
        a.dtype = a.dtype.squeeze((0, 1))
        return a
    return row(q), row(k), row(v), length, q_s0, row(o0), row(o1)

def dense_split64(q, k, v, length, q_s0, o0, o1):
    pid = ntl.program_id(0)
    chunks = (length + {bm - 1}) // {bm}
    qb = pid % chunks
    bh = pid // chunks
    batch = bh // 16
    head = bh % 16
    rows = qb * {bm} + ntl.arange(0, {bm})
    safe_rows = ntl.minimum(rows, length - 1)
    d64 = ntl.arange(0, 64)
    d8_ok = d64 < 8
    safe_d8 = ntl.minimum(d64, 7)

    q_base = q.source.data_ptr() + batch * q_s0 + head * 72
    k_base = k.source.data_ptr() + batch * q_s0 + head * 72
    v_base = v.source.data_ptr() + batch * q_s0 + head * 72

    q0 = ntl.load(q_base + safe_rows[:, None] * 3456 + d64[None, :])
    q1 = ntl.where(d8_ok[None, :], ntl.load(q_base + safe_rows[:, None] * 3456 + 64 + safe_d8[None, :]), 0.0).to(ntl.bfloat16)

    acc0 = ntl.zeros(({bm}, 64), dtype=ntl.float32)
    acc1 = ntl.zeros(({bm}, 64), dtype=ntl.float32)
    den = ntl.full(({bm},), 0.0, dtype=ntl.float32)
    peak = ntl.full(({bm},), -1e20, dtype=ntl.float32)
    cols_off = ntl.arange(0, {bn})
    k_tiles = (length + {bn - 1}) // {bn}
    for j in range(0, k_tiles):
        cols = j * {bn} + cols_off
        col_ok = cols < length
        safe_cols = ntl.minimum(cols, length - 1)
        k0t = ntl.load(k_base + safe_cols[None, :] * 3456 + d64[:, None])
        k1t = ntl.where(d8_ok[:, None], ntl.load(k_base + safe_cols[None, :] * 3456 + 64 + safe_d8[:, None]), 0.0).to(ntl.bfloat16)
        score = (ntl.dot(q0, k0t) + ntl.dot(q1, k1t)) * 0.11785113019775792
        score = ntl.where(col_ok[None, :], score, -1e20)
        maximum = ntl.maximum(peak, ntl.max(score, 1))
        prob = ntl.where(col_ok[None, :], ntl.exp2((score - maximum[:, None]) * 1.44269504089), 0.0)
        alpha = ntl.exp2((peak - maximum) * 1.44269504089)
        p_bf16 = prob.to(ntl.bfloat16)
        v0 = ntl.load(v_base + safe_cols[:, None] * 3456 + d64[None, :])
        v1 = ntl.where(d8_ok[None, :], ntl.load(v_base + safe_cols[:, None] * 3456 + 64 + safe_d8[None, :]), 0.0).to(ntl.bfloat16)
        acc0 = acc0 * alpha[:, None] + ntl.dot(p_bf16, v0)
        acc1 = acc1 * alpha[:, None] + ntl.dot(p_bf16, v1)
        den = den * alpha + ntl.sum(prob, 1)
        peak = maximum
    o0 = acc0 / den[:, None]
    o1 = acc1 / den[:, None]
"""
        mp = OUT / f"vis_s64_{bm}_{bn}_recipe.py"
        mp.write_text(code)
        spec = importlib.util.spec_from_file_location(f"vis_s64_{bm}_{bn}", mp)
        rmod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rmod)
        shared_s = nt.Tensor(1).shape[0]
        t_s4 = lambda: nt.Tensor(shape=(B, 16, shared_s, 64), dtype=nt.bfloat16, other=0)
        i64 = lambda: nt.Tensor(0, dtype=nt.int64)
        specs = [t_s4(), t_s4(), t_s4(), i64(), i64(), t_s4(), t_s4()]
        pv = lambda t: (t.data_ptr(), [B, H, S, 64], [0, 0, 0, 0], t)
        o0v = (out.data_ptr(), [B, H, S, 64], [out.stride(0), 72, 1152, 1], out)
        o1v = (out.data_ptr() + 64 * 2, [B, H, S, 8], [out.stride(0), 72, 1152, 1], out)
        grid = B * H * ((S + bm - 1) // bm)
        const_s = {(i, ax): 0 for i in range(3) for ax in range(4)}
        const_s.update({(5, 3): 1, (6, 3): 1})
        fixed = {(5, "strides", 1): 72, (5, "strides", 2): 1152, (6, "strides", 1): 72, (6, "strides", 2): 1152}
        for nw in (2, 4):
            key = f"split64_{bm}x{bn}_nw{nw}_ns1"
            try:
                fn, meta = compile_and_bind(
                    rmod.layout, rmod.dense_split64, specs,
                    [pv(q), pv(k), pv(v), S, q.stride(0), o0v, o1v], grid,
                    f"mt_vis_{key}",
                    block=256, num_warps=nw, num_stages=1, en_wmma=True,
                    const_strides=const_s, constexpr_params=fixed,
                )
                out.fill_(float("nan")); fn(); torch.musa.synchronize()
                err = (out.float() - ref).abs().max().item()
                t = timing(fn)
                tiles_out[key] = dict(ms=t["ms"], ms_27l=t["ms"]*27, speedup=nat_t["ms"]/t["ms"],
                                      max_abs=err, samples_ms=t["samples_ms"], meta=meta)
                print(f"  {key:24s}: {t['ms']:6.3f}ms ({t['ms']*27:5.1f}ms/27L, {nat_t['ms']/t['ms']:5.2f}x) err={err:.6f} sh={meta['shared']}B", flush=True)
            except Exception as ex:
                tiles_out[key] = dict(error=str(ex)[:200])
                print(f"  {key:24s}: FAIL {str(ex).splitlines()[0][:100]}", flush=True)

    valid = {k: v for k, v in tiles_out.items() if "ms" in v and v["max_abs"] < 0.002}
    best_k = min(valid, key=lambda k: valid[k]["ms"])
    print(f"  >>> Best Vision FA: {best_k} = {valid[best_k]['ms']:.3f}ms ({valid[best_k]['ms_27l']:.1f}ms/27L, {valid[best_k]['speedup']:.2f}x vs native)", flush=True)
    return dict(
        shape=[B, S, H, D],
        native_unfused=dict(ms=nat_t["ms"], ms_27l=nat_t["ms"]*27, max_abs=nat_err, samples_ms=nat_t["samples_ms"]),
        pytorch_sdpa=dict(ms=pt_t["ms"], ms_27l=pt_t["ms"]*27, max_abs=pt_err, samples_ms=pt_t["samples_ms"]),
        best_key=best_k, best=valid[best_k], tiles=tiles_out,
    )


def run_prefill():
    print("\n=== GOLDMINE 3B: LLM Scalar-Page Causal Prefill FA ([702] & [38, 400, 264]) ===", flush=True)
    results = []
    for lengths in ([702], [38, 400, 264]):
        torch.manual_seed(421)
        total = sum(lengths)
        B = len(lengths)
        pages = (max(lengths) + 255) // 256
        q = (torch.randn((total, 36, 128), device="musa", dtype=torch.bfloat16) * 0.25)[:, :28, :]
        k, v = [torch.randn((B * pages, 256, 4, 128), device="musa", dtype=torch.bfloat16) * 0.25 for _ in range(2)]
        tab = torch.randperm(B * pages, device="musa", dtype=torch.int32).view(B, pages).contiguous()
        cu = torch.tensor([0] + list(itertools.accumulate(lengths)), device="musa", dtype=torch.int32)
        ref_list = []
        for i, n_ in enumerate(lengths):
            a_, b_ = [x[tab[i].long()].reshape(-1, 4, 128)[:n_].repeat_interleave(7, 1).transpose(0, 1).cpu().float() for x in (k, v)]
            ref_list.append(F.scaled_dot_product_attention(
                q[sum(lengths[:i]):sum(lengths[:i + 1])].transpose(0, 1).cpu().float(), a_, b_, is_causal=True
            ).transpose(0, 1))
        ref = torch.cat(ref_list).musa()

        def pt_sdpa():
            outs = []
            for i, n_ in enumerate(lengths):
                a_, b_ = [x[tab[i].long()].reshape(-1, 4, 128)[:n_].repeat_interleave(7, 1).transpose(0, 1) for x in (k, v)]
                outs.append(F.scaled_dot_product_attention(
                    q[sum(lengths[:i]):sum(lengths[:i + 1])].transpose(0, 1), a_, b_, is_causal=True
                ).transpose(0, 1))
            return torch.cat(outs)
        pt_out = pt_sdpa(); torch.musa.synchronize()
        pt_err = (pt_out.float() - ref).abs().max().item()
        pt_t = timing(pt_sdpa)

        nout = torch.empty((total, 28, 128), device="musa", dtype=torch.bfloat16)
        nf = native("prefill", [q, k, v, cu, tab, nout], slot=0)
        nout.fill_(float("nan")); nf(); torch.musa.synchronize()
        nat_err = (nout.float() - ref).abs().max().item()
        nat_t = timing(nf)
        print(f"[Prefill {lengths}] native={nat_t['ms']:.3f}ms ({nat_t['ms']*28:.1f}ms/28L, err={nat_err:.5f}) | "
              f"PyTorch={pt_t['ms']:.3f}ms (err={pt_err:.5f})", flush=True)

        tiles_out = {}
        out = torch.empty((total, 28, 128), device="musa", dtype=torch.bfloat16)
        for bm, bn in [(64, 64), (64, 32), (128, 32), (128, 64)]:
            tiles_per_page = 256 // bn
            max_tiles = pages * tiles_per_page
            code = f"""
import ninetoothed.language as ntl

def layout(q, k, v, cq, ck, table, batch, pitch, total, max_tiles, q_pitch, out):
    def tile(t):
        z = t.tile((1, {bm}, 128))
        z.dtype = z.dtype.squeeze(0)
        return z
    return tile(q), tile(k), tile(v), tile(cq), tile(ck), tile(table), batch, pitch, total, max_tiles, q_pitch, tile(out)

def prefill(q, k, v, cq, ck, table, batch, pitch, total, max_tiles, q_pitch, out):
    pid = ntl.program_id(0)
    chunks = (total + {bm - 1}) // {bm}
    qstart = pid % chunks * {bm}
    head = pid // chunks
    end = ntl.minimum(qstart + {bm - 1}, total - 1)
    first = 0
    last = 0
    for b in range(1, batch):
        boundary = ntl.load(cq.source.data_ptr() + b)
        first = first + (qstart >= boundary).to(ntl.int32)
        last = last + (end >= boundary).to(ntl.int32)
    k_end = ntl.load(ck.source.data_ptr() + last + 1) - ntl.load(ck.source.data_ptr() + last)
    q_end = ntl.load(cq.source.data_ptr() + last + 1)
    limit = ntl.maximum(0, k_end + end - q_end + 1)
    ds = ntl.arange(0, 128)
    rows = qstart + ntl.arange(0, {bm})
    cols = ntl.arange(0, {bn})
    query = ntl.load(q.source.data_ptr() + (ntl.minimum(rows, total - 1) * q_pitch + head * 128)[:, None] + ds[None, :])
    peak = ntl.full(({bm},), -1e20, dtype=ntl.float32)
    acc = ntl.zeros(({bm}, 128), dtype=ntl.float32)
    den = ntl.zeros(({bm},), dtype=ntl.float32)
    for step in range(first * max_tiles, last * max_tiles + (limit + {bn - 1}) // {bn}):
        req = step // max_tiles
        pos = step % max_tiles * {bn}
        qs = ntl.load(cq.source.data_ptr() + req)
        qe = ntl.load(cq.source.data_ptr() + req + 1)
        length = ntl.load(ck.source.data_ptr() + req + 1) - ntl.load(ck.source.data_ptr() + req)
        page = ntl.load(table.source.data_ptr() + req * pitch + ntl.minimum(pos // 256, ntl.maximum(0, (length - 1) // 256)))
        base = ((page * 256 + pos % 256) * 4 + head // 7) * 128
        key = ntl.load(k.source.data_ptr() + base + ds[:, None] + cols[None, :] * 512)
        value = ntl.load(v.source.data_ptr() + base + cols[:, None] * 512 + ds[None, :])
        valid = (rows[:, None] >= qs) & (rows[:, None] < qe) & (pos + cols[None, :] < length) & (pos + cols[None, :] <= length + rows[:, None] - qe)
        score = ntl.where(valid, ntl.dot(query, key) * 0.08838834764831845, -1e20)
        maximum = ntl.maximum(peak, ntl.max(score, 1))
        prob = ntl.where(valid, ntl.exp2((score - maximum[:, None]) * 1.44269504089), 0.0)
        alpha = ntl.exp2((peak - maximum) * 1.44269504089)
        acc = acc * alpha[:, None] + ntl.dot(prob.to(ntl.bfloat16), value)
        den = den * alpha + ntl.sum(prob, 1)
        peak = maximum
    out = acc / ntl.maximum(den, 1e-20)[:, None]
"""
            mp = OUT / f"pref_{bm}_{bn}_recipe.py"
            mp.write_text(code)
            spec = importlib.util.spec_from_file_location(f"pref_{bm}_{bn}", mp)
            rmod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(rmod)

            shared = nt.Tensor(1).shape[0]
            ts = lambda shape, d: nt.Tensor(shape=shape, dtype=d, other=0)
            specs = ([ts((28, shared, 128), d) for d in (nt.bfloat16, nt.bfloat16, nt.bfloat16, nt.int32, nt.int32, nt.int32)]
                     + [ts((), nt.int64) for _ in range(5)]
                     + [ts((28, shared, 128), nt.bfloat16)])
            pv = lambda tens: (tens.data_ptr(), [28, total, 128], [0, 0, 0], tens)
            out_v = (out.data_ptr(), [28, total, 128], [128, 3584, 1], out)
            args = [pv(q), pv(k), pv(v), pv(cu), pv(cu), pv(tab), B, pages, total, max_tiles, q.stride(0), out_v]
            grid = 28 * ((total + bm - 1) // bm)

            for nw in (2, 4):
                for ns in (1, 2):
                    key = f"{bm}x{bn}_nw{nw}_ns{ns}"
                    try:
                        fn, meta = compile_and_bind(
                            rmod.layout, rmod.prefill, specs, args, grid,
                            f"mt_pref_{len(lengths)}_{key}",
                            num_warps=nw, num_stages=ns, en_wmma=True,
                            constexpr_params={(11, "strides", 0): 128, (11, "strides", 1): 3584},
                            const_strides={(11, 2): 1},
                        )
                        out.fill_(float("nan")); fn(); torch.musa.synchronize()
                        err = (out.float() - ref).abs().max().item()
                        t = timing(fn)
                        tiles_out[key] = dict(ms=t["ms"], ms_28l=t["ms"]*28, speedup=nat_t["ms"]/t["ms"],
                                              max_abs=err, samples_ms=t["samples_ms"], meta=meta)
                        print(f"  {key:16s}: {t['ms']:6.3f}ms ({t['ms']*28:5.1f}ms/28L, {nat_t['ms']/t['ms']:5.2f}x) err={err:.5f} sh={meta['shared']}B", flush=True)
                    except Exception as ex:
                        tiles_out[key] = dict(error=str(ex)[:200])
                        print(f"  {key:16s}: FAIL {str(ex).splitlines()[0][:100]}", flush=True)

        valid = {k: v for k, v in tiles_out.items() if "ms" in v and v["max_abs"] < 0.006}
        best_k = min(valid, key=lambda k: valid[k]["ms"])
        print(f"  >>> Best Prefill {lengths}: {best_k} = {valid[best_k]['ms']:.3f}ms ({valid[best_k]['ms_28l']:.1f}ms/28L, {valid[best_k]['speedup']:.2f}x vs native)", flush=True)
        results.append(dict(
            lengths=lengths, q_pitch=int(q.stride(0)),
            native=dict(ms=nat_t["ms"], ms_28l=nat_t["ms"]*28, max_abs=nat_err, samples_ms=nat_t["samples_ms"]),
            pytorch=dict(ms=pt_t["ms"], ms_28l=pt_t["ms"]*28, max_abs=pt_err, samples_ms=pt_t["samples_ms"]),
            best_key=best_k, best=valid[best_k], tiles=tiles_out,
        ))
    return results


if __name__ == "__main__":
    with torch.inference_mode():
        vis = run_vision()
        (OUT / "gold3_vision.json").write_text(json.dumps(vis, indent=2, allow_nan=False) + "\n")
        pref = run_prefill()
        (OUT / "gold3_prefill.json").write_text(json.dumps(pref, indent=2, allow_nan=False) + "\n")
    print("GOLDMINE 3 COMPLETE!")
