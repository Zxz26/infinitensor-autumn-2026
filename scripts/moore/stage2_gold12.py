"""Goldmine 1 (Split-KV Paged Decode) & Goldmine 2 (Patch Conv) prototypes on MTT S4000."""
from functools import partial
import importlib.util
import json
from pathlib import Path
import torch
import torch.nn.functional as F
import ninetoothed as nt
import ninetoothed.language as ntl

from stage2_common import OUT, compile_and_bind, native, native_rtti, timing


def build_decode_pair(q, k, v, tab, lens, out, num_splits, nw_split, en_wmma):
    B = q.shape[0]
    pages = tab.shape[1]
    programs = B * 4 * num_splits
    part = torch.empty((programs, 7, 128), device="musa", dtype=torch.float32)
    stats = torch.empty((programs, 7, 1), device="musa", dtype=torch.float32)

    code = f"""
import ninetoothed.language as ntl

def split_layout(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    def tiled(t):
        a = t.tile((1, 16, 128))
        a.dtype = a.dtype.squeeze(0)
        return a
    return tiled(q), tiled(k), tiled(v), tiled(tab), tiled(lens), pitch, q_pitch, tiled(part), tiled(lse)

def split_app(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    pid = ntl.program_id(0)
    batch = pid // {4 * num_splits}
    head = (pid // {num_splits}) % 4
    split = pid % {num_splits}
    rows = ntl.arange(0, 16)
    ds = ntl.arange(0, 128)
    cols = ntl.arange(0, 32)
    length = ntl.load(lens.source.data_ptr() + batch)
    query = ntl.load(q.source.data_ptr() + (batch * q_pitch + (head * 7 + ntl.minimum(rows, 6))[:, None] * 128 + ds[None, :]))
    peak = ntl.full((16,), -1e20, dtype=ntl.float32)
    den = ntl.zeros((16,), dtype=ntl.float32)
    acc = ntl.zeros((16, 128), dtype=ntl.float32)
    total_tiles = (length + 31) // 32
    steps = ntl.maximum(0, (total_tiles + {num_splits - 1} - split) // {num_splits})
    for step in range(0, steps):
        tile_idx = split + step * {num_splits}
        pos = tile_idx * 32
        page_id = ntl.load(tab.source.data_ptr() + batch * pitch + pos // 256)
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
    lse_vec = ntl.where(den > 0.0, peak + ntl.log2(ntl.maximum(den, 1e-20)) * 0.6931471805599453, -1e20)
    lse = lse_vec[:, None] + ntl.zeros((16, 128), dtype=ntl.float32)

def merge_layout(a, s, out):
    def tile(t):
        z = t.tile((1, 128))
        z.dtype = z.dtype.squeeze(0)
        return z
    return tile(a), tile(s), tile(out)

def merge_app(a, s, out):
    h = ntl.program_id(0)
    kv_group = h // 7
    q_in_g = h % 7
    ds = ntl.arange(0, 128)
    peak = ntl.full((), -1e20, dtype=ntl.float32)
    den = ntl.full((), 0.0, dtype=ntl.float32)
    acc = ntl.zeros((128,), dtype=ntl.float32)
    for sp in range(0, {num_splits}):
        row = (kv_group * {num_splits} + sp) * 7 + q_in_g
        ls = ntl.load(s.source.data_ptr() + row)
        ys = ntl.load(a.source.data_ptr() + row * 128 + ds)
        new_peak = ntl.maximum(peak, ls)
        a_old = ntl.where(den > 0.0, ntl.exp2((peak - new_peak) * 1.44269504089), 0.0)
        a_new = ntl.where(ls > -1e19, ntl.exp2((ls - new_peak) * 1.44269504089), 0.0)
        acc = acc * a_old + ys * a_new
        den = den * a_old + a_new
        peak = new_peak
    out = acc / ntl.maximum(den, 1e-20)
"""
    mod_path = OUT / f"decode_s{num_splits}_recipe.py"
    mod_path.write_text(code)
    spec = importlib.util.spec_from_file_location(f"decode_s{num_splits}_recipe", mod_path)
    rmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rmod)

    shared = nt.Tensor(1).shape[0]
    t = lambda shape, d: nt.Tensor(shape=shape, dtype=d, other=0)
    split_specs = (
        [t((shared, 1, 1), dt) for dt in [nt.bfloat16] * 3 + [nt.int32] * 2]
        + [t((), nt.int64), t((), nt.int64), t((shared, 7, 128), nt.float32), t((shared, 7, 1), nt.float32)]
    )
    ptr_view = lambda tens: (tens.data_ptr(), [programs, 1, 1], [0, 0, 0], tens)
    split_args = [
        ptr_view(q), ptr_view(k), ptr_view(v), ptr_view(tab), ptr_view(lens),
        pages, q.stride(0),
        (part.data_ptr(), [programs, 7, 128], [896, 128, 1], part),
        (stats.data_ptr(), [programs, 7, 1], [7, 1, 1], stats),
    ]
    const_s = {(i, j): 0 for i in range(5) for j in range(3)}
    const_s.update({(7, 2): 1, (8, 2): 1, (8, 1): 1})
    f_split, m_split = compile_and_bind(
        rmod.split_layout, rmod.split_app, split_specs, split_args, programs,
        f"mt_dec_s{num_splits}_nw{nw_split}_w{int(en_wmma)}",
        num_warps=nw_split, num_stages=1, en_wmma=en_wmma, const_strides=const_s,
    )

    merge_specs = [t((shared, 128), dt) for dt in (nt.float32, nt.float32, nt.bfloat16)]
    merge_args = [
        (part.data_ptr(), [B * 28, 128], [0, 0], part),
        (stats.data_ptr(), [B * 28, 128], [0, 0], stats),
        (out.data_ptr(), [B * 28, 128], [128, 1], out),
    ]
    f_merge, m_merge = compile_and_bind(
        rmod.merge_layout, rmod.merge_app, merge_specs, merge_args, B * 28,
        f"mt_mrg_s{num_splits}",
        block=128, num_warps=1, num_stages=1, en_wmma=False,
        const_strides={(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0, (2, 1): 1},
    )

    def run():
        f_split()
        f_merge()

    return run, {"split": m_split, "merge": m_merge}


def run_goldmine1():
    print("=== GOLDMINE 1: Split-KV Paged Decode Attention ===", flush=True)
    results = []
    # First sweep num_splits x num_warps x en_wmma on (B=1, L=702) and (B=4, L=702) to pick best configs
    sweep_summary = {}
    for B in (1, 4):
        L = 702
        torch.manual_seed(421)
        pages = (L + 255) // 256
        q = torch.randn((B, 1, 28, 128), device="musa", dtype=torch.bfloat16) * 0.25
        k, v = [torch.randn((B * pages, 256, 4, 128), device="musa", dtype=torch.bfloat16) * 0.25 for _ in range(2)]
        tab = torch.randperm(B * pages, device="musa", dtype=torch.int32).view(B, pages).contiguous()
        lens = torch.tensor([max(1, L - 17 * b) for b in range(B)], device="musa", dtype=torch.int32)
        ref_list = []
        for b in range(B):
            lval = int(lens[b])
            kt, vt = [x[tab[b].long()].reshape(-1, 4, 128)[:lval].repeat_interleave(7, 1).transpose(0, 1).cpu().float() for x in (k, v)]
            ref_list.append(F.scaled_dot_product_attention(q[b].transpose(0, 1).cpu().float(), kt, vt).transpose(0, 1))
        ref = torch.stack(ref_list).musa()
        nout = torch.empty_like(q)
        nf = native("decode", [q, k, v, lens, tab, nout])
        rtti = native_rtti("decode", [q, k, v, lens, tab, nout])
        nf(); torch.musa.synchronize()
        nat_t = timing(nf)
        print(f"[Sweep B={B} L={L}] native ({rtti[-20:]}): {nat_t['ms']:.4f} ms ({nat_t['ms']*28:.2f} ms/28L)", flush=True)
        cand = []
        for ns in (4, 8, 16):
            for nw in (1, 2, 4):
                for wmma in (True, False):
                    out = torch.full_like(q, float("nan"))
                    try:
                        fn, meta = build_decode_pair(q, k, v, tab, lens, out, ns, nw, wmma)
                        fn(); torch.musa.synchronize()
                        err = (out.float() - ref).abs().max().item()
                        t = timing(fn)
                        rec = dict(num_splits=ns, num_warps=nw, en_wmma=wmma, ms=t["ms"], ms_28l=t["ms"]*28,
                                   speedup=nat_t["ms"]/t["ms"], err=err, split_shared=meta["split"]["shared"])
                        cand.append(rec)
                        print(f"  S={ns:2d} nw={nw} wmma={str(wmma):5s}: {t['ms']:.4f}ms ({t['ms']*28:5.2f}ms/28L, {nat_t['ms']/t['ms']:6.2f}x) err={err:.6f} sh={meta['split']['shared']}B", flush=True)
                    except Exception as ex:
                        print(f"  S={ns:2d} nw={nw} wmma={str(wmma):5s}: FAIL {ex}", flush=True)
        sweep_summary[f"B{B}_L{L}"] = dict(native_ms=nat_t["ms"], native_rtti=rtti, candidates=cand)

    # Now evaluate full grid B in {1, 4} x L in {128, 702, 1024, 2048} with top configs (S=4, 8, 16 best nw/wmma)
    best_per_s = {}
    for ns in (4, 8, 16):
        c1 = [c for c in sweep_summary["B1_L702"]["candidates"] if c["num_splits"] == ns and c["err"] < 0.005]
        best = min(c1, key=lambda x: x["ms"])
        best_per_s[ns] = (best["num_warps"], best["en_wmma"])
    print("Best (nw, wmma) per num_splits:", best_per_s, flush=True)

    for B in (1, 4):
        for L in (128, 702, 1024, 2048):
            torch.manual_seed(421 + B * 10 + L)
            pages = (L + 255) // 256
            q = (torch.randn((B, 1, 36, 128), device="musa", dtype=torch.bfloat16) * 0.25)[:, :, :28, :]
            k, v = [torch.randn((B * pages, 256, 4, 128), device="musa", dtype=torch.bfloat16) * 0.25 for _ in range(2)]
            tab = torch.randperm(B * pages, device="musa", dtype=torch.int32).view(B, pages).contiguous()
            lens = torch.tensor([max(1, L - 17 * b) for b in range(B)], device="musa", dtype=torch.int32)
            def compute_ref():
                oo = []
                for b in range(B):
                    lval = int(lens[b])
                    kt, vt = [x[tab[b].long()].reshape(-1, 4, 128)[:lval].repeat_interleave(7, 1).transpose(0, 1).cpu().float() for x in (k, v)]
                    oo.append(F.scaled_dot_product_attention(q[b].transpose(0, 1).cpu().float(), kt, vt).transpose(0, 1))
                return torch.stack(oo).musa()
            ref = compute_ref()
            nout = torch.empty_like(q)
            nf = native("decode", [q, k, v, lens, tab, nout])
            nout.fill_(float("nan")); nf(); torch.musa.synchronize()
            nat_err = (nout.float() - ref).abs().max().item()
            nat_t = timing(nf)
            row = dict(batch=B, length=L, q_pitch=int(q.stride(0)),
                       native=dict(ms=nat_t["ms"], ms_28l=nat_t["ms"]*28, max_abs=nat_err, samples_ms=nat_t["samples_ms"]),
                       splits={})
            for ns in (4, 8, 16):
                nw, wmma = best_per_s[ns]
                out = torch.full_like(q, float("nan"))
                fn, meta = build_decode_pair(q, k, v, tab, lens, out, ns, nw, wmma)
                fn(); torch.musa.synchronize()
                err = (out.float() - ref).abs().max().item()
                t = timing(fn)
                # Test in-place cache_seqlens mutation!
                old = lens.clone()
                lens.copy_((lens - 19).clamp_min(1))
                out.fill_(float("nan")); fn(); torch.musa.synchronize()
                changed_err = (out.float() - compute_ref()).abs().max().item()
                lens.copy_(old)
                assert err < 0.005 and changed_err < 0.005, (B, L, ns, err, changed_err)
                row["splits"][f"S{ns}"] = dict(
                    num_splits=ns, num_warps=nw, en_wmma=wmma,
                    ms=t["ms"], ms_28l=t["ms"]*28, speedup=nat_t["ms"]/t["ms"],
                    max_abs=err, changed_len_max_abs=changed_err,
                    samples_ms=t["samples_ms"], meta=meta,
                )
            best_s = min(row["splits"].values(), key=lambda r: r["ms"])
            row["best"] = best_s
            results.append(row)
            print(f"[Decode B={B} L={L:4d}] native={nat_t['ms']:.4f}ms ({nat_t['ms']*28:6.2f}ms/28L) | "
                  f"S4={row['splits']['S4']['ms']:.4f} S8={row['splits']['S8']['ms']:.4f} S16={row['splits']['S16']['ms']:.4f} | "
                  f"best S{best_s['num_splits']}={best_s['ms']:.4f}ms ({best_s['ms_28l']:.2f}ms/28L, {best_s['speedup']:.2f}x) err={best_s['max_abs']:.6f}/{best_s['changed_len_max_abs']:.6f}", flush=True)
    return dict(sweep=sweep_summary, cases=results)


def run_goldmine2():
    print("\n=== GOLDMINE 2: Patch Convolution (packed 14x14364 & square 448x448) ===", flush=True)
    results = {}
    for tag, (n, c, h, w, oc, kh, kw) in [
        ("packed_14x14364", (10, 3, 14, 14364, 1152, 14, 14)),
        ("square_448x448", (10, 3, 448, 448, 1152, 14, 14)),
    ]:
        torch.manual_seed(421)
        x = torch.randn((n, c, h, w), device="musa", dtype=torch.bfloat16) * 0.25
        filt = torch.randn((oc, c, kh, kw), device="musa", dtype=torch.bfloat16) * 0.25
        bias = torch.randn((oc,), device="musa", dtype=torch.bfloat16) * 0.25
        oh, ow = h // kh, w // kw
        rows, inner = n * oh * ow, c * kh * kw

        # PyTorch reference
        ref = F.conv2d(x, filt, bias, stride=(kh, kw))
        pt_t = timing(lambda: F.conv2d(x, filt, bias, stride=(kh, kw)))

        # Native slot 0 (takes ~2.1s per call -> 1 warmup + 3 repeats if >500ms, or 3+9? Wait: 12*2.1s = 25s, totally fine for 3+9!)
        nout = torch.full((n, oc, oh, ow), float("nan"), device="musa", dtype=torch.bfloat16)
        nf = native("conv", [x, filt, bias, nout], slot=0, bias=True)
        nf(); torch.musa.synchronize()
        nat_err = (nout.float() - ref.float()).abs().max().item()
        nat_t = timing(nf, warmup=3, repeats=9)
        print(f"[Conv {tag}] native={nat_t['ms']:.3f}ms (err={nat_err:.5f}) | PyTorch={pt_t['ms']:.3f}ms", flush=True)

        tiles_out = {}
        for bm, bn, bk in [(64, 64, 16), (64, 64, 32), (128, 64, 16), (64, 128, 16), (128, 64, 32)]:
            code = f"""
import ninetoothed.language as ntl

def patch_layout(x, w, bias, oc, out):
    result = out.flatten(end_dim=3).permute((1, 0)).tile(({bm}, {bn}))
    patch = x.flatten(end_dim=3).flatten(start_dim=1).permute((1, 0))
    a = w.permute((1, 0)).tile(({bm}, {bk})).tile((1, -1)).expand((-1, result.shape[1]))
    a.dtype = a.dtype.squeeze(0)
    b = patch.tile(({bk}, {bn})).tile((-1, 1)).expand((result.shape[0], -1))
    b.dtype = b.dtype.squeeze(1)
    return b, a, bias.tile(({bm}, {bn})), oc, result

def conv(patch, weight, bias, oc, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    for j in range(weight.shape[0]):
        acc += ntl.dot(weight[j], patch[j])
    off = ntl.minimum(bias.offsets(0), oc - 1)
    out = acc + ntl.load(bias.source.data_ptr() + off).to(ntl.float32)[:, None]
"""
            mp = OUT / f"conv_{bm}_{bn}_{bk}_recipe.py"
            mp.write_text(code)
            spec = importlib.util.spec_from_file_location(f"conv_{bm}_{bn}_{bk}", mp)
            rmod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(rmod)

            t_spec = lambda r: nt.Tensor(r, dtype=nt.bfloat16, other=0)
            specs = [t_spec(6), t_spec(2), t_spec(2), nt.Tensor(0, dtype=nt.int64), t_spec(4)]
            out = torch.full((n, oc, oh, ow), float("nan"), device="musa", dtype=torch.bfloat16)
            patch_v = (x.data_ptr(), [n, oh, ow, c, kh, kw], [c * h * w, kh * w, kw, h * w, w, 1], x)
            filt_v = (filt.data_ptr(), [inner, oc], [1, inner], filt)
            bias_v = (bias.data_ptr(), [oc, rows], [1, 0], bias)
            dst_v = (out.data_ptr(), [n, oh, ow, oc], [oc * oh * ow, ow, 1, oh * ow], out)
            grid = ((rows + bn - 1) // bn) * ((oc + bm - 1) // bm)
            const_s = {(0, 5): 1, (1, 0): 1, (2, 0): 1, (2, 1): 0, (4, 2): 1}

            for nw in (2, 4):
                for ns in (1, 2):
                    key = f"{bm}x{bn}x{bk}_nw{nw}_ns{ns}"
                    try:
                        fn, meta = compile_and_bind(
                            rmod.patch_layout, rmod.conv, specs,
                            [patch_v, filt_v, bias_v, oc, dst_v], grid,
                            f"mt_conv_{tag}_{key}",
                            block=256, num_warps=nw, num_stages=ns, en_wmma=True,
                            const_strides=const_s, aligned_inputs=[0, 1, 2, 4],
                        )
                        out.fill_(float("nan")); fn(); torch.musa.synchronize()
                        err = (out.float() - ref.float()).abs().max().item()
                        t = timing(fn)
                        rec = dict(ms=t["ms"], speedup=nat_t["ms"]/t["ms"], max_abs=err,
                                   samples_ms=t["samples_ms"], meta=meta)
                        tiles_out[key] = rec
                        print(f"  {key:18s}: {t['ms']:6.3f}ms ({nat_t['ms']/t['ms']:7.2f}x) err={err:.5f} sh={meta['shared']}B", flush=True)
                    except Exception as ex:
                        tiles_out[key] = dict(error=str(ex)[:200])
                        print(f"  {key:18s}: FAIL {str(ex).splitlines()[0][:100]}", flush=True)

        valid = {k: v for k, v in tiles_out.items() if "ms" in v and v["max_abs"] <= 0.0625}
        best_k = min(valid, key=lambda k: valid[k]["ms"])
        results[tag] = dict(
            shape=[n, c, h, w], out_shape=[n, oc, oh, ow],
            native=dict(ms=nat_t["ms"], max_abs=nat_err, samples_ms=nat_t["samples_ms"]),
            pytorch=dict(ms=pt_t["ms"], samples_ms=pt_t["samples_ms"]),
            best_key=best_k, best=valid[best_k], tiles=tiles_out,
        )
        print(f"  >>> Best [{tag}]: {best_k} = {valid[best_k]['ms']:.3f}ms ({valid[best_k]['speedup']:.2f}x vs native)", flush=True)
    return results


if __name__ == "__main__":
    with torch.inference_mode():
        g1 = run_goldmine1()
        (OUT / "gold1_decode.json").write_text(json.dumps(g1, indent=2, allow_nan=False) + "\n")
        g2 = run_goldmine2()
        (OUT / "gold2_conv.json").write_text(json.dumps(g2, indent=2, allow_nan=False) + "\n")
    print("GOLDMINES 1 & 2 COMPLETE!")
