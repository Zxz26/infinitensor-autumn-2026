"""Goldmine 4 (Add 1D vs 2D) & Goldmine 5 (RMSNorm, RoPE, SiluAndMul, LayerNorm, Gelu) on MTT S4000."""
from functools import partial
import importlib.util
import json
import torch
import torch.nn.functional as F
import ninetoothed as nt
import ninetoothed.language as ntl

from stage2_common import OUT, compile_and_bind, native, timing


def _write_and_load(name, code):
    p = OUT / f"{name}_recipe.py"
    p.write_text(code)
    spec = importlib.util.spec_from_file_location(f"rec_{name}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_goldmine4():
    print("=== GOLDMINE 4: Add (1D flat_tiles vs 2D tile=(1, B)) ===", flush=True)
    results = []
    for tag, m, n, is_broadcast in [
        ("broadcast_10260x4304", 10260, 4304, True),
        ("residual_10260x1152", 10260, 1152, False),
        ("decode_res_1x3584", 1, 3584, False),
    ]:
        torch.manual_seed(421)
        x = torch.randn((m, n), device="musa", dtype=torch.bfloat16) * 0.25
        y = (torch.randn((n,), device="musa", dtype=torch.bfloat16) * 0.25) if is_broadcast else (
            torch.randn((m, n), device="musa", dtype=torch.bfloat16) * 0.25
        )
        ref = x + y
        pt_t = timing(lambda: x + y)

        nout = torch.full((m, n), float("nan"), device="musa", dtype=torch.bfloat16)
        nf = native("add", [x, y, nout], slot=0)
        nf(); torch.musa.synchronize()
        nat_err = (nout.float() - ref.float()).abs().max().item()
        nat_t = timing(nf)
        print(f"[Add {tag}] native={nat_t['ms']:.4f}ms | PyTorch={pt_t['ms']:.4f}ms", flush=True)

        cands = {}
        out = torch.full((m, n), float("nan"), device="musa", dtype=torch.bfloat16)

        # 2D tile=(1, blk)
        for blk in (1024, 2048, 4096):
            rmod = _write_and_load(f"add2d_{blk}", f"""
def layout(x, y, out):
    return x.tile((1, {blk})), y.tile((1, {blk})), out.tile((1, {blk}))
def app(x, y, out):
    out = x + y
""")
            t2 = lambda: nt.Tensor(2, dtype=nt.bfloat16, other=0)
            xv = (x.data_ptr(), [m, n], [n, 1], x)
            yv = (y.data_ptr(), [m, n], [0 if is_broadcast else n, 1], y)
            ov = (out.data_ptr(), [m, n], [n, 1], out)
            cs = {(0, 1): 1, (1, 1): 1, (2, 1): 1}
            if is_broadcast:
                cs[(1, 0)] = 0
            grid = m * ((n + blk - 1) // blk)
            div = {(0, "sizes", 1): 16, (1, "sizes", 1): 16, (2, "sizes", 1): 16,
                   (0, "strides", 0): 16, (2, "strides", 0): 16}
            if not is_broadcast:
                div[(1, "strides", 0)] = 16
            for nw in (1, 2, 4):
                key = f"2d_1x{blk}_nw{nw}"
                fn, meta = compile_and_bind(
                    rmod.layout, rmod.app, [t2(), t2(), t2()], [xv, yv, ov], grid,
                    f"mt_add_{tag}_{key}", block=blk, num_warps=nw, num_stages=1,
                    const_strides=cs, aligned_inputs=[0, 1, 2], divisible_by=div,
                )
                out.fill_(float("nan")); fn(); torch.musa.synchronize()
                err = (out.float() - ref.float()).abs().max().item()
                assert err == 0.0, (tag, key, err)
                t = timing(fn)
                cands[key] = dict(ms=t["ms"], speedup=nat_t["ms"]/t["ms"], max_abs=err, samples_ms=t["samples_ms"], meta=meta)
                print(f"  {key:18s}: {t['ms']:.4f}ms ({nat_t['ms']/t['ms']:5.2f}x) err={err:.5f}", flush=True)

        # 1D flat_tiles
        for blk in (1024, 2048, 4096):
            if is_broadcast:
                rmod = _write_and_load(f"add1d_bc_{blk}", f"""
def layout(x, y, out):
    return x.flatten().tile(({blk},)), y.flatten().tile(({blk},)), out.flatten().tile(({blk},))
def app(x, y, out):
    out = x + y
""")
                t2 = lambda: nt.Tensor(2, dtype=nt.bfloat16, other=0)
                specs = [t2(), t2(), t2()]
                xv = (x.data_ptr(), [m, n], [n, 1], x)
                yv = (y.data_ptr(), [m, n], [0, 1], y)
                ov = (out.data_ptr(), [m, n], [n, 1], out)
                cs = {(0, 1): 1, (1, 0): 0, (1, 1): 1, (2, 1): 1}
                div = {(0, "sizes", 1): 16, (1, "sizes", 1): 16, (2, "sizes", 1): 16,
                       (0, "strides", 0): 16, (2, "strides", 0): 16}
            else:
                rmod = _write_and_load(f"add1d_fl_{blk}", f"""
def layout(x, y, out):
    return x.tile(({blk},)), y.tile(({blk},)), out.tile(({blk},))
def app(x, y, out):
    out = x + y
""")
                t1 = lambda: nt.Tensor(1, dtype=nt.bfloat16, other=0)
                specs = [t1(), t1(), t1()]
                xv = (x.data_ptr(), [m * n], [1], x)
                yv = (y.data_ptr(), [m * n], [1], y)
                ov = (out.data_ptr(), [m * n], [1], out)
                cs = {(0, 0): 1, (1, 0): 1, (2, 0): 1}
                div = {(0, "sizes", 0): 16, (1, "sizes", 0): 16, (2, "sizes", 0): 16}
            grid = (m * n + blk - 1) // blk
            for nw in (1, 2, 4):
                key = f"1d_{blk}_nw{nw}"
                fn, meta = compile_and_bind(
                    rmod.layout, rmod.app, specs, [xv, yv, ov], grid,
                    f"mt_add_{tag}_{key}", block=blk, num_warps=nw, num_stages=1,
                    const_strides=cs, aligned_inputs=[0, 1, 2], divisible_by=div,
                )
                out.fill_(float("nan")); fn(); torch.musa.synchronize()
                err = (out.float() - ref.float()).abs().max().item()
                assert err == 0.0, (tag, key, err)
                t = timing(fn)
                cands[key] = dict(ms=t["ms"], speedup=nat_t["ms"]/t["ms"], max_abs=err, samples_ms=t["samples_ms"], meta=meta)
                print(f"  {key:18s}: {t['ms']:.4f}ms ({nat_t['ms']/t['ms']:5.2f}x) err={err:.5f}", flush=True)

        best_k = min(cands, key=lambda k: cands[k]["ms"])
        best_2d = min((k for k in cands if k.startswith("2d_")), key=lambda k: cands[k]["ms"])
        best_1d = min((k for k in cands if k.startswith("1d_")), key=lambda k: cands[k]["ms"])
        print(f"  >>> Best [{tag}]: {best_k}={cands[best_k]['ms']:.4f}ms ({cands[best_k]['speedup']:.2f}x) | "
              f"best2D={best_2d}({cands[best_2d]['ms']:.4f}) vs best1D={best_1d}({cands[best_1d]['ms']:.4f})", flush=True)
        results.append(dict(
            name=tag, shape=[m, n], broadcast=is_broadcast,
            native=dict(ms=nat_t["ms"], max_abs=nat_err, samples_ms=nat_t["samples_ms"]),
            pytorch=dict(ms=pt_t["ms"], samples_ms=pt_t["samples_ms"]),
            best_key=best_k, best=cands[best_k],
            best_2d_key=best_2d, best_2d=cands[best_2d],
            best_1d_key=best_1d, best_1d=cands[best_1d],
            candidates=cands,
        ))
    return results


def run_goldmine5():
    print("\n=== GOLDMINE 5: High-Frequency Vector & Reduction Operators ===", flush=True)
    out_all = {}

    # 5.1 FusedAddRmsNorm [1, 3584], [4, 3584], [702, 3584] (in-place semantics!)
    print("--- 5.1 FusedAddRmsNorm ---", flush=True)
    rms_rows = []
    rmod_rms = _write_and_load("rms3584", """
import ninetoothed.language as ntl
def layout(x, residual, weight, width, eps, out, summed):
    return (x.tile((1, 4096)), residual.tile((1, 4096)), weight.tile((1, 4096)),
            width, eps, out.tile((1, 4096)), summed.tile((1, 4096)))
def app(x, residual, weight, width, eps, out, summed):
    r = (x.to(ntl.float32) + residual.to(ntl.float32)).to(ntl.bfloat16)
    a = r.to(ntl.float32)
    inv = ntl.rsqrt(ntl.sum(a * a, axis=1) / width + eps)
    out = a * inv[:, None] * weight.to(ntl.float32)
    summed = r
""")
    for m in (1, 4, 702):
        torch.manual_seed(421)
        n = 3584
        x0 = torch.randn((1, m, n), device="musa", dtype=torch.bfloat16) * 0.25
        r0 = torch.randn((1, m, n), device="musa", dtype=torch.bfloat16) * 0.25
        w = torch.randn((n,), device="musa", dtype=torch.bfloat16) * 0.25
        x_nat, r_nat = x0.clone(), r0.clone()
        x_nt, r_nt = x0.clone(), r0.clone()
        summed_ref = x0 + r0
        out_ref = F.rms_norm(summed_ref.float(), (n,), w.float(), 1e-6).to(torch.bfloat16)

        nf = native("rms", [x_nat, r_nat, w], slot=0)
        nf(); torch.musa.synchronize()
        nat_err_out = (x_nat.float() - out_ref.float()).abs().max().item()
        nat_err_res = (r_nat.float() - summed_ref.float()).abs().max().item()
        nat_t = timing(nf, reset=lambda: (x_nat.copy_(x0), r_nat.copy_(r0)))

        t2 = lambda: nt.Tensor(2, dtype=nt.bfloat16, other=0)
        specs = [t2(), t2(), t2(), nt.Tensor(0, dtype=nt.int64), nt.Tensor(0, dtype=nt.float32), t2(), t2()]
        xv = (x_nt.data_ptr(), [m, n], [n, 1], x_nt)
        rv = (r_nt.data_ptr(), [m, n], [n, 1], r_nt)
        wv = (w.data_ptr(), [m, n], [0, 1], w)
        cs = {(0, 1): 1, (1, 1): 1, (2, 0): 0, (2, 1): 1, (5, 1): 1, (6, 1): 1}
        cands = {}
        for nw in (1, 2, 4):
            fn, meta = compile_and_bind(
                rmod_rms.layout, rmod_rms.app, specs, [xv, rv, wv, n, 1e-6, xv, rv], m,
                f"mt_rms_m{m}_nw{nw}", block=4096, num_warps=nw, num_stages=1,
                const_strides=cs, aligned_inputs=[0, 1, 2, 5, 6],
            )
            x_nt.copy_(x0); r_nt.copy_(r0); fn(); torch.musa.synchronize()
            eo = (x_nt.float() - out_ref.float()).abs().max().item()
            er = (r_nt.float() - summed_ref.float()).abs().max().item()
            assert er == 0.0 and eo <= 0.016, (m, nw, eo, er)
            t = timing(fn, reset=lambda: (x_nt.copy_(x0), r_nt.copy_(r0)))
            cands[f"nw{nw}"] = dict(ms=t["ms"], speedup=nat_t["ms"]/t["ms"], max_abs=eo, res_max_abs=er, samples_ms=t["samples_ms"], meta=meta)
        bk = min(cands, key=lambda k: cands[k]["ms"])
        print(f"  RMS [{m:3d},3584]: native={nat_t['ms']:.4f}ms | best {bk}={cands[bk]['ms']:.4f}ms ({cands[bk]['speedup']:.2f}x) err={cands[bk]['max_abs']:.5f} res_err={cands[bk]['res_max_abs']:.5f}", flush=True)
        rms_rows.append(dict(shape=[m, n], native=dict(ms=nat_t["ms"], max_abs=nat_err_out, res_max_abs=nat_err_res),
                             best_key=bk, best=cands[bk], candidates=cands))
    out_all["fused_add_rms_norm"] = rms_rows

    # 5.2 RotaryEmbedding (3D dynamic token_stride packed QKV single-launch!)
    print("--- 5.2 RotaryEmbedding (3D dynamic stride, packed QKV 4608) ---", flush=True)
    rope_rows = []
    rmod_rope = _write_and_load("rope3d", """
import ninetoothed.language as ntl
def layout(a, b, cache, pos, h, out1, out2):
    def tiled(t):
        z = t.tile((1, 1, 64))
        z.dtype = z.dtype.squeeze((0, 1))
        return z
    return tiled(a), tiled(b), tiled(cache), tiled(pos), h, tiled(out1), tiled(out2)
def app(a, b, cache, pos, heads, out1, out2):
    token = ntl.program_id(0) // heads
    p = ntl.load(pos.source.data_ptr() + token)
    j = ntl.arange(0, 64)
    c = ntl.load(cache.source.data_ptr() + p * 128 + j).to(ntl.float32)
    s = ntl.load(cache.source.data_ptr() + p * 128 + j + 64).to(ntl.float32)
    x = a.to(ntl.float32)
    y = b.to(ntl.float32)
    out1 = x * c - y * s
    out2 = y * c + x * s
""")
    for B in (1, 4):
        for heads_mode in ("packed_28p4", "packed_32"):
            torch.manual_seed(421 + B)
            pos = torch.randperm(B + 11, device="musa", dtype=torch.int64)[:B].contiguous()
            cache = torch.randn((B + 11, 128), device="musa", dtype=torch.bfloat16) * 0.25
            qkv0 = torch.randn((B, 36, 128), device="musa", dtype=torch.bfloat16) * 0.25
            qkv_nat = qkv0.clone()
            qkv_nt = qkv0.clone()
            v_orig = qkv0[:, 32:, :].clone()

            c, s_ = cache[pos].float().unsqueeze(1).chunk(2, -1)
            def rot_ref(t):
                x1, x2 = t.float().chunk(2, -1)
                return torch.cat([x1 * c - x2 * s_, x2 * c + x1 * s_], -1).to(torch.bfloat16)
            ref_qk = rot_ref(qkv0[:, :32, :])

            if heads_mode == "packed_32":
                q_nat = qkv_nat[:, :32, :]
                nf = native("rope", [pos, q_nat, qkv_nat[:, 28:32, :], cache], slot=0)
            else:
                q_nat, k_nat = qkv_nat[:, :28, :], qkv_nat[:, 28:32, :]
                nf = native("rope", [pos, q_nat, k_nat, cache], slot=0)
            nf(); torch.musa.synchronize()
            nat_err = (qkv_nat[:, :32, :].float() - ref_qk.float()).abs().max().item()
            nat_t = timing(nf, reset=lambda: qkv_nat.copy_(qkv0))

            # Single-launch 3D fused Q+K (32 heads, pitch=4608)
            tokens_sym = nt.Tensor(1).shape[0]
            heads_sym = nt.Tensor(1).shape[0]
            t3 = lambda dt: nt.Tensor(shape=(tokens_sym, heads_sym, 64), dtype=dt, other=0)
            specs = [t3(nt.bfloat16), t3(nt.bfloat16), t3(nt.bfloat16), t3(nt.int64),
                     nt.Tensor(0, dtype=nt.int64), t3(nt.bfloat16), t3(nt.bfloat16)]
            pitch = qkv_nt.stride(0)
            av = (qkv_nt.data_ptr(), [B, 32, 64], [pitch, 128, 1], qkv_nt)
            bv = (qkv_nt.data_ptr() + 64 * 2, [B, 32, 64], [pitch, 128, 1], qkv_nt)
            cv = (cache.data_ptr(), [B, 32, 64], [0, 0, 0], cache)
            pv = (pos.data_ptr(), [B, 32, 64], [0, 0, 0], pos)
            cands = {}
            for nw in (1, 2):
                fn, meta = compile_and_bind(
                    rmod_rope.layout, rmod_rope.app, specs, [av, bv, cv, pv, 32, av, bv], B * 32,
                    f"mt_rope_b{B}_{heads_mode}_nw{nw}", block=64, num_warps=nw, num_stages=1,
                    const_strides={(i, 2): 1 for i in (0, 1, 5, 6)},
                    constexpr_params={(i, "strides", 1): 128 for i in (0, 1, 5, 6)},
                )
                qkv_nt.copy_(qkv0); fn(); torch.musa.synchronize()
                err = (qkv_nt[:, :32, :].float() - ref_qk.float()).abs().max().item()
                assert torch.equal(qkv_nt[:, 32:, :], v_orig), "V slice corrupted!"
                assert err <= 0.008, (B, heads_mode, nw, err)
                t = timing(fn, reset=lambda: qkv_nt.copy_(qkv0))
                cands[f"nw{nw}"] = dict(ms=t["ms"], speedup=nat_t["ms"]/t["ms"], max_abs=err, v_untouched=True, samples_ms=t["samples_ms"], meta=meta)
            bk = min(cands, key=lambda k: cands[k]["ms"])
            print(f"  RoPE B={B} {heads_mode:11s} (pitch={pitch}): native={nat_t['ms']:.4f}ms | best {bk}={cands[bk]['ms']:.4f}ms ({cands[bk]['speedup']:.2f}x) err={cands[bk]['max_abs']:.5f}", flush=True)
            rope_rows.append(dict(batch=B, mode=heads_mode, pitch=int(pitch),
                                  native=dict(ms=nat_t["ms"], max_abs=nat_err),
                                  best_key=bk, best=cands[bk], candidates=cands))
    out_all["rotary_embedding"] = rope_rows

    # 5.3 SiluAndMul [1, 18944], [4, 18944], [702, 18944]
    print("--- 5.3 SiluAndMul ---", flush=True)
    silu_rows = []
    for m in (1, 4, 702):
        torch.manual_seed(421)
        n = 18944
        x = torch.randn((1, m, 2 * n), device="musa", dtype=torch.bfloat16) * 0.25
        a_ref, b_ref = x.float().chunk(2, -1)
        ref = (F.silu(a_ref) * b_ref).to(torch.bfloat16)
        nout = torch.full((1, m, n), float("nan"), device="musa", dtype=torch.bfloat16)
        nf = native("silu", [x, nout], slot=0)
        nf(); torch.musa.synchronize()
        nat_err = (nout.float() - ref.float()).abs().max().item()
        nat_t = timing(nf)

        out = torch.full((1, m, n), float("nan"), device="musa", dtype=torch.bfloat16)
        cands = {}
        for blk in (512, 1024, 2048):
            rmod = _write_and_load(f"silu_{blk}", f"""
import ninetoothed.language as ntl
def layout(x, gate, out):
    return x.tile((1, {blk})), gate.tile((1, {blk})), out.tile((1, {blk}))
def app(x, gate, out):
    a = x.to(ntl.float32)
    out = (a / (1.0 + ntl.exp(-a))) * gate.to(ntl.float32)
""")
            t2 = lambda: nt.Tensor(2, dtype=nt.bfloat16, other=0)
            xv = (x.data_ptr(), [m, n], [2 * n, 1], x)
            gv = (x.data_ptr() + n * 2, [m, n], [2 * n, 1], x)
            ov = (out.data_ptr(), [m, n], [n, 1], out)
            grid = m * ((n + blk - 1) // blk)
            for nw in (1, 2, 4):
                key = f"b{blk}_nw{nw}"
                fn, meta = compile_and_bind(
                    rmod.layout, rmod.app, [t2(), t2(), t2()], [xv, gv, ov], grid,
                    f"mt_silu_m{m}_{key}", block=blk, num_warps=nw, num_stages=1,
                    const_strides={(0, 1): 1, (1, 1): 1, (2, 1): 1},
                    aligned_inputs=[0, 1, 2],
                )
                out.fill_(float("nan")); fn(); torch.musa.synchronize()
                err = (out.float() - ref.float()).abs().max().item()
                assert err <= 0.008, (m, key, err)
                t = timing(fn)
                cands[key] = dict(ms=t["ms"], speedup=nat_t["ms"]/t["ms"], max_abs=err, samples_ms=t["samples_ms"], meta=meta)
        bk = min(cands, key=lambda k: cands[k]["ms"])
        print(f"  SiluAndMul [{m:3d},18944]: native={nat_t['ms']:.4f}ms | best {bk}={cands[bk]['ms']:.4f}ms ({cands[bk]['speedup']:.2f}x) err={cands[bk]['max_abs']:.5f}", flush=True)
        silu_rows.append(dict(shape=[m, n], native=dict(ms=nat_t["ms"], max_abs=nat_err),
                              best_key=bk, best=cands[bk], candidates=cands))
    out_all["silu_and_mul"] = silu_rows

    # 5.4 LayerNorm [10260, 1152] & [64, 3584]
    print("--- 5.4 LayerNorm ---", flush=True)
    ln_rows = []
    for m, n, blk in [(10260, 1152, 2048), (64, 3584, 4096)]:
        torch.manual_seed(421)
        x = torch.randn((m, n), device="musa", dtype=torch.bfloat16) * 0.25
        w = torch.randn((n,), device="musa", dtype=torch.bfloat16) * 0.25
        b = torch.randn((n,), device="musa", dtype=torch.bfloat16) * 0.25
        ref = F.layer_norm(x.float(), (n,), w.float(), b.float(), 1e-5).to(torch.bfloat16)
        nout = torch.full((m, n), float("nan"), device="musa", dtype=torch.bfloat16)
        nf = native("layer", [x, w, b, nout], slot=0)
        nf(); torch.musa.synchronize()
        nat_err = (nout.float() - ref.float()).abs().max().item()
        nat_t = timing(nf)

        rmod = _write_and_load(f"ln_{blk}", f"""
import ninetoothed.language as ntl
def layout(x, weight, bias, width, eps, out):
    return (x.tile((1, {blk})), weight.tile((1, {blk})), bias.tile((1, {blk})),
            width, eps, out.tile((1, {blk})))
def app(x, weight, bias, width, eps, out):
    a = x.to(ntl.float32)
    avg = ntl.sum(a, axis=1) / width
    delta = a - avg[:, None]
    valid = ntl.arange(0, {blk}) < width
    var = ntl.sum(ntl.where(valid, delta * delta, 0.0), axis=1) / width
    out = delta * ntl.rsqrt(var + eps)[:, None] * weight.to(ntl.float32) + bias.to(ntl.float32)
""")
        out = torch.full((m, n), float("nan"), device="musa", dtype=torch.bfloat16)
        t2 = lambda: nt.Tensor(2, dtype=nt.bfloat16, other=0)
        specs = [t2(), t2(), t2(), nt.Tensor(0, dtype=nt.int64), nt.Tensor(0, dtype=nt.float32), t2()]
        xv = (x.data_ptr(), [m, n], [n, 1], x)
        wv = (w.data_ptr(), [m, n], [0, 1], w)
        bv = (b.data_ptr(), [m, n], [0, 1], b)
        ov = (out.data_ptr(), [m, n], [n, 1], out)
        cs = {(0, 1): 1, (1, 0): 0, (1, 1): 1, (2, 0): 0, (2, 1): 1, (5, 1): 1}
        cands = {}
        for nw in (1, 2, 4):
            fn, meta = compile_and_bind(
                rmod.layout, rmod.app, specs, [xv, wv, bv, n, 1e-5, ov], m,
                f"mt_ln_{m}x{n}_nw{nw}", block=blk, num_warps=nw, num_stages=1,
                const_strides=cs, aligned_inputs=[0, 1, 2, 5],
            )
            out.fill_(float("nan")); fn(); torch.musa.synchronize()
            err = (out.float() - ref.float()).abs().max().item()
            assert err <= 0.016, (m, n, nw, err)
            t = timing(fn)
            cands[f"nw{nw}"] = dict(ms=t["ms"], speedup=nat_t["ms"]/t["ms"], max_abs=err, samples_ms=t["samples_ms"], meta=meta)
        bk = min(cands, key=lambda k: cands[k]["ms"])
        print(f"  LayerNorm [{m:5d},{n:4d}]: native={nat_t['ms']:.4f}ms | best {bk}={cands[bk]['ms']:.4f}ms ({cands[bk]['speedup']:.2f}x) err={cands[bk]['max_abs']:.5f}", flush=True)
        ln_rows.append(dict(shape=[m, n], native=dict(ms=nat_t["ms"], max_abs=nat_err),
                            best_key=bk, best=cands[bk], candidates=cands))
    out_all["layer_norm"] = ln_rows

    # 5.5 Gelu (none) [10260, 4304]
    print("--- 5.5 Gelu (none) ---", flush=True)
    torch.manual_seed(421)
    m, n = 10260, 4304
    x = torch.randn((m, n), device="musa", dtype=torch.bfloat16) * 0.25
    ref = F.gelu(x.float(), approximate="none").to(torch.bfloat16)
    nout = torch.full((m, n), float("nan"), device="musa", dtype=torch.bfloat16)
    nf = native("gelu", [x, nout], slot=0, mode="none")
    nf(); torch.musa.synchronize()
    nat_err = (nout.float() - ref.float()).abs().max().item()
    nat_t = timing(nf)

    out = torch.full((m, n), float("nan"), device="musa", dtype=torch.bfloat16)
    cands = {}
    for blk in (1024, 2048, 4096):
        rmod = _write_and_load(f"gelu_{blk}", f"""
import ninetoothed.language as ntl
def layout(x, out):
    return x.tile(({blk},)), out.tile(({blk},))
def app(x, out):
    a = x.to(ntl.float32)
    out = (a * 0.5) * (1.0 + ntl.erf(a * 0.7071067811865475))
""")
        t1 = lambda: nt.Tensor(1, dtype=nt.bfloat16, other=0)
        xv = (x.data_ptr(), [m * n], [1], x)
        ov = (out.data_ptr(), [m * n], [1], out)
        grid = (m * n + blk - 1) // blk
        for nw in (1, 2, 4):
            key = f"b{blk}_nw{nw}"
            fn, meta = compile_and_bind(
                rmod.layout, rmod.app, [t1(), t1()], [xv, ov], grid,
                f"mt_gelu_{key}", block=blk, num_warps=nw, num_stages=1,
                const_strides={(0, 0): 1, (1, 0): 1}, aligned_inputs=[0, 1],
            )
            out.fill_(float("nan")); fn(); torch.musa.synchronize()
            err = (out.float() - ref.float()).abs().max().item()
            assert err <= 0.008, (key, err)
            t = timing(fn)
            cands[key] = dict(ms=t["ms"], speedup=nat_t["ms"]/t["ms"], max_abs=err, samples_ms=t["samples_ms"], meta=meta)
    bk = min(cands, key=lambda k: cands[k]["ms"])
    print(f"  Gelu none [10260,4304]: native={nat_t['ms']:.4f}ms | best {bk}={cands[bk]['ms']:.4f}ms ({cands[bk]['speedup']:.2f}x) err={cands[bk]['max_abs']:.5f}", flush=True)
    out_all["gelu_none"] = [dict(shape=[m, n], mode="none", native=dict(ms=nat_t["ms"], max_abs=nat_err),
                                 best_key=bk, best=cands[bk], candidates=cands)]
    return out_all


if __name__ == "__main__":
    with torch.inference_mode():
        g4 = run_goldmine4()
        (OUT / "gold4_add.json").write_text(json.dumps(g4, indent=2, allow_nan=False) + "\n")
        g5 = run_goldmine5()
        (OUT / "gold5_vec_red.json").write_text(json.dumps(g5, indent=2, allow_nan=False) + "\n")
    print("GOLDMINES 4 & 5 COMPLETE!")
