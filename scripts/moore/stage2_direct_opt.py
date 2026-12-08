"""Direct-pointer vectorized prototypes for Add broadcast, SiluAndMul [702], and hoisted-index Conv."""
import importlib.util
import json
import torch
import torch.nn.functional as F
import ninetoothed as nt
from stage2_common import OUT, compile_and_bind, native, timing


def load_rec(name, code):
    p = OUT / f"{name}.py"
    p.write_text(code)
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    with torch.inference_mode():
        # A. Direct-row vectorized Add broadcast [10260, 4304]
        m, n = 10260, 4304
        torch.manual_seed(421)
        x = torch.randn((m, n), device="musa", dtype=torch.bfloat16) * 0.25
        y = torch.randn((n,), device="musa", dtype=torch.bfloat16) * 0.25
        ref = x + y
        out = torch.empty_like(x)
        nout = torch.empty_like(x)
        nat_ms = timing(native("add", [x, y, nout], slot=0))["ms"]
        best_add = None
        for blk in (512, 1024, 2048, 4096):
            rm = load_rec(f"add_dir_{blk}", f"""
import ninetoothed.language as ntl
def layout(x, y, n_col, out):
    return x.tile((1, {blk})), y.tile((1, {blk})), n_col, out.tile((1, {blk}))
def app(x, y, n_col, out):
    pid = ntl.program_id(0)
    tiles_per_row = (n_col + {blk - 1}) // {blk}
    row = pid // tiles_per_row
    col = (pid % tiles_per_row) * {blk} + ntl.arange(0, {blk})
    safe_col = ntl.minimum(col, n_col - 1)
    xv = ntl.load(x.source.data_ptr() + row * n_col + safe_col)
    yv = ntl.load(y.source.data_ptr() + safe_col)
    out = (xv + yv)[None, :]
""")
            t2 = lambda: nt.Tensor(2, dtype=nt.bfloat16, other=0)
            specs = [t2(), t2(), nt.Tensor(0, dtype=nt.int64), t2()]
            xv = (x.data_ptr(), [m, n], [0, 0], x)
            yv = (y.data_ptr(), [m, n], [0, 0], y)
            ov = (out.data_ptr(), [m, n], [n, 1], out)
            grid = m * ((n + blk - 1) // blk)
            for nw in (1, 2, 4):
                fn, meta = compile_and_bind(
                    rm.layout, rm.app, specs, [xv, yv, n, ov], grid,
                    f"mt_add_dir_{blk}_nw{nw}", block=blk, num_warps=nw, num_stages=1,
                    const_strides={(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0, (3, 1): 1},
                    aligned_inputs=[0, 1, 3], divisible_by={(3, "sizes", 1): 16, (3, "strides", 0): 16},
                )
                out.fill_(float("nan")); fn(); torch.musa.synchronize()
                err = (out.float() - ref.float()).abs().max().item()
                assert err == 0.0
                t = timing(fn)
                if best_add is None or t["ms"] < best_add["ms"]:
                    best_add = dict(key=f"direct_2d_{blk}_nw{nw}", ms=t["ms"], speedup=nat_ms / t["ms"],
                                    max_abs=err, samples_ms=t["samples_ms"], meta=meta)

        # B. Direct-row vectorized SiluAndMul [702, 18944]
        m, n = 702, 18944
        torch.manual_seed(421)
        x = torch.randn((1, m, 2 * n), device="musa", dtype=torch.bfloat16) * 0.25
        a_r, b_r = x.float().chunk(2, -1)
        ref = (F.silu(a_r) * b_r).to(torch.bfloat16)
        out = torch.empty((1, m, n), device="musa", dtype=torch.bfloat16)
        nout = torch.empty_like(out)
        nat_ms = timing(native("silu", [x, nout], slot=0))["ms"]
        best_silu = None
        for blk in (512, 1024, 2048):
            rm = load_rec(f"silu_dir_{blk}", f"""
import ninetoothed.language as ntl
def layout(x, n_col, out):
    return x.tile((1, {blk})), n_col, out.tile((1, {blk}))
def app(x, n_col, out):
    pid = ntl.program_id(0)
    tiles_per_row = (n_col + {blk - 1}) // {blk}
    row = pid // tiles_per_row
    col = (pid % tiles_per_row) * {blk} + ntl.arange(0, {blk})
    safe_col = ntl.minimum(col, n_col - 1)
    base = x.source.data_ptr() + row * (2 * n_col)
    a = ntl.load(base + safe_col).to(ntl.float32)
    g = ntl.load(base + n_col + safe_col).to(ntl.float32)
    out = ((a / (1.0 + ntl.exp(-a))) * g)[None, :]
""")
            t2 = lambda: nt.Tensor(2, dtype=nt.bfloat16, other=0)
            specs = [t2(), nt.Tensor(0, dtype=nt.int64), t2()]
            xv = (x.data_ptr(), [m, n], [0, 0], x)
            ov = (out.data_ptr(), [m, n], [n, 1], out)
            grid = m * ((n + blk - 1) // blk)
            for nw in (1, 2, 4):
                fn, meta = compile_and_bind(
                    rm.layout, rm.app, specs, [xv, n, ov], grid,
                    f"mt_silu_dir_{blk}_nw{nw}", block=blk, num_warps=nw, num_stages=1,
                    const_strides={(0, 0): 0, (0, 1): 0, (2, 1): 1},
                    aligned_inputs=[0, 2], divisible_by={(2, "sizes", 1): 16, (2, "strides", 0): 16},
                )
                out.fill_(float("nan")); fn(); torch.musa.synchronize()
                err = (out.float() - ref.float()).abs().max().item()
                assert err <= 0.008
                t = timing(fn)
                if best_silu is None or t["ms"] < best_silu["ms"]:
                    best_silu = dict(key=f"direct_silu_{blk}_nw{nw}", ms=t["ms"], speedup=nat_ms / t["ms"],
                                     max_abs=err, samples_ms=t["samples_ms"], meta=meta)

        # C. Direct-index Conv
        conv_dir_res = {}
        for tag, (N, C, H, W, OC, KH, KW) in [
            ("packed_14x14364", (10, 3, 14, 14364, 1152, 14, 14)),
            ("square_448x448", (10, 3, 448, 448, 1152, 14, 14)),
        ]:
            torch.manual_seed(421)
            x = torch.randn((N, C, H, W), device="musa", dtype=torch.bfloat16) * 0.25
            filt = torch.randn((OC, C, KH, KW), device="musa", dtype=torch.bfloat16) * 0.25
            bias = torch.randn((OC,), device="musa", dtype=torch.bfloat16) * 0.25
            OH, OW = H // KH, W // KW
            ROWS, K = N * OH * OW, C * KH * KW
            ref = F.conv2d(x, filt, bias, stride=(KH, KW))
            out = torch.empty((N, OC, OH, OW), device="musa", dtype=torch.bfloat16)
            best_c = None
            for bm, bn, bk in [(128, 64, 32), (128, 128, 32), (64, 128, 32)]:
                rm = load_rec(f"conv_dir_{bm}_{bn}_{bk}", f"""
import ninetoothed.language as ntl
def layout(x, w, bias, oc, rows, oh, ow, width, kh, kw, out):
    result = out.flatten(end_dim=3).permute((1, 0)).tile(({bm}, {bn}))
    return x.tile((1, 1)), w.tile((1, 1)), bias.tile((1, 1)), oc, rows, oh, ow, width, kh, kw, result
def app(x, w, bias, oc, rows, oh, ow, width, kh, kw, out):
    pid = ntl.program_id(0)
    n_tiles = (rows + {bn - 1}) // {bn}
    pm = pid // n_tiles
    pn = pid % n_tiles
    rm = pm * {bm} + ntl.arange(0, {bm})
    rn = pn * {bn} + ntl.arange(0, {bn})
    safe_m = ntl.minimum(rm, oc - 1)
    safe_n = ntl.minimum(rn, rows - 1)
    ohw = oh * ow
    img_idx = safe_n // ohw
    rem = safe_n % ohw
    py = rem // ow
    px = rem % ow
    h = oh * kh
    patch_base = img_idx * (3 * h * width) + py * (kh * width) + px * kw
    inner = 3 * kh * kw
    hw = h * width
    khkw = kh * kw
    acc = ntl.zeros(({bm}, {bn}), dtype=ntl.float32)
    ks = ntl.arange(0, {bk})
    steps = (inner + {bk - 1}) // {bk}
    for j in range(0, steps):
        k = j * {bk} + ks
        k_ok = k < inner
        safe_k = ntl.minimum(k, inner - 1)
        wt = ntl.where(k_ok[None, :], ntl.load(w.source.data_ptr() + safe_m[:, None] * inner + safe_k[None, :]), 0.0).to(ntl.bfloat16)
        kc = safe_k // khkw
        krem = safe_k % khkw
        ky = krem // kw
        kx = krem % kw
        k_off = kc * hw + ky * width + kx
        pt = ntl.where(k_ok[:, None], ntl.load(x.source.data_ptr() + patch_base[None, :] + k_off[:, None]), 0.0).to(ntl.bfloat16)
        acc += ntl.dot(wt, pt)
    bv = ntl.load(bias.source.data_ptr() + safe_m).to(ntl.float32)[:, None]
    out = acc + bv
""")
                t2 = lambda: nt.Tensor(2, dtype=nt.bfloat16, other=0)
                i64 = lambda: nt.Tensor(0, dtype=nt.int64)
                specs = [t2(), t2(), t2()] + [i64() for _ in range(7)] + [nt.Tensor(4, dtype=nt.bfloat16, other=0)]
                grid = ((ROWS + bn - 1) // bn) * ((OC + bm - 1) // bm)
                p1 = lambda t: (t.data_ptr(), [1, 1], [0, 0], t)
                dst_v = (out.data_ptr(), [N, OH, OW, OC], [OC * OH * OW, OW, 1, OH * OW], out)
                for ns in (1, 2):
                    fn, meta = compile_and_bind(
                        rm.layout, rm.app, specs,
                        [p1(x), p1(filt), p1(bias), OC, ROWS, OH, OW, W, KH, KW, dst_v], grid,
                        f"mt_conv_dir_{tag}_{bm}_{bn}_{bk}_nw4_ns{ns}",
                        num_warps=4, num_stages=ns, en_wmma=True,
                        const_strides={(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0, (2, 0): 0, (2, 1): 0, (10, 2): 1},
                    )
                    out.fill_(float("nan")); fn(); torch.musa.synchronize()
                    err = (out.float() - ref.float()).abs().max().item()
                    assert err <= 0.0625
                    t = timing(fn)
                    if best_c is None or t["ms"] < best_c["ms"]:
                        best_c = dict(key=f"direct_{bm}x{bn}x{bk}_nw4_ns{ns}", ms=t["ms"], max_abs=err,
                                      samples_ms=t["samples_ms"], meta=meta)
            conv_dir_res[tag] = best_c

        (OUT / "gold_direct_opt.json").write_text(json.dumps(
            dict(add_broadcast=best_add, silu_702=best_silu, conv_direct=conv_dir_res), indent=2
        ) + "\n")


if __name__ == "__main__":
    main()
