"""Run the 8 official InfiniLM examples/bench.py test points on Moore MTT S4000."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

POINTS = [
    (1, 1, 32, 32),
    (2, 1, 32, 1024),
    (3, 1, 1024, 32),
    (4, 1, 1024, 1024),
    (5, 16, 32, 32),
    (6, 16, 32, 1024),
    (7, 16, 1024, 32),
    (8, 16, 1024, 1024),
]

PREFILL_RE = re.compile(
    r"Prefill TTFT:\s*([0-9.]+)\s*ms\s+Throughput:\s*([0-9.]+)\s*tok/s"
)
DECODE_RE = re.compile(
    r"Decode\s+Avg ITL:\s*([0-9.]+)\s*ms\s+Throughput:\s*([0-9.]+)\s*tok/s"
)
TOTAL_RE = re.compile(r"Generation completed in\s*([0-9.]+)\s*ms")
EFF_IN_RE = re.compile(r"Per_Batch_Input_Len=(\d+)")
MTHREADS_VRAM_RE = re.compile(r"(\d+)\s*MiB\s*/\s*(\d+)\s*MiB")
MTHREADS_CSV_NUM_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)")


def clamp(value: float, lo: float = -10.0, hi: float = 10.0) -> float:
    return max(lo, min(hi, value))


def score_stage(base_tps: float, opt_tps: float) -> dict:
    delta_pct = (opt_tps / base_tps - 1.0) * 100.0
    raw_score = clamp(delta_pct * 0.1, -10.0, 10.0)
    return {
        "delta_pct_raw": delta_pct,
        "delta_pct_1dp": round(delta_pct, 1),
        "score_raw": raw_score,
        "score_1dp": round(raw_score, 1),
    }


def _target_gpu_indices(tp: int) -> list[int]:
    vis = os.environ.get("MUSA_VISIBLE_DEVICES")
    if vis:
        return [int(x.strip()) for x in vis.split(",") if x.strip()][:tp]
    return list(range(tp))


def _poll_mthreads_vram_mib(gpu_indices: list[int]) -> list[int]:
    # Prefer selective CSV query; fall back to summary table parsing.
    try:
        out = subprocess.check_output(
            ["mthreads-gmi", "--query-gpu=memory.used", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        all_vals = []
        for line in out.splitlines():
            m = MTHREADS_CSV_NUM_RE.search(line)
            if m:
                val = float(m.group(1))
                # Handle GiB vs MiB unit if reported.
                if "gib" in line.lower():
                    val *= 1024.0
                all_vals.append(int(round(val)))
        if all_vals:
            return [all_vals[idx] for idx in gpu_indices if idx < len(all_vals)]
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            ["mthreads-gmi", "-cf"], text=True, stderr=subprocess.DEVNULL, timeout=5
        )
        all_vals = [int(m[0]) for m in MTHREADS_VRAM_RE.findall(out)]
        return [all_vals[idx] for idx in gpu_indices if idx < len(all_vals)]
    except Exception:
        return []


def run_one(
    bench_script: Path,
    model_dir: Path,
    *,
    tp: int,
    batch: int,
    input_len: int,
    output_len: int,
    attn: str,
    disable_nt: bool,
    image_path: Path | None = None,
    monitor_vram: bool = False,
) -> dict:
    env = os.environ.copy()
    if disable_nt:
        env["INFINI_OPS_DISABLE_NINETOOTHED"] = "1"
    else:
        env.pop("INFINI_OPS_DISABLE_NINETOOTHED", None)

    cli_args = [
        "--model",
        str(model_dir),
        "--device",
        "musa",
        "--tp",
        str(tp),
        "--pp",
        "1",
        "--enable-paged-attn",
        "--attn",
        attn,
        "--block-size",
        "256",
        "--batch-size",
        str(batch),
        "--input-len",
        str(input_len),
        "--output-len",
        str(output_len),
        "--top-k",
        "1",
        "--top-p",
        "1.0",
        "--temperature",
        "1.0",
        "--warmup",
    ]
    if image_path is not None:
        cli_args.extend(["--image", str(image_path)])

    cmd = [
        sys.executable,
        "-c",
        (
            "import runpy, sys, torch, torch_musa, infinilm; "
            "sys.modules['infinicore'] = infinilm._core; "
            "sys.argv = sys.argv[1:]; "
            "runpy.run_path(sys.argv[0], run_name='__main__')"
        ),
        str(bench_script),
        *cli_args,
    ]

    gpu_indices = _target_gpu_indices(tp)
    peaks_mib = [0] * len(gpu_indices)
    stop_flag = False
    watcher = None
    if monitor_vram:
        def _watch():
            while not stop_flag:
                vals = _poll_mthreads_vram_mib(gpu_indices)
                for idx, val in enumerate(vals[: len(peaks_mib)]):
                    if val > peaks_mib[idx]:
                        peaks_mib[idx] = val
                time.sleep(0.15)

        watcher = threading.Thread(target=_watch, daemon=True)
        watcher.start()

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(bench_script.parent.parent),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=1800,
            check=False,
        )
    finally:
        stop_flag = True
        if watcher is not None:
            watcher.join(timeout=2.0)

    out = proc.stdout
    if proc.returncode != 0:
        raise RuntimeError(
            f"bench.py failed (rc={proc.returncode}, B={batch}, I={input_len}, "
            f"O={output_len}, disable_nt={disable_nt}):\n{out[-2000:]}"
        )

    pre_m = PREFILL_RE.findall(out)
    dec_m = DECODE_RE.findall(out)
    tot_m = TOTAL_RE.findall(out)
    eff_m = EFF_IN_RE.findall(out)
    if not pre_m or not dec_m:
        raise RuntimeError(
            f"Failed to parse throughput from bench.py output:\n{out[-2000:]}"
        )

    rec = {
        "effective_input_len": int(eff_m[-1]) if eff_m else input_len,
        "ttft_ms": float(pre_m[-1][0]),
        "prefill_tok_s": float(pre_m[-1][1]),
        "decode_itl_ms": float(dec_m[-1][0]),
        "decode_tok_s": float(dec_m[-1][1]),
        "gen_total_ms": float(tot_m[-1]) if tot_m else None,
    }
    if monitor_vram:
        rec["gpu_indices"] = gpu_indices
        rec["peak_vram_mib_per_card"] = peaks_mib
        rec["peak_vram_gib_per_card"] = [round(v / 1024.0, 2) for v in peaks_mib]
        rec["peak_vram_max_gib"] = (
            round(max(peaks_mib) / 1024.0, 2) if peaks_mib else 0.0
        )
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bench-script",
        type=Path,
        default=Path("/root/autodl-tmp/infinitensor-moore/src/InfiniLM/examples/bench.py"),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/root/autodl-tmp/infinitensor-moore/models/MiniCPM-V-2_6"),
    )
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--attn", default="paged-attn")
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--monitor-vram", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    lib_path = Path(os.environ["INFINI_ROOT"]) / "lib/libinfiniops.so"
    lib_sha = hashlib.sha256(lib_path.read_bytes()).hexdigest()
    image_sha = (
        hashlib.sha256(args.image.read_bytes()).hexdigest()
        if args.image is not None
        else None
    )

    rows = []
    for idx, batch, in_len, out_len in POINTS:
        print(
            f"=== Point {idx}/8: B={batch}, I={in_len}, O={out_len} ===",
            flush=True,
        )
        base = run_one(
            args.bench_script,
            args.model,
            tp=args.tp,
            batch=batch,
            input_len=in_len,
            output_len=out_len,
            attn=args.attn,
            disable_nt=True,
            image_path=args.image,
            monitor_vram=args.monitor_vram,
        )
        opt = run_one(
            args.bench_script,
            args.model,
            tp=args.tp,
            batch=batch,
            input_len=in_len,
            output_len=out_len,
            attn=args.attn,
            disable_nt=False,
            image_path=args.image,
            monitor_vram=args.monitor_vram,
        )
        p_sc = score_stage(base["prefill_tok_s"], opt["prefill_tok_s"])
        d_sc = score_stage(base["decode_tok_s"], opt["decode_tok_s"])
        pt_raw = p_sc["score_raw"] + d_sc["score_raw"]
        bv = (
            f" | VRAM={base['peak_vram_max_gib']:.2f}GiB"
            if "peak_vram_max_gib" in base
            else ""
        )
        ov = (
            f" | VRAM={opt['peak_vram_max_gib']:.2f}GiB"
            if "peak_vram_max_gib" in opt
            else ""
        )
        print(
            f"  [BASE  ] eff_I={base['effective_input_len']} "
            f"Prefill={base['prefill_tok_s']:.2f} tok/s (TTFT {base['ttft_ms']:.2f}ms) | "
            f"Decode={base['decode_tok_s']:.2f} tok/s (ITL {base['decode_itl_ms']:.2f}ms){bv}",
            flush=True,
        )
        print(
            f"  [OPT   ] eff_I={opt['effective_input_len']} "
            f"Prefill={opt['prefill_tok_s']:.2f} tok/s (TTFT {opt['ttft_ms']:.2f}ms) | "
            f"Decode={opt['decode_tok_s']:.2f} tok/s (ITL {opt['decode_itl_ms']:.2f}ms){ov}",
            flush=True,
        )
        print(
            f"  [SCORE ] Prefill={p_sc['delta_pct_raw']:+.2f}% ({p_sc['score_raw']:+.3f}) | "
            f"Decode={d_sc['delta_pct_raw']:+.2f}% ({d_sc['score_raw']:+.3f}) | "
            f"Point={pt_raw:+.3f} (1dp {round(pt_raw, 1):+.1f})",
            flush=True,
        )
        rows.append(
            {
                "point": idx,
                "batch_size": batch,
                "input_len": in_len,
                "output_len": out_len,
                "baseline": base,
                "optimized": opt,
                "prefill_score": p_sc,
                "decode_score": d_sc,
                "point_score_raw": pt_raw,
                "point_score_1dp": round(pt_raw, 1),
            }
        )

    total_prefill_raw = sum(r["prefill_score"]["score_raw"] for r in rows)
    total_decode_raw = sum(r["decode_score"]["score_raw"] for r in rows)
    total_raw = sum(r["point_score_raw"] for r in rows)

    payload = {
        "platform": "moore-mtt-s4000",
        "arch": "mp_22",
        "musa_version": "5.2.0",
        "tp": args.tp,
        "model": args.model.name,
        "mode": "image" if args.image is not None else "text",
        "image": str(args.image) if args.image is not None else None,
        "image_sha256": image_sha,
        "attn": args.attn,
        "block_size": 256,
        "baseline_label": "official_aad7f151_nt_off",
        "libinfiniops_sha256": lib_sha,
        "commits": {
            "NineToothed": "4295e9c767805b619418f9ab8d0692f186772b1b",
            "InfiniOps": "c81cd47117ca87bc7675c18117bb43eb25301670",
            "InfiniLM": "aad7f15105ac2da588065dec4876ffcf8e84da3f",
        },
        "points": rows,
        "summary": {
            "prefill_score_raw": total_prefill_raw,
            "prefill_score_1dp": round(total_prefill_raw, 1),
            "decode_score_raw": total_decode_raw,
            "decode_score_1dp": round(total_decode_raw, 1),
            "total_score_raw": total_raw,
            "total_score_1dp": round(total_raw, 1),
            "max_peak_vram_gib": max(
                (
                    max(
                        r["baseline"].get("peak_vram_max_gib", 0.0),
                        r["optimized"].get("peak_vram_max_gib", 0.0),
                    )
                    for r in rows
                ),
                default=0.0,
            ),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n=== SUMMARY ({payload['mode'].upper()}, TP={args.tp}) ===\n"
        f"  Prefill: {total_prefill_raw:+.3f} (1dp {round(total_prefill_raw, 1):+.1f})\n"
        f"  Decode : {total_decode_raw:+.3f} (1dp {round(total_decode_raw, 1):+.1f})\n"
        f"  TOTAL  : {total_raw:+.3f} (1dp {round(total_raw, 1):+.1f})\n"
        f"  MaxVRAM: {payload['summary']['max_peak_vram_gib']:.2f} GiB\n"
        f"Saved to {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
