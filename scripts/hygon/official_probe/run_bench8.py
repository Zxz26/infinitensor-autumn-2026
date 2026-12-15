"""Run the 8 official InfiniLM examples/bench.py test points on Hygon BW1000."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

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


def run_one(
    bench_script: Path,
    model_dir: Path,
    *,
    batch: int,
    input_len: int,
    output_len: int,
    attn: str,
    disable_nt: bool,
    preload_torch: bool,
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
        "hygon",
        "--tp",
        "1",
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
    if preload_torch:
        cmd = [
            sys.executable,
            "-c",
            (
                "import runpy, sys, torch, infinilm; "
                "sys.modules['infinicore'] = infinilm._core; "
                "sys.argv = sys.argv[1:]; "
                "runpy.run_path(sys.argv[0], run_name='__main__')"
            ),
            str(bench_script),
            *cli_args,
        ]
    else:
        cmd = [sys.executable, str(bench_script), *cli_args]

    proc = subprocess.run(
        cmd,
        cwd=str(bench_script.parent.parent),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    out = proc.stdout
    if proc.returncode != 0:
        raise RuntimeError(
            f"bench.py failed (rc={proc.returncode}, B={batch}, I={input_len}, "
            f"O={output_len}, disable_nt={disable_nt}):\n{out[-2000:]}"
        )

    pre_m = PREFILL_RE.findall(out)
    dec_m = DECODE_RE.findall(out)
    tot_m = TOTAL_RE.findall(out)
    if not pre_m or not dec_m:
        raise RuntimeError(
            f"Failed to parse throughput from bench.py output:\n{out[-2000:]}"
        )

    ttft_ms, prefill_tps = float(pre_m[-1][0]), float(pre_m[-1][1])
    itl_ms, decode_tps = float(dec_m[-1][0]), float(dec_m[-1][1])
    gen_ms = float(tot_m[-1]) if tot_m else None
    return {
        "ttft_ms": ttft_ms,
        "prefill_tok_s": prefill_tps,
        "decode_itl_ms": itl_ms,
        "decode_tok_s": decode_tps,
        "gen_total_ms": gen_ms,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-script", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--attn", default="flash-attn")
    parser.add_argument("--preload-torch", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    lib_path = Path(os.environ["INFINI_ROOT"]) / "lib/libinfiniops.so"
    lib_sha = hashlib.sha256(lib_path.read_bytes()).hexdigest()

    points_out = []
    total_prefill_raw = 0.0
    total_decode_raw = 0.0
    total_score_raw = 0.0

    for idx, batch, in_len, out_len in POINTS:
        print(
            f"=== Point {idx}/8: B={batch}, I={in_len}, O={out_len} (attn={args.attn}) ===",
            flush=True,
        )
        base = run_one(
            args.bench_script,
            args.model,
            batch=batch,
            input_len=in_len,
            output_len=out_len,
            attn=args.attn,
            disable_nt=True,
            preload_torch=args.preload_torch,
        )
        print(
            f"  [NT_OFF] Prefill={base['prefill_tok_s']:.2f} tok/s (TTFT {base['ttft_ms']:.2f}ms) | "
            f"Decode={base['decode_tok_s']:.2f} tok/s (ITL {base['decode_itl_ms']:.2f}ms)",
            flush=True,
        )
        opt = run_one(
            args.bench_script,
            args.model,
            batch=batch,
            input_len=in_len,
            output_len=out_len,
            attn=args.attn,
            disable_nt=False,
            preload_torch=args.preload_torch,
        )
        print(
            f"  [NT_ON ] Prefill={opt['prefill_tok_s']:.2f} tok/s (TTFT {opt['ttft_ms']:.2f}ms) | "
            f"Decode={opt['decode_tok_s']:.2f} tok/s (ITL {opt['decode_itl_ms']:.2f}ms)",
            flush=True,
        )

        p_score = score_stage(base["prefill_tok_s"], opt["prefill_tok_s"])
        d_score = score_stage(base["decode_tok_s"], opt["decode_tok_s"])
        pt_raw = p_score["score_raw"] + d_score["score_raw"]
        total_prefill_raw += p_score["score_raw"]
        total_decode_raw += d_score["score_raw"]
        total_score_raw += pt_raw

        print(
            f"  [SCORE ] Prefill {p_score['delta_pct_raw']:+.2f}% ({p_score['score_raw']:+.3f}) | "
            f"Decode {d_score['delta_pct_raw']:+.2f}% ({d_score['score_raw']:+.3f}) | "
            f"Point={pt_raw:+.3f} ({round(pt_raw, 1):+.1f})",
            flush=True,
        )

        points_out.append(
            {
                "point": idx,
                "batch_size": batch,
                "input_len": in_len,
                "output_len": out_len,
                "baseline_nt_off": base,
                "optimized_nt_on": opt,
                "prefill": p_score,
                "decode": d_score,
                "point_score_raw": pt_raw,
                "point_score_1dp": round(pt_raw, 1),
            }
        )

    payload = {
        "platform": "hygon-bw1000",
        "arch": "gfx936",
        "commits": {
            "NineToothed": "4295e9c767805b619418f9ab8d0692f186772b1b",
            "InfiniOps": "c81cd47117ca87bc7675c18117bb43eb25301670",
            "InfiniLM": "aad7f15105ac2da588065dec4876ffcf8e84da3f",
        },
        "libinfiniops_sha256": lib_sha,
        "attn_backend": args.attn,
        "preload_torch": args.preload_torch,
        "points": points_out,
        "summary": {
            "prefill_score_sum_raw": total_prefill_raw,
            "prefill_score_sum_1dp": round(total_prefill_raw, 1),
            "decode_score_sum_raw": total_decode_raw,
            "decode_score_sum_1dp": round(total_decode_raw, 1),
            "total_score_raw": total_score_raw,
            "total_score_1dp": round(total_score_raw, 1),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n=== HYGON 8-POINT TOTAL SCORE: {total_score_raw:+.4f} "
        f"(display: {round(total_score_raw, 1):+.1f}) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
