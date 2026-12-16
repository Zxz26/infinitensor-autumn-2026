"""Run the official InfiniLM throughput matrix on one Ascend 910B2."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from threading import Event, Thread

RADAR_SHA = "70c06ada634e439926167f97db1eda35ba691a238a84bb2a3ab08996b6ff1dc3"
POINTS = tuple(itertools.product((1, 16), (32, 1024), (32, 1024)))
PREFILL = re.compile(r"Prefill TTFT:\s*([\d.]+)\s*ms\s+Throughput:\s*([\d.]+)")
DECODE = re.compile(r"Decode\s+Avg ITL:\s*([\d.]+)\s*ms\s+Throughput:\s*([\d.]+)")
LENGTH = re.compile(r"Per_Batch_Input_Len=(\d+)\s+Per_Batch_New_Tokens=(\d+)")
MEMORY = re.compile(r"(\d+)\s*/\s*(\d+)\s*\|\s*$")
SHIM = (
    "import runpy, sys, torch, torch_npu, infinilm; "
    "sys.modules['infinicore'] = infinilm._core; "
    "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')"
)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def worker_env(repo, card, baseline):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        str(item) for item in (repo / "python", repo / "test/bench", env.get("PYTHONPATH"))
        if item
    )
    env["ASCEND_RT_VISIBLE_DEVICES"] = str(card)
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env.pop("INFINI_OPS_DISABLE_NINETOOTHED", None)
    if baseline:
        env["INFINI_OPS_DISABLE_NINETOOTHED"] = "1"
    return env


def parse_hbm_mib(summary, card):
    # A card name row precedes its chip row, where HBM is the last column.
    lines = iter(summary.splitlines())
    if not any("HBM-Usage(MB)" in line for line in lines):
        return []
    samples = []
    selected = None
    for line in lines:
        if "Process id" in line or "Process name" in line:
            break
        fields = line.split("|")
        if len(fields) < 3:
            continue
        identifier = fields[1].split()
        if len(identifier) == 2 and identifier[0].isdigit() and not identifier[1].isdigit():
            selected = int(identifier[0])
        match = MEMORY.search(line)
        if selected == card and match and int(match[2]) >= 16384:
            samples.append(int(match[1]))
    return samples


def sample_memory(card, completed, samples):
    while not completed.is_set():
        try:
            status = subprocess.run(
                ["npu-smi", "info"], capture_output=True, text=True, timeout=5, check=True,
            )
            samples.extend(parse_hbm_mib(status.stdout, card))
        except (OSError, subprocess.SubprocessError):
            pass
        completed.wait(0.2)


def last(pattern, output):
    matches = pattern.findall(output)
    if not matches:
        raise ValueError(f"Missing {pattern.pattern} in bench.py output")
    return matches[-1]


def run_trial(repo, model, card, baseline, point, image, log):
    batch, input_len, output_len = point
    cmd = [
        sys.executable, "-c", SHIM, str(repo / "examples/bench.py"),
        "--model", str(model), "--device", "ascend", "--tp", "1", "--pp", "1",
        "--enable-paged-attn", "--attn", "paged-attn", "--block-size", "256",
        "--batch-size", str(batch), "--input-len", str(input_len),
        "--output-len", str(output_len), "--top-k", "1", "--top-p", "1.0",
        "--temperature", "1.0", "--warmup",
    ]
    if image:
        cmd.extend(("--image", str(image)))
    completed = Event()
    samples = []
    watcher = Thread(target=sample_memory, args=(card, completed, samples))
    watcher.start()
    try:
        with log.open("w", encoding="utf-8") as handle:
            subprocess.run(
                cmd, cwd=repo, env=worker_env(repo, card, baseline),
                stdout=handle, stderr=subprocess.STDOUT, check=True,
            )
    finally:
        completed.set()
        watcher.join()
    output = log.read_text(encoding="utf-8", errors="replace")
    ttft, prefill_tps = map(float, last(PREFILL, output))
    itl, decode_tps = map(float, last(DECODE, output))
    effective_input, generated = map(int, last(LENGTH, output))
    if generated != output_len or min(prefill_tps, decode_tps) <= 0:
        raise ValueError(f"Invalid throughput or output length. See {log}")
    if not samples:
        raise RuntimeError(f"No npu-smi HBM samples for device {card}. See {log}")
    return {
        "input_tokens_per_batch": effective_input, "output_tokens_per_batch": generated,
        "ttft_ms": ttft, "prefill_tok_s": prefill_tps,
        "decode_itl_ms": itl, "decode_tok_s": decode_tps, "peak_vram_mib": max(samples),
        "memory_samples": len(samples), "log": str(log),
    }


def score(baseline, optimized):
    delta = 100 * (optimized / baseline - 1)
    points = max(-10.0, min(10.0, 0.1 * delta))
    return {"delta_pct": delta, "score_raw": points, "score_1dp": round(points, 1)}


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--optimized-root", type=Path, default=root / "src/InfiniLM")
    parser.add_argument("--model", type=Path, default=root / "models/MiniCPM-V-2_6")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--tp", type=int, choices=[1], default=1)
    parser.add_argument("--mode", choices=["image", "text", "both"], default="both")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_dir = args.out.parent / (args.out.stem + "_trials")
    log_dir.mkdir(exist_ok=True)
    model = args.model.resolve(strict=True)
    base = args.baseline_root.resolve(strict=True)
    opt = args.optimized_root.resolve(strict=True)
    image = model / "assets/radar_final.png"
    modes = ("image", "text") if args.mode == "both" else (args.mode,)
    if "image" in modes and sha256(image) != RADAR_SHA:
        raise ValueError(f"Unexpected radar_final.png SHA-256 for {image}")
    payload = {
        "platform": "ascend-910b2", "tp": args.tp, "modes": {},
        "baseline_root": str(base), "optimized_root": str(opt),
        "baseline_lib_sha256": sha256(base / "python/infinilm/_lib/libinfiniops.so"),
        "optimized_lib_sha256": sha256(opt / "python/infinilm/_lib/libinfiniops.so"),
        "ablation_only": base == opt,
        "model": str(model), "image_sha256": RADAR_SHA if "image" in modes else None,
    }

    for mode in modes:
        points = []
        for index, point in enumerate(POINTS, 1):
            trials = {"baseline": [], "optimized": []}
            for run in range(1, args.repeat + 1):
                for label, repo in (("baseline", base), ("optimized", opt)):
                    log = log_dir / f"{mode}-{index}-{label}-{run}.log"
                    trials[label].append(run_trial(
                        repo, model, args.device_id, label == "baseline", point,
                        image if mode == "image" else None, log,
                    ))
            if len({x["input_tokens_per_batch"] for trial in trials.values() for x in trial}) != 1:
                raise ValueError(f"Mismatched effective input lengths for {mode} point {index}")
            medians = {
                label: {key: statistics.median(row[key] for row in runs)
                        for key in ("ttft_ms", "prefill_tok_s", "decode_itl_ms", "decode_tok_s")}
                for label, runs in trials.items()
            }
            prefill = score(medians["baseline"]["prefill_tok_s"],
                            medians["optimized"]["prefill_tok_s"])
            decode = score(medians["baseline"]["decode_tok_s"],
                           medians["optimized"]["decode_tok_s"])
            value = prefill["score_raw"] + decode["score_raw"]
            points.append({
                "point": index, "batch": point[0], "input": point[1], "output": point[2],
                "prefill": prefill, "decode": decode, "score_raw": value,
                "score_1dp": round(value, 1), "medians": medians, "trials": trials,
                "peak_vram_mib": {
                    label: max(item["peak_vram_mib"] for item in runs)
                    for label, runs in trials.items()
                },
            })
            print(f"{mode} point {index}/8 {value:+.1f}", flush=True)
        totals = {stage: sum(row[stage]["score_raw"] for row in points)
                  for stage in ("prefill", "decode")}
        totals["total"] = totals["prefill"] + totals["decode"]
        payload["modes"][mode] = {
            "points": points, "summary_raw": totals,
            "summary_1dp": {stage: round(value, 1) for stage, value in totals.items()},
        }
        temporary = args.out.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.out)
        print(f"{mode} total {totals['total']:+.1f}", flush=True)


if __name__ == "__main__":
    main()
