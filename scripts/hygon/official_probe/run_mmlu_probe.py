"""Run official InfiniLM test_benchmark.py MMLU comparison (NT_OFF vs NT_ON)."""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

PRELOAD_SHIM = (
    "import runpy, sys, torch; "
    "sys.argv = sys.argv[1:]; "
    "runpy.run_path(sys.argv[0], run_name='__main__')"
)


def _parse_csv(csv_path: Path) -> tuple[list[dict], dict]:
    subjects = []
    overall = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            item = {
                "subject": row["Subject"],
                "correct": int(row["Correct"]),
                "total": int(row["Total"]),
                "accuracy_csv": float(row["Accuracy"]),
                "accuracy_raw": int(row["Correct"]) / int(row["Total"])
                if int(row["Total"]) > 0
                else 0.0,
            }
            if row["Subject"] == "Overall":
                overall = item
            else:
                subjects.append(item)
    return subjects, overall


def _run_one(
    bench_script: Path,
    model: Path,
    device: str,
    subject: str,
    attn: str,
    enable_paged_attn: bool,
    cache_dir: Path | None,
    disable_nt: bool,
    csv_out: Path,
) -> dict:
    env = os.environ.copy()
    env["INFINI_OPS_DISABLE_NINETOOTHED"] = "1" if disable_nt else "0"
    infinilm_root = bench_script.parent.parent.parent
    bench_dir = bench_script.parent
    py_paths = [str(infinilm_root / "python"), str(bench_dir)]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)

    cmd = [
        sys.executable,
        "-c",
        PRELOAD_SHIM,
        str(bench_script),
        "--bench",
        "mmlu",
        "--device",
        device,
        "--model",
        str(model),
        "--subject",
        subject,
        "--split",
        "test",
        "--output-csv",
        str(csv_out),
    ]
    if enable_paged_attn:
        cmd.append("--enable-paged-attn")
    if attn:
        cmd.extend(["--attn", attn])
    if cache_dir is not None:
        cmd.extend(["--cache-dir", str(cache_dir)])

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(infinilm_root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail_lines = []
    lat_val = None
    tok_val = None
    tps_val = None
    done_count = 0
    assert proc.stdout is not None
    for line in proc.stdout:
        tail_lines.append(line)
        if len(tail_lines) > 200:
            tail_lines.pop(0)
        if "Subject '" in line and "completed:" in line:
            done_count += 1
            print(f"    [{done_count:02d}] {line.strip()}", flush=True)
        elif "Total Latency:" in line:
            m = re.search(r"Total Latency:\s+([0-9.]+)\s+seconds", line)
            if m:
                lat_val = float(m.group(1))
        elif "Total Tokens Processed:" in line:
            m = re.search(r"Total Tokens Processed:\s+([0-9]+)\s+tokens", line)
            if m:
                tok_val = int(m.group(1))
        elif "Overall Throughput:" in line:
            m = re.search(r"Overall Throughput:\s+([0-9.]+)\s+tokens/s", line)
            if m:
                tps_val = float(m.group(1))
    rc = proc.wait()
    wall_s = time.perf_counter() - t0
    if rc != 0:
        raise RuntimeError(
            f"test_benchmark.py failed (rc={rc}, disable_nt={disable_nt}):\n"
            + "".join(tail_lines[-60:])
        )

    subjects, overall = _parse_csv(csv_out)
    return {
        "disable_nt": disable_nt,
        "wall_seconds": round(wall_s, 3),
        "eval_latency_seconds": lat_val,
        "total_tokens": tok_val,
        "throughput_tok_s": tps_val,
        "overall": overall,
        "subjects": subjects,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-script", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="hygon")
    parser.add_argument("--subject", default="abstract_algebra")
    parser.add_argument("--attn", default="flash-attn")
    parser.add_argument("--enable-paged-attn", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    off_csv = args.work_dir / "mmlu_nt_off.csv"
    on_csv = args.work_dir / "mmlu_nt_on.csv"

    print(f"=== Running MMLU NT_OFF (subject={args.subject}) ===", flush=True)
    nt_off = _run_one(
        args.bench_script,
        args.model,
        args.device,
        args.subject,
        args.attn,
        args.enable_paged_attn,
        args.cache_dir,
        True,
        off_csv,
    )
    print(
        f"  [NT_OFF] {nt_off['overall']['correct']}/{nt_off['overall']['total']} = "
        f"{nt_off['overall']['accuracy_raw'] * 100:.4f}% | "
        f"eval={nt_off['eval_latency_seconds']:.2f}s wall={nt_off['wall_seconds']:.2f}s",
        flush=True,
    )

    print(f"=== Running MMLU NT_ON (subject={args.subject}) ===", flush=True)
    nt_on = _run_one(
        args.bench_script,
        args.model,
        args.device,
        args.subject,
        args.attn,
        args.enable_paged_attn,
        args.cache_dir,
        False,
        on_csv,
    )
    print(
        f"  [NT_ON ] {nt_on['overall']['correct']}/{nt_on['overall']['total']} = "
        f"{nt_on['overall']['accuracy_raw'] * 100:.4f}% | "
        f"eval={nt_on['eval_latency_seconds']:.2f}s wall={nt_on['wall_seconds']:.2f}s",
        flush=True,
    )

    acc_off = nt_off["overall"]["accuracy_raw"]
    acc_on = nt_on["overall"]["accuracy_raw"]
    abs_diff_pp = abs(acc_on - acc_off) * 100.0
    n_total = nt_off["overall"]["total"]
    est_full_off_min = (
        (nt_off["eval_latency_seconds"] / n_total) * 14042 / 60.0
        if n_total > 0 and nt_off["eval_latency_seconds"]
        else None
    )
    est_full_on_min = (
        (nt_on["eval_latency_seconds"] / n_total) * 14042 / 60.0
        if n_total > 0 and nt_on["eval_latency_seconds"]
        else None
    )

    summary = {
        "platform": "hygon-bw1000-gfx936",
        "benchmark": "mmlu",
        "split": "test",
        "subject_arg": args.subject,
        "enable_paged_attn": args.enable_paged_attn,
        "attn": args.attn,
        "nt_off": nt_off,
        "nt_on": nt_on,
        "comparison": {
            "accuracy_off_raw": acc_off,
            "accuracy_on_raw": acc_on,
            "accuracy_off_pct": acc_off * 100.0,
            "accuracy_on_pct": acc_on * 100.0,
            "delta_pct_points_signed": (acc_on - acc_off) * 100.0,
            "abs_delta_pct_points": abs_diff_pp,
            "official_threshold_pct_points": 1.0,
            "pass_official_threshold": abs_diff_pp <= 1.0,
            "est_full_57_subjects_nt_off_min": round(est_full_off_min, 2)
            if est_full_off_min is not None
            else None,
            "est_full_57_subjects_nt_on_min": round(est_full_on_min, 2)
            if est_full_on_min is not None
            else None,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== MMLU DIFF: |Δacc| = {abs_diff_pp:.4f} pp (threshold <= 1.0 pp, "
        f"PASS={abs_diff_pp <= 1.0}) | est full 57-subj: "
        f"OFF={est_full_off_min:.1f}m / ON={est_full_on_min:.1f}m ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
