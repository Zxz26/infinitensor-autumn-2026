"""Run full 57-subject MMLU (14,042 questions) on Moore MTT S4000 (single or dual card)."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

SHIM = (
    "import runpy, sys, torch, torch_musa, infinilm; "
    "sys.modules['infinicore'] = infinilm._core; "
    "sys.argv = sys.argv[1:]; "
    "runpy.run_path(sys.argv[0], run_name='__main__')"
)


def parse_csv(csv_path: Path):
    subjects, overall = [], {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            total = int(row["Total"])
            correct = int(row["Correct"])
            item = {
                "subject": row["Subject"],
                "correct": correct,
                "total": total,
                "accuracy_csv": float(row["Accuracy"]),
                "accuracy_raw": correct / total if total > 0 else 0.0,
            }
            if row["Subject"] == "Overall":
                overall = item
            else:
                subjects.append(item)
    return subjects, overall


def run_worker(
    label: str,
    *,
    workspace: Path,
    bench_script: Path,
    model_dir: Path,
    cache_dir: Path,
    gpu_visible: str,
    tp: int,
    subject: str,
    attn: str,
    disable_nt: bool,
    csv_out: Path,
    log_out: Path,
    result_box: dict,
):
    env = os.environ.copy()
    env["INFINI_OPS_DISABLE_NINETOOTHED"] = "1" if disable_nt else "0"
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["MUSA_VISIBLE_DEVICES"] = gpu_visible
    py_paths = [str(workspace / "src/InfiniLM/python"), str(bench_script.parent)]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)

    cmd = [
        sys.executable,
        "-c",
        SHIM,
        str(bench_script),
        "--bench",
        "mmlu",
        "--device",
        "musa",
        "--tp",
        str(tp),
        "--model",
        str(model_dir),
        "--subject",
        subject,
        "--split",
        "test",
        "--enable-paged-attn",
        "--attn",
        attn,
        "--cache-dir",
        str(cache_dir),
        "--output-csv",
        str(csv_out),
    ]

    t0 = time.perf_counter()
    lat_val = tok_val = tps_val = None
    done = 0
    tail = []
    with log_out.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(workspace / "src/InfiniLM"),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            tail.append(line)
            if len(tail) > 100:
                tail.pop(0)
            if "Subject '" in line and "completed:" in line:
                done += 1
                print(f"[{label} {done:02d}] {line.strip()}", flush=True)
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
        result_box["error"] = f"{label} failed rc={rc}:\n" + "".join(tail[-40:])
        return

    subjects, overall = parse_csv(csv_out)
    result_box["data"] = {
        "disable_nt": disable_nt,
        "tp": tp,
        "gpu": gpu_visible,
        "wall_seconds": round(wall_s, 3),
        "eval_latency_seconds": lat_val,
        "total_tokens": tok_val,
        "throughput_tok_s": tps_val,
        "overall": overall,
        "subjects": subjects,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path("/root/autodl-tmp/infinitensor-moore"),
    )
    parser.add_argument(
        "--gpus",
        default="0",
        help="Comma-separated GPU IDs (0 for sequential, 0,1 for dual-card parallel)",
    )
    parser.add_argument("--subject", default="all")
    parser.add_argument("--attn", default="paged-attn")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    w = args.workspace
    bench = w / "src/InfiniLM/test/bench/test_benchmark.py"
    model = w / "models/MiniCPM-V-2_6"
    cache = w / "cache/hf/datasets"
    work = w / "results/official-eval/mmlu_work"
    work.mkdir(parents=True, exist_ok=True)

    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    lib_sha = hashlib.sha256(
        (Path(os.environ["INFINI_ROOT"]) / "lib/libinfiniops.so").read_bytes()
    ).hexdigest()

    box_off, box_on = {}, {}
    if len(gpu_list) >= 2:
        exec_mode = f"2-card parallel (GPU{gpu_list[0]}=NT_OFF, GPU{gpu_list[1]}=NT_ON)"
        print(f"===== MMLU ({args.subject}) {exec_mode} =====", flush=True)
        t_off = threading.Thread(
            target=run_worker,
            args=("MMLU-OFF",),
            kwargs=dict(
                workspace=w,
                bench_script=bench,
                model_dir=model,
                cache_dir=cache,
                gpu_visible=gpu_list[0],
                tp=1,
                subject=args.subject,
                attn=args.attn,
                disable_nt=True,
                csv_out=work / "mmlu_off.csv",
                log_out=work / "mmlu_off.log",
                result_box=box_off,
            ),
        )
        t_on = threading.Thread(
            target=run_worker,
            args=("MMLU-ON ",),
            kwargs=dict(
                workspace=w,
                bench_script=bench,
                model_dir=model,
                cache_dir=cache,
                gpu_visible=gpu_list[1],
                tp=1,
                subject=args.subject,
                attn=args.attn,
                disable_nt=False,
                csv_out=work / "mmlu_on.csv",
                log_out=work / "mmlu_on.log",
                result_box=box_on,
            ),
        )
        t_off.start()
        t_on.start()
        t_off.join()
        t_on.join()
    else:
        exec_mode = f"single-card sequential (GPU{gpu_list[0]}: NT_OFF then NT_ON)"
        print(f"===== MMLU ({args.subject}) {exec_mode} =====", flush=True)
        run_worker(
            "MMLU-OFF",
            workspace=w,
            bench_script=bench,
            model_dir=model,
            cache_dir=cache,
            gpu_visible=gpu_list[0],
            tp=1,
            subject=args.subject,
            attn=args.attn,
            disable_nt=True,
            csv_out=work / "mmlu_off.csv",
            log_out=work / "mmlu_off.log",
            result_box=box_off,
        )
        if "error" not in box_off:
            run_worker(
                "MMLU-ON ",
                workspace=w,
                bench_script=bench,
                model_dir=model,
                cache_dir=cache,
                gpu_visible=gpu_list[0],
                tp=1,
                subject=args.subject,
                attn=args.attn,
                disable_nt=False,
                csv_out=work / "mmlu_on.csv",
                log_out=work / "mmlu_on.log",
                result_box=box_on,
            )

    if "error" in box_off or "error" in box_on:
        raise RuntimeError(
            f"MMLU error: off={box_off.get('error')} on={box_on.get('error')}"
        )

    nt_off, nt_on = box_off["data"], box_on["data"]
    acc_off = nt_off["overall"]["accuracy_raw"]
    acc_on = nt_on["overall"]["accuracy_raw"]
    abs_diff_pp = abs(acc_on - acc_off) * 100.0
    payload = {
        "platform": "moore-mtt-s4000-mp22",
        "musa_version": "5.2.0",
        "tp": 1,
        "benchmark": "mmlu",
        "split": "test",
        "subject_arg": args.subject,
        "enable_paged_attn": True,
        "attn": args.attn,
        "execution_mode": exec_mode,
        "libinfiniops_sha256": lib_sha,
        "official_commits": {
            "NineToothed": "4295e9c767805b619418f9ab8d0692f186772b1b",
            "InfiniOps": "c81cd47117ca87bc7675c18117bb43eb25301670",
            "InfiniLM": "aad7f15105ac2da588065dec4876ffcf8e84da3f",
        },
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
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== SAVED {args.out.name}: OFF={acc_off * 100:.4f}% "
        f"({nt_off['overall']['correct']}/{nt_off['overall']['total']}) vs "
        f"ON={acc_on * 100:.4f}% "
        f"({nt_on['overall']['correct']}/{nt_on['overall']['total']}) | "
        f"|dacc|={abs_diff_pp:.4f} pp (PASS={abs_diff_pp <= 1.0}) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
