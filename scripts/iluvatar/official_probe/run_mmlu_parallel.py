"""Run full 57-subject MMLU in parallel across 2x BI-V150 (TP=1), plus 5-subj TP=2 check."""
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

W = Path("/data/infinitensor-iluvatar")
BENCH = W / "src/InfiniLM/test/bench/test_benchmark.py"
MODEL = W / "models/MiniCPM-V-2_6"
CACHE = W / "cache/hf/datasets"
WORK = W / "official_eval/mmlu_work"
WORK.mkdir(parents=True, exist_ok=True)

SHIM = (
    "import runpy, sys, torch, infinilm; "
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


def run_worker(label: str, *, gpu_visible: str | None, tp: int, subject: str,
               disable_nt: bool, csv_out: Path, log_out: Path, result_box: dict):
    env = os.environ.copy()
    env["INFINI_OPS_DISABLE_NINETOOTHED"] = "1" if disable_nt else "0"
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    if gpu_visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu_visible
    else:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    py_paths = [str(W / "src/InfiniLM/python"), str(BENCH.parent)]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)

    cmd = [
        sys.executable, "-c", SHIM, str(BENCH),
        "--bench", "mmlu", "--device", "iluvatar", "--tp", str(tp),
        "--model", str(MODEL), "--subject", subject, "--split", "test",
        "--enable-paged-attn", "--attn", "paged-attn",
        "--cache-dir", str(CACHE), "--output-csv", str(csv_out),
    ]
    t0 = time.perf_counter()
    lat_val = tok_val = tps_val = None
    done = 0
    tail = []
    with log_out.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd, cwd=str(W / "src/InfiniLM"), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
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
        "gpu": gpu_visible if gpu_visible is not None else "0,1",
        "wall_seconds": round(wall_s, 3),
        "eval_latency_seconds": lat_val,
        "total_tokens": tok_val,
        "throughput_tok_s": tps_val,
        "overall": overall,
        "subjects": subjects,
    }


def save_summary(out_path: Path, tp: int, subject_arg: str, nt_off: dict, nt_on: dict, extra=None):
    acc_off = nt_off["overall"]["accuracy_raw"]
    acc_on = nt_on["overall"]["accuracy_raw"]
    abs_diff_pp = abs(acc_on - acc_off) * 100.0
    payload = {
        "platform": "iluvatar-bi-v150-ivcore11",
        "tp": tp,
        "benchmark": "mmlu",
        "split": "test",
        "subject_arg": subject_arg,
        "enable_paged_attn": True,
        "attn": "paged-attn",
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
    if extra:
        payload.update(extra)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== SAVED {out_path.name}: OFF={acc_off*100:.4f}% ({nt_off['overall']['correct']}/{nt_off['overall']['total']}) "
        f"vs ON={acc_on*100:.4f}% ({nt_on['overall']['correct']}/{nt_on['overall']['total']}) | "
        f"|dacc|={abs_diff_pp:.4f} pp (PASS={abs_diff_pp <= 1.0}) ===",
        flush=True,
    )


def main():
    print("===== PHASE 1: FULL 57-SUBJECT MMLU (TP=1, 2-CARD PARALLEL) =====", flush=True)
    box_off, box_on = {}, {}
    t_off = threading.Thread(
        target=run_worker,
        args=("TP1-OFF",),
        kwargs=dict(
            gpu_visible="0", tp=1, subject="all", disable_nt=True,
            csv_out=WORK / "mmlu_tp1_off.csv", log_out=WORK / "mmlu_tp1_off.log",
            result_box=box_off,
        ),
    )
    t_on = threading.Thread(
        target=run_worker,
        args=("TP1-ON ",),
        kwargs=dict(
            gpu_visible="1", tp=1, subject="all", disable_nt=False,
            csv_out=WORK / "mmlu_tp1_on.csv", log_out=WORK / "mmlu_tp1_on.log",
            result_box=box_on,
        ),
    )
    t_off.start()
    t_on.start()
    t_off.join()
    t_on.join()
    if "error" in box_off or "error" in box_on:
        raise RuntimeError(f"TP1 MMLU error: off={box_off.get('error')} on={box_on.get('error')}")
    save_summary(
        W / "official_eval/iluvatar-mmlu-full57-final.json",
        tp=1, subject_arg="all", nt_off=box_off["data"], nt_on=box_on["data"],
        extra={"execution_mode": "2-card parallel (GPU0=NT_OFF, GPU1=NT_ON)"},
    )

    print("\n===== PHASE 2: 5-SUBJECT TP=2 SPOT CHECK (752 QUESTIONS) =====", flush=True)
    spot = "abstract_algebra,anatomy,astronomy,business_ethics,clinical_knowledge"
    s_off, s_on = {}, {}
    run_worker(
        "TP2-OFF", gpu_visible=None, tp=2, subject=spot, disable_nt=True,
        csv_out=WORK / "mmlu_tp2_spot5_off.csv", log_out=WORK / "mmlu_tp2_spot5_off.log",
        result_box=s_off,
    )
    if "error" in s_off:
        raise RuntimeError(s_off["error"])
    run_worker(
        "TP2-ON ", gpu_visible=None, tp=2, subject=spot, disable_nt=False,
        csv_out=WORK / "mmlu_tp2_spot5_on.csv", log_out=WORK / "mmlu_tp2_spot5_on.log",
        result_box=s_on,
    )
    if "error" in s_on:
        raise RuntimeError(s_on["error"])
    save_summary(
        W / "official_eval/iluvatar-mmlu-tp2-spot5.json",
        tp=2, subject_arg=spot, nt_off=s_off["data"], nt_on=s_on["data"],
    )
    print("===== ALL MMLU PHASES COMPLETED =====", flush=True)


if __name__ == "__main__":
    main()
