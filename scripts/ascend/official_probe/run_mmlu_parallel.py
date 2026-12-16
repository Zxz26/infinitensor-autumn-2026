"""Run all 57 official MMLU subjects with one 910B2 per variant."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

from run_bench8 import SHIM, sha256, worker_env

TOTAL_QUESTIONS = 14042
TOTAL_SUBJECTS = 57


def check_cache(cache):
    folder = cache / "cais___mmlu"
    manifest = json.loads((folder / "official-test-manifest.json").read_text())
    subjects = manifest["subjects"]
    if len(subjects) != TOTAL_SUBJECTS or manifest["questions"] != TOTAL_QUESTIONS:
        raise ValueError("Unexpected MMLU cache manifest dimensions")
    for subject, expected in subjects.items():
        files = list((folder / subject).rglob("*test*.arrow"))
        if len(files) != 1 or sha256(files[0]) != expected["sha256"]:
            raise ValueError(f"Missing, duplicated or invalid MMLU Arrow file for {subject}")
    return manifest


def parse_csv(path, expected):
    subjects = {}
    overall = None
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            subject = row["Subject"]
            count = {"correct": int(row["Correct"]), "total": int(row["Total"])}
            if not 0 <= count["correct"] <= count["total"]:
                raise ValueError(f"Invalid {subject} count in {path}")
            if subject == "Overall":
                if overall is not None:
                    raise ValueError(f"Multiple Overall rows in {path}")
                overall = count
            else:
                if subject in subjects or subject not in expected:
                    raise ValueError(f"Unexpected or duplicate subject {subject} in {path}")
                if count["total"] != expected[subject]["questions"]:
                    raise ValueError(f"Incomplete MMLU coverage for {subject} in {path}")
                subjects[subject] = count
    correct = sum(row["correct"] for row in subjects.values())
    if subjects.keys() != expected.keys() or overall != {
        "correct": correct, "total": TOTAL_QUESTIONS,
    }:
        raise ValueError(f"Subject coverage or totals do not match the manifest in {path}")
    return {"subjects": subjects, "overall": overall, "accuracy": correct / TOTAL_QUESTIONS}


def run_worker(repo, model, cache, manifest, out_dir, baseline):
    label, card = ("baseline", 0) if baseline else ("optimized", 1)
    output = out_dir / f"{label}.csv"
    log = out_dir / f"{label}.log"
    cmd = [
        sys.executable, "-c", SHIM, str(repo / "test/bench/test_benchmark.py"),
        "--bench", "mmlu", "--device", "ascend", "--tp", "1", "--model", str(model),
        "--subject", "all", "--split", "test", "--enable-paged-attn",
        "--attn", "paged-attn", "--cache-dir", str(cache), "--output-csv", str(output),
    ]
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as handle:
        subprocess.run(
            cmd, cwd=repo, env=worker_env(repo, card, baseline),
            stdout=handle, stderr=subprocess.STDOUT, check=True,
        )
    return {
        **parse_csv(output, manifest["subjects"]),
        "card": card, "wall_seconds": time.monotonic() - started,
        "libinfiniops_sha256": sha256(repo / "python/infinilm/_lib/libinfiniops.so"),
        "csv": str(output), "log": str(log),
    }


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--optimized-root", type=Path, default=root / "src/InfiniLM")
    parser.add_argument("--model", type=Path, default=root / "models/MiniCPM-V-2_6")
    parser.add_argument("--cache-dir", type=Path, default=root / "cache/hf/datasets")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cache = args.cache_dir.resolve(strict=True)
    model = args.model.resolve(strict=True)
    base = args.baseline_root.resolve(strict=True)
    opt = args.optimized_root.resolve(strict=True)
    manifest = check_cache(cache)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_dir = args.out.parent / f"{args.out.stem}-{time.time_ns()}"
    log_dir.mkdir()
    with ThreadPoolExecutor(max_workers=2) as pool:
        off = pool.submit(run_worker, base, model, cache, manifest, log_dir, True)
        on = pool.submit(run_worker, opt, model, cache, manifest, log_dir, False)
        baseline, optimized = off.result(), on.result()
    delta = abs(baseline["accuracy"] - optimized["accuracy"]) * 100
    summary = {
        "platform": "ascend-910b2", "tp": 1, "split": "test",
        "revision": manifest["revision"], "questions": TOTAL_QUESTIONS,
        "subjects": TOTAL_SUBJECTS, "ablation_only": base == opt,
        "baseline": baseline, "optimized": optimized,
        "absolute_delta_pp": delta, "threshold_pp": 1.0, "pass": delta <= 1.0,
    }
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.out)
    print(f"MMLU absolute accuracy delta {delta:.4f} pp. PASS={summary['pass']}")
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
