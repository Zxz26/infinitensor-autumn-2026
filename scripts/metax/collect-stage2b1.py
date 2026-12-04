"""Validate the C500 probe outputs and assemble the portable Stage 2B-1 result."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess

import torch
import triton


def collect(directory):
    def read(name):
        return json.loads((directory / name).read_text())

    def measured(name, count):
        rows = read(name)
        if len(rows) != count:
            raise ValueError(f"{name}: expected {count} rows, got {len(rows)}")
        for row in rows:
            samples = row["samples_ms"]
            if (len(samples) != 9 or row["warmup"] != 3 or
                    not all(math.isfinite(x) and x > 0 for x in samples) or
                    median(samples) != row["median_ms"] or row["accuracy"]["mismatches"]):
                raise ValueError(f"{name}: incomplete measurement for {row['case']}")
        return rows

    scans = {key: measured(name, count) for key, name, count in [
        ("initial", "ops.json", 10), ("extra", "ops-extra.json", 10),
        ("transposed_dot", "ops-transpose.json", 6)]}
    rows = [row for scan in scans.values() for row in scan]
    best = {case: min((r for r in rows if r["case"] == case), key=lambda r: r["median_ms"])
            for case in ("add-bias", "add-residual", "conv")}
    paged = {}
    for label, count in [("native-worker", 8), ("native-default", 8),
                         ("nt-worker", 4), ("nt-flash-worker", 4)]:
        cases = measured(f"paged-{label}.json", count)
        for row in cases:
            if (row["changed_metadata_accuracy"]["mismatches"] or
                    row["hook_positive_control"] < 1 or len(row["mcStreamSynchronize"]) != 3):
                raise ValueError(f"{label}: metadata or synchronization control failed")
        paged[label] = cases

    aot = read("aot/export.json")
    aot["standalone"] = read("aot/run.json")
    libraries = [line.split()[0] for line in (directory / "aot/ldd.txt").read_text().splitlines()
                 if line.strip()]
    if (any("python" in name.lower() or "torch" in name.lower() for name in libraries) or
            aot["standalone"]["matched"] != aot["standalone"]["elements"]):
        raise ValueError("standalone dependency or BF16 bit check failed")
    aot["ldd"] = libraries
    root = Path(os.environ["W"])
    lib = Path(os.environ["INFINI_ROOT"]) / "lib/libinfiniops.so"
    with lib.open("rb") as file:
        lib_hash = hashlib.file_digest(file, "sha256").hexdigest()
    source = Path(__file__).parent
    probe_files = ["export-triton-add.py", "launch-triton-add.cpp", "bench-stage2b1-ops.py",
                   "bench-stage2b1-paged.py", "paged-slot16.cpp", "paged-nt-proto.py",
                   "run-stage2b1.sh", "collect-stage2b1.py"]
    log = (directory / "worker.log").read_text()
    return {
        "stage": "2B-1", "device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "triton": triton.__version__, "libinfiniops_sha256": lib_hash,
        "upstream": {name: subprocess.check_output(
            ["git", "-C", str(root / "src" / name), "rev-parse", "HEAD"], text=True).strip()
            for name in ("InfiniLM", "InfiniCore", "InfiniRT", "InfiniCCL", "InfiniOps", "NineToothed")},
        "probe_sha256": {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                         for name in probe_files},
        "aot": aot, "operator_sweeps": scans, "best_operator_rows": best,
        "paged_shape": {"q_heads": 28, "kv_heads": 4, "head_dim": 128, "page_tokens": 256,
                        "dtype": "bfloat16", "reference": "FP32 grouped dot, softmax and weighted sum"},
        "paged": paged, "native_worker_destructor_frames": log.count("SplitKvAccumulatorD"),
        "timing": "GPU Events around a warm call. equivalent_28_ms is 28 times the single-layer median.",
        "hook_scope": "Each count brackets one warm operator invocation. Timing and explicit drains are outside the region.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    build = parser.parse_args().directory
    (build / "stage2b1-proto-metax.json").write_text(
        json.dumps(collect(build), indent=2, allow_nan=False) + "\n")
