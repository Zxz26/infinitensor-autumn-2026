"""Assemble measured rows, the complete symbolized stack, and Decode kernel durations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode_stack(path):
    log = subprocess.run(["c++filt"], input=path.read_bytes(), capture_output=True,
                         check=True).stdout.decode(errors="replace")
    blocks = re.findall(r"SYNC_STACK (\d+) (\d+)\n(.*?)END_SYNC_STACK", log, re.S)
    stacks = {}
    callers = {}
    for number, count, raw in blocks:
        frames = [Path(line.split("(", 1)[0]).name + "(" + line.split("(", 1)[1]
                  for line in raw.strip().splitlines()]
        frames = [re.sub(r"\[0x[0-9a-f]+\]$", "", line) for line in frames]
        if len(frames) != int(count):
            raise ValueError("Incomplete backtrace")
        stacks[int(number)] = frames
        callers[int(number)] = frames[1]
    layer_ids = [i for i, caller in callers.items() if "SplitKvAccumulator::~" in caller]
    if len(blocks) != 38 or layer_ids != list(range(9, 37)):
        raise ValueError("Decode sync pattern differs from the frozen trace")
    return {"generation_tokens": 2, "marked_decode_steps": 1, "calls": len(blocks),
            "ordinals_with_split_kv_destructor": layer_ids,
            "immediate_callers": dict(Counter(callers.values())), "example_ordinal": 9,
            "example_frames_leaf_to_root": stacks[9]}


def kernel_samples(directory):
    paths = list(directory.glob("*.json"))
    if len(paths) != 1:
        raise ValueError("Expected one fresh mcTracer JSON")
    events = [e for e in json.loads(paths[0].read_bytes())["traceEvents"] if e["ph"] == "X"]
    result = {}
    for backend in ("native", "cuda", "triton"):
        durations = []
        symbols = Counter()
        for i in range(9):
            tag = f"stage2-norm-{backend}-{i}"
            marker, = [e for e in events if e["name"] == tag]
            kernel, = [e for e in events if e["pid"] == 2 and not e["name"].startswith("memcpy ")
                       and marker["ts"] <= e["ts"] and
                       e["ts"] + e["dur"] <= marker["ts"] + marker["dur"]]
            durations.append(kernel["dur"]/1000)
            symbols[kernel["name"]] += 1
        result[backend] = {"median_us": statistics.median(durations), "samples_us": durations,
                           "device_symbols": dict(symbols)}
    return result


def main(build, out):
    rows = []
    for case in ("conv", "norm-decode", "norm-prefill", "add-bias", "add-residual", "vision"):
        backends = ["native"] if case == "vision" else ["native","cuda","triton"]
        if case == "conv":
            backends.insert(1,"torch")
        for backend in backends:
            row = json.loads((build / f"{case}-{backend}.json").read_bytes())
            if (row["case"], row["backend"]) != (case, backend) or len(row["samples_ms"]) != 9:
                raise ValueError(f"Missing measurements for {case}/{backend}")
            row["passed"] = all(v["mismatches"] == 0 for v in row.values()
                                if isinstance(v,dict) and "mismatches" in v)
            rows.append(row)

    root = Path(__file__).resolve().parents[2]
    lib = root / "install/lib/libinfiniops.so"
    flash, = Path("/opt/conda/lib/python3.12/site-packages").glob("flash_attn_2_cuda*.so")
    import torch
    import triton
    report = {
        "stage": "2A-2", "device": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
        "triton": triton.__version__, "libinfiniops_sha256": digest(lib),
        "flash_attn_2_cuda_sha256": digest(flash),
        "locked_commits": {name: subprocess.check_output(
            ["git","-C",str(root / "src" / name),"rev-parse","HEAD"], text=True).strip()
            for name in ("InfiniOps","InfiniLM","NineToothed")},
        "timing": "BF16, default PyTorch stream, GPU start/stop events around one warmed callable; 3 warmups and 9 samples, median. Four untimed GEMMs queued before the event. Includes enqueue gaps and output layout conversion; isolated kernel durations are reported separately for single-row RMSNorm.",
        "correctness": "All elements tested on fixed seed 421. BF16 add and rounded RMS residual require exact equality. Per-reference absolute and relative tolerances, mismatch counts, and max absolute error are stored in each row.",
        "paths": {"conv": "Native slot 0; torch F.conv2d; NineToothed GEMM plus FP32 bias, with torch patch packing and NCHW restoration inside timing. CUDA generic WMMA compilation diagnosed undeclared wmma; the timed code uses a process-local wmma=false profile and mxcc -O3 -x maca --offload-arch=xcore1000.",
                  "norm": "Slot 0 updates both tensors in place. NT reads disjoint inputs and writes both outputs, with a masked 4096-element tile and FP32 division by 3584. Expanded weight view has zero row stride.",
                  "add": "Slot 0 and NT see unmaterialized broadcast bias or full residual. NT views contiguous leading axes as rows.",
                  "vision": "Slot 16, optional lengths and block table absent, K/V supplied as dense tensors. Maximum error covers all elements. Sync count brackets one warmed provider call and excludes measurement and reference synchronization. 27-layer figure is an extrapolation."},
        "decode_sync": decode_stack(build / "decode.log"),
        "rows": rows, "decode_norm_kernel_only": kernel_samples(build / "norm-trace"),
    }
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    main(args.build,args.out)
