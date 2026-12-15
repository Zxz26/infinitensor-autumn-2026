"""Verify Hygon Stage 2B ROCTracer/Kineto traces for NT_OFF (0 NT) and NT_ON."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def _is_nt_kernel(name: str) -> bool:
    return "nt_hygon_" in name


def _is_aten_expand(name: str) -> bool:
    low = name.lower()
    return ("at::native::" in low or "vectorized_elementwise_kernel" in low
            or "index_elementwise_kernel" in low or "unrolled_elementwise_kernel" in low)


def analyze_trace(trace_path: Path, step_prefix: str = "hygon-step-"):
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    events = data.get("traceEvents", [])

    # Locate host step ranges
    ranges = {}
    for ev in events:
        if ev.get("ph") == "X" and ev.get("name", "").startswith(("hygon-step-", "hygon-warmup-")):
            ts = ev["ts"]
            dur = ev.get("dur", 0.0)
            ranges[ev["name"]] = (ts, ts + dur)

    # Map correlation ID -> host range name via hipLaunchKernel / cudaLaunchKernel / runtime calls
    corr_to_step = {}
    sync_counts = Counter()
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        name = ev.get("name", "")
        ts = ev.get("ts", 0.0)
        if "runtime" in cat or "hip" in cat or "cuda" in cat:
            matched_step = None
            for sname, (s0, s1) in ranges.items():
                if s0 <= ts <= s1:
                    matched_step = sname
                    break
            if matched_step is None:
                continue
            if "StreamSynchronize" in name:
                sync_counts[matched_step] += 1
            corr = ev.get("args", {}).get("correlation")
            if corr is not None:
                corr_to_step[corr] = matched_step

    total_gpu_kernels = 0
    total_nt_kernels = 0
    step_nt = defaultdict(Counter)
    step_gpu_us = defaultdict(float)
    step_aten_expand = Counter()
    step_flash_fwd = Counter()

    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        if "kernel" not in cat:
            continue
        name = ev.get("name", "")
        dur = float(ev.get("dur", 0.0))
        corr = ev.get("args", {}).get("correlation")
        step = corr_to_step.get(corr, "unattributed")
        total_gpu_kernels += 1
        if _is_nt_kernel(name):
            total_nt_kernels += 1
            step_nt[step][name] += 1
        step_gpu_us[step] += dur
        if _is_aten_expand(name):
            step_aten_expand[step] += 1
        if "flash_fwd" in name or "mha_fwd" in name:
            step_flash_fwd[step] += 1

    official_steps = [f"{step_prefix}{i}" for i in range(4)]
    prefill_gpu_ms = round(step_gpu_us.get("hygon-step-0", 0.0) / 1000.0, 3)
    decode_gpu_ms = [
        round(step_gpu_us.get(f"hygon-step-{i}", 0.0) / 1000.0, 3) for i in (1, 2, 3)
    ]
    return {
        "total_gpu_kernels": total_gpu_kernels,
        "total_nt_kernels": total_nt_kernels,
        "stream_syncs": {s: sync_counts.get(s, 0) for s in official_steps},
        "prefill_gpu_ms": prefill_gpu_ms,
        "decode_gpu_ms": decode_gpu_ms,
        "decode_gpu_mean_ms": round(sum(decode_gpu_ms) / 3.0, 3),
        "prefill_nt_counts": dict(sorted(step_nt.get("hygon-step-0", {}).items())),
        "decode_step1_nt_counts": dict(sorted(step_nt.get("hygon-step-1", {}).items())),
        "decode_step2_nt_counts": dict(sorted(step_nt.get("hygon-step-2", {}).items())),
        "decode_step3_nt_counts": dict(sorted(step_nt.get("hygon-step-3", {}).items())),
        "aten_expand_counts": {s: step_aten_expand.get(s, 0) for s in official_steps},
        "flash_fwd_counts": {s: step_flash_fwd.get(s, 0) for s in official_steps},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--off-trace", type=Path, required=True)
    parser.add_argument("--on-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    off_res = analyze_trace(args.off_trace)
    on_res = analyze_trace(args.on_trace)

    assert off_res["total_nt_kernels"] == 0, (
        f"NT_OFF had {off_res['total_nt_kernels']} NineToothed kernels!"
    )
    assert on_res["total_nt_kernels"] > 0, "NT_ON had 0 NineToothed kernels!"
    for i in (1, 2, 3):
        key = f"hygon-step-{i}"
        assert on_res["aten_expand_counts"][key] == 0, (
            f"NT_ON Decode {key} still has ATen expand kernels: {on_res['aten_expand_counts']}"
        )

    payload = {"nt_off": off_res, "nt_on": on_res}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
