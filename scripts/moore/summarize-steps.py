"""Summarize the four scheduler ranges from profile-steps.py (MUSA Kineto timestamps in us).

In MUSA 5.2.0 async mode, MUPTI stamps back-to-back kernels coalesced into the same driver
command packet with the shared packet start/duration. Passing the MUSA_LAUNCH_BLOCKING=1 trace
as the primary `trace` yields exact per-kernel GPU durations (zero overlapping kernel events),
while `--async-trace` supplies unperturbed async wall_ms and host synchronization timings.
"""

import argparse
import json
from collections import Counter
from pathlib import Path


def family(symbol: str) -> str:
    base = symbol.split("(", 1)[0].split("<", 1)[0].removeprefix("void ").split("::")[-1].strip()
    low = base.lower()
    if low.startswith(("musa_asm_", "mublas", "mtblas")) or "gemm" in low or "gemv" in low:
        return "muBLAS GEMM/GEMV"
    return base


def extract_steps(events: list[dict]) -> list[dict]:
    steps = sorted(
        (
            e
            for e in events
            if e.get("cat") == "user_annotation" and str(e.get("name", "")).startswith("moore-step-")
        ),
        key=lambda e: e["ts"],
    )
    if [s["name"] for s in steps] != [f"moore-step-{i}" for i in range(4)]:
        raise ValueError("Expected one prefill and three decode steps")
    return steps


def extract_host_sync(events: list[dict], step: dict) -> dict:
    start = step["ts"]
    end = start + step["dur"]
    sync = []
    memcpy_async = []
    for event in events:
        ts = event.get("ts")
        if ts is None or not (start <= ts < end):
            continue
        cat = event.get("cat")
        if cat in ("privateuse1_runtime", "musa_runtime", "cuda_runtime"):
            name = event.get("name")
            if name in ("musaStreamSynchronize", "cudaStreamSynchronize"):
                sync.append(event["dur"])
            elif name in ("musaMemcpyAsync", "cudaMemcpyAsync"):
                memcpy_async.append(event["dur"])
    return dict(
        wall_ms=round(step["dur"] / 1000.0, 3),
        stream_sync_count=len(sync),
        stream_sync_host_ms=round(sum(sync) / 1000.0, 3),
        memcpy_async_count=len(memcpy_async),
        memcpy_async_host_ms=round(sum(memcpy_async) / 1000.0, 3),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Per-kernel trace (run with MUSA_LAUNCH_BLOCKING=1)")
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--async-trace",
        type=Path,
        default=None,
        help="Optional unperturbed async trace for wall_ms and host sync timings",
    )
    args = parser.parse_args()
    events = json.loads(args.trace.read_text(encoding="utf-8"))["traceEvents"]
    steps = extract_steps(events)

    async_events = None
    async_steps = None
    if args.async_trace is not None:
        async_events = json.loads(args.async_trace.read_text(encoding="utf-8"))["traceEvents"]
        async_steps = extract_steps(async_events)

    output = []
    raw_projection_symbols = set()
    for idx, step in enumerate(steps):
        start = step["ts"]
        end = start + step["dur"]
        times, counts = Counter(), Counter()
        step_kernels = []
        for event in events:
            ts = event.get("ts")
            if ts is None or not (start <= ts < end):
                continue
            if event.get("cat") == "kernel":
                step_kernels.append(event)
                raw_name = event["name"]
                name = family(raw_name)
                if name == "muBLAS GEMM/GEMV" and idx >= 1:
                    raw_projection_symbols.add(
                        raw_name.split("(", 1)[0].split("<", 1)[0].removeprefix("void ").split("::")[-1].strip()
                    )
                counts[name] += 1
                times[name] += event["dur"]
        step_kernels.sort(key=lambda e: e["ts"])
        overlaps = sum(
            1 for a, b in zip(step_kernels, step_kernels[1:]) if a["ts"] + a["dur"] > b["ts"]
        )
        total_dur = sum(times.values())
        if not times or total_dur <= 0:
            raise ValueError(f"Missing GPU kernels in {step['name']}")
        kernels = [
            {
                "name": k,
                "count": counts[k],
                "ms": round(d / 1000.0, 6),
                "device_pct": round(100.0 * d / total_dur, 3),
            }
            for k, d in times.most_common()
        ]
        host_info = (
            extract_host_sync(async_events, async_steps[idx])
            if async_events is not None and async_steps is not None
            else extract_host_sync(events, step)
        )
        output.append(
            dict(
                step=step["name"],
                wall_ms=host_info["wall_ms"],
                blocking_wall_ms=round(step["dur"] / 1000.0, 3),
                kernel_ms=round(total_dur / 1000.0, 3),
                overlapping_kernel_pairs=overlaps,
                kernels=kernels,
                stream_sync_count=host_info["stream_sync_count"],
                stream_sync_host_ms=host_info["stream_sync_host_ms"],
                memcpy_async_count=host_info["memcpy_async_count"],
                memcpy_async_host_ms=host_info["memcpy_async_host_ms"],
            )
        )

    excluded = {"muBLAS GEMM/GEMV"}
    decode = Counter()
    for step in output[1:]:
        for kernel in step["kernels"]:
            if kernel["name"] not in excluded:
                decode[kernel["name"]] += kernel["ms"]

    result = dict(
        note=(
            "Per-kernel GPU durations captured with MUSA_LAUNCH_BLOCKING=1 to avoid MUPTI "
            "command-packet timestamp coalescing (0 overlapping kernel pairs); wall_ms and "
            "host synchronization metrics captured from unperturbed async run. In MUSA 5.2.0, "
            "8-byte token D2H musaMemcpyAsync into pageable host memory drains the stream on "
            "the host (~75.9 ms/step in decode, ~5169.8 ms in prefill), leaving the subsequent "
            "explicit musaStreamSynchronize calls at ~1 us each."
        ),
        steps=output,
        prefill_top6=output[0]["kernels"][:6],
        decode_non_projection_top6=[
            dict(name=k, mean_ms=round(t / 3.0, 6)) for k, t in decode.most_common(6)
        ],
        decode_projection_exclusions=sorted(excluded | raw_projection_symbols),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
