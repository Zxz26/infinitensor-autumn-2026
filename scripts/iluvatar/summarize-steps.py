"""Summarize the four scheduler ranges from profile-steps.py (Kineto timestamps in us)."""
import argparse
import json
from collections import Counter
from pathlib import Path


def family(symbol):
    return symbol.split("<", 1)[0].removeprefix("void ").split("::")[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    events = json.loads(args.trace.read_text())["traceEvents"]
    steps = sorted((e for e in events if e.get("cat") == "user_annotation"
                    and e["name"].startswith("iluvatar-step-")), key=lambda e: e["ts"])
    if [s["name"] for s in steps] != [f"iluvatar-step-{i}" for i in range(4)]:
        raise ValueError("Expected one prefill and three decode steps")
    output = []
    for step in steps:
        start = step["ts"]
        end = start + step["dur"]
        times, counts = Counter(), Counter()
        sync = []
        for event in events:
            if not start <= event.get("ts", 0) < end:
                continue
            if event.get("cat") == "kernel":
                if event["ts"] + event["dur"] > end:
                    raise ValueError("A kernel crosses a scheduler boundary")
                name = family(event["name"])
                counts[name] += 1
                times[name] += event["dur"]
            if event.get("cat") == "cuda_runtime" and event["name"] == "cudaStreamSynchronize":
                sync.append(event["dur"])
        kernels = [{"name": k, "count": counts[k], "ms": round(d / 1000, 6),
                    "device_pct": round(100 * d / times.total(), 3)} for k, d in times.most_common()]
        if not kernels:
            raise ValueError("Missing GPU kernels")
        output.append(dict(step=step["name"], wall_ms=round(step["dur"] / 1000, 3),
                           kernel_ms=round(times.total() / 1000, 3), kernels=kernels,
                           stream_sync_count=len(sync), stream_sync_host_ms=round(sum(sync) / 1000, 3)))
    excluded = {"gemm_tcu_h", "merge_fp32_splits"}
    decode = Counter()
    for step in output[1:]:
        for kernel in step["kernels"]:
            if kernel["name"] not in excluded:
                decode[kernel["name"]] += kernel["ms"]
    result = dict(steps=output, prefill_top6=output[0]["kernels"][:6],
                  decode_non_projection_top6=[dict(name=k, mean_ms=round(t / 3, 6))
                                              for k, t in decode.most_common(6)],
                  decode_projection_exclusions=sorted(excluded))
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
