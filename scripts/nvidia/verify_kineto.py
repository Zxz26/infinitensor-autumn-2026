"""Reduce CUDA traces from capture.py. Include the warmup for NT_OFF only."""

import json
from collections import Counter
from pathlib import Path

from summarize import symbol


def load(path):
    return json.loads(path.read_text())


def nt_counts(kernels):
    return Counter(symbol(event["name"]) for event in kernels if "nt_nvidia_" in event["name"])


def reduce_trace(folder):
    events = load(folder / "cuda-trace.json")["traceEvents"]
    kernels = [event for event in events if event.get("cat") == "kernel"]
    marks = sorted(
        (
            event
            for event in events
            if event.get("cat") == "user_annotation" and event["name"].startswith("nvidia-")
        ),
        key=lambda event: event["ts"],
    )
    expected = [f"nvidia-step-{index}" for index in range(4)]
    if folder.name == "NT_OFF":
        expected = [f"nvidia-warmup-{index}" for index in range(4)] + expected
    if [mark["name"] for mark in marks] != expected:
        raise ValueError("Incomplete Kineto step annotations")

    steps = []
    for mark in marks:
        start = mark["ts"]
        end = start + mark["dur"]
        active = [event for event in kernels if start <= event["ts"] < end]
        if not active:
            raise ValueError(f"Missing CUPTI kernels in {mark['name']}")
        syncs = [
            event
            for event in events
            if event.get("cat") == "cuda_runtime"
            and event["name"] == "cudaStreamSynchronize"
            and start <= event["ts"] < end
        ]
        times = Counter()
        counts = Counter()
        for event in active:
            name = symbol(event["name"]).split("::")[-1]
            times[name] += event["dur"]
            counts[name] += 1
        steps.append(
            dict(
                step=mark["name"],
                wall_ms=mark["dur"] / 1000,
                kernel_ms=round(sum(times.values()) / 1000, 6),
                total_kernels=len(active),
                stream_sync_count=len(syncs),
                stream_sync_host_ms=round(sum(event["dur"] for event in syncs) / 1000, 6),
                nt_counts=nt_counts(active),
                flash_splitkv=counts["flash_fwd_splitkv_kernel"],
                kernels=[
                    dict(name=name, count=counts[name], ms=round(duration / 1000, 6))
                    for name, duration in times.most_common()
                    if name.startswith("nt_nvidia_") or name in ("ConvKernel", "AddKernel")
                ],
            )
        )

    measured = steps[-4:]
    totals = nt_counts(kernels)
    counts = sum((step["nt_counts"] for step in measured), Counter())
    if totals != counts or [step["stream_sync_count"] for step in measured] != [24, 10, 10, 10]:
        raise ValueError((totals, steps))
    if measured[0]["flash_splitkv"] != 55:
        raise ValueError("Expected 27 vision and 28 language attention kernels")
    return dict(
        library=load(folder / "library.json"),
        sample_token_ids=load(folder / "profile-ids.json"),
        all_trace_nt_counts=totals,
        all_trace_nt_total=sum(totals.values()),
        measured_4step_nt_counts=counts,
        measured_4step_nt_total=sum(counts.values()),
        warmup=steps[:-4],
        steps=measured,
    )


def main():
    root = Path("logs/b2")
    off, on = (reduce_trace(root / mode) for mode in ("NT_OFF", "NT_ON"))
    expected = dict(
        nt_nvidia_conv_bias_bf16_kernel=1,
        nt_nvidia_add_broadcast_bf16_kernel=140,
        nt_nvidia_add_residual_bf16_kernel=55,
        nt_nvidia_gelu_none_bf16_kernel=27,
        nt_nvidia_silu_and_mul_bf16_kernel=28,
    )
    if off["all_trace_nt_total"] or on["measured_4step_nt_counts"] != expected:
        raise ValueError((off["all_trace_nt_counts"], on["measured_4step_nt_counts"]))
    if off["library"]["sha256"] != on["library"]["sha256"]:
        raise ValueError("Library identity changed between modes")
    report = dict(NT_OFF=off, NT_ON=on)
    (root / "kineto.json").write_text(json.dumps(report, indent=2) + "\n")
    for mode, result in report.items():
        print(mode, result["all_trace_nt_total"], result["steps"][0]["kernel_ms"])


if __name__ == "__main__":
    main()
