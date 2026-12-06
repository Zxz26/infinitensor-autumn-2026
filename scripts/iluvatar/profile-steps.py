"""Capture a warmed four-token radar request using the Corex Kineto backend."""

import argparse
import runpy
from pathlib import Path

import torch
from infinilm.llm.llm import LLMEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    bench = runpy.run_path(str(Path(__file__).resolve().parents[1] / "bench-minicpmv-baseline.py"))
    original = LLMEngine.step
    index = 0
    profile = torch.profiler.profile(activities=[
        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
    ])

    def measured(engine, *args, **kwargs):
        nonlocal index
        step = index
        index += 1
        if step < 4:
            return original(engine, *args, **kwargs)
        if step == 4:
            profile.start()
        try:
            with torch.profiler.record_function(f"iluvatar-step-{step - 4}"):
                return original(engine, *args, **kwargs)
        finally:
            if step == 7:
                profile.stop()
                profile.export_chrome_trace(str(trace_path))

    trace_path = args.trace
    LLMEngine.step = measured
    try:
        bench["run_bench"](4, warmup=1, repeats=1, device="iluvatar")
    finally:
        LLMEngine.step = original
    if index != 8:
        raise RuntimeError(f"Expected eight scheduler steps, got {index}")


if __name__ == "__main__":
    main()
