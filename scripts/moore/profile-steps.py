"""Capture a warmed four-token radar request using the MUSA PrivateUse1 Kineto backend."""

import argparse
import runpy
from pathlib import Path

import torch
import torch_musa  # noqa: F401
from infinilm.llm.llm import LLMEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    bench = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "bench-minicpmv-baseline.py")
    )
    original = LLMEngine.step
    index = 0
    profile = torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.PrivateUse1,
        ]
    )

    def measured(engine, *step_args, **step_kwargs):
        nonlocal index
        step = index
        index += 1
        if step < 4:
            return original(engine, *step_args, **step_kwargs)
        if step == 4:
            profile.start()
        try:
            with torch.profiler.record_function(f"moore-step-{step - 4}"):
                return original(engine, *step_args, **step_kwargs)
        finally:
            if step == 7:
                profile.stop()
                args.trace.parent.mkdir(parents=True, exist_ok=True)
                profile.export_chrome_trace(str(args.trace))

    LLMEngine.step = measured
    try:
        bench["run_bench"](4, warmup=1, repeats=1, device="musa")
    finally:
        LLMEngine.step = original
    if index != 8:
        raise RuntimeError(f"Expected eight scheduler steps, got {index}")


if __name__ == "__main__":
    main()
