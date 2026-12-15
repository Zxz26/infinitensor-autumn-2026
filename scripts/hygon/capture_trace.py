"""Capture 1 Prefill + 3 Decode warmed Kineto/ROCTracer trace on Hygon DCU."""

import argparse
import hashlib
import json
import os
import runpy
from pathlib import Path

import torch
from infinilm.llm.llm import LLMEngine


def verify_library(output_dir: Path):
    maps = Path("/proc/self/maps").read_text(encoding="utf-8").splitlines()
    mapped_paths = {line.split()[-1] for line in maps if "/libinfiniops.so" in line}
    if len(mapped_paths) != 1:
        raise RuntimeError(f"Expected 1 mapped libinfiniops.so, found {mapped_paths}")
    files = {
        "installed": Path(os.environ["INFINI_ROOT"]) / "lib/libinfiniops.so",
        "packaged": Path("src/InfiniLM/python/infinilm/_lib/libinfiniops.so").resolve(),
        "mapped": Path(mapped_paths.pop()),
    }
    hashes = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in files.items()
    }
    if len(set(hashes.values())) != 1:
        raise RuntimeError(f"libinfiniops.so SHA-256 mismatch: {hashes}")
    payload = {
        "paths": {name: str(path) for name, path in files.items()},
        "sha256": hashes,
    }
    (output_dir / "library.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("logs"))
    parser.add_argument("--trace-warmup", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    first_step = 0 if args.trace_warmup else 4

    if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        raise RuntimeError("Kineto CUDA/ROCm activity unavailable")

    bench_mod = runpy.run_path(str(Path(__file__).parents[1] / "bench-minicpmv-baseline.py"))
    orig_step = LLMEngine.step
    step_counter = 0
    prof = torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    )

    def traced_step(engine, *step_args, **step_kwargs):
        nonlocal step_counter
        step_idx = step_counter
        step_counter += 1
        if step_idx < first_step:
            return orig_step(engine, *step_args, **step_kwargs)
        if step_idx == first_step:
            verify_library(output_dir)
            torch.cuda.synchronize()
            prof.start()
        label = f"hygon-warmup-{step_idx}" if step_idx < 4 else f"hygon-step-{step_idx - 4}"
        try:
            with torch.profiler.record_function(label):
                return orig_step(engine, *step_args, **step_kwargs)
        finally:
            if step_idx == 7:
                torch.cuda.synchronize()
                prof.stop()
                prof.export_chrome_trace(str(output_dir / "hygon-trace.json"))

    LLMEngine.step = traced_step
    try:
        result = bench_mod["run_bench"](4, warmup=1, repeats=1, device="hygon")
    finally:
        LLMEngine.step = orig_step

    if step_counter != 8:
        raise RuntimeError(f"Expected 8 scheduler steps, got {step_counter}")
    (output_dir / "profile-ids.json").write_text(
        json.dumps(result["sample_token_ids"]) + "\n", encoding="utf-8"
    )
    print("Captured trace to", output_dir / "hygon-trace.json", flush=True)


if __name__ == "__main__":
    main()
