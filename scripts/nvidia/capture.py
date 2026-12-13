"""Trace one warmed four-token request from $W, optionally including its warmup."""

import argparse
import hashlib
import json
import os
import runpy
from pathlib import Path

import torch
from infinilm.llm.llm import LLMEngine


def verify_library(output):
    maps = Path("/proc/self/maps").read_text().splitlines()
    paths = {line.split()[-1] for line in maps if "/libinfiniops.so" in line}
    if len(paths) != 1:
        raise RuntimeError(paths)
    files = dict(
        installed=Path(os.environ["INFINI_ROOT"]) / "lib/libinfiniops.so",
        packaged=Path("src/InfiniLM/python/infinilm/_lib/libinfiniops.so").resolve(),
        mapped=Path(paths.pop()),
    )
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}
    if len(set(hashes.values())) != 1:
        raise RuntimeError(hashes)
    (output / "library.json").write_text(json.dumps(dict(paths=files, sha256=hashes), default=str))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("logs"))
    parser.add_argument("--trace-warmup", action="store_true")
    options = parser.parse_args()
    output = options.output_dir
    output.mkdir(parents=True, exist_ok=True)
    first_step = 0 if options.trace_warmup else 4
    if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        raise RuntimeError("Kineto CUDA unavailable")
    bench = runpy.run_path(str(Path(__file__).parents[1] / "bench-minicpmv-baseline.py"))
    original = LLMEngine.step
    index = 0
    profile = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    )

    def measured(engine, *args, **kwargs):
        nonlocal index
        step = index
        index += 1
        if step < first_step:
            return original(engine, *args, **kwargs)
        if step == first_step:
            verify_library(output)
            torch.cuda.synchronize()
            profile.start()
        label = f"nvidia-warmup-{step}" if step < 4 else f"nvidia-step-{step - 4}"
        try:
            with torch.profiler.record_function(label):
                return original(engine, *args, **kwargs)
        finally:
            if step == 7:
                profile.stop()
                profile.export_chrome_trace(str(output / "cuda-trace.json"))

    LLMEngine.step = measured
    try:
        result = bench["run_bench"](4, warmup=1, repeats=1, device="cuda")
    finally:
        LLMEngine.step = original
    if index != 8:
        raise RuntimeError(f"Expected eight scheduler steps, got {index}")
    (output / "profile-ids.json").write_text(json.dumps(result["sample_token_ids"]))


if __name__ == "__main__":
    main()
