"""Run from $W. Only the second four-token request is traced."""
import hashlib
import json
import os
import runpy
from pathlib import Path

import torch
from infinilm.llm.llm import LLMEngine


def verify_library():
    maps = Path("/proc/self/maps").read_text().splitlines()
    paths = {line.split()[-1] for line in maps if "/libinfiniops.so" in line}
    if len(paths) != 1:
        raise RuntimeError(paths)
    files = dict(installed=Path(os.environ["INFINI_ROOT"]) / "lib/libinfiniops.so",
                 packaged=Path("src/InfiniLM/python/infinilm/_lib/libinfiniops.so").resolve(),
                 mapped=Path(paths.pop()))
    hashes = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in files.items()}
    if len(set(hashes.values())) != 1:
        raise RuntimeError(hashes)
    Path("logs/library.json").write_text(json.dumps(dict(paths=files, sha256=hashes), default=str))


def main():
    if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        raise RuntimeError("Kineto CUDA unavailable")
    bench = runpy.run_path(str(Path(__file__).parents[1] / "bench-minicpmv-baseline.py"))
    original = LLMEngine.step
    index = 0
    profile = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                 torch.profiler.ProfilerActivity.CUDA])

    def measured(engine, *args, **kwargs):
        nonlocal index
        step = index
        index += 1
        if step < 4:
            return original(engine, *args, **kwargs)
        if step == 4:
            verify_library()
            torch.cuda.synchronize()
            profile.start()
        try:
            with torch.profiler.record_function(f"nvidia-step-{step - 4}"):
                return original(engine, *args, **kwargs)
        finally:
            if step == 7:
                profile.stop()
                profile.export_chrome_trace("logs/cuda-trace.json")

    LLMEngine.step = measured
    try:
        result = bench["run_bench"](4, warmup=1, repeats=1, device="cuda")
    finally:
        LLMEngine.step = original
    if index != 8:
        raise RuntimeError(f"Expected eight scheduler steps, got {index}")
    Path("logs/profile-ids.json").write_text(json.dumps(result["sample_token_ids"]))


if __name__ == "__main__":
    main()
