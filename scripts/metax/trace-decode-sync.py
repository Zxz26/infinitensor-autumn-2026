"""Enable the local preload probe only during the second model step."""
import ctypes
import runpy
from pathlib import Path

import torch
from infinilm.llm.llm import LLMEngine


def main():
    region = ctypes.CDLL(None).metax_probe_region
    step = LLMEngine.step
    count = 0

    def measured(self, *args, **kwargs):
        nonlocal count
        count += 1
        if count != 2:
            return step(self, *args, **kwargs)
        region(1)
        try:
            return step(self, *args, **kwargs)
        finally:
            print("decode sync calls:", region(0))

    LLMEngine.step = measured
    try:
        path = Path(__file__).resolve().parents[1] / "bench-minicpmv-baseline.py"
        runpy.run_path(str(path))["run_bench"](2, warmup=0, repeats=1, device="metax")
    finally:
        LLMEngine.step = step


if __name__ == "__main__":
    main()
