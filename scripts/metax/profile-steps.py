"""Mark each scheduler step for mcTracer in a short radar benchmark."""

import ctypes
import runpy
from functools import wraps
from itertools import count
from pathlib import Path

import torch  # Initialize MACA before InfiniLM loads linked flash-attn.
from infinilm.llm.llm import LLMEngine


def main():
    bench = runpy.run_path(str(Path(__file__).resolve().parents[1] / "bench-minicpmv-baseline.py"))
    mctx = ctypes.CDLL("libmcToolsExt.so")
    mctx.mctxRangePushA.argtypes = [ctypes.c_char_p]
    original = LLMEngine.step
    steps = count()

    @wraps(original)
    def measured(self, *args, **kwargs):
        mctx.mctxRangePushA(f"stage1-step-{next(steps)}".encode())
        try:
            return original(self, *args, **kwargs)
        finally:
            mctx.mctxRangePop()

    LLMEngine.step = measured
    try:
        bench["run_bench"](4, warmup=1, repeats=1, device="metax")
    finally:
        LLMEngine.step = original


if __name__ == "__main__":
    main()
