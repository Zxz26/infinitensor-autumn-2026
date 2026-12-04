"""Independently isolate each Decode RMSNorm device kernel in a warmed MCTX range."""
import argparse
import ctypes
from pathlib import Path

import torch
import metax_native_probe
from stage2a2_nt import prepare


def main(build):
    torch.manual_seed(421)
    mctx = ctypes.CDLL("libmcToolsExt.so")
    mctx.mctxRangePushA.argtypes = [ctypes.c_char_p]
    x, r = (torch.randn(1, 1, 3584, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    w = torch.randn_like(x).flatten()
    a, b = x.clone(), r.clone()
    out, summed = torch.empty_like(x), torch.empty_like(r)
    for backend in ("native", "cuda", "triton"):
        if backend == "native":
            run = metax_native_probe.prepare("norm", [x,r,w], torch.cuda.current_stream().cuda_stream)
        else:
            run = prepare("norm", backend, build, x, r, w, out, summed)
        for i in range(12):
            x.copy_(a)
            r.copy_(b)
            torch.cuda.synchronize()
            if i >= 3:
                mctx.mctxRangePushA(f"stage2-norm-{backend}-{i-3}".encode())
            try:
                run()
                torch.cuda.synchronize()
            finally:
                if i >= 3:
                    mctx.mctxRangePop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, type=Path)
    with torch.inference_mode():
        main(parser.parse_args().build)
