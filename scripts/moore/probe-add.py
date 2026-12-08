"""Run the BF16 Triton check on MTT S4000 or emit the same add for the C++ MUSA check."""

import argparse
from pathlib import Path

import ninetoothed as nt
import torch
import torch_musa  # noqa: F401
from ninetoothed.compiler import lower


def arrange(x, y, out):
    return tuple(t.tile((128,)) for t in (x, y, out))


def add(x, y, out):
    out = x + y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("triton", "cuda"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--platform",
        default="moore-threads-mtt-s5000",
        help="NineToothed platform profile accepting device_types=('musa',)",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tensors = tuple(nt.Tensor(1, dtype=nt.bfloat16) for _ in range(3))
    options = dict(backend=args.backend, kernel_name="stage1_add", output_dir=args.out_dir)
    if args.backend == "cuda":
        lower(arrange, add, tensors, write=True, **options)
        return

    kernel = nt.make(
        arrange,
        add,
        tensors,
        platform=args.platform,
        max_num_configs=1,
        **options,
    )
    torch.manual_seed(421)
    x, y = (torch.randn(1027, device="musa", dtype=torch.bfloat16) for _ in range(2))
    out = torch.full_like(x, float("nan"))
    kernel(x, y, out)
    torch.musa.synchronize()
    torch.testing.assert_close(out, x + y, rtol=0, atol=0)
    matches = int(
        (out.cpu().view(torch.int16) == (x + y).cpu().view(torch.int16)).sum().item()
    )
    print(f"Triton BF16 add: PASS {matches}/{out.numel()}")


if __name__ == "__main__":
    main()
