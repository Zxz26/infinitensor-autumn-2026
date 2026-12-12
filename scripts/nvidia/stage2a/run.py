"""Run independent cases from $W. Keep raw samples for every configuration."""

import argparse
import json
import shutil

import torch
from aot import OUT


def cases(group):
    if group in ("vision", "recheck"):
        from vision import attention, convolution

        for shape in (
            (10, 14, 14364, 1152),
            (10, 448, 448, 1152),
            (1, 448, 448, 1152),
            (2, 112, 112, 70),
        ):
            yield convolution, shape
        for shape in ((10, 1026), (1, 256), (2, 512)):
            yield attention, shape
    if group == "vector":
        from vector import elementwise, layer, rms, rope

        shapes = {
            "broadcast": [(10260, 4304), (1024, 1152)],
            "residual": [(10260, 1152), (702, 3584), (1, 3584)],
            "gelu": [(10260, 4304), (1026, 4304)],
            "silu": [(702, 18944), (64, 18944), (1, 18944), (4, 18944)],
        }
        for name, sizes in shapes.items():
            for shape in sizes:
                yield elementwise, (name, *shape)
        for shape in ((10260, 1152), (64, 3584)):
            yield layer, shape
        for rows in (1, 4, 702):
            yield rms, (rows, 3584)
        for batch in (1, 2, 4):
            for heads in (28, 32):
                yield rope, (batch, heads)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=("vision", "vector", "recheck"))
    group = parser.parse_args().group
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    for index, (function, args) in enumerate(cases(group)):
        if group == "recheck" and index not in (0, 4):
            continue
        if shutil.disk_usage(OUT).free < 12 * 2**30:
            raise RuntimeError("Insufficient disk space")
        torch.manual_seed(421 + index)
        rows.append(function(*args))
        (OUT / f"{group}.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    main()
