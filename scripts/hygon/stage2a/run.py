"""Run all Stage 2A Hygon BW1000 (gfx936) microbenchmarks and save bench.json."""

import json

import torch
from aot import OUT
from paged_decode import benchmark_paged_decode
from vector import elementwise, layer, rms, rope
from vision import attention, convolution


def main():
    torch.manual_seed(0)
    rows = []

    # Goldmine 1: Patch Conv (real packed, square, single image, non-64 oc=70)
    rows.extend(
        [
            convolution(10, 14, 14364, 1152),
            convolution(10, 448, 448, 1152),
            convolution(1, 448, 448, 1152),
            convolution(2, 112, 112, 70),
        ]
    )

    # Goldmine 2: SigLIP Vision Dense Non-Causal FA
    rows.extend(
        [
            attention(10, 1026),
            attention(2, 512),
            attention(1, 256),
        ]
    )

    # Goldmine 3: Prefill Vector / Reduction (Add, Gelu, SiluAndMul, LayerNorm)
    rows.extend(
        [
            elementwise("broadcast", 10260, 4304),
            elementwise("broadcast", 1024, 1152),
            elementwise("residual", 10260, 1152),
            elementwise("residual", 702, 3584),
            elementwise("residual", 1, 3584),
            elementwise("gelu", 10260, 4304),
            elementwise("gelu", 1026, 4304),
            elementwise("silu", 702, 18944),
            elementwise("silu", 64, 18944),
            layer(10260, 1152),
            layer(64, 3584),
        ]
    )

    # Goldmine 4: Decode High-Frequency Hotspots (FusedAddRmsNorm, RoPE, SiluAndMul)
    rows.extend(
        [
            rms(1, 3584),
            rms(4, 3584),
            rms(702, 3584),
            rope(1, 28),
            rope(2, 28),
            rope(4, 28),
            rope(1, 32),
            rope(2, 32),
            rope(4, 32),
            elementwise("silu", 1, 18944),
            elementwise("silu", 4, 18944),
        ]
    )

    # Task 2.5 (Optional): Split-KV Paged Decode vs linked slot 16
    rows.extend(benchmark_paged_decode())

    out_path = OUT / "bench.json"
    out_path.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved {len(rows)} benchmark cases to {out_path}", flush=True)


if __name__ == "__main__":
    main()
