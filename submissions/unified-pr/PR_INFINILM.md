# [2026秋季][1-1][2] Unified 6-Platform SigLIP Vision FlashAttention Dispatch

> **Base Commit**: `aad7f15105ac2da588065dec4876ffcf8e84da3f`
> **Patch**: `submissions/unified-pr/infinilm-unified-6platforms.patch` (`1 file changed, +110 / -1`, `143` diff lines)
> **Scope Guarantee**: Single-file minimal change restricted strictly to `csrc/models/minicpmv/siglip_vision.cpp`.
> **Related PRs**: `PR_NINETOOTHED.md` (NineToothed@`4295e9c7`) · `PR_INFINIOPS.md` (InfiniOps@`c81cd471`)

---

## 1. Motivation & Design

In `MiniCPM-V-2_6` under `--enable-paged-attn --attn paged-attn`, `SiglipAttention::forward` previously fell back to an unfused `Permute + Contiguous + GEMM + Softmax + GEMM` pipeline on all platforms (accounting for 30%–55% of image TTFT).

This PR adds a single, self-contained helper `ShouldUseVisionFlashAttn(...)` in `csrc/models/minicpmv/siglip_vision.cpp` that enables non-causal `FlashAttnWithKvcache` for SigLIP vision attention across all 6 platforms with strict safety & ablation guards:

1. **Unified Preconditions**:
   - Honors explicit `AttentionBackend::FLASH_ATTN` unchanged;
   - Respects `INFINI_OPS_DISABLE_NINETOOTHED=1` runtime kill switch (strictly reverting to stock `aad7f151` behavior);
   - Requires `!attention_mask`, non-empty `batch_size`, `BF16`/`FP16` dtype, and 16B alignment on `Q`/`K`/`V`.
2. **Per-Device Active-Slot Probe (Prevents `WITH_NINETOOTHED=OFF` Mis-Dispatch)**:
   - `kNvidia` & `kAscend`: requires active `FlashAttnWithKvcache` slot `0` **and** `Add` slot `9` (`kNvidia` further checks `seq_len >= 64, 0 < head_dim <= 256, head_dim % 8 == 0`).
   - `kMetax`: requires active linked `FlashAttnWithKvcache` slot `16` **and** `Add` slot `9`, plus general dense shape guard.
   - `kHygon`: requires a non-9 `FlashAttnWithKvcache` provider (linked slot `16`, since slot `9` is paged-decode only) **and** `Add` slot `9`, plus general dense shape guard.
   - `kIluvatar` & `kMoore`: requires active NineToothed `FlashAttnWithKvcache` slot `9` and exact SigLIP dense vision shape (`seq_len >= 256, num_heads == 16, head_dim == 72`).
   - All other devices fall back safely to stock behavior.

---

## 2. Build & Reproduction Entry Point

```bash
# Build & install InfiniLM against the unified InfiniOps SDK (example for xmake)
xmake f -m release --infinirt="$INFINI_ROOT" --infiniops="$INFINI_ROOT" --infiniccl="$INFINI_ROOT"
xmake build -j8 infinilm_runtime _infinilm
# Sync libinfiniops.so & libinfinilm_runtime.so into python/infinilm/_lib/

# Official 8-point benchmark (image + text)
python examples/bench.py --model "$MODEL_DIR" --enable-paged-attn --attn paged-attn \
  --block-size 256 --tp 1 --batch-size 1 --input-len 32 --output-len 32 \
  --image "$MODEL_DIR/assets/radar_final.png"

# Full 57-subject MMLU correctness check
python test/bench/test_benchmark.py --model "$MODEL_DIR" --benchmark mmlu \
  --subject all --enable-paged-attn --attn paged-attn --tp 1
```

---

## 3. Runtime Ablation & Kill Switch

Setting `INFINI_OPS_DISABLE_NINETOOTHED=1` immediately bypasses the vision FlashAttention fast path (when `--attn paged-attn`) and disables all slot-9 NineToothed kernels in `InfiniOps`, guaranteeing 100% parity with stock `InfiniLM@aad7f151`.

---

## 4. Official 6-Platform End-to-End Results (`OpenBMB/MiniCPM-V-2_6`, BF16)

| Platform | Hardware & Config | Image 8-Point Score (`/ 160.0`) | Image Prefill / Decode | Text 8-Point Score (`/ 160.0`) | Max Peak VRAM | Full 57-Subj MMLU `|Δacc|` |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| **Moore Threads** | MTT S4000 (`--tp 1`) | **`+152.0`** (`+151.986`) | `+80.000 / +71.986` | **`+87.5`** (`+87.508`) | `38.91 GiB` | **`0.0285 pp`** PASS |
| **Iluvatar** | BI-V150 (`--tp 2`) | **`+136.2`** (`+136.213`) | `+80.000 / +56.213` | **`+90.4`** (`+90.376`) | `30.23 GiB` | **`0.1139 pp`** PASS |
| **MetaX** | C500 (`--tp 1`) | **`+96.7`** (`+96.718`) | `+80.000 / +16.718` | **`+23.0`** (`+22.950`) | `39.26 GiB` | **`0.1211 pp`** PASS |
| **Hygon** | BW1000 (`--tp 1`) | **`+89.3`** (`+89.335`) | `+80.000 / +9.335` | **`+13.6`** (`+13.584`) | `38.66 GiB` | **`0.1496 pp`** PASS |
| **NVIDIA** | L20 (`--tp 1`) | **`+80.1`** (`+80.079`) | `+80.000 / +0.079` | **`+1.3`** (`+1.301`) | `38.36 GiB` | **`0.0356 pp`** PASS |
| **Huawei Ascend** | 910B2 (`--tp 1`) | **`+25.8`** (`+25.79`) | `+24.27 / +1.52` | **`+0.2`** (`+0.20`) | `44.89 GiB` | **`0.1638 pp`** PASS |
