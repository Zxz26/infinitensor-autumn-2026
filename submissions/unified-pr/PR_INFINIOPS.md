# [2026秋季][1-1][2] Unified 6-Platform NineToothed Slot-9 Operators & Zero-Inversion Dispatch

> **Base Commit**: `c81cd47117ca87bc7675c18117bb43eb25301670`
> **Patch**: `submissions/unified-pr/infiniops-unified-6platforms.patch` (`120 files changed, +13577 / -115`, `14,788` diff lines)
> **Public Interface Guarantee**: **`src/base/` has 0 lines modified.**
> **Related PRs**: `PR_NINETOOTHED.md` (NineToothed@`4295e9c7`) · `PR_INFINILM.md` (InfiniLM@`aad7f151`)

---

## 1. Motivation & Unified Architecture

This PR integrates high-ROI NineToothed slot-9 AOT operators and zero-inversion runtime dispatch across **all 6 accelerator platforms** (NVIDIA, Hygon, Iluvatar, MetaX, Moore Threads, Huawei Ascend) with strict platform isolation and **zero changes to `src/base/`**:

1. **Deduplicated Core Dispatch (`src/operator.h`)**:
   - Single `detail::IsNineToothedDisabled()` checking `INFINI_OPS_DISABLE_NINETOOTHED=1`, unified `detail::IsNineToothedDevice()` / `detail::IsNineToothedGpuDevice()`, and compile-time `HasAnyNineToothedImplementation()`.
   - Unified `CacheKey::AbsorbAlignment` (16B alignment key absorption for all 5 Triton AOT GPU backends + explicit alignment overload for Ascend RoPE) prevents stale cache hits between 16B-aligned fast paths and unaligned fallback tensors.
   - Unified `DefaultConfig` & `SelectWithDevice`: prioritizes slot 9 automatically when active and enabled, seamlessly falls back to native slot 0/16 when `supports()` returns `false` or when `INFINI_OPS_DISABLE_NINETOOTHED=1` (clearing thread-local cache cleanly on same-process toggle).

2. **Unified Build & Wrapper Generation (`CMakeLists.txt`, `src/CMakeLists.txt`, `scripts/generate_wrappers.py`)**:
   - Enables `WITH_NINETOOTHED=ON` across all 6 backends via a single mutually exclusive `if/elseif` codegen dispatch (with SHA-256 incremental caching in every platform's `build.py` / `generate.py`).
   - `scripts/generate_wrappers.py`: unified `_matches_scan_dir()` restricts `src/ninetoothed/<device>/` exclusively to the active device — verified across all **12 combinations** (`6 devices × {WITH_NINETOOTHED=ON, OFF}`) with **0 cross-platform header leaks** and **0 slot-9 registrations** when `WITH_NINETOOTHED=OFF`.

3. **Modular Platform Operator Suites (`src/ninetoothed/<platform>/`)**:
   - Every Triton GPU platform follows an identical layout: `build.py` + `recipes/*.py` + zero-heap stack-array `views.hpp` (with dynamic growing persistent `ScratchPool` for `B=1..16` Split-KV Decode) + concise operator headers with explicit shape-specialization contract comments above `supports()`.
   - Minimal baseline runtime/native fixes kept strictly isolated per platform (`src/native/cuda/ops/argmax/kernel.{cuh,h}` Release error checks; `iluvatar`/`moore` native registrations; `hygon`/`metax` linked FlashAttention compatibility; `ascend` native `Convolution`/`Gelu`/`LayerNorm`/non-causal `FlashAttnWithKvcache` & 2 MB hugepage `WorkspacePool`).

| Platform | Slot-9 Operators (Count) | Key High-ROI Kernels & `B=16` Guards |
| --- | --- | --- |
| **NVIDIA** | 4 (`add`, `convolution`, `gelu`, `silu_and_mul`) | 6D zero-copy Conv, `div16` Add/Gelu/SiluAndMul (`rows=16, hidden>=16384`), 12 AOT kernels |
| **Hygon** | 7 (`add`, `convolution`, `flash_attn_with_kvcache`, `fused_add_rms_norm`, `gelu`, `rotary_embedding`, `silu_and_mul`) | Split-KV Decode (`S4/S16`, `B>=8` tunes `S16` threshold), 2D `div16` SiluAndMul, `nw=4` FusedAddRmsNorm, 24 kernels |
| **Iluvatar** | 7 (`add`, `convolution`, `flash_attn_varlen_func`, `flash_attn_with_kvcache`, `gelu`, `layer_norm`, `rotary_embedding`) | TP=1/2 (`14Q/2KV` & `28Q/4KV`) Split-KV Decode + Paged Prefill + Dense Vision FA (`16×72`), dynamic `ScratchPool` |
| **MetaX** | 8 (`add`, `convolution`, `flash_attn_with_kvcache`, `fused_add_rms_norm`, `gelu`, `layer_norm`, `rotary_embedding`, `silu_and_mul`) | Zero-sync Split-KV Decode, 3D fused RoPE, 6D clamped-bias Conv, 2D `div16` SiluAndMul/FusedAddRmsNorm |
| **Moore** | 7 (`add`, `convolution`, `flash_attn_varlen_func`, `flash_attn_with_kvcache`, `gelu`, `rotary_embedding`, `silu_and_mul`) | Dual-tier Split-KV Decode (`B>4` pure `S4` saving 4× scratch), Paged Prefill (`total>=128`), Dense Vision FA, 26 kernels |
| **Ascend** | 8 (`add`, `fused_add_rms_norm`, `gelu`, `layer_norm`, `rms_norm`, `rotary_embedding`, `silu_and_mul`, `softmax`) | 48-core `dav-c220-vec` AscendC UB pipelines with `B=16` large-Prefill zero-inversion caps |

---

## 2. Build & Regression Test Commands

```bash
# Common CMake pattern (replace <BACKEND> with NVIDIA / HYGON / ILUVATAR / METAX / MOORE / ASCEND)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DWITH_CPU=ON -DWITH_<BACKEND>=ON -DWITH_NINETOOTHED=ON \
  -DNINETOOTHED_PYTHON_EXECUTABLE="$(which python)" \
  -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT"
cmake --build build --target infiniops -j8
cmake --install build

# Per-platform BF16+FP16 zero-inversion A/B & guardrail regression suites
bash tests/nvidia/run.sh    # 52/52 PASS
bash tests/hygon/run.sh     # 74/74 A/B + 6/6 guardrails PASS
bash tests/iluvatar/run.sh  # 100% PASS (TP=1/2, B=1..16, alignment & ablation)
bash tests/metax/run.sh     # 100% PASS (8 ops, 2B offset fallback & kv_bound)
bash tests/moore/run.sh     # 78/78 PASS (dual-dtype, B=16 growth & same-process 0-NT)
```

---

## 3. Runtime Ablation & Kill Switch

```bash
# Strict 0-NineToothed baseline (0 slot-9 kernels launched; same-process toggle supported)
export INFINI_OPS_DISABLE_NINETOOTHED=1

# Re-enable NineToothed slot-9 fast paths
unset INFINI_OPS_DISABLE_NINETOOTHED
```

---

## 4. Official 6-Platform End-to-End Results (`OpenBMB/MiniCPM-V-2_6`, BF16)

| Platform | Hardware & Config | Ops Regression | Image 8-Point Score (`/ 160.0`) | Text 8-Point Score (`/ 160.0`) | Full 57-Subj MMLU `|Δacc|` (`<= 1.0 pp`) |
| --- | --- | --- | ---: | ---: | ---: |
| **Moore Threads** | MTT S4000 (`--tp 1`) | 78/78 PASS | **`+152.0`** (`+151.986`) | **`+87.5`** (`+87.508`) | **`0.0285 pp`** PASS |
| **Iluvatar** | BI-V150 (`--tp 2`) | 100% PASS | **`+136.2`** (`+136.213`) | **`+90.4`** (`+90.376`) | **`0.1139 pp`** PASS |
| **MetaX** | C500 (`--tp 1`) | 100% PASS | **`+96.7`** (`+96.718`) | **`+23.0`** (`+22.950`) | **`0.1211 pp`** PASS |
| **Hygon** | BW1000 (`--tp 1`) | 74/74 + 6/6 PASS | **`+89.3`** (`+89.335`) | **`+13.6`** (`+13.584`) | **`0.1496 pp`** PASS |
| **NVIDIA** | L20 (`--tp 1`) | 52/52 PASS | **`+80.1`** (`+80.079`) | **`+1.3`** (`+1.301`) | **`0.0356 pp`** PASS |
| **Huawei Ascend** | 910B2 (`--tp 1`) | 100% PASS | **`+25.8`** (`+25.79`) | **`+0.2`** (`+0.20`) | **`0.1638 pp`** PASS |
