# [2026秋季][1-1][2] Unified 6-Platform NineToothed Backends (AscendC Vectorization + Triton AOT for Hygon / Iluvatar / MetaX / Moore / NVIDIA)

> **Base Commit**: `4295e9c767805b619418f9ab8d0692f186772b1b` (`NineToothed 0.26.0`)
> **Patch**: `submissions/unified-pr/ninetoothed-unified-6platforms.patch` ([patch statistics](../../HANDOFF.md))
> **Related PRs**: `PR_INFINIOPS.md` (InfiniOps@`c81cd471`) · `PR_INFINILM.md` (InfiniLM@`aad7f151`)

---

## 1. Motivation & Design Architecture

To accelerate `OpenBMB/MiniCPM-V-2_6` end-to-end inference in `InfiniLM` across **all 6 accelerator platforms** without modifying any public `InfiniOps` interface (`src/base/`), this PR introduces two cohesive, zero-regression capabilities in `NineToothed`:

1. **Common SSA / Triton Lowering Fixes (5 shared files)**:
   - `frontend/python.py`, `ir/operations.py`, `backends/emitters/ssa.py`, `backends/emitters/triton.py`: support `ntl.arange` & `ntl.program_id` with constant-endpoint literal folding; emit `tl.cast(value, dtype)` for 0-D scalar `vector_splat` & `loop_initializer` (fixes Triton 3.1/3.2 0-D scalar failures and aligns with CUDA/TileLang); rewrite `_nt_exp_input` `or` branch to `if/elif` for Triton 3.1/3.2 compatibility.
   - `targets.py`: add `moore-threads-mtt-s4000` (`musa-22`, warp 128, Triton JIT/AOT) and enable Triton `aot` mode on `hygon-bw1000` (`gfx936`).
   - `tests/test_ssa_first_backend_lowering.py`: update the two 0-D scalar expectations (`tl.full((), ...)` → `tl.cast(...)`).

2. **5 Pure-C++ Triton AOT Materializers (Zero Python/PyTorch Runtime Dependency)**:
   - `src/ninetoothed/backends/materializers/{hygon,iluvatar,metax,moore,nvidia}_aot.{py,hpp}` + `tests/test_{hygon,iluvatar,metax,moore,nvidia}_aot.py`.
   - `_triton_aot.py` centralizes SSA bindings, launch contract checks, Triton compilation, and `.inc` generation. Each platform defines its Triton attributes, target and ABI checks, and image extraction.
   - Compiles NineToothed-lowered Triton kernels ahead-of-time via `triton.compile(ASTSource)` into embedded device binaries (`.hsaco` / `.cubin` / `.mcfatbin` / `.mubin`), inspects LLIR to verify ABI & scratch pointer contracts, and generates self-contained C++17 launcher headers/sources.
   - All 5 runtime headers (`*_aot.hpp`) enforce identical safety invariants: `grid > INT_MAX` overflow checks, explicit driver error checks (`std::runtime_error`), context-keyed `ModuleCache`, cold-load thread safety via `static std::mutex load_mutex` inside `std::call_once`, and clean module unload + nulling on `GetFunction` failure.

3. **AscendC Multi-Core Vectorized UB Pipeline Backend (Huawei Ascend 910B2)**:
   - `src/ninetoothed/backends/emitters/ascendc.py`, `toolchain.py`, and modularized vector lowering:
     - `ascendc_vec.py` (320 lines): public facade (`plan_ascendc_vector`) & 1D 2-stage ping-pong double-buffered planning;
     - `_ascendc_vec_dma.py` (181 lines): shared constants, `AscendCVectorPlan`, tensor metadata & 32B-aligned `DataCopy`/`DataCopyPad` DMA emitters;
     - `_ascendc_vec_plan2d.py` (568 lines): 2D column-tile-outer elementwise/broadcast & multi-row UB batched reduction planning (up to 48 AIV cores);
     - `_ascendc_vec_body.py` (578 lines): SSA-to-AscendC Vector Unit lowering (fast `erf`, safe fallback for non-float casts & non-finite constants).
   - Pure AIVEC `dav-c220-vec` toolchain target support (eliminating `MIX_AIC` cross-engine barriers) with idempotent `dav-c220-mix` normalization.
   - Verified 100% character-for-character identical output across 8 frozen AscendC golden snapshots before and after modular splitting.

---

## 2. Build & Unit Test Commands

```bash
# Editable install from NineToothed root
pip install -e . --no-build-isolation --no-deps

# Pure-CPU contract tests (runs anywhere without GPU; hardware tests skip cleanly)
pytest -v tests/test_ascendc_backend.py tests/test_ssa_first_backend_lowering.py \
          tests/test_target_profiles.py tests/test_hygon_aot.py \
          tests/test_iluvatar_aot.py tests/test_metax_aot.py \
          tests/test_moore_aot.py tests/test_nvidia_aot.py tests/test_triton_aot_common.py

# Per-platform on-device AOT / backend verification
pytest -v tests/test_hygon_aot.py        # Hygon BW1000 (7/7 PASS)
pytest -v tests/test_iluvatar_aot.py     # Iluvatar BI-V150 (5/5 PASS)
pytest -v tests/test_metax_aot.py        # MetaX C500 (5/5 PASS)
pytest -v tests/test_moore_aot.py        # Moore MTT S4000 (7/7 PASS)
pytest -v tests/test_nvidia_aot.py       # NVIDIA L20 / A100 (7/7 PASS)
pytest -v tests/test_ascendc_backend.py  # Ascend 910B2 (2/2 PASS)
```

---

## 3. Runtime Ablation & Kill Switch

Setting `INFINI_OPS_DISABLE_NINETOOTHED=1` disables all NineToothed slot-9 kernels and vision fast paths at runtime (handled in `InfiniOps` / `InfiniLM`), guaranteeing **0 NineToothed kernel launches** and bit-exact equivalence to the stock official baseline.

---

## 4. Official 6-Platform End-to-End Results (`OpenBMB/MiniCPM-V-2_6`, BF16)

All 6 platforms were evaluated on the exact official commits (`4295e9c7` / `c81cd471` / `aad7f151`), `radar_final.png` (`I=32` effective length `688`), 8 official test points (`B∈{1,16}, I∈{32,1024}, O∈{32,1024}`), and full offline 57-subject MMLU (14,042 questions, official threshold `|Δacc| <= 1.0 pp`):

| Platform | Hardware & Config | AOT / Backend Tests | Image 8-Point Score (`/ 160.0`) | Text 8-Point Score (`/ 160.0`) | Full 57-Subj MMLU `|Δacc|` (`<= 1.0 pp`) |
| --- | --- | --- | ---: | ---: | ---: |
| **Moore Threads** | MTT S4000 (1×48 GB, `mp_22`, `--tp 1`) | 7/7 PASS | **`+152.0`** (`+151.986`) | **`+87.5`** (`+87.508`) | **`0.0285 pp`** PASS |
| **Iluvatar** | BI-V150 (2×32 GB, `ivcore11`, `--tp 2`) | 5/5 PASS | **`+136.2`** (`+136.213`) | **`+90.4`** (`+90.376`) | **`0.1139 pp`** PASS |
| **MetaX** | C500 (1×64 GB, `xcore1000`, `--tp 1`) | 5/5 PASS | **`+96.7`** (`+96.718`) | **`+23.0`** (`+22.950`) | **`0.1211 pp`** PASS |
| **Hygon** | BW1000 (1×64 GB, `gfx936`, `--tp 1`) | 7/7 PASS | **`+89.3`** (`+89.335`) | **`+13.6`** (`+13.584`) | **`0.1496 pp`** PASS |
| **NVIDIA** | L20 (1×48 GB, `sm_89`, `--tp 1`) | 7/7 PASS | **`+80.1`** (`+80.079`) | **`+1.3`** (`+1.301`) | **`0.0356 pp`** PASS |
| **Huawei Ascend** | 910B2 (1×64 GB, `dav-c220-vec`, `--tp 1`) | 2/2 PASS | **`+25.8`** (`+25.79`) | **`+0.2`** (`+0.20`) | **`0.1638 pp`** PASS |
