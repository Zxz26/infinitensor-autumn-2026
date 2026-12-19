# 6-Platform Unified PR 10–15 Minute Smoke Test Checklist

> **Purpose**: Verify the unified `feat/six-platforms-unified` patches on each of the six platforms.
> **Base Commits**: `NineToothed@4295e9c7` · `InfiniOps@c81cd471` · `InfiniLM@aad7f151`
> **Unified Patches**: `submissions/unified-pr/{ninetoothed,infiniops,infinilm}-unified-6platforms.patch`

---

## Step 0: Apply Unified Patches on Clean Official Base (All Platforms, ~1 min)

```bash
# In each repo checked out at its official locked commit:
git -C "$W/src/NineToothed" apply --whitespace=error-all "$PATCH_DIR/ninetoothed-unified-6platforms.patch"
git -C "$W/src/InfiniOps"   apply --whitespace=error-all "$PATCH_DIR/infiniops-unified-6platforms.patch"
git -C "$W/src/InfiniLM"    apply --whitespace=error-all "$PATCH_DIR/infinilm-unified-6platforms.patch"

# Verify zero public interface changes and zero InfiniLM scope creep:
test -z "$(git -C "$W/src/InfiniOps" diff --name-only -- src/base/)"
test "$(git -C "$W/src/InfiniLM" diff --name-only)" = "csrc/models/minicpmv/siglip_vision.cpp"
python -m py_compile "$W/src/InfiniOps/src/ninetoothed/ascend/build.py"
```

---

## Step 1: Per-Platform Build, AOT Unit Tests, Ops Regression & Single-Point Image Smoke (~10–14 min/platform)

### 1. NVIDIA (`L20` / `A100`, `--tp 1`)
```bash
pip install -e "$W/src/NineToothed" --no-build-isolation --no-deps
pytest -v "$W/src/NineToothed/tests/test_nvidia_aot.py"                    # Expect: 7/7 PASS
cmake -S "$W/src/InfiniOps" -B "$W/build/InfiniOps" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DWITH_CPU=ON -DWITH_NVIDIA=ON -DWITH_NINETOOTHED=ON \
  -DNINETOOTHED_PYTHON_EXECUTABLE="$(which python)" -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT"
cmake --build "$W/build/InfiniOps" --target infiniops -j8 && cmake --install "$W/build/InfiniOps"
# Rebuild & sync InfiniLM libinfiniops.so / libinfinilm_runtime.so (verify triple SHA-256 match)
bash "$W/src/InfiniOps/tests/nvidia/run.sh"                                # Expect: 52/52 PASS
INFINI_OPS_DISABLE_NINETOOTHED=1 python "$W/src/InfiniLM/examples/bench.py" \
  --model "$MODEL" --tp 1 --enable-paged-attn --attn paged-attn --block-size 256 \
  --batch-size 1 --input-len 32 --output-len 32 --image "$MODEL/assets/radar_final.png"
unset INFINI_OPS_DISABLE_NINETOOTHED
python "$W/src/InfiniLM/examples/bench.py" \
  --model "$MODEL" --tp 1 --enable-paged-attn --attn paged-attn --block-size 256 \
  --batch-size 1 --input-len 32 --output-len 32 --image "$MODEL/assets/radar_final.png"
```

### 2. Hygon (`BW1000`, `gfx936`, `--tp 1`)
```bash
pip install -e "$W/src/NineToothed" --no-build-isolation --no-deps
pytest -v "$W/src/NineToothed/tests/test_hygon_aot.py"                     # Expect: 7/7 PASS
cmake -S "$W/src/InfiniOps" -B "$W/build/InfiniOps" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DWITH_CPU=ON -DWITH_HYGON=ON -DWITH_LINKED=ON -DWITH_NINETOOTHED=ON \
  -DDTK_ROOT=/opt/dtk -DHYGON_ARCH=gfx936 \
  -DNINETOOTHED_PYTHON_EXECUTABLE="$(which python)" -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT"
cmake --build "$W/build/InfiniOps" --target infiniops -j8 && cmake --install "$W/build/InfiniOps"
# Rebuild & sync InfiniLM; verify triple SHA-256 match
bash "$W/src/InfiniOps/tests/hygon/run.sh"                                 # Expect: 74/74 + 6/6 PASS
# Run NT_OFF vs NT_ON single-point image smoke (B=1, I=32, O=32, radar_final.png)
```

### 3. Iluvatar (`BI-V150`, `ivcore11`, `--tp 2` or `--tp 1` for B=1 smoke)
```bash
pip install -e "$W/src/NineToothed" --no-build-isolation --no-deps
pytest -v "$W/src/NineToothed/tests/test_iluvatar_aot.py"                  # Expect: 5/5 PASS
cmake -S "$W/src/InfiniOps" -B "$W/build/InfiniOps" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DWITH_CPU=ON -DWITH_ILUVATAR=ON -DWITH_NINETOOTHED=ON \
  -DNINETOOTHED_PYTHON_EXECUTABLE="$(which python)" -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT"
cmake --build "$W/build/InfiniOps" --target infiniops -j8 && cmake --install "$W/build/InfiniOps"
# Rebuild & sync InfiniLM; verify triple SHA-256 match
bash "$W/src/InfiniOps/tests/iluvatar/run.sh"                              # Expect: 100% PASS
# Run NT_OFF vs NT_ON single-point image smoke (--tp 2, B=1, I=32, O=32, radar_final.png)
```

### 4. MetaX (`C500`, `xcore1000`, `--tp 1`)
```bash
pip install -e "$W/src/NineToothed" --no-build-isolation --no-deps
pytest -v "$W/src/NineToothed/tests/test_metax_aot.py"                     # Expect: 5/5 PASS
cmake -S "$W/src/InfiniOps" -B "$W/build/InfiniOps" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DWITH_CPU=ON -DWITH_METAX=ON -DWITH_LINKED=ON -DWITH_NINETOOTHED=ON \
  -DNINETOOTHED_PYTHON_EXECUTABLE="$(which python)" -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT"
cmake --build "$W/build/InfiniOps" --target infiniops -j8 && cmake --install "$W/build/InfiniOps"
# Rebuild & sync InfiniLM; verify triple SHA-256 match
bash "$W/src/InfiniOps/tests/metax/run.sh"                                 # Expect: 100% PASS (incl. kv_bound)
# Run NT_OFF vs NT_ON single-point image smoke (--attn flash-attn & --attn paged-attn, B=1, I=32, O=32)
```

### 5. Moore Threads (`MTT S4000`, `mp_22`, `--tp 1`)
```bash
unset CC CXX
pip install -e "$W/src/NineToothed" --no-build-isolation --no-deps
pytest -v "$W/src/NineToothed/tests/test_moore_aot.py"                     # Expect: 7/7 PASS
cmake -S "$W/src/InfiniOps" -B "$W/build/InfiniOps" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DWITH_CPU=ON -DWITH_MOORE=ON -DWITH_NINETOOTHED=ON \
  -DNINETOOTHED_PYTHON_EXECUTABLE="$(which python)" -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT"
cmake --build "$W/build/InfiniOps" --target infiniops -j8 && cmake --install "$W/build/InfiniOps"
# Rebuild & sync InfiniLM; verify triple SHA-256 match
bash "$W/src/InfiniOps/tests/moore/run.sh"                                 # Expect: 78/78 PASS
# Run NT_OFF vs NT_ON single-point image smoke (B=1, I=32, O=32, radar_final.png)
```

### 6. Huawei Ascend (`910B2`, `dav-c220-vec`, `--tp 1`)
```bash
pip install -e "$W/src/NineToothed" --no-build-isolation --no-deps
pytest -v "$W/src/NineToothed/tests/test_ascendc_backend.py"               # Expect: 2/2 PASS
cmake -S "$W/src/InfiniOps" -B "$W/build/InfiniOps" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DWITH_CPU=ON -DWITH_ASCEND=ON -DWITH_NINETOOTHED=ON \
  -DNINETOOTHED_ASCEND_ARCH=dav-c220-vec \
  -DNINETOOTHED_PYTHON_EXECUTABLE="$(which python)" -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT"
cmake --build "$W/build/InfiniOps" --target infiniops -j8 && cmake --install "$W/build/InfiniOps"
# Rebuild & sync InfiniLM; verify triple SHA-256 match
# Run ascend regression script + NT_OFF vs NT_ON single-point image smoke (B=1, I=32, O=32, radar_final.png)
```

---

## Pass Criteria (Per Platform)
1. Clean `git apply --whitespace=error-all` on all 3 official locked commits;
2. `libinfiniops.so` SHA-256 triple-match (installed / packaged / mapped in process);
3. Platform `test_*_aot.py` / `test_ascendc_backend.py` 100% PASS;
4. Platform `tests/*/run.sh` 100% PASS (zero inversion + alignment cache + same-process 0-NT toggle);
5. `B=1, I=32, O=32` (`radar_final.png`, effective `I=688`) `NT_OFF` vs `NT_ON` completes with expected Prefill/Decode speedup and zero runtime errors.
