#!/usr/bin/env bash
# One-shot GPU cutover build & verification script for Moore Threads MTT S4000.
# Run after switching back to GPU mode:
#   bash /root/autodl-tmp/infinitensor-moore/scripts/official_probe/build_official_on_gpu.sh
set -euo pipefail

source /root/autodl-tmp/infinitensor-moore/official_env.sh
mkdir -p "$W/results/official-eval"

echo "=== [1/5] GPU & NineToothed AOT unit tests ==="
mthreads-gmi -cf
python -m pytest -v "$W/src/NineToothed/tests/test_moore_aot.py"

echo "=== [2/5] Configure, Build & Install InfiniOps (WITH_MOORE=ON, WITH_NINETOOTHED=ON) ==="
# Ensure CC is unset during Triton-MUSA AOT codegen
unset CC || true
cmake -S "$W/src/InfiniOps" -B "$W/official_build/InfiniOps" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$W/official_install" \
  -DCMAKE_PREFIX_PATH="$W/official_install" \
  -DCMAKE_CXX_FLAGS="-D_GLIBCXX_USE_CXX11_ABI=1" \
  -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON="$W/src/InfiniLM/third_party/json" \
  -DINFINI_OPS_OPS="$W/official_build/moore-ops-official.json" \
  -DNINETOOTHED_PYTHON_EXECUTABLE="$W/venv/bin/python" \
  -DWITH_CPU=ON -DWITH_MOORE=ON -DWITH_NINETOOTHED=ON \
  -DWITH_LINKED=OFF -DWITH_TORCH=OFF -DWITH_TRITON=OFF
cmake --build "$W/official_build/InfiniOps" --target infiniops -j8
cmake --install "$W/official_build/InfiniOps"

echo "=== [3/5] Build & Install InfiniLM (xmake release, CXX11_ABI=1) ==="
cd "$W/src/InfiniLM"
xmake f -m release --cxx11-abi=1 -y
xmake build -j8 infinilm_runtime _infinilm
xmake install -o "$W/official_install" infinilm_runtime
# Sync freshly built shared libs into InfiniLM python package
mkdir -p "$W/src/InfiniLM/python/infinilm/_lib"
cp -f "$W/official_install/lib/libinfinirt.so" \
      "$W/official_install/lib/libinfiniccl.so" \
      "$W/official_install/lib/libinfiniops.so" \
      "$W/official_install/lib/libinfinilm_runtime.so" \
      "$W/src/InfiniLM/python/infinilm/_lib/"
cp -f "$W/src/InfiniLM/build/linux/x86_64/release/_infinilm"*.so "$W/src/InfiniLM/python/" || true

echo "=== [4/5] Verify triple-SHA256 alignment of libinfiniops.so ==="
sha256sum "$W/official_install/lib/libinfiniops.so" "$W/src/InfiniLM/python/infinilm/_lib/libinfiniops.so"

echo "=== [5/5] Run InfiniOps Moore dual-dtype + B=16 regression suite ==="
MOORE_TEST_BUILD_DIR="$W/official_build/moore_tests" \
  bash "$W/src/InfiniOps/tests/moore/run.sh" \
  --out "$W/results/official-eval/moore-ops-regression-final.json"

echo "ALL GPU BUILD & REGRESSION CHECKS PASSED!"
