#!/usr/bin/env bash
# Reproducible Stage 2A entry for Hygon BW1000 (gfx936, Wave64, Triton 3.1.0).
# Run from $W (/public/home/zxz1234/infinitensor-hygon).
set -eo pipefail
source /public/home/zxz1234/infinitensor-hygon/env.sh
cd "$W"
set -u

SCRIPT_DIR="$W/scripts/hygon/stage2a"
BUILD_DIR="$W/build/stage2a"
mkdir -p "$BUILD_DIR"

echo "=== 1/4 DYNAMIC HIP AOT CONTRACT (Triton 3.1.0 -> .hsaco) ==="
python "$SCRIPT_DIR/aot.py"

echo "=== 2/4 PURE C++ HIP CONTRACT RUNNER (8/8 BF16 + GUARD) ==="
g++ -std=c++17 -O2 -D_GLIBCXX_USE_CXX11_ABI=1 \
    -I"$DTK_ROOT/include" -I"$DTK_ROOT/hip/include" -I"$SCRIPT_DIR" \
    "$SCRIPT_DIR/contract.cpp" \
    -L"$DTK_ROOT/hip/lib" -Wl,-rpath,"$DTK_ROOT/hip/lib" -lamdhip64 \
    -o "$BUILD_DIR/contract_hip"

LDD_OUT=$(ldd "$BUILD_DIR/contract_hip")
if echo "$LDD_OUT" | grep -qE "libpython|libtorch|not found"; then
    echo "Unexpected ldd output:" >&2
    echo "$LDD_OUT" >&2
    exit 1
fi
CONTRACT_OUT=$(cd "$BUILD_DIR" && ./contract_hip)
echo "$CONTRACT_OUT"

python - "$CONTRACT_OUT" "$LDD_OUT" <<'PY'
import json, sys
from pathlib import Path

lines = [line.strip() for line in sys.argv[1].splitlines() if line.strip()]
ldd = [line.split()[0] for line in sys.argv[2].splitlines() if line.strip()]
if len(lines) != 8 or not all(line.endswith("PASS") for line in lines):
    raise RuntimeError(f"Expected 8 PASS lines, got: {lines}")
payload = {
    "passed": len(lines),
    "total": 8,
    "zero_python_torch_deps": True,
    "ldd": ldd,
    "cases": lines,
}
Path("build/stage2a/contract_cpp.json").write_text(
    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
)
PY

echo "=== 3/4 BUILD PYBIND11 HARNESS (hygon_native) ==="
EXT_SUFFIX=$(python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
PY_INC=$(python -c "import sysconfig; print(sysconfig.get_path('include'))")
PYBIND_INC=$(python -c "import pybind11; print(pybind11.get_include())")
g++ -std=c++17 -O2 -fPIC -D_GLIBCXX_USE_CXX11_ABI=1 \
    -I"$DTK_ROOT/include" -I"$DTK_ROOT/hip/include" -I"$SCRIPT_DIR" \
    -c "$SCRIPT_DIR/hip_launcher.cpp" -o "$BUILD_DIR/hip_launcher.o"

g++ -std=c++17 -O2 -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI=1 \
    -I"$PY_INC" -I"$PYBIND_INC" -I"$INFINI_ROOT/include" \
    -I"$CUDA_HOME/include" -I"$SCRIPT_DIR" \
    "$SCRIPT_DIR/harness.cpp" "$BUILD_DIR/hip_launcher.o" \
    -L"$INFINI_ROOT/lib" -L"$DTK_ROOT/hip/lib" -L"$CUDA_HOME/lib64" \
    -Wl,-rpath,"$INFINI_ROOT/lib" -Wl,-rpath,"$DTK_ROOT/hip/lib" \
    -Wl,--allow-shlib-undefined \
    -linfiniops -linfinirt -lamdhip64 \
    -o "$BUILD_DIR/hygon_native${EXT_SUFFIX}"

echo "=== 4/4 RUN STAGE 2A MICROBENCHMARKS & COLLECT ==="
PYTHONPATH="$BUILD_DIR:$SCRIPT_DIR:${PYTHONPATH:-}" python "$SCRIPT_DIR/run.py"
python "$SCRIPT_DIR/collect.py"
