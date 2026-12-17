#!/usr/bin/env bash
# One-shot GPU cutover build & verification script for NVIDIA L20 (sm_89).
# Run after switching to a GPU instance:
#   bash /root/autodl-tmp/infinitensor-nvidia/scripts/official_probe/build_official_on_gpu.sh
set -euo pipefail

W="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$W/official_env.sh"
mode="${1:-all}"
if [[ "$mode" != "all" && "$mode" != "--ops-only" ]]; then
  echo "usage: $0 [--ops-only]" >&2
  exit 2
fi
export JOBS="${JOBS:-8}"
mkdir -p "$W/results/official-eval" "$W/official_build" "$INFINI_ROOT"

echo "=== [0/6] GPU check and SM arch auto-detection ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version \
  --format=csv,noheader
CUDA_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader \
  | head -n1 | tr -d '. ')"
if ! [[ "$CUDA_ARCH" =~ ^[0-9]+$ ]]; then
  echo "ERROR: failed to detect compute capability: '$CUDA_ARCH'" >&2
  exit 1
fi
echo "Detected CUDA arch: sm_${CUDA_ARCH}"

echo "=== [1/6] NineToothed NVIDIA AOT unit tests ==="
python3 -c "import ninetoothed; print(\"ninetoothed:\", ninetoothed.__file__)"
if [[ "$mode" == "all" ]]; then
  python3 -m pytest -v "$W/src/NineToothed/tests/test_nvidia_aot.py"
fi

echo "=== [2/6] Build & install InfiniOps (WITH_NVIDIA=ON WITH_NINETOOTHED=ON) ==="
OPS_JSON="$W/official_build/nvidia-ops-official.json"
if [ ! -s "$OPS_JSON" ]; then
  python3 - "$W" "$OPS_JSON" <<'PY'
import json
from pathlib import Path
import sys

w = Path(sys.argv[1])
out = Path(sys.argv[2])
repo = w / "src/InfiniOps"
sys.path.insert(0, str(repo / "scripts"))
import generate_wrappers as wrappers
import ops_config

ops = wrappers._get_all_ops(["cpu", "nvidia"], with_native_flash=True, with_ninetoothed=True)
template = json.loads(
    (repo / "scripts/configs/infiniops_ops_nvidia_dense_sampling_torch_free_no_marlin.json").read_text()
)
slots = {}
for name, impl in sorted(ops.items()):
    if impl:
        slots[name] = {
            "implementations": sorted({ops_config.implementation_slot(x.path) for x in impl})
        }
for name, value in template.items():
    if value.get("public_api_only") and name not in slots:
        slots[name] = value
out.write_text(json.dumps(slots, indent=2) + "\n")
print(f"Generated {out} with {len(slots)} operators")
PY
fi

fetch_args=()
if [ -d "$W/src/deps/json" ]; then
  fetch_args+=("-DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=$W/src/deps/json")
fi
if [ -f "$W/build_src/cutlass/include/cutlass/cutlass.h" ]; then
  fetch_args+=("-DFETCHCONTENT_SOURCE_DIR_CUTLASS=$W/build_src/cutlass")
fi
if [ -f "$W/build_src/flash_attention/csrc/flash_attn/flash_api.cpp" ]; then
  fetch_args+=("-DFETCHCONTENT_SOURCE_DIR_FLASH_ATTENTION=$W/build_src/flash_attention")
fi
if [ -f "$W/build_src/flash_attention_cutlass/include/cutlass/cutlass.h" ]; then
  fetch_args+=("-DFETCHCONTENT_SOURCE_DIR_FLASH_ATTENTION_CUTLASS=$W/build_src/flash_attention_cutlass")
fi

unset CC || true
cmake -S "$W/src/InfiniOps" -B "$W/official_build/InfiniOps" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" \
  -DCMAKE_PREFIX_PATH="$INFINI_ROOT" \
  -DINFINI_RT_ROOT="$INFINI_ROOT" \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DCMAKE_CXX_FLAGS="-D_GLIBCXX_USE_CXX11_ABI=1" \
  -DCMAKE_CUDA_FLAGS="-D_GLIBCXX_USE_CXX11_ABI=1" \
  -DINFINI_OPS_OPS="$OPS_JSON" \
  -DNINETOOTHED_PYTHON_EXECUTABLE="$(command -v python3)" \
  -DWITH_CPU=ON -DWITH_NVIDIA=ON -DWITH_NINETOOTHED=ON \
  -DWITH_LINKED=OFF -DWITH_TORCH=OFF -DWITH_TRITON=OFF \
  -DBUILD_NVIDIA_FLASH_INFERENCE=ON \
  "${fetch_args[@]}"
cmake --build "$W/official_build/InfiniOps" --target infiniops -j"$JOBS"
cmake --install "$W/official_build/InfiniOps"

echo "=== [3/6] Build & install InfiniLM (xmake release, editable) ==="
if [[ "$mode" == "--ops-only" ]]; then
  cp -p --reflink=auto "$INFINI_ROOT/lib/libinfiniops.so" \
    "$W/src/InfiniLM/python/infinilm/_lib/libinfiniops.so"
else
  if [ ! -f "$W/src/InfiniLM/third_party/spdlog/include/spdlog/spdlog.h" ]; then
    mkdir -p "$W/src/InfiniLM/third_party/spdlog"
    cp -a "$W/src/deps/spdlog/include" "$W/src/InfiniLM/third_party/spdlog/"
  fi
  if [ ! -f "$W/src/InfiniLM/third_party/json/single_include/nlohmann/json.hpp" ]; then
    mkdir -p "$W/src/InfiniLM/third_party/json"
    cp -a "$W/src/deps/json/single_include" "$W/src/InfiniLM/third_party/json/"
  fi
  export CPLUS_INCLUDE_PATH="$W/src/InfiniLM/third_party/spdlog/include:$W/src/InfiniLM/third_party/json/single_include:${CPLUS_INCLUDE_PATH:-}"
  (
    cd "$W/src/InfiniLM"
    xmake f -y -m release --cxx11-abi=1
    xmake build -j"$JOBS" _infinilm
    python3 -m pip install -e . --no-build-isolation --no-deps --no-cache-dir
  )
fi

echo "=== [4/6] Verify libinfiniops.so triple SHA-256 alignment ==="
python3 - "$W" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

w = Path(sys.argv[1])
root = Path(os.environ["INFINI_ROOT"])
installed = root / "lib/libinfiniops.so"
packaged = w / "src/InfiniLM/python/infinilm/_lib/libinfiniops.so"
code = (
    "import infinilm\n"
    "for line in open('/proc/self/maps'):\n"
    "    if 'libinfiniops.so' in line:\n"
    "        print(line.split()[-1])\n"
    "        break\n"
)
mapped_out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
if not mapped_out:
    raise SystemExit("ERROR: libinfiniops.so is not mapped after importing infinilm")
mapped = Path(mapped_out)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

hashes = {
    "installed": sha256(installed),
    "packaged": sha256(packaged),
    "mapped": sha256(mapped),
}
print(json.dumps(hashes, indent=2))
if len(set(hashes.values())) != 1:
    raise SystemExit("ERROR: libinfiniops.so SHA-256 mismatch across three locations")
out = w / "results/official-eval/nvidia-lib-sha256.json"
out.write_text(
    json.dumps(
        {
            "paths": {
                "installed": str(installed),
                "packaged": str(packaged),
                "mapped": str(mapped),
            },
            "sha256": hashes,
        },
        indent=2,
    )
    + "\n"
)
print(f"Saved {out}")
PY

echo "=== [5/6] InfiniOps NVIDIA dual-dtype + B=16 regression ==="
NVIDIA_TEST_BUILD_DIR="$W/official_build/nvidia_tests" \
  bash "$W/src/InfiniOps/tests/nvidia/run.sh" \
  --out "$W/results/official-eval/nvidia-ops-regression-final.json"

echo "=== [6/6] ALL GPU BUILD & REGRESSION CHECKS PASSED! ==="
