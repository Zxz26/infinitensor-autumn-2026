#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-build/probe}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MUSA_DIR="${MUSA_HOME:-${MUSA_ROOT:-/usr/local/musa}}"

mkdir -p "$OUT_DIR/cuda_shim"
for h in cuda_runtime.h cuda_fp16.h cuda_bf16.h cuda_fp8.h; do
  echo "#include <musa_${h#cuda_}>" > "$OUT_DIR/cuda_shim/$h"
done
cat > "$OUT_DIR/cuda_shim/compat.hpp" <<'EOF'
#include <musa_runtime.h>
#include <musa_fp16.h>
#include <musa_bf16.h>
#include <musa_fp8.h>
namespace nvcuda {}
using __nv_bfloat16 = __mt_bfloat16;
using cudaStream_t = musaStream_t;
constexpr auto cudaSuccess = musaSuccess;
inline musaError_t cudaGetLastError() { return musaGetLastError(); }
EOF

mcc -x musa --offload-arch=mp_22 -O3 -fPIC -std=c++17 \
  -I"$OUT_DIR/cuda_shim" \
  -include "$OUT_DIR/cuda_shim/compat.hpp" \
  -c "$OUT_DIR/stage1_add.cu" \
  -o "$OUT_DIR/stage1_add_cuda.o"

g++ "$SCRIPT_DIR/check-add.cpp" "$OUT_DIR/stage1_add_cuda.o" \
  -O3 -std=c++17 -I"$MUSA_DIR/include" -L"$MUSA_DIR/lib" -lmusart -lmusa \
  -o "$OUT_DIR/cuda-add"

"$OUT_DIR/cuda-add"
