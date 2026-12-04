#!/usr/bin/env bash
# Source the Stage 1 data-disk env.sh first.
set -euo pipefail
: "${W:?source env.sh first}"
S=$(cd "$(dirname "$0")" && pwd)
D=$(mktemp -d "$W/build/stage2b1-XXXXXX")
echo "Build and results: $D"
export PYTHONPATH="$D:$S:${PYTHONPATH:-}"
python "$S/export-triton-add.py" "$D/aot"
g++ -O2 -std=c++17 -I"$D/aot" -I"$MACA_PATH/include" -I"$MACA_PATH/include/mcr" \
    "$S/launch-triton-add.cpp" -L"$MACA_PATH/lib" -lmcruntime -o "$D/aot/add"
ldd "$D/aot/add" > "$D/aot/ldd.txt"
"$D/aot/add" > "$D/aot/run.json"

g++ -O2 -std=c++17 -shared -fPIC -I"$MACA_PATH/include" -I"$MACA_PATH/include/mcr" \
    "$S/sync-stack.cpp" -ldl -o "$D/sync-stack.so"
g++ -O2 -std=c++17 -shared -fPIC -I"$PYBIND11_INCLUDE" -I"$PYTHON_INCLUDE_DIR" \
    -I"$INFINI_ROOT/include" "$S/paged-slot16.cpp" -L"$INFINI_ROOT/lib" \
    -linfiniops -linfinirt -o "$D/metax_paged_probe.so"
instrument="$D/sync-stack.so:$MACA_PATH/lib/libmcruntime.so"
python "$S/bench-stage2b1-ops.py" "$D"
python "$S/bench-stage2b1-ops.py" "$D" --extra
python "$S/bench-stage2b1-ops.py" "$D" --transpose
LD_PRELOAD="$instrument" python "$S/bench-stage2b1-paged.py" "$D" native >"$D/default.log" 2>&1
LD_PRELOAD="$instrument" python "$S/bench-stage2b1-paged.py" "$D" native --worker-stream >"$D/worker.log" 2>&1
for mode in nt nt-flash; do
    LD_PRELOAD="$instrument" python "$S/bench-stage2b1-paged.py" "$D" "$mode" --worker-stream >"$D/$mode.log" 2>&1
done
python "$S/collect-stage2b1.py" "$D"
sha256sum "$D/stage2b1-proto-metax.json"
