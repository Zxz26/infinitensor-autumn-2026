#!/usr/bin/env bash
# Run from the Stage 1 data disk, with env.sh already sourced.
set -eu
: "${W:?source the Stage 1 env.sh first}"
cd "$W"
D=$(mktemp -d "$W/build/stage2a2-XXXXXX")
export PYTHONPATH="$D:${PYTHONPATH:-}"
S=scripts/metax
g++ -std=c++17 -fPIC -shared -I"$MACA_PATH/include" -I"$MACA_PATH/include/mcr" \
    "$S/sync-stack.cpp" -ldl -o "$D/sync-stack.so"
instrument="$D/sync-stack.so:$MACA_PATH/lib/libmcruntime.so"
LD_PRELOAD="$instrument" python "$S/trace-decode-sync.py" >"$D/decode.log" 2>&1

g++ -O2 -std=c++17 -shared -fPIC -I"$MACA_PATH/include" -I"$MACA_PATH/include/mcr" \
    -I"$PYBIND11_INCLUDE" -I"$PYTHON_INCLUDE_DIR" -I"$INFINI_ROOT/include" \
    "$S/native-microbench.cpp" -L"$INFINI_ROOT/lib" -linfiniops -linfinirt -o "$D/metax_native_probe.so"
for op in vision conv norm-decode norm-prefill add-bias add-residual; do
    LD_PRELOAD="$instrument" python "$S/bench-stage2a2.py" "$op" native --build "$D"
done
python "$S/bench-stage2a2.py" conv torch --build "$D"
for op in conv norm-decode norm-prefill add-bias add-residual; do
    for backend in cuda triton; do
        python "$S/bench-stage2a2.py" "$op" "$backend" --build "$D"
    done
done
mcTracer --mctx --odname "${D#"$W"/}/norm-trace" python "$S/profile-stage2a2-norm.py" --build "$D"
out="$D/stage2a2-microbench-metax.json"
python "$S/collect-stage2a2.py" --build "$D" --out "$out"
sha256sum "$out"
