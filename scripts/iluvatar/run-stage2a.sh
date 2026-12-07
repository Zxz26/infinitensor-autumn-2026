#!/usr/bin/env bash
set -euo pipefail
source /data/infinitensor-iluvatar/env.sh
cd "$W"
P=scripts/iluvatar
D=build/2a
mkdir -p "$D" results
export PYTHONPATH="$W/$D:$W/$P${PYTHONPATH:+:$PYTHONPATH}"
expected=fd709f77f89deb3f3d45524e8b1ba40c9e1a1e486b77bf0ff44dc27d7e199258
check_baseline() {
    echo "$expected  $INFINI_ROOT/lib/libinfiniops.so" | sha256sum -c -
    test "$(df -B1 --output=avail /data | tail -1)" -ge 16106127360
}
check_baseline
g++ -O2 -std=c++17 -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI=0 $(python -m pybind11 --includes) \
    -I"$CUDA_HOME/include" -I"$INFINI_ROOT/include" "$P/stage2-native.cpp" \
    -L"$INFINI_ROOT/lib" -linfiniops -o "$D/iv_native.so"
python "$P/stage2-aot.py"
g++ -O2 "$P/stage2-dynamic.cpp" -I"$CUDA_HOME/include" -L"$CUDA_HOME/lib64" -lcuda -o "$D/dynamic"
"$D/dynamic" > "$D/dynamic.log"
"$D/dynamic" aligned > "$D/aligned.log"
python "$P/stage2_bench.py"
python "$P/stage2_attention.py"
python "$P/stage2_paged.py"
check_baseline
python "$P/collect-stage2a.py"
