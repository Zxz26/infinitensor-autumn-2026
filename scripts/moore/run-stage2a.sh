#!/usr/bin/env bash
set -euo pipefail
source /root/autodl-tmp/infinitensor-moore/env.sh
unset CC
cd "$W"
mkdir -p build/2a platforms/moore/results

# 1. Dynamic AOT .mubin export & pure C++ MUSA driver 8/8 check
python -u scripts/moore/stage2-aot.py
g++ -std=c++17 -O2 -DNDEBUG -I"$MUSA_HOME/include" scripts/moore/stage2-dynamic.cpp \
    -L"$MUSA_HOME/lib" -lmusa -o build/2a/stage2-dynamic
./build/2a/stage2-dynamic
./build/2a/stage2-dynamic aligned

# 2. Build standalone ABI=1 pybind11 harness (read-only against production libinfiniops.so)
PYBIND11_INC=$(python -m pybind11 --includes)
g++ -std=c++17 -O2 -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI=1 \
    -I"$MUSA_HOME/include" -I"$INFINI_ROOT/include" $PYBIND11_INC \
    scripts/moore/stage2-native.cpp \
    -L"$INFINI_ROOT/lib" -L"$MUSA_HOME/lib" \
    -Wl,-rpath,"$INFINI_ROOT/lib" -linfiniops -linfinirt -lmusa \
    -o build/2a/mt_native.so

export PYTHONPATH="$W/build/2a:$W/scripts/moore:${PYTHONPATH:-}"
python -u scripts/moore/stage2_gold12.py
python -u scripts/moore/stage2_gold3.py
python -u scripts/moore/stage2_gold45.py
python -u scripts/moore/stage2_direct_opt.py
python -u scripts/moore/collect-stage2a.py
