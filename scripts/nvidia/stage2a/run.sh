#!/usr/bin/env bash
# Reuse the frozen Stage 1 install, sources, and profiling summaries.
set -eo pipefail
source /root/rivermind-data/infinitensor-nvidia/env.sh
cd "$W"
set -u
probe=scripts/nvidia/stage2a
build=build/stage2a
export PYTHONPATH="$W/$build:$W/$probe"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=4 CUDA_HOME=/usr/local/cuda
flags=(-std=c++17 -O2 -DNDEBUG -D_GLIBCXX_USE_CXX11_ABI=1 -I"$CUDA_HOME/include")

check_state() {
    test "$(df -B1 --output=avail "$W" | tail -1)" -ge 12884901888
    for project in InfiniCCL InfiniCore InfiniLM InfiniOps InfiniRT NineToothed; do
        git -C "src/$project" diff --quiet HEAD
    done
    for library in install/lib src/InfiniLM/python/infinilm/_lib; do
        echo "7110662472afdfe5fc1011871f161e234867e8349ffabb46fe6389d6f69d8467  $library/libinfiniops.so" |
            sha256sum -c -
    done
}

check_state
python "$probe/aot.py"
g++ "${flags[@]}" "$probe/contract.cpp" -lcuda -o "$build/contract"
(
    cd "$build"
    ldd ./contract > ldd.txt
    ./contract | tee checks.txt
)
g++ "${flags[@]}" -shared -fPIC -I"$INFINI_ROOT/include" $(python -m pybind11 --includes) \
    "$probe/harness.cpp" -L"$INFINI_ROOT/lib" -Wl,-rpath,"$INFINI_ROOT/lib" \
    -linfiniops -linfinirt -lcuda -o "$build/a100_native.so"
python -u "$probe/run.py" vision
python -u "$probe/run.py" vector
python -u "$probe/run.py" recheck
check_state
python "$probe/collect.py"
