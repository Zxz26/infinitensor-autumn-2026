#!/usr/bin/env bash
# Run from the prepared disk. The CMake projects fetch only missing third-party dependencies.
set -eo pipefail
source /root/rivermind-data/infinitensor-nvidia/env.sh
cd "$W"
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
export XMAKE_ROOT=y INFINILM_CXX11_ABI=1
nccl=$(python -c 'import nvidia.nccl; print(next(iter(nvidia.nccl.__path__)))')
export LD_LIBRARY_PATH="$nccl/lib:$LD_LIBRARY_PATH"
mkdir -p logs
check_space() {
    test "$(df -B1 --output=avail "$W" | tail -1)" -ge 12884901888
}
check_space
build_one() {
    local project="$1"
    shift
    cmake -S "src/$project" -B "build/$project" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" -DWITH_NVIDIA=ON -DAUTO_DETECT_DEVICES=OFF \
        -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=1 \
        -DCMAKE_CUDA_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=1 "$@"
    cmake --build "build/$project" -j8
    cmake --install "build/$project"
    check_space
}

if [[ ${1:-} == build ]]; then
    build_one InfiniRT -DWITH_CPU=ON
    build_one InfiniCCL -DWITH_NCCL=ON -DBUILD_EXAMPLES=OFF \
        -D_INFINICCL_NCCL_INC="$nccl/include" -D_INFINICCL_NCCL_LIB="$nccl/lib/libnccl.so.2"
    overrides=()
    if [[ -d build/fa && -d build/facut ]]; then
        overrides+=("-DFETCHCONTENT_SOURCE_DIR_FLASH_ATTENTION=$W/build/fa"
                    "-DFETCHCONTENT_SOURCE_DIR_FLASH_ATTENTION_CUTLASS=$W/build/facut")
    fi
    python scripts/nvidia/summarize.py --export-ops
    build_one InfiniOps -DINFINI_OPS_OPS="$W/logs/nvidia-ops.json" -DWITH_CPU=ON -DWITH_NINETOOTHED=OFF -DWITH_TORCH=OFF \
        -DWITH_LINKED=OFF -DBUILD_NVIDIA_FLASH_INFERENCE=ON "${overrides[@]}"
    export PYBIND11_INCLUDE="$(python -c 'import pybind11;print(pybind11.get_include())')"
    export PYTHON_INCLUDE_DIR="$(python -c 'import sysconfig;print(sysconfig.get_path("include"))')"
    spdlog=88a0e07ad5bb3e2651cd5613530b3f06a15fc400
    export CPLUS_INCLUDE_PATH="$W/build/spdlog-$spdlog/include:$W/build/InfiniOps/_deps/nlohmann_json-src/single_include:$CPLUS_INCLUDE_PATH"
    (cd src/InfiniLM && xmake f -y -m release --cxx11-abi=1 && xmake build -j8 _infinilm &&
        python -m pip install -e . --no-build-isolation --no-deps --no-cache-dir)
    check_space
    exit 0
fi

if [[ ${1:-} != reuse-reference ]]; then
    python scripts/verify-minicpmv-logits.py dump_pytorch --device cuda
    python scripts/nvidia/probe.py
fi
python scripts/verify-minicpmv-logits.py compare_native --device cuda --out logs/minicpmv-logits-nvidia.json
python scripts/bench-minicpmv-baseline.py --device cuda --device-name NVIDIA-A100-PCIE-40GB \
    --out logs/minicpmv-baseline-nvidia.json
python scripts/nvidia/capture.py
check_space
python scripts/nvidia/summarize.py
