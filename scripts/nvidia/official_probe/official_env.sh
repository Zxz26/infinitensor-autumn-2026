#!/usr/bin/env bash
export W=/root/rivermind-data/infinitensor-nvidia
export NCCL_DIR=/usr/local/lib/python3.12/dist-packages/nvidia/nccl
export INFINI_ROOT="$W/official_install"
export PATH="$W/bin:/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$INFINI_ROOT/lib64:$NCCL_DIR/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$W/src/InfiniLM/python:$W/src/NineToothed/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export HF_HOME="$W/cache/hf"
export HF_DATASETS_CACHE="$W/cache/hf/datasets"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export MODELSCOPE_CACHE="$W/cache/modelscope"
export XMAKE_ROOT=y
export INFINILM_CXX11_ABI=1
export PYBIND11_INCLUDE="$(python3 -c 'import pybind11; print(pybind11.get_include())')"
export PYTHON_INCLUDE_DIR="$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')"
