"""Audit the Release build and reduce CUDA Kineto events. Run from $W."""
import csv
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import torch

LOG = Path("logs")
PEAK, WEIGHT = 1555, 14.138
BLAS = "cuBLAS GEMM/GEMV"


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(export=False):
    root = Path("src/InfiniOps")
    sys.path.insert(0, str(root.resolve() / "scripts"))
    import generate_wrappers as wrappers
    import ops_config

    cwd = Path.cwd()
    try:
        os.chdir(root)
        gpu = wrappers._get_all_ops(["nvidia"], with_native_flash=True)
        ops = wrappers._get_all_ops(["cpu", "nvidia"], with_native_flash=True)
        template = load("scripts/configs/infiniops_ops_nvidia_dense_sampling_torch_free_no_marlin.json")
        slots = {name: dict(implementations=sorted({ops_config.implementation_slot(x.path) for x in impl}))
                 for name, impl in sorted(ops.items()) if impl}
        slots.update({k: v for k, v in template.items() if v.get("public_api_only") and k not in slots})
        if not export:
            for name in ops:
                if not (Path("generated/src") / name / "operator.cc").exists():
                    raise ValueError(name)
            api = Path("generated/include/infini/operator_call_instantiations.h").read_text().lower()
            for name in set(slots) - set(ops):
                if f"::{name.replace('_', '')}>" not in api:
                    raise ValueError(name)
    finally:
        os.chdir(cwd)
    path = LOG / "nvidia-ops.json"
    if export:
        save(path, slots)
    elif load(path) != slots:
        raise ValueError("Installed configuration differs from upstream inventory")
    return dict(nvidia=len(gpu), cpu_only=sorted(set(ops) - set(gpu)),
                public_api_only=sorted(set(slots) - set(ops)), total=len(slots))


def environment():
    props = torch.cuda.get_device_properties(0)
    x = torch.ones((64, 64), dtype=torch.bfloat16, device="cuda")
    y = x @ x
    if not torch.all(y == 64) or y.dtype != torch.bfloat16:
        raise RuntimeError("BF16 matmul")
    fields = "name,clocks.max.sm,clocks.max.memory,memory.total,driver_version,compute_cap,power.limit"
    rows = csv.reader(command("nvidia-smi", "--query-gpu=" + fields, "--format=csv").splitlines(),
                      skipinitialspace=True)
    hw = dict(zip(next(rows), next(rows)))
    hw.update(sm_count=props.multi_processor_count, warp_size=props.warp_size,
              l2_bytes=props.L2_cache_size, theoretical_GB_s=PEAK,
              nproc=int(command("env", "-u", "OMP_NUM_THREADS", "nproc")),
              memory=command("free", "-h").splitlines()[1],
              cgroup_cpu_max=Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
              cgroup_memory_max=Path("/sys/fs/cgroup/memory.max").read_text().strip())
    packages = ("torch", "torchvision", "triton", "ninetoothed", "transformers", "tokenizers",
                "safetensors", "pybind11", "pytest", "pillow", "timm", "einops", "janus", "xxhash")
    env = dict(python=platform.python_version(), os=platform.freedesktop_os_release()["PRETTY_NAME"],
               packages={name: version(name) for name in packages}, cuda_available=torch.cuda.is_available(),
               bf16_supported=torch.cuda.is_bf16_supported(including_emulation=False),
               bf16_matmul_64x64_ones=float(y[0, 0]), cxx11_abi=torch.compiled_with_cxx11_abi(),
               nvcc=command("nvcc", "--version").splitlines()[-2],
               gcc=command("gcc", "-dumpfullversion"), cmake=command("cmake", "--version").splitlines()[0],
               xmake=re.search(r"xmake v[\d.+]+", command("xmake", "--version")).group(),
               torch_cuda=torch.version.cuda, device="cuda",
               python_flash_attn=bool(importlib.util.find_spec("flash_attn")),
               OMP_NUM_THREADS=os.getenv("OMP_NUM_THREADS"))
    return hw, env


def build():
    configs = {}
    for name in ("InfiniRT", "InfiniCCL", "InfiniOps"):
        cache = (Path("build") / name / "CMakeCache.txt").read_text()
        config = dict(re.findall(r"^(WITH_\w+|BUILD_NVIDIA_\w+|CMAKE_(?:CUDA_ARCHITECTURES|BUILD_TYPE|CXX_FLAGS|CUDA_FLAGS)|INFINI_OPS_OPS):\w+=(.*)$",
                                 cache, re.M))
        if config.get("WITH_NVIDIA") != "ON" or config["CMAKE_BUILD_TYPE"] != "Release":
            raise ValueError(config)
        configs[name] = config
    ops = configs["InfiniOps"]
    if (ops["CMAKE_CUDA_ARCHITECTURES"] != "80" or ops["BUILD_NVIDIA_FLASH_INFERENCE"] != "ON"
            or any(ops["WITH_" + key] != "OFF" for key in ("NINETOOTHED", "LINKED", "TORCH", "TRITON"))
            or Path(ops["INFINI_OPS_OPS"]).resolve() != (LOG / "nvidia-ops.json").resolve()):
        raise ValueError(ops)
    return dict(configs=configs, jobs=8, InfiniLM="xmake release --cxx11-abi=1, editable",
                ops_count=inventory(), library=load(LOG / "library.json"))


def symbol(name):
    return name.replace("(anonymous namespace)::", "").removeprefix("void ").split("<")[0].split("(")[0].strip()


def family(name):
    base = symbol(name).split("::")[-1]
    low = base.lower()
    if "gemm" in name.lower() or "gemv" in low or "cublasLt::splitKreduce_kernel" in name:
        return BLAS
    if base.startswith("flash_fwd_splitkv"):
        return "Paged FlashAttention"
    if "nvidia_argmax_detail" in name:
        return "Argmax"
    return base


def rows(times, counts, n=1):
    total = sum(times.values())
    return [dict(name=k, count=counts[k] / n, ms=round(t / (1000 * n), 6),
                 device_pct=round(t * 100 / total, 3)) for k, t in times.most_common()]


def analyze():
    events = load(LOG / "cuda-trace.json")["traceEvents"]
    copies = {e["args"]["correlation"]: e for e in events if e.get("cat") == "gpu_memcpy"}
    marks = sorted([e for e in events if e.get("cat") == "user_annotation"
                    and e["name"].startswith("nvidia-step-")], key=lambda e: e["ts"])
    if [e["name"] for e in marks] != [f"nvidia-step-{i}" for i in range(4)]:
        raise RuntimeError("Missing step markers")
    steps, decode_us, decode_counts = [], Counter(), Counter()
    symbols, kernels_seen = {}, 0
    for idx, mark in enumerate(marks):
        start, end = mark["ts"], mark["ts"] + mark["dur"]
        block = [e for e in events if start <= e.get("ts", -1) < end]
        kernels = sorted([e for e in block if e.get("cat") == "kernel"], key=lambda e: e["ts"])
        if not kernels:
            raise RuntimeError("Missing CUPTI kernels")
        if not idx:
            # siglip_vision.cpp:239-273, excluding the Resampler softmax.
            centers = [i for i, e in enumerate(kernels) if family(e["name"]) == "SoftmaxInfinilmKernel"]
            pattern = ["CopyKernel"] * 3 + [BLAS, "SoftmaxInfinilmKernel", BLAS, "CopyKernel"]
            if len(centers) != 28:
                raise ValueError(centers)
            vision = Counter()
            for center in centers[:27]:
                group = kernels[center-4:center+3]
                if [family(e["name"]) for e in group] != pattern:
                    raise ValueError(center)
                for e in group:
                    vision[family(e["name"])] += e["dur"]
        kernels_seen += len(kernels)
        times, counts = Counter(), Counter()
        for e in kernels:
            key = family(e["name"])
            times[key] += e["dur"]
            counts[key] += 1
            info = symbols.setdefault(e["name"], dict(family=key, count=[0] * 4, us=[0.0] * 4,
                                                       grid=e["args"].get("grid"), block=e["args"].get("block")))
            info["count"][idx] += 1
            info["us"][idx] = round(info["us"][idx] + e["dur"], 4)
        host = {}
        for api in ("cudaStreamSynchronize", "cudaMemcpyAsync", "cudaDeviceSynchronize",
                    "cudaEventSynchronize", "cudaMemcpy"):
            group = [e for e in block if e.get("cat") == "cuda_runtime" and e["name"] == api]
            host[api] = dict(count=len(group), host_ms=round(sum(e["dur"] for e in group) / 1000, 6))
            if api == "cudaMemcpyAsync":
                host[api]["long_calls"] = []
                for e in group:
                    if e["dur"] >= 1000:
                        copy = copies[e["args"]["correlation"]]
                        host[api]["long_calls"].append(dict(direction=copy["name"], bytes=copy["args"]["bytes"],
                                                           host_ms=e["dur"] / 1000, device_us=copy["dur"]))
        if idx:
            decode_us.update(times)
            decode_counts.update(counts)
        overlap = sum(a["ts"] + a["dur"] > b["ts"] + .001 for a, b in zip(kernels, kernels[1:]))
        steps.append(dict(step=idx, wall_ms=round(mark["dur"] / 1000, 6), host=host,
                          kernel_count=len(kernels), overlapping_pairs=overlap,
                          kernel_ms=round(sum(times.values()) / 1000, 6), families=rows(times, counts)))
    d = rows(decode_us, decode_counts, 3)
    paths = dict(
        basis="Source dispatch plus matching CUPTI symbols, not runtime slot instrumentation.",
        siglip=dict(source="InfiniLM/csrc/models/minicpmv/siglip_vision.cpp:239-273",
                    branch="PAGED_ATTN takes the unfused else branch. DefaultConfig selects first active slot.",
                    slots={"Copy": 0, "Gemm": 0, "Softmax": 0},
                    pattern=pattern, layers=27, nested_in_prefill_families=True,
                    sum_ms=sum(vision.values()) / 1000,
                    breakdown_ms={k: v / 1000 for k, v in vision.items()}),
        paged=dict(source="InfiniLM/csrc/layers/attention/backends/paged_attn.cpp:48-94",
                   slots={"ReshapeAndCacheFlash": 0, "FlashAttnVarlenFunc": 0, "FlashAttnWithKvcache": 0},
                   evidence="Equal K/V head widths 128 exclude MLA slot 1. Native slot 0 uses "
                            "infini_flash::flash_fwd_splitkv_kernel for prefill and decode, "
                            "plus flash_fwd_splitkv_combine_kernel in decode. See symbols for counts and grids."))
    return dict(method="torch.profiler CPU + CUDA, CUPTI kernel durations in four warmed LLMEngine.step ranges; "
                       "device_pct uses the sum of GPU kernel durations, excluding memcpy/memset. "
                       "Host API time can overlap GPU execution. Decode means are per step over all three steps.",
                profile_token_ids=load(LOG / "profile-ids.json"), steps=steps, attention_paths=paths,
                kernels_outside_steps=sum(e.get("cat") == "kernel" for e in events) - kernels_seen,
                prefill_top8=steps[0]["families"][:8], decode_mean=d,
                decode_non_projection_top8=[r for r in d if r["name"] != BLAS][:8], symbols=symbols)


def bandwidth(trace, bench):
    def rate(ms):
        gb = WEIGHT * 1000 / ms
        return dict(ms_per_token=ms, GB_s=round(gb, 3), peak_pct=round(100 * gb / PEAK, 3))

    blas = next(r for r in trace["decode_mean"] if r["name"] == BLAS)
    reduce = [v for k, v in trace["symbols"].items() if "cublasLt::splitKreduce_kernel" in k]
    reduce_ms = sum(sum(v["us"][1:]) for v in reduce) / 3000
    reduce_count = sum(sum(v["count"][1:]) for v in reduce) / 3
    return dict(weight_GB_per_token=WEIGHT, peak_GB_s=PEAK,
                note="Estimated weight bandwidth, not DRAM counters. End-to-end decode uses median unprofiled TPOT.",
                projection_main_kernels_per_step=blas["count"] - reduce_count,
                splitK_reductions_per_step=reduce_count, splitK_reduce_ms=reduce_ms,
                blas_kernel_only=rate(blas["ms"] - reduce_ms), blas_with_reductions=rate(blas["ms"]),
                decode={str(b["max_tokens"]): rate(statistics.median(r["tpot_ms"] for r in b["runs"]))
                        for b in bench["benchmarks"]})


def main():
    hardware, env = environment()
    config = build()
    repos = sorted(p for p in Path("src").iterdir() if (p / ".git").is_dir())
    commits = {p.name: command("git", "-C", p, "rev-parse", "HEAD") for p in repos}
    diffs = {p.name: command("git", "-C", p, "diff", "--name-only", "HEAD") for p in repos}
    extras = {p.name: command("git", "-C", p, "ls-files", "--others", "--exclude-standard").splitlines()
              for p in repos}
    for name, paths in extras.items():
        for path in paths:
            if name != "InfiniLM" or not (path.startswith("python/infinilm/licenses/InfiniOps/")
                                          or (path.endswith(".so") and path.startswith(
                                              ("python/_infinilm.", "python/infinilm/_lib/")))):
                raise RuntimeError(path)
    if len(commits) != 6 or any(diffs.values()):
        raise RuntimeError(diffs)
    model = Path("models/MiniCPM-V-2_6")
    weights = sorted(model.glob("*.safetensors"))
    if len(weights) != 4:
        raise ValueError(weights)
    model_hashes = {p.name: sha(p) for p in [*weights, model / "assets/radar_final.png"]}
    trace = analyze()
    base = load(LOG / "minicpmv-baseline-nvidia.json")
    logits = load(LOG / "minicpmv-logits-nvidia.json")
    for case, n in (("radar_128", 128), ("text_64", 64)):
        r = logits[case]
        if (r["reference"] != "PYTORCH" or not r["all_finite"] or not r["prompt_ids_verified"]
                or r["total_steps"] != n or any(len(r[k]) != n for k in
                    ("ref_token_ids", "free_on_token_ids", "tf_argmax_ids", "tf_selected_ids"))):
            raise ValueError(case)
    if [b["max_tokens"] for b in base["benchmarks"]] != [64, 128]:
        raise ValueError("Baseline lengths")
    for b in base["benchmarks"]:
        n = b["max_tokens"]
        if (b["warmup"] != 1 or len(b["runs"]) != 5 or len(b["sample_token_ids"]) != n
                or b["sample_token_ids"][:4] != trace["profile_token_ids"]):
            raise ValueError(n)
    artifacts = [LOG / name for name in ("minicpmv-baseline-nvidia.json", "minicpmv-logits-nvidia.json",
                                          "nvidia-ops.json")]
    result = dict(hardware=hardware, environment=env, commits=commits, tracked_diff=diffs,
                  config=dict(model="MiniCPM-V-2_6 BF16", batch=1, tensor_parallel=1, paged_kv=[64, 256],
                              prefix_caching=False, enable_graph=False, ignore_eos=True, top_k=1,
                              reference="PyTorch BF16 SDPA, repetition_penalty=1.0, cuda:0"),
                  targets_py=dict(profile="nvidia-a100", arch="sm_80", device="cuda",
                                  backends=["triton", "tilelang", "cuda"], unsupported=["dtype.fp8"]),
                  untracked_build_products=extras,
                  model_sha256=model_hashes, build=config, probes=load("build/probe/probe.json"),
                  trace=trace, bandwidth=bandwidth(trace, base),
                  artifact_sha256={p.name: sha(p) for p in artifacts},
                  free_GiB=round(shutil.disk_usage(".").free / 2**30, 2),
                  reproduce=["bash scripts/nvidia/run-stage1.sh build", "bash scripts/nvidia/run-stage1.sh"])
    save(LOG / "stage1-nvidia.json", result)
    for k in ("prefill_top8", "decode_mean"):
        print(k, json.dumps(trace[k]))
    print(result["bandwidth"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--export-ops"]:
        print(inventory(export=True))
    else:
        main()
