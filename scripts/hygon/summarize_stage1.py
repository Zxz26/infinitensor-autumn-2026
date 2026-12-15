"""Build stage1-hygon.json from verified Hygon BW1000 Stage 1 artifacts.

Run from $W (/public/home/zxz1234/infinitensor-hygon).
"""

import ctypes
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

LOG_DIR = Path("logs")
WEIGHT_GB_PER_TOK = 14.138
THEORETICAL_PEAK_GB_S = 1843.20
BLAS_FAMILY = "rocBLAS/Tensile GEMM/GEMV"


def run_cmd(*args):
    return subprocess.check_output(args, text=True).strip()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload):
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def collect_hardware_and_env():
    props = torch.cuda.get_device_properties(0)
    ones_bf16 = torch.ones((64, 64), dtype=torch.bfloat16, device="cuda")
    prod_bf16 = ones_bf16 @ ones_bf16
    ones_fp16 = torch.ones((64, 64), dtype=torch.float16, device="cuda")
    prod_fp16 = ones_fp16 @ ones_fp16
    torch.cuda.synchronize()
    if not torch.all(prod_bf16 == 64) or prod_bf16.dtype != torch.bfloat16:
        raise RuntimeError("BF16 matmul check failed")
    if not torch.all(prod_fp16 == 64) or prod_fp16.dtype != torch.float16:
        raise RuntimeError("FP16 matmul check failed")

    dtk_version = Path("/opt/dtk/.dtk_version").read_text(encoding="utf-8").strip()
    hyhal_info = ""
    hyhal_files = sorted(Path("/opt/hyhal/.info").glob("*"))
    if hyhal_files:
        hyhal_info = hyhal_files[0].read_text(encoding="utf-8").splitlines()[0].strip()

    hipcc_lines = run_cmd("hipcc", "--version").splitlines()
    hip_version = ""
    for line in run_cmd("hipconfig", "--full").splitlines():
        if line.startswith("HIP version"):
            hip_version = line.split(":", 1)[1].strip()
            break

    triton_target = None
    try:
        import triton

        triton_target = str(triton.runtime.driver.active.get_current_target())
    except Exception as exc:
        triton_target = f"error: {exc}"

    hardware = {
        "name": props.name,
        "marketing_name": "Hygon BW1000 (BW, C-3000)",
        "gcnArchName": props.gcnArchName,
        "arch": props.gcnArchName.split(":")[0],
        "major": props.major,
        "minor": props.minor,
        "multi_processor_count": props.multi_processor_count,
        "warp_size": props.warp_size,
        "total_memory_bytes": props.total_memory,
        "total_memory_MiB": round(props.total_memory / (1024 ** 2)),
        "l2_cache_bytes": props.L2_cache_size,
        "regs_per_multiprocessor": props.regs_per_multiprocessor,
        "max_threads_per_multi_processor": props.max_threads_per_multi_processor,
        "shared_mem_per_block_bytes": 65536,
        "core_clock_MHz": 1500,
        "memory_clock_MHz": 1800,
        "memory_bus_width_bits": 4096,
        "theoretical_GB_s": THEORETICAL_PEAK_GB_S,
        "nproc": int(run_cmd("env", "-u", "OMP_NUM_THREADS", "nproc")),
        "memory": run_cmd("free", "-h").splitlines()[1],
        "cgroup_cpu_max": Path("/sys/fs/cgroup/cpu.max").read_text(encoding="utf-8").strip(),
        "cgroup_memory_max": Path("/sys/fs/cgroup/memory.max").read_text(encoding="utf-8").strip(),
    }

    pkg_names = (
        "torch",
        "triton",
        "ninetoothed",
        "transformers",
        "tokenizers",
        "safetensors",
        "pybind11",
        "pytest",
        "pillow",
        "timm",
        "einops",
        "flash-attn",
        "janus",
        "xxhash",
    )
    pkgs = {}
    for pkg in pkg_names:
        try:
            pkgs[pkg] = version(pkg)
        except Exception:
            pkgs[pkg] = None

    fa_spec = importlib.util.find_spec("flash_attn")
    env = {
        "os": platform.freedesktop_os_release()["PRETTY_NAME"],
        "kernel": platform.release(),
        "python": platform.python_version(),
        "dtk_root": os.environ.get("DTK_ROOT", "/opt/dtk"),
        "dtk_version": dtk_version,
        "hyhal_version": hyhal_info,
        "hip_version": hip_version,
        "hipcc_version": hipcc_lines[:2],
        "hip_runtime_libs": [
            "/opt/dtk-26.04/hip/lib/libamdhip64.so",
            "/opt/dtk-26.04/hip/lib/libgalaxyhip.so.5",
        ],
        "gcc": run_cmd("g++", "-dumpfullversion"),
        "cmake": run_cmd("cmake", "--version").splitlines()[0],
        "ninja": run_cmd("ninja", "--version"),
        "xmake": re.search(r"xmake v[\d.+]+", run_cmd("xmake", "--version")).group(),
        "profilers": {
            "torch_profiler_kineto": True,
            "rocprof": str(Path("/opt/dtk/rocprofiler/bin/rocprof")),
            "rocprofv2": str(Path("/opt/dtk/rocprofiler/bin/rocprofv2")),
            "hipprof": str(Path("/opt/dtk/bin/hipprof")),
        },
        "torch_version": torch.__version__,
        "torch_hip": getattr(torch.version, "hip", None),
        "cxx11_abi": bool(torch.compiled_with_cxx11_abi()),
        "cuda_available": bool(torch.cuda.is_available()),
        "bf16_matmul_64x64_ones": float(prod_bf16[0, 0]),
        "fp16_matmul_64x64_ones": float(prod_fp16[0, 0]),
        "triton_target": triton_target,
        "flash_attn_path": fa_spec.origin if fa_spec else None,
        "packages": pkgs,
        "device_llm": "hygon",
        "device_torch": "cuda",
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
    }
    return hardware, env


def collect_build_info():
    configs = {}
    for proj in ("InfiniRT", "InfiniCCL", "InfiniOps"):
        cache_text = (Path("build") / proj / "CMakeCache.txt").read_text(encoding="utf-8")
        cfg = dict(
            re.findall(
                r"^(WITH_\w+|HYGON_ARCH|DTK_ROOT|CMAKE_(?:BUILD_TYPE|CXX_FLAGS|CUDA_FLAGS|CUDA_COMPILER)|INFINI_OPS_OPS):\w+=(.*)$",
                cache_text,
                re.M,
            )
        )
        if cfg.get("WITH_HYGON") != "ON" or cfg.get("CMAKE_BUILD_TYPE") != "Release":
            raise ValueError(f"Unexpected {proj} CMakeCache: {cfg}")
        configs[proj] = cfg

    ops_json = load_json(LOG_DIR / "hygon-ops.json")
    implemented = sorted(k for k, v in ops_json.items() if "implementations" in v)
    linked = sorted(
        k for k, v in ops_json.items() if 16 in v.get("implementations", [])
    )
    public_only = sorted(k for k, v in ops_json.items() if v.get("public_api_only"))

    return {
        "configs": configs,
        "jobs": 8,
        "InfiniLM": "xmake release --cxx11-abi=1, editable",
        "ops_summary": {
            "total_entries": len(ops_json),
            "implemented_count": len(implemented),
            "linked_slot16_ops": linked,
            "public_api_only_count": len(public_only),
        },
        "library": load_json(LOG_DIR / "library.json"),
    }


def strip_symbol(name: str) -> str:
    cleaned = name.replace("(anonymous namespace)::", "").removeprefix("void ")
    return cleaned.split("<")[0].split("(")[0].strip()


def classify_family(name: str) -> str:
    if name.startswith("Cijk_") or "gemm" in name.lower() or "gemv" in name.lower():
        return BLAS_FAMILY
    if "flash_fwd_splitkv" in name:
        return "Paged FlashAttention"
    if "cuda_argmax_detail" in name or "DeviceReduce" in name:
        return "Argmax"
    if "at::native::" in name or "arange_cuda_out" in name:
        if "direct_copy_kernel" in name:
            return "ATen Copy (Linked FA)"
        return "ATen BlockTable Expand (Linked FA)"
    return strip_symbol(name).split("::")[-1]


def format_rows(times: Counter, counts: Counter, divisor: int = 1):
    total_us = sum(times.values())
    out = []
    for name, dur_us in times.most_common():
        out.append(
            {
                "name": name,
                "count": round(counts[name] / divisor, 3),
                "ms": round(dur_us / (1000.0 * divisor), 6),
                "device_pct": round(dur_us * 100.0 / total_us, 3) if total_us else 0.0,
            }
        )
    return out


def analyze_trace():
    events = load_json(LOG_DIR / "hygon-trace.json")["traceEvents"]
    copies = {
        e["args"]["correlation"]: e
        for e in events
        if e.get("cat") == "gpu_memcpy" and "correlation" in e.get("args", {})
    }
    marks = sorted(
        [
            e
            for e in events
            if e.get("cat") == "user_annotation" and e["name"].startswith("hygon-step-")
        ],
        key=lambda e: e["ts"],
    )
    if [m["name"] for m in marks] != [f"hygon-step-{i}" for i in range(4)]:
        raise RuntimeError(f"Unexpected step markers: {[m['name'] for m in marks]}")

    steps = []
    decode_us = Counter()
    decode_counts = Counter()
    symbols = {}
    kernels_seen = 0
    siglip_vision_breakdown = Counter()
    siglip_pattern = [
        "CopyKernel",
        "CopyKernel",
        "CopyKernel",
        BLAS_FAMILY,
        "SoftmaxInfinilmKernel",
        BLAS_FAMILY,
        "CopyKernel",
    ]

    for idx, mark in enumerate(marks):
        start_ts = mark["ts"]
        end_ts = start_ts + mark["dur"]
        step_events = [e for e in events if start_ts <= e.get("ts", -1) < end_ts]
        kernels = sorted(
            [e for e in step_events if e.get("cat") == "kernel"],
            key=lambda e: e["ts"],
        )
        if not kernels:
            raise RuntimeError(f"No GPU kernels in step {idx}")

        if idx == 0:
            softmax_pos = [
                i
                for i, ev in enumerate(kernels)
                if classify_family(ev["name"]) == "SoftmaxInfinilmKernel"
            ]
            if len(softmax_pos) == 28:
                for pos in softmax_pos[:27]:
                    grp = kernels[pos - 4 : pos + 3]
                    if [classify_family(ev["name"]) for ev in grp] == siglip_pattern:
                        for ev in grp:
                            siglip_vision_breakdown[classify_family(ev["name"])] += ev["dur"]

        kernels_seen += len(kernels)
        fam_us = Counter()
        fam_cnt = Counter()
        for ev in kernels:
            fam = classify_family(ev["name"])
            fam_us[fam] += ev["dur"]
            fam_cnt[fam] += 1
            sym = symbols.setdefault(
                ev["name"],
                {
                    "family": fam,
                    "count": [0, 0, 0, 0],
                    "us": [0.0, 0.0, 0.0, 0.0],
                    "grid": ev.get("args", {}).get("grid"),
                    "block": ev.get("args", {}).get("block"),
                },
            )
            sym["count"][idx] += 1
            sym["us"][idx] = round(sym["us"][idx] + ev["dur"], 4)

        host_apis = {}
        for api in (
            "hipStreamSynchronize",
            "hipMemcpyAsync",
            "hipDeviceSynchronize",
            "hipEventSynchronize",
            "hipMemcpy",
            "hipGetDeviceProperties_v2",
        ):
            grp = [
                e
                for e in step_events
                if e.get("cat") == "cuda_runtime" and e["name"] == api
            ]
            entry = {
                "count": len(grp),
                "host_ms": round(sum(e["dur"] for e in grp) / 1000.0, 6),
            }
            if api == "hipMemcpyAsync":
                long_calls = []
                for ev in grp:
                    if ev["dur"] >= 1000:
                        corr = ev.get("args", {}).get("correlation")
                        cp = copies.get(corr, {})
                        long_calls.append(
                            {
                                "direction": cp.get("name"),
                                "bytes": cp.get("args", {}).get("bytes"),
                                "host_ms": round(ev["dur"] / 1000.0, 6),
                                "device_us": cp.get("dur"),
                            }
                        )
                entry["long_calls"] = long_calls
            host_apis[api] = entry

        if idx > 0:
            decode_us.update(fam_us)
            decode_counts.update(fam_cnt)

        overlap_pairs = sum(
            a["ts"] + a["dur"] > b["ts"] + 0.001 for a, b in zip(kernels, kernels[1:])
        )
        steps.append(
            {
                "step": idx,
                "wall_ms": round(mark["dur"] / 1000.0, 6),
                "host": host_apis,
                "kernel_count": len(kernels),
                "overlapping_pairs": overlap_pairs,
                "kernel_ms": round(sum(fam_us.values()) / 1000.0, 6),
                "families": format_rows(fam_us, fam_cnt),
            }
        )

    decode_rows = format_rows(decode_us, decode_counts, divisor=3)
    paths = {
        "basis": "Source dispatch plus matching ROCTracer/Kineto kernel symbols.",
        "siglip": {
            "source": "InfiniLM/csrc/models/minicpmv/siglip_vision.cpp:239-273",
            "branch": "PAGED_ATTN enters unfused else branch (Copy x3 -> GEMM -> Softmax -> GEMM -> Copy).",
            "slots": {"Copy": 0, "Gemm": 0, "Softmax": 0},
            "layers": 27,
            "nested_in_prefill_families": True,
            "sum_ms": round(sum(siglip_vision_breakdown.values()) / 1000.0, 6),
            "breakdown_ms": {
                k: round(v / 1000.0, 6) for k, v in siglip_vision_breakdown.items()
            },
        },
        "paged": {
            "source": "InfiniLM/csrc/layers/attention/backends/paged_attn.cpp:48-98",
            "slots": {
                "ReshapeAndCacheFlash": 0,
                "FlashAttnVarlenFunc": 16,
                "FlashAttnWithKvcache": 16,
            },
            "evidence": (
                "Both Prefill and Decode hit linked PyTorch flash_attn 2.6.1 slot 16 "
                "(flash_fwd_splitkv_kernel_16x64_prefetch + decode splitkv_combine) "
                "using 64-token zero-copy page views and block_table expansion."
            ),
        },
    }

    return {
        "method": (
            "torch.profiler CPU + CUDA (ROCTracer/Kineto) over 1 warmed Prefill + 3 Decode "
            "LLMEngine.step intervals; device_pct sums GPU kernel durations excluding memcpy."
        ),
        "profile_token_ids": load_json(LOG_DIR / "profile-ids.json"),
        "steps": steps,
        "attention_paths": paths,
        "kernels_outside_steps": sum(e.get("cat") == "kernel" for e in events) - kernels_seen,
        "prefill_top8": steps[0]["families"][:8],
        "decode_mean": decode_rows,
        "decode_non_projection_top8": [
            r for r in decode_rows if r["name"] != BLAS_FAMILY
        ][:8],
        "symbols": symbols,
    }


def compute_bandwidth(trace, baseline):
    def rate(ms):
        gb_s = WEIGHT_GB_PER_TOK * 1000.0 / ms
        return {
            "ms_per_token": round(ms, 4),
            "GB_s": round(gb_s, 3),
            "peak_pct": round(100.0 * gb_s / THEORETICAL_PEAK_GB_S, 3),
        }

    blas_row = next(r for r in trace["decode_mean"] if r["name"] == BLAS_FAMILY)
    return {
        "weight_GB_per_token": WEIGHT_GB_PER_TOK,
        "peak_GB_s": THEORETICAL_PEAK_GB_S,
        "note": (
            "Estimated weight bandwidth using 14.138 GB/tok decoding weights. "
            "End-to-end decode uses unprofiled median TPOT from 64/128-tok runs."
        ),
        "blas_kernels_per_step": blas_row["count"],
        "blas_kernel_only": rate(blas_row["ms"]),
        "decode": {
            str(b["max_tokens"]): rate(
                statistics.median(r["tpot_ms"] for r in b["runs"])
            )
            for b in baseline["benchmarks"]
        },
    }


def main():
    hardware, env = collect_hardware_and_env()
    build_info = collect_build_info()

    repos = sorted(p for p in Path("src").iterdir() if (p / ".git").is_dir())
    commits = {p.name: run_cmd("git", "-C", str(p), "rev-parse", "HEAD") for p in repos}
    diffs = {
        p.name: run_cmd("git", "-C", str(p), "diff", "--name-only", "HEAD")
        for p in repos
    }

    model_dir = Path("models/MiniCPM-V-2_6")
    weights = sorted(model_dir.glob("*.safetensors"))
    if len(weights) != 4:
        raise ValueError(f"Expected 4 safetensors shards, found {len(weights)}")
    model_sha256 = {
        p.name: sha256_file(p) for p in [*weights, model_dir / "assets/radar_final.png"]
    }

    trace = analyze_trace()
    baseline = load_json(LOG_DIR / "minicpmv-baseline-hygon.json")
    logits = load_json(LOG_DIR / "minicpmv-logits-hygon.json")
    probe = load_json(Path("build/probe/probe-hygon.json"))

    for case, expected_len in (("radar_128", 128), ("text_64", 64)):
        rec = logits[case]
        if (
            rec["reference"] != "PYTORCH"
            or not rec["all_finite"]
            or not rec["prompt_ids_verified"]
            or rec["total_steps"] != expected_len
        ):
            raise ValueError(f"Logits validation failed for {case}")

    for bench in baseline["benchmarks"]:
        if (
            bench["warmup"] != 1
            or len(bench["runs"]) != 5
            or bench["sample_token_ids"][:4] != trace["profile_token_ids"]
        ):
            raise ValueError(f"Baseline/trace token mismatch for {bench['max_tokens']}")

    artifact_names = (
        "minicpmv-baseline-hygon.json",
        "minicpmv-logits-hygon.json",
        "hygon-ops.json",
        "stage1-baseline-hygon.patch",
    )
    artifact_sha256 = {name: sha256_file(LOG_DIR / name) for name in artifact_names}

    summary = {
        "hardware": hardware,
        "environment": env,
        "commits": commits,
        "tracked_diff": diffs,
        "baseline_patch": {
            "path": "platforms/hygon/patches/stage1-baseline-hygon.patch",
            "lines": len((LOG_DIR / "stage1-baseline-hygon.patch").read_text(encoding="utf-8").splitlines()),
            "src_base_changes": 0,
            "summary": (
                "Minimal non-invasive Stage 1 fixes: register native Hygon LayerNorm "
                "(CudaLayerNorm), replace Argmax assert() with Release-safe throw, "
                "and add 64-token zero-copy page view + block_table expansion in "
                "linked Hygon flash_attn_with_kvcache to match flash_attn_varlen_func."
            ),
        },
        "config": {
            "model": "MiniCPM-V-2_6 BF16",
            "batch": 1,
            "tensor_parallel": 1,
            "paged_kv": [64, 256],
            "prefix_caching": False,
            "enable_graph": False,
            "ignore_eos": True,
            "top_k": 1,
            "reference": "PyTorch 2.7.1 BF16 SDPA, repetition_penalty=1.0, cuda:0 (HIP)",
        },
        "model_sha256": model_sha256,
        "build": build_info,
        "probes": probe,
        "trace": trace,
        "bandwidth": compute_bandwidth(trace, baseline),
        "artifact_sha256": artifact_sha256,
        "free_GiB": round(shutil.disk_usage(".").free / (1024 ** 3), 2),
    }

    out_path = LOG_DIR / "stage1-hygon.json"
    save_json(out_path, summary)
    print("Saved", out_path)
    print("PREFILL TOP-8:", json.dumps(trace["prefill_top8"], indent=2))
    print("SIGLIP 27L:", json.dumps(trace["attention_paths"]["siglip"], indent=2))
    print("DECODE NON-PROJ TOP-8:", json.dumps(trace["decode_non_projection_top8"], indent=2))
    print("BANDWIDTH:", json.dumps(summary["bandwidth"], indent=2))
    print("HOST SYNCS:")
    for st in trace["steps"]:
        print(
            f"  step {st['step']} wall={st['wall_ms']:.2f}ms kernel={st['kernel_ms']:.2f}ms "
            f"sync={st['host']['hipStreamSynchronize']} memcpy={st['host']['hipMemcpyAsync']}"
        )


if __name__ == "__main__":
    main()
