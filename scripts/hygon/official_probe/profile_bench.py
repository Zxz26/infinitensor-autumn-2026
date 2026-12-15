"""Profile official pure-text B=1 and B=16 (I=1024, O=4) with ROCTracer/Kineto."""

import argparse
import importlib.util
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch


def _classify_kernel(name: str) -> str:
    low = name.lower()
    if "nt_hygon_" in name:
        return name.split("(")[0]
    if "cijk_" in low or "gemm" in low or "rocblas" in low or "tensile" in low:
        return "rocBLAS/Tensile GEMM"
    if "flash_fwd" in low or "mha_fwd" in low:
        return "FlashAttn (slot16)"
    if "fusedaddrmsnorm" in low or "rmsnorm" in low:
        return "Native FusedAddRmsNorm"
    if "rotary" in low or "rope" in low:
        return "Native RotaryEmbedding"
    if "siluandmul" in low or "silu_and_mul" in low:
        return "Native SiluAndMul"
    if "reshapeandcache" in low or "reshape_and_cache" in low:
        return "Native ReshapeAndCacheFlash"
    if "addkernel" in low or "add<" in low:
        return "Native Add"
    if "copykernel" in low or "copy<" in low:
        return "Native Copy"
    if "embedding" in low:
        return "Native Embedding"
    if "argmax" in low or "devicereduce" in low or "storeindex" in low:
        return "Native Argmax/CUB"
    if "at::native::" in low or "elementwise_kernel" in low:
        return "ATen Elementwise/Expand"
    if "causal" in low or "softmax" in low:
        return "Native Softmax"
    return name[:72]


def _analyze_trace(trace_path: Path) -> dict:
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    events = data.get("traceEvents", [])

    ranges = {}
    for ev in events:
        if ev.get("ph") == "X" and ev.get("name", "").startswith("step-"):
            ts = ev["ts"]
            ranges[ev["name"]] = (ts, ts + ev.get("dur", 0.0))

    corr_to_step = {}
    sync_counts = Counter()
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        name = ev.get("name", "")
        ts = ev.get("ts", 0.0)
        if "runtime" in cat or "hip" in cat or "cuda" in cat:
            matched = None
            for sname, (s0, s1) in ranges.items():
                if s0 <= ts <= s1:
                    matched = sname
                    break
            if matched is None:
                continue
            if "StreamSynchronize" in name:
                sync_counts[matched] += 1
            corr = ev.get("args", {}).get("correlation")
            if corr is not None:
                corr_to_step[corr] = matched

    step_fam_us = defaultdict(lambda: defaultdict(float))
    step_fam_cnt = defaultdict(Counter)
    step_gpu_us = defaultdict(float)
    step_nt_cnt = defaultdict(Counter)
    step_total_kernels = Counter()

    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        if "kernel" not in cat:
            continue
        name = ev.get("name", "")
        dur = float(ev.get("dur", 0.0))
        corr = ev.get("args", {}).get("correlation")
        step = corr_to_step.get(corr)
        if step is None:
            continue
        fam = _classify_kernel(name)
        step_fam_us[step][fam] += dur
        step_fam_cnt[step][fam] += 1
        step_gpu_us[step] += dur
        step_total_kernels[step] += 1
        if "nt_hygon_" in name:
            step_nt_cnt[step][name.split("(")[0]] += 1

    def top_table(us_map, cnt_map, denom_steps: int, total_us: float, limit: int = 12):
        rows = []
        for fam, us in sorted(us_map.items(), key=lambda kv: kv[1], reverse=True)[:limit]:
            rows.append(
                {
                    "family": fam,
                    "ms_per_step": round(us / 1000.0 / denom_steps, 4),
                    "calls_per_step": round(cnt_map[fam] / denom_steps, 1),
                    "pct_gpu": round((us / total_us * 100.0) if total_us > 0 else 0.0, 2),
                }
            )
        return rows

    prefill_us = step_gpu_us.get("step-0", 0.0)
    decode_steps = ["step-1", "step-2", "step-3"]
    dec_fam_us = defaultdict(float)
    dec_fam_cnt = Counter()
    dec_total_us = 0.0
    for s in decode_steps:
        dec_total_us += step_gpu_us.get(s, 0.0)
        for fam, us in step_fam_us[s].items():
            dec_fam_us[fam] += us
            dec_fam_cnt[fam] += step_fam_cnt[s][fam]

    dec_non_gemm_us = {
        k: v for k, v in dec_fam_us.items() if k != "rocBLAS/Tensile GEMM"
    }
    dec_non_gemm_total = sum(dec_non_gemm_us.values())

    return {
        "prefill_gpu_ms": round(prefill_us / 1000.0, 3),
        "decode_gpu_mean_ms": round(dec_total_us / 3000.0, 3),
        "decode_gpu_steps_ms": [round(step_gpu_us.get(s, 0.0) / 1000.0, 3) for s in decode_steps],
        "stream_syncs": {s: sync_counts.get(s, 0) for s in ["step-0", *decode_steps]},
        "kernel_counts": {s: step_total_kernels.get(s, 0) for s in ["step-0", *decode_steps]},
        "prefill_nt_hits": dict(sorted(step_nt_cnt["step-0"].items())),
        "decode_step1_nt_hits": dict(sorted(step_nt_cnt["step-1"].items())),
        "prefill_top12": top_table(step_fam_us["step-0"], step_fam_cnt["step-0"], 1, prefill_us),
        "decode_top12": top_table(dec_fam_us, dec_fam_cnt, 3, dec_total_us),
        "decode_non_gemm_top12": top_table(
            dec_non_gemm_us, dec_fam_cnt, 3, dec_non_gemm_total
        ),
    }


def _run_profile_case(
    bench_script: Path,
    model_dir: Path,
    batch_size: int,
    input_len: int,
    output_len: int,
    attn: str,
    trace_path: Path,
):
    import infinilm
    sys.modules["infinicore"] = infinilm._core
    import infinicore
    from infinilm.cache import PagedKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import GenerationConfig, InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file
    from infinilm.processors import AutoInfinilmProcessor

    os.chdir(bench_script.parent.parent)
    spec = importlib.util.spec_from_file_location("official_bench", bench_script)
    bench_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench_mod)

    processor = AutoInfinilmProcessor.from_pretrained(str(model_dir))
    tokenizer = processor.get_tokenizer()
    segments = bench_mod.build_benchmark_prompt_ids(processor, tokenizer, bench_mod.prompt)
    prompt_ids = bench_mod.resize_benchmark_prompt(*segments, target_length=input_len)

    block_size = 256
    num_blocks = ((input_len + output_len + block_size - 1) // block_size) * batch_size
    cache_cfg = PagedKVCacheConfig(num_blocks, block_size, max_batch_size=batch_size)
    device = infinicore.device("hygon", 0)
    model = InferEngine(
        str(model_dir),
        device=device,
        distributed_config=DistConfig(1),
        cache_config=cache_cfg,
        enable_graph_compiling=False,
        attention_backend=attn,
    )
    load_model_state_dict_by_file(model, str(model_dir), dtype=model.dtype)

    input_tensor = infinicore.from_list([prompt_ids] * batch_size, dtype=infinicore.int64)
    gen_cfg = GenerationConfig(
        max_new_tokens=output_len,
        eos_token_id=[],
        top_k=1,
        top_p=1.0,
        temperature=1.0,
        stop_on_eos=False,
    )

    # Warmup (1 full run at exact batch/input_len)
    _ = model.generate(input_tensor, gen_cfg, _measure_and_log_time=False)
    torch.cuda.synchronize()

    # Profiled run: hook InferEngine.forward to label step-0..step-3
    orig_forward = InferEngine.forward
    step_idx = 0

    def wrapped_forward(self, *f_args, **f_kwargs):
        nonlocal step_idx
        idx = step_idx
        step_idx += 1
        with torch.profiler.record_function(f"step-{idx}"):
            return orig_forward(self, *f_args, **f_kwargs)

    prof = torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    )
    InferEngine.forward = wrapped_forward
    try:
        prof.start()
        _ = model.generate(input_tensor, gen_cfg, _measure_and_log_time=False)
        torch.cuda.synchronize()
        prof.stop()
    finally:
        InferEngine.forward = orig_forward

    trace_path.parent.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(trace_path))
    return _analyze_trace(trace_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-script", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--input-len", type=int, default=1024)
    parser.add_argument("--output-len", type=int, default=4)
    parser.add_argument("--attn", default="flash-attn")
    parser.add_argument("--trace-out", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()

    summary = _run_profile_case(
        args.bench_script,
        args.model,
        args.batch_size,
        args.input_len,
        args.output_len,
        args.attn,
        args.trace_out,
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
