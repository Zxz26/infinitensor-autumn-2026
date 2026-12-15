import argparse
import json
import statistics
import time
from pathlib import Path

MODEL_DIR = "models/MiniCPM-V-2_6"
IMAGE_PATH = "models/MiniCPM-V-2_6/assets/radar_final.png"
PROMPT = "请详细描述这张图表展示的内容、坐标轴维度以及各模型的表现趋势。"

def run_bench(max_tokens: int, warmup: int = 1, repeats: int = 5, device: str = "npu"):
    llm_device = "musa" if device in ("moore", "musa") else device
    if llm_device == "musa":
        import torch, torch_musa  # noqa: F401
    elif device in ("metax", "iluvatar", "hygon"):
        import torch  # Initialize the vendor's linked PyTorch runtime before the native module.
    from infinilm.llm.llm import LLM
    from infinilm.llm.sampling_params import SamplingParams

    model = LLM(
        model_path=MODEL_DIR,
        device=llm_device,
        tensor_parallel_size=1,
        cache_type="paged",
        attn_backend="paged-attn",
        max_batch_size=1,
        max_tokens=max_tokens,
        num_blocks=64,
        block_size=256,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
        enable_prefix_caching=False,
        enable_graph=False,
    )
    step_times_ms = []
    orig_step = model.engine.step
    def timed_step(*args, **kwargs):
        t0 = time.perf_counter()
        ret = orig_step(*args, **kwargs)
        step_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return ret
    model.engine.step = timed_step

    conv = [[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": IMAGE_PATH}},
        {"type": "text", "text": PROMPT},
    ]}]]
    sp = SamplingParams(top_k=1, top_p=1.0, temperature=1.0, max_tokens=max_tokens, ignore_eos=True)

    runs = []
    sample_text = ""
    sample_token_ids = []
    try:
        for i in range(warmup + repeats):
            step_times_ms.clear()
            t0 = time.perf_counter()
            outs = model.chat(messages=conv, sampling_params=sp)
            total_ms = (time.perf_counter() - t0) * 1000.0
            n_steps = len(step_times_ms)
            ttft_ms = step_times_ms[0] if n_steps >= 1 else 0.0
            decode_steps = step_times_ms[1:] if n_steps > 1 else []
            decode_ms = sum(decode_steps)
            preprocess_ms = max(0.0, total_ms - ttft_ms - decode_ms)
            tpot_ms = (decode_ms / len(decode_steps)) if decode_steps else 0.0
            tps = (1000.0 / tpot_ms) if tpot_ms > 0 else 0.0
            n_out_tokens = len(outs[0].outputs[0].token_ids)
            if n_out_tokens != max_tokens or n_steps != max_tokens:
                raise RuntimeError(f"Expected {max_tokens} tokens and steps, got {n_out_tokens} and {n_steps}")
            tag = "WARMUP" if i < warmup else f"RUN {i - warmup + 1}"
            print(
                f"[max_tokens={max_tokens}][{tag}] total={total_ms:.1f}ms | "
                f"preproc={preprocess_ms:.1f}ms | TTFT(step0)={ttft_ms:.1f}ms | "
                f"decode({len(decode_steps)} steps)={decode_ms:.1f}ms | "
                f"TPOT={tpot_ms:.2f}ms/tok ({tps:.2f} tok/s) | out_toks={n_out_tokens}",
                flush=True,
            )
            if i == warmup:
                sample_text = outs[0].outputs[0].text
                sample_token_ids = list(outs[0].outputs[0].token_ids)
            if i >= warmup:
                runs.append({
                    "total_ms": total_ms,
                    "preprocess_ms": preprocess_ms,
                    "ttft_ms": ttft_ms,
                    "decode_ms": decode_ms,
                    "decode_steps": len(decode_steps),
                    "tpot_ms": tpot_ms,
                    "decode_tps": tps,
                    "out_tokens": n_out_tokens,
                })
    finally:
        model.close()

    def agg(key):
        vals = [r[key] for r in runs]
        return {
            "median": round(statistics.median(vals), 2),
            "mean": round(statistics.mean(vals), 2),
            "min": round(min(vals), 2),
            "max": round(max(vals), 2),
        }

    summary = {
        "max_tokens": max_tokens,
        "warmup": warmup,
        "repeats": repeats,
        "total_ms": agg("total_ms"),
        "preprocess_ms": agg("preprocess_ms"),
        "ttft_ms": agg("ttft_ms"),
        "decode_ms": agg("decode_ms"),
        "tpot_ms": agg("tpot_ms"),
        "decode_tps": agg("decode_tps"),
        "sample_text": sample_text,
        "sample_token_ids": sample_token_ids,
        "runs": runs,
    }
    print(f"=== SUMMARY max_tokens={max_tokens} ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("runs", "sample_text")}, indent=2), flush=True)
    return summary

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="npu")
    parser.add_argument("--device-name", help="Hardware label for the JSON report")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    platform = "ascend" if args.device == "npu" else ("moore" if args.device in ("moore", "musa") else args.device)
    llm_device = "musa" if args.device in ("moore", "musa") else args.device
    out = args.out or Path(f"logs/minicpmv-baseline-{platform}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    all_res = {
        "model": MODEL_DIR,
        "image": IMAGE_PATH,
        "image_size": [1822, 1314],
        "prompt": PROMPT,
        "device": args.device_name or ("Ascend 910B2 (1x64GB, CANN 9.0.0)" if args.device == "npu" else args.device),
        "llm_device": llm_device,
        "cache": "paged (num_blocks=64, block_size=256, prefix_caching=False)",
        "enable_graph": False,
        "ignore_eos": True,
        "benchmarks": [run_bench(length, device=args.device) for length in (64, 128)],
    }
    with out.open("w", encoding="utf-8") as f:
        json.dump(all_res, f, ensure_ascii=False, indent=2)
    print("Saved", out, flush=True)


if __name__ == "__main__":
    main()
