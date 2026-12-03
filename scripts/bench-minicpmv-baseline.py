import json, statistics, time
from infinilm.llm.llm import LLM
from infinilm.llm.sampling_params import SamplingParams

MODEL_DIR = "models/MiniCPM-V-2_6"
IMAGE_PATH = "models/MiniCPM-V-2_6/assets/radar_final.png"
PROMPT = "请详细描述这张图表展示的内容、坐标轴维度以及各模型的表现趋势。"

def run_bench(max_tokens: int, warmup: int = 1, repeats: int = 5):
    model = LLM(
        model_path=MODEL_DIR,
        device="npu",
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
        "runs": runs,
    }
    print(f"=== SUMMARY max_tokens={max_tokens} ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("runs", "sample_text")}, indent=2), flush=True)
    return summary

all_res = {
    "model": MODEL_DIR,
    "image": IMAGE_PATH,
    "image_size": [1822, 1314],
    "prompt": PROMPT,
    "device": "Ascend 910B2 (1x64GB, CANN 9.0.0)",
    "cache": "paged (num_blocks=64, block_size=256, prefix_caching=False)",
    "benchmarks": [
        run_bench(64, warmup=1, repeats=5),
        run_bench(128, warmup=1, repeats=5),
    ],
}
with open("logs/minicpmv-baseline-ascend.json", "w", encoding="utf-8") as f:
    json.dump(all_res, f, ensure_ascii=False, indent=2)
print("Saved logs/minicpmv-baseline-ascend.json", flush=True)
