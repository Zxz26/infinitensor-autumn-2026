"""Generalization & stress benchmark matrix for MiniCPM-V-2_6.
Tests 9 diverse scenarios simulating unseen contest judge benchmarks:
  1. Single square image (448x448, 1 slice, 64 tok)
  2. High-res landscape radar_final.png (1822x1314, 10 slices, 64 tok)
  3. Extreme panoramic aspect ratio (2000x400, wide tiling, 64 tok)
  4. Multi-image prompt (2 images of different resolutions, 64 tok)
  5. Pure text-only prompt (no image, 128 tok)
  6a. Multi-batch B=2 uniform image (64 tok)
  6b. Multi-batch B=4 uniform text (64 tok)
  6c. Multi-batch B=2 heterogeneous text (unequal prompt lengths, 64 tok)
  7. Long multi-page generation (high-res image + 256 tok, spanning >4 KV pages)
"""

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from PIL import Image, ImageDraw

MODEL_DIR = "models/MiniCPM-V-2_6"
RADAR_PATH = f"{MODEL_DIR}/assets/radar_final.png"


def prepare_images():
    os.makedirs("logs/gen_imgs", exist_ok=True)
    radar = Image.open(RADAR_PATH).convert("RGB")

    sq_path = "logs/gen_imgs/square_448.png"
    radar.resize((448, 448)).save(sq_path)

    wide_path = "logs/gen_imgs/wide_2000x400.png"
    im = Image.new("RGB", (2000, 400), (240, 248, 255))
    dr = ImageDraw.Draw(im)
    dr.rectangle([200, 60, 1800, 340], outline=(30, 80, 200), width=10)
    dr.line([0, 0, 2000, 400], fill=(200, 40, 40), width=8)
    im.save(wide_path)

    chart2_path = "logs/gen_imgs/chart_640x480.png"
    im2 = Image.new("RGB", (640, 480), (255, 250, 240))
    dr2 = ImageDraw.Draw(im2)
    dr2.rectangle([80, 80, 560, 400], outline=(200, 50, 50), width=8)
    dr2.ellipse([220, 140, 420, 340], outline=(30, 140, 80), width=8)
    im2.save(chart2_path)
    return sq_path, wide_path, chart2_path


def run_case(model, step_times_ms, name, convs, max_tokens, warmup=1, repeats=3):
    from infinilm.llm.sampling_params import SamplingParams

    sp = SamplingParams(
        top_k=1, top_p=1.0, temperature=1.0, max_tokens=max_tokens, ignore_eos=True
    )
    runs = []
    sample_outputs = []
    sample_token_ids = []
    for i in range(warmup + repeats):
        step_times_ms.clear()
        t0 = time.perf_counter()
        outs = model.chat(messages=convs, sampling_params=sp)
        total_ms = (time.perf_counter() - t0) * 1000.0
        n_steps = len(step_times_ms)
        # For batch>1, continuous batching may do B prefill steps or 1 batched prefill step
        ttft_ms = step_times_ms[0] if n_steps >= 1 else 0.0
        decode_steps = step_times_ms[1:] if n_steps > 1 else []
        decode_ms = sum(decode_steps)
        preprocess_ms = max(0.0, total_ms - ttft_ms - decode_ms)
        tpot_ms = (decode_ms / len(decode_steps)) if decode_steps else 0.0
        actual_gen_toks = sum(len(o.outputs[0].token_ids) for o in outs)
        agg_tps = actual_gen_toks / (total_ms / 1000.0)
        dec_tps = (len(convs) * len(decode_steps)) / (decode_ms / 1000.0) if decode_ms > 0 else 0.0
        if i == warmup:
            sample_outputs = [o.outputs[0].text for o in outs]
            sample_token_ids = [list(o.outputs[0].token_ids) for o in outs]
        if i >= warmup:
            runs.append({
                "total_ms": total_ms,
                "preprocess_ms": preprocess_ms,
                "ttft_ms": ttft_ms,
                "decode_ms": decode_ms,
                "n_steps": n_steps,
                "tpot_ms": tpot_ms,
                "dec_tps": dec_tps,
                "agg_tps": agg_tps,
            })

    rec = {
        "name": name,
        "batch_size": len(convs),
        "max_tokens": max_tokens,
        "total_ms_med": round(statistics.median(r["total_ms"] for r in runs), 2),
        "ttft_ms_med": round(statistics.median(r["ttft_ms"] for r in runs), 2),
        "decode_ms_med": round(statistics.median(r["decode_ms"] for r in runs), 2),
        "tpot_ms_med": round(statistics.median(r["tpot_ms"] for r in runs), 2),
        "dec_tps_med": round(statistics.median(r["dec_tps"] for r in runs), 2),
        "agg_tps_med": round(statistics.median(r["agg_tps"] for r in runs), 2),
        "n_steps": runs[0]["n_steps"],
        "sample_outputs": sample_outputs,
        "sample_token_ids": sample_token_ids,
    }
    print(
        f"[{name:30s}] B={len(convs)} tok={max_tokens:3d} steps={rec['n_steps']:3d} | "
        f"tot={rec['total_ms_med']:7.1f}ms ttft={rec['ttft_ms_med']:6.1f}ms "
        f"dec={rec['decode_ms_med']:7.1f}ms tpot={rec['tpot_ms_med']:5.2f}ms "
        f"dec_tps={rec['dec_tps_med']:6.1f} | out0={sample_outputs[0][:36]!r}",
        flush=True,
    )
    return rec


def main():
    mode = "NT_OFF" if os.environ.get("INFINI_OPS_DISABLE_NINETOOTHED") == "1" else "NT_ON"
    parser = argparse.ArgumentParser()
    parser.add_argument("output", nargs="?", type=Path, help="Legacy positional output path")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="npu")
    args = parser.parse_args()
    if args.out and args.output:
        parser.error("Use one output path")
    out_path = args.out or args.output or Path(f"logs/gen-matrix-{mode}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sq_path, wide_path, chart2_path = prepare_images()

    llm_device = "musa" if args.device in ("moore", "musa") else args.device
    if llm_device == "musa":
        import torch, torch_musa  # noqa: F401
    elif args.device in ("metax", "iluvatar", "hygon"):
        import torch  # Initialize the vendor's linked PyTorch runtime before the native module.
    from infinilm.llm.llm import LLM

    model = LLM(
        model_path=MODEL_DIR,
        device=llm_device,
        tensor_parallel_size=1,
        cache_type="paged",
        attn_backend="paged-attn",
        max_batch_size=4,
        max_tokens=256,
        num_blocks=128,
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

    c_sq = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": sq_path}},
        {"type": "text", "text": "请简要描述这张图片的内容。"},
    ]}]
    c_radar = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": RADAR_PATH}},
        {"type": "text", "text": "请详细描述这张图表展示的内容、坐标轴维度以及各模型的表现趋势。"},
    ]}]
    c_wide = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": wide_path}},
        {"type": "text", "text": "Describe the shapes and colors in this image."},
    ]}]
    c_multi = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": RADAR_PATH}},
        {"type": "image_url", "image_url": {"url": chart2_path}},
        {"type": "text", "text": "请比较这两张图片的视觉内容和结构差异。"},
    ]}]
    c_text = [{"role": "user", "content": "请用中文简明解释什么是 GPU 的 Roofline 模型以及算术强度。"}]
    c_text_short = [{"role": "user", "content": "什么是注意力机制？"}]

    cases = [
        ("1_square_448x448_64tok", [c_sq], 64),
        ("2_highres_1822x1314_64tok", [c_radar], 64),
        ("3_panoramic_2000x400_64tok", [c_wide], 64),
        ("4_multi_image_2imgs_64tok", [c_multi], 64),
        ("5_text_only_128tok", [c_text], 128),
        ("6a_batch2_uniform_img_64tok", [c_sq, c_sq], 64),
        ("6b_batch4_uniform_text_64tok", [c_text, c_text, c_text, c_text], 64),
        ("6c_batch2_hetero_text_64tok", [c_text, c_text_short], 64),
        ("7_long_gen_highres_256tok", [c_radar], 256),
    ]

    results = []
    try:
        for name, convs, mt in cases:
            try:
                results.append(run_case(model, step_times_ms, name, convs, mt, warmup=1, repeats=3))
            except Exception as e:
                print(f"[{name:30s}] FAILED: {type(e).__name__}: {e}", flush=True)
                results.append({"name": name, "error": f"{type(e).__name__}: {e}"})
    finally:
        model.close()

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"device": args.device, "mode": mode, "results": results}, f, ensure_ascii=False, indent=2)
    print("Saved", out_path, flush=True)


if __name__ == "__main__":
    main()

