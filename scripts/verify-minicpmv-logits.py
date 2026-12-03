"""Rigorous MiniCPM-V-2_6 correctness verification:
Records full token IDs and per-step logits (BF16->FP32) on identical inputs and
teacher-forced generation history, comparing NT_ON vs strict NT_OFF (pure ACLNN).
"""

import ctypes
import json
import os
import sys
import numpy as np
from infinilm import _core as core
from infinilm.infer_engine import InferEngine
from infinilm.llm.llm import LLM
from infinilm.llm.sampling_params import SamplingParams

MODEL_DIR = "models/MiniCPM-V-2_6"
RADAR_PATH = f"{MODEL_DIR}/assets/radar_final.png"
PROMPT_IMG = "请详细描述这张图表展示的内容、坐标轴维度以及各模型的表现趋势。"
PROMPT_TXT = "请用中文简明解释什么是 GPU 的 Roofline 模型以及算术强度。"


def get_scores(tensor):
    tensor = core.Tensor(tensor)
    if tensor.dtype != core.bfloat16:
        return tensor.to_numpy().astype(np.float32)
    cpu = tensor.to("cpu").contiguous()
    bits = np.empty(cpu.shape, dtype=np.uint16)
    ctypes.memmove(bits.ctypes.data, cpu.data_ptr(), bits.nbytes)
    return (bits.astype(np.uint32) << 16).view(np.float32)


def run_trace(mode_tag: str, case_name: str, conv, max_tokens: int, teacher_tokens=None):
    records = []
    orig_forward = InferEngine.forward

    def traced_forward(self, input_ids, **kwargs):
        step_idx = len(records)
        args = self._build_input(input_ids, **kwargs)
        output = super(InferEngine, self).forward(args)
        selected = core.Tensor(output.output_ids)
        scores = get_scores(output.logits)
        last = scores.reshape(-1, scores.shape[-1])[-1].copy()
        actual = int(selected.to_numpy().ravel()[0])
        records.append({
            "step": step_idx,
            "selected": actual,
            "argmax": int(last.argmax()),
            "finite": bool(np.isfinite(last).all()),
            "logits": last,
        })
        if teacher_tokens is not None and step_idx < len(teacher_tokens):
            return core.from_list([int(teacher_tokens[step_idx])], dtype=selected.dtype).to(selected.device)
        return selected

    InferEngine.forward = traced_forward
    try:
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
        sp = SamplingParams(
            top_k=1, top_p=1.0, temperature=1.0, max_tokens=max_tokens, ignore_eos=True
        )
        outs = model.chat(messages=conv, sampling_params=sp)
        out_ids = list(outs[0].outputs[0].token_ids)
        out_text = outs[0].outputs[0].text
    finally:
        InferEngine.forward = orig_forward

    logits_mat = np.stack([r["logits"] for r in records], axis=0)  # [T, V]
    meta = {
        "mode": mode_tag,
        "case": case_name,
        "max_tokens": max_tokens,
        "token_ids": out_ids,
        "selected_ids": [r["selected"] for r in records],
        "argmax_ids": [r["argmax"] for r in records],
        "all_finite": all(r["finite"] for r in records),
        "text": out_text,
    }
    return meta, logits_mat


def main():
    action = sys.argv[1]
    if action == "dump_off":
        # Run under INFINI_OPS_DISABLE_NINETOOTHED=1 (strict 0 NineToothed kernels!)
        c_img = [[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": RADAR_PATH}},
            {"type": "text", "text": PROMPT_IMG},
        ]}]]
        c_txt = [[{"role": "user", "content": PROMPT_TXT}]]
        m_img, l_img = run_trace("NT_OFF_STRICT", "radar_128", c_img, 128)
        m_txt, l_txt = run_trace("NT_OFF_STRICT", "text_64", c_txt, 64)
        np.savez("logs/verify-minicpmv-off-logits.npz", radar_128=l_img, text_64=l_txt)
        with open("logs/verify-minicpmv-off-meta.json", "w", encoding="utf-8") as f:
            json.dump({"radar_128": m_img, "text_64": m_txt}, f, ensure_ascii=False, indent=2)
        print("Dumped strict NT_OFF logits & full token IDs.", flush=True)

    elif action == "compare_on":
        off_meta = json.load(open("logs/verify-minicpmv-off-meta.json", encoding="utf-8"))
        off_npz = np.load("logs/verify-minicpmv-off-logits.npz")
        c_img = [[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": RADAR_PATH}},
            {"type": "text", "text": PROMPT_IMG},
        ]}]]
        c_txt = [[{"role": "user", "content": PROMPT_TXT}]]

        report = {}
        for cname, conv, mt in [("radar_128", c_img, 128), ("text_64", c_txt, 64)]:
            ref_m = off_meta[cname]
            ref_l = off_npz[cname]
            ref_ids = ref_m["selected_ids"]
            ref_argmax_ids = ref_m["argmax_ids"]

            # 1) Free greedy generation under NT_ON
            free_m, _ = run_trace("NT_ON_FREE", cname, conv, mt, teacher_tokens=None)
            free_ids = free_m["selected_ids"]
            assert len(free_ids) == len(ref_ids) == mt, f"trace length mismatch: {len(free_ids)} vs {len(ref_ids)}"
            first_div = next((i for i, (a, b) in enumerate(zip(free_ids, ref_ids)) if a != b), None)

            # 2) Teacher-forced generation under NT_ON (exact same token history as strict NT_OFF!)
            tf_m, tf_l = run_trace("NT_ON_TEACHER_FORCED", cname, conv, mt, teacher_tokens=ref_ids)
            tf_ids = tf_m["argmax_ids"]
            tf_selected_ids = tf_m["selected_ids"]
            assert len(tf_l) == len(ref_l) == mt, f"logits length mismatch: {len(tf_l)} vs {len(ref_l)}"

            step_stats = []
            exact_tf_matches = 0
            exact_sel_matches = 0
            for i in range(len(ref_ids)):
                a = tf_l[i].astype(np.float64)
                b = ref_l[i].astype(np.float64)
                cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
                mae = float(np.mean(np.abs(a - b)))
                max_abs = float(np.max(np.abs(a - b)))
                top2 = np.partition(b, -2)[-2:]
                ref_margin = float(top2[1] - top2[0])
                match = (tf_ids[i] == ref_argmax_ids[i])
                sel_match = (tf_selected_ids[i] == ref_ids[i])
                if match:
                    exact_tf_matches += 1
                if sel_match:
                    exact_sel_matches += 1
                step_stats.append({
                    "step": i,
                    "ref_argmax_id": int(ref_argmax_ids[i]),
                    "tf_argmax_id": int(tf_ids[i]),
                    "ref_sel_id": int(ref_ids[i]),
                    "tf_sel_id": int(tf_selected_ids[i]),
                    "free_id": int(free_ids[i]),
                    "tf_match": match,
                    "sel_match": sel_match,
                    "cos": round(cos, 6),
                    "mae": round(mae, 6),
                    "max_abs": round(max_abs, 5),
                    "ref_margin": round(ref_margin, 5),
                })

            min_cos = min(s["cos"] for s in step_stats)
            mean_cos = float(np.mean([s["cos"] for s in step_stats]))
            mean_mae = float(np.mean([s["mae"] for s in step_stats]))
            mismatches = [s for s in step_stats if not s["tf_match"]]
            first_div_stat = step_stats[first_div] if first_div is not None else None

            print(
                f"=== {cname} ({mt} tok) ===\n"
                f"  all_finite: ref={ref_m['all_finite']} free={free_m['all_finite']} tf={tf_m['all_finite']}\n"
                f"  free first_divergence_step: {first_div}\n"
                f"  teacher_forced argmax matches: {exact_tf_matches}/{len(ref_ids)} ({100.0*exact_tf_matches/len(ref_ids):.1f}%) | sampler matches: {exact_sel_matches}/{len(ref_ids)}\n"
                f"  logits cosine: min={min_cos:.6f}, mean={mean_cos:.6f} | mean_MAE={mean_mae:.5f}\n"
                f"  first_div_stat: {first_div_stat}\n"
                f"  all_tf_mismatches ({len(mismatches)}): {mismatches[:5]}",
                flush=True,
            )
            report[cname] = {
                "max_tokens": mt,
                "all_finite": ref_m["all_finite"] and free_m["all_finite"] and tf_m["all_finite"],
                "free_first_divergence_step": first_div,
                "first_divergence_detail": first_div_stat,
                "teacher_forced_argmax_matches": exact_tf_matches,
                "teacher_forced_sampler_matches": exact_sel_matches,
                "total_steps": len(ref_ids),
                "min_cosine": round(min_cos, 6),
                "mean_cosine": round(mean_cos, 6),
                "mean_mae": round(mean_mae, 6),
                "tf_mismatches": mismatches,
                "ref_token_ids": ref_ids,
                "free_on_token_ids": free_ids,
                "ref_text": ref_m["text"],
                "free_on_text": free_m["text"],
            }

        with open("logs/minicpmv-logits-verify.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print("Saved logs/minicpmv-logits-verify.json", flush=True)


if __name__ == "__main__":
    main()

