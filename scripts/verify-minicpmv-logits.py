"""Rigorous MiniCPM-V-2_6 correctness verification:
Records full token IDs and per-step logits (BF16->FP32) on identical inputs and
teacher-forced generation history, comparing against a native or PyTorch reference.
"""

import argparse
import ctypes
import json
from pathlib import Path
import numpy as np

MODEL_DIR = "models/MiniCPM-V-2_6"
RADAR_PATH = f"{MODEL_DIR}/assets/radar_final.png"
PROMPT_IMG = "请详细描述这张图表展示的内容、坐标轴维度以及各模型的表现趋势。"
PROMPT_TXT = "请用中文简明解释什么是 GPU 的 Roofline 模型以及算术强度。"


def get_scores(tensor):
    from infinilm import _core as core

    tensor = core.Tensor(tensor)
    if tensor.dtype != core.bfloat16:
        return tensor.to_numpy().astype(np.float32)
    cpu = tensor.to("cpu").contiguous()
    bits = np.empty(cpu.shape, dtype=np.uint16)
    ctypes.memmove(bits.ctypes.data, cpu.data_ptr(), bits.nbytes)
    return (bits.astype(np.uint32) << 16).view(np.float32)


def run_trace(mode_tag: str, case_name: str, conv, max_tokens: int, teacher_tokens=None, device="npu"):
    llm_device = "musa" if device in ("moore", "musa") else device
    if llm_device == "musa":
        import torch, torch_musa  # noqa: F401
    elif device in ("metax", "iluvatar", "hygon"):
        import torch  # Initialize the vendor's linked PyTorch runtime before the native module.
    from infinilm import _core as core
    from infinilm.infer_engine import InferEngine
    from infinilm.llm.llm import LLM
    from infinilm.llm.sampling_params import SamplingParams

    records = []
    prompt_ids = []
    orig_forward = InferEngine.forward

    def traced_forward(self, input_ids, **kwargs):
        step_idx = len(records)
        if step_idx == 0:
            ids = core.Tensor(getattr(input_ids, "_underlying", input_ids))
            prompt_ids.extend(ids.to_numpy().ravel().tolist())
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

    model = None
    InferEngine.forward = traced_forward
    try:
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
        sp = SamplingParams(
            top_k=1, top_p=1.0, temperature=1.0, max_tokens=max_tokens, ignore_eos=True
        )
        outs = model.chat(messages=conv, sampling_params=sp)
        out_ids = list(outs[0].outputs[0].token_ids)
        out_text = outs[0].outputs[0].text
    finally:
        InferEngine.forward = orig_forward
        if model is not None:
            model.close()

    logits_mat = np.stack([r["logits"] for r in records], axis=0)  # [T, V]
    meta = {
        "mode": mode_tag,
        "case": case_name,
        "max_tokens": max_tokens,
        "token_ids": out_ids,
        "prompt_ids": prompt_ids,
        "selected_ids": [r["selected"] for r in records],
        "argmax_ids": [r["argmax"] for r in records],
        "all_finite": all(r["finite"] for r in records),
        "text": out_text,
    }
    return meta, logits_mat


def pytorch_reference(device):
    import torch
    if device in ("moore", "musa"):
        import torch_musa  # noqa: F401
    from PIL import Image
    from transformers import AutoModel, AutoProcessor, GenerationConfig

    torch_device = "cuda" if device in ("metax", "iluvatar", "hygon") else ("musa" if device in ("moore", "musa") else device)
    processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL_DIR, trust_remote_code=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval().to(torch_device)
    meta, logits = {}, {}
    with torch.inference_mode():
        for name, text, length in (("radar_128", PROMPT_IMG, 128), ("text_64", PROMPT_TXT, 64)):
            content = "(<image>./</image>)\n" + text if name == "radar_128" else text
            prompt = processor.tokenizer.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
            )
            if name == "radar_128":
                with Image.open(RADAR_PATH) as im:
                    inputs = processor([prompt], [[im.convert("RGB")]], return_tensors="pt", max_slice_nums=9).to(torch_device)
                embeds, _ = model.get_vllm_embedding(inputs)
            else:
                inputs = processor.tokenizer([prompt], return_tensors="pt").to(torch_device)
                embeds = model.llm.get_input_embeddings()(inputs.input_ids)
            config = GenerationConfig(
                do_sample=False, num_beams=1, repetition_penalty=1.0, max_new_tokens=length,
                eos_token_id=None, pad_token_id=0, return_dict_in_generate=True, output_logits=True,
            )
            output = model.llm.generate(inputs_embeds=embeds, attention_mask=inputs.attention_mask,
                                        generation_config=config, eos_token_id=None)
            scores = torch.stack([step[0] for step in output.logits]).float().cpu().numpy()
            ids = output.sequences[0].tolist()
            argmax = scores.argmax(axis=1).tolist()
            if len(ids) != length or ids != argmax:
                raise RuntimeError(f"{name}: PyTorch trace differs from raw greedy argmax")
            logits[name] = scores
            meta[name] = dict(mode="PYTORCH", case=name, max_tokens=length, token_ids=ids,
                              selected_ids=ids, argmax_ids=argmax, all_finite=bool(np.isfinite(scores).all()),
                              prompt_ids=inputs.input_ids[0].tolist(), text=processor.tokenizer.decode(ids),
                              device=device, repetition_penalty=1.0)
    return meta, logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("dump_off", "compare_on", "dump_pytorch", "compare_native"))
    parser.add_argument("--device", default="npu")
    parser.add_argument("--out", type=Path, help="Reference metadata JSON for dump, or comparison report JSON")
    parser.add_argument("--reference", type=Path, help="Metadata JSON previously written by the dump command")
    args = parser.parse_args()
    action = args.action
    is_pytorch = action in ("dump_pytorch", "compare_native")
    kind = "pytorch" if is_pytorch else "off"
    default_ref = Path(f"logs/verify-minicpmv-{kind}-meta.json")
    c_img = [[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": RADAR_PATH}},
        {"type": "text", "text": PROMPT_IMG},
    ]}]]
    c_txt = [[{"role": "user", "content": PROMPT_TXT}]]
    cases = [("radar_128", c_img, 128), ("text_64", c_txt, 64)]
    dumping = action.startswith("dump_")
    reference = (args.out if dumping else args.reference) or default_ref
    stem = reference.stem.removesuffix("-meta")
    archive = reference.with_name(f"{stem}-logits.npz")
    if dumping:
        reference.parent.mkdir(parents=True, exist_ok=True)
        if is_pytorch:
            meta, logits = pytorch_reference(args.device)
        else:
            meta, logits = {}, {}
            for name, conv, mt in cases:
                meta[name], logits[name] = run_trace("NT_OFF_STRICT", name, conv, mt, device=args.device)
        np.savez(archive, **logits)
        reference.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Saved", reference, archive, flush=True)
    else:
        off_meta = json.loads(reference.read_text(encoding="utf-8"))
        off_npz = np.load(archive)

        report = {}
        for cname, conv, mt in cases:
            ref_m = off_meta[cname]
            ref_l = off_npz[cname]
            ref_ids = ref_m["selected_ids"]
            ref_argmax_ids = ref_m["argmax_ids"]

            # 1) Free greedy generation under NT_ON
            label = "NATIVE" if is_pytorch else "NT_ON"
            free_m, _ = run_trace(label + "_FREE", cname, conv, mt, device=args.device)
            free_ids = free_m["selected_ids"]
            assert len(free_ids) == len(ref_ids) == mt, f"trace length mismatch: {len(free_ids)} vs {len(ref_ids)}"
            first_div = next((i for i, (a, b) in enumerate(zip(free_ids, ref_ids)) if a != b), None)

            # 2) Teacher-forced generation under NT_ON (exact same token history as strict NT_OFF!)
            tf_m, tf_l = run_trace(label + "_TEACHER_FORCED", cname, conv, mt, teacher_tokens=ref_ids, device=args.device)
            if "prompt_ids" in ref_m and not (ref_m["prompt_ids"] == free_m["prompt_ids"] == tf_m["prompt_ids"]):
                raise ValueError(f"{cname}: input token IDs differ")
            if tf_m["token_ids"] != ref_ids:
                raise ValueError(f"{cname}: teacher-forced token history differs")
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
                "device": args.device,
                "reference": ref_m["mode"],
                "prompt_tokens": len(free_m["prompt_ids"]),
                "prompt_ids_verified": "prompt_ids" in ref_m,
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
                "tf_argmax_ids": tf_ids,
                "tf_selected_ids": tf_selected_ids,
                "ref_token_ids": ref_ids,
                "free_on_token_ids": free_ids,
                "ref_text": ref_m["text"],
                "free_on_text": free_m["text"],
            }

        out = args.out or Path("logs/minicpmv-logits-verify.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print("Saved", out, flush=True)


if __name__ == "__main__":
    main()

