"""Aggregate Stage 2A AOT contract and microbenchmarks into stage2a-proto-hygon.json."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

EXPECTED_LIB_SHA = "7a360a45d0db95fabae0d4d4850867709a9432098d8853bf1b71eaa45e1eeec2"
BUILD_DIR = Path("build/stage2a")
LOG_DIR = Path("logs")


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run_cmd(*args) -> str:
    return subprocess.check_output(args, text=True).strip()


def verify_production_state():
    inst_lib = Path(os.environ["INFINI_ROOT"]) / "lib/libinfiniops.so"
    pkg_lib = Path("src/InfiniLM/python/infinilm/_lib/libinfiniops.so")
    inst_sha = sha256_file(inst_lib)
    pkg_sha = sha256_file(pkg_lib)
    if inst_sha != EXPECTED_LIB_SHA or pkg_sha != EXPECTED_LIB_SHA:
        raise RuntimeError(
            f"Production libinfiniops.so SHA mismatch: installed={inst_sha}, packaged={pkg_sha}"
        )

    du_kib = int(run_cmd("du", "-sk", ".").split()[0])
    used_gib = round(du_kib / (1024 ** 2), 2)
    if used_gib > 36.0:
        raise RuntimeError(f"$W disk usage {used_gib} GiB exceeds 36 GiB quota limit")

    repos = sorted(p for p in Path("src").iterdir() if (p / ".git").is_dir())
    commits = {p.name: run_cmd("git", "-C", str(p), "rev-parse", "HEAD") for p in repos}
    return {
        "libinfiniops_sha256": {
            "installed": inst_sha,
            "packaged": pkg_sha,
            "matches_stage1": True,
        },
        "workspace_used_GiB": used_gib,
        "commits": commits,
    }


def main():
    state = verify_production_state()
    contract_abi = json.loads((BUILD_DIR / "contract.json").read_text(encoding="utf-8"))
    contract_cpp = json.loads((BUILD_DIR / "contract_cpp.json").read_text(encoding="utf-8"))
    bench_rows = json.loads((BUILD_DIR / "bench.json").read_text(encoding="utf-8"))
    stage1 = json.loads((LOG_DIR / "stage1-hygon.json").read_text(encoding="utf-8"))
    slot16_vision_path = BUILD_DIR / "slot16_vision.json"
    slot16_vision = (
        json.loads(slot16_vision_path.read_text(encoding="utf-8"))
        if slot16_vision_path.exists()
        else []
    )

    summary_table = []
    for row in bench_rows:
        best_tag = row.get("best")
        native_block = row.get("native") or row.get("native_slot16")
        best_trial = row["trials"][best_tag] if best_tag else None
        summary_table.append(
            {
                "op": row["op"],
                "shape": row["shape"],
                "mode": row.get("mode"),
                "native_ms": native_block["ms"],
                "pytorch_ms": row["pytorch"]["ms"] if "pytorch" in row else None,
                "best_tag": best_tag,
                "nt_ms": best_trial["ms"] if best_trial else None,
                "speedup": best_trial["speedup"] if best_trial else None,
                "max_abs": best_trial["max_abs"] if best_trial else None,
            }
        )

    lookup = {(r["op"], tuple(r["shape"])): r for r in summary_table}
    stage1_prefill = {r["name"]: r["ms"] for r in stage1["trace"]["prefill_top8"]}
    stage1_siglip = stage1["trace"]["attention_paths"]["siglip"]["sum_ms"]

    conv_real = lookup[("conv", (10, 3, 14, 14364, 1152))]
    add_bcast = lookup[("broadcast", (10260, 4304))]
    gelu_real = lookup[("gelu", (10260, 4304))]
    rms_dec = lookup[("rms", (1, 3584))]
    rope_dec = next(
        r for r in summary_table if r["op"] == "rope" and r["shape"] == [1, 28, 128]
    )
    paged_512 = lookup[("paged_decode", (1, 512, 28, 4, 128))]

    # Prefill savings: Conv + Add + Gelu (pure NT) + optional slot-16 SigLIP FA.
    nt_prefill_save = (
        max(0.0, stage1_prefill["ConvKernel"] - conv_real["nt_ms"])
        + max(0.0, stage1_prefill["AddKernel"] * (1.0 - 1.0 / max(1.0, add_bcast["speedup"])))
        + max(0.0, stage1_prefill["GeluInfinilmKernel"] - 27.0 * gelu_real["nt_ms"])
    )
    slot16_siglip_save = (
        max(0.0, stage1_siglip - slot16_vision[0]["equivalent_27L_ms"])
        if slot16_vision
        else 0.0
    )

    # Decode savings per token (from Stage 1 Kineto kernel times vs Stage 2A prototypes):
    # FusedAddRmsNorm (56x): 1.281ms -> 56 * 0.0117ms
    # RoPE (28x): 0.252ms -> 28 * 0.0046ms
    # Paged Decode (28x): Stage 1 GPU time (0.896ms FA + 0.422ms ATen expand = 1.318ms)
    #   -> 28 * 0.0137ms = 0.384ms (microbench also saves ~2.4ms/step host/DtoD overhead).
    decode_rms_save = max(0.0, 1.280849 - 56.0 * rms_dec["nt_ms"])
    decode_rope_save = max(0.0, 0.252025 - 28.0 * rope_dec["nt_ms"])
    decode_paged_gpu_save = max(0.0, (0.89589 + 0.421622) - 28.0 * paged_512["nt_ms"])
    decode_total_save = decode_rms_save + decode_rope_save + decode_paged_gpu_save

    est_ttft_nt_only = round(755.41 - nt_prefill_save, 2)
    est_ttft_combined = round(755.41 - nt_prefill_save - slot16_siglip_save, 2)
    est_tpot = round(16.40 - decode_total_save, 2)

    payload = {
        "platform": "Hygon BW1000 (1x64 GiB, gfx936, Wave64, DTK-26.04, Triton 3.1.0)",
        "gfx936_matrix_instruction": "v_mmac_f32_16x16x16_bf16",
        "production_state": state,
        "aot_contract": {
            "abi": contract_abi,
            "cpp_verification": contract_cpp,
        },
        "slot16_dense_vision_fa": slot16_vision,
        "summary": summary_table,
        "estimated_e2e_impact": {
            "stage1_64tok": {"total_ms": 1979.78, "ttft_ms": 755.41, "tpot_ms": 16.40},
            "stage1_128tok": {"total_ms": 3041.13, "ttft_ms": 755.62, "tpot_ms": 16.45},
            "nt_prefill_savings_ms": round(nt_prefill_save, 2),
            "slot16_siglip_savings_ms": round(slot16_siglip_save, 2),
            "estimated_ttft_nt_only_ms": est_ttft_nt_only,
            "estimated_ttft_combined_ms": est_ttft_combined,
            "estimated_decode_gpu_savings_ms_per_tok": round(decode_total_save, 3),
            "decode_breakdown_ms_per_tok": {
                "fused_add_rms_norm": round(decode_rms_save, 3),
                "rope": round(decode_rope_save, 3),
                "paged_decode_gpu_only": round(decode_paged_gpu_save, 3),
            },
            "estimated_tpot_ms": est_tpot,
            "estimated_total_64tok_combined_ms": round(
                191.02 + est_ttft_combined + 63 * est_tpot, 2
            ),
            "estimated_total_128tok_combined_ms": round(
                194.15 + est_ttft_combined + 127 * est_tpot, 2
            ),
        },
        "benchmarks": bench_rows,
    }

    out_path = LOG_DIR / "stage2a-proto-hygon.json"
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Saved", out_path, "SHA-256:", sha256_file(out_path))
    print("USED_GIB:", state["workspace_used_GiB"])
    print("ESTIMATED E2E:", json.dumps(payload["estimated_e2e_impact"], indent=2))


if __name__ == "__main__":
    main()
