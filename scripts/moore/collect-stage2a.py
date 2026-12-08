"""Collect all MTT S4000 Stage 2A AOT contract & 5-goldmine prototype results into stage2a-proto-moore.json."""
import hashlib
import json
import subprocess
from pathlib import Path

W = Path("/root/autodl-tmp/infinitensor-moore")
B = W / "build/2a"

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load(p):
    return json.loads(Path(p).read_text())

stage1_ops_sha = "e6d1be8603a224e160551d1b6d572722211a7dea5bd99f05ba18785322f6c803"
installed_sha = sha(W / "install/lib/libinfiniops.so")
packaged_sha = sha(W / "src/InfiniLM/python/infinilm/_lib/libinfiniops.so")
assert installed_sha == stage1_ops_sha, f"installed libinfiniops.so changed! {installed_sha}"
assert packaged_sha == stage1_ops_sha, f"packaged libinfiniops.so changed! {packaged_sha}"

# Verify pure C++ dynamic AOT binary dependencies and run 8/8 check
ldd_out = subprocess.check_output(["ldd", str(B / "stage2-dynamic")], text=True)
assert "python" not in ldd_out.lower() and "libtorch" not in ldd_out.lower(), ldd_out
dyn_out = subprocess.check_output([str(B / "stage2-dynamic")], text=True).strip().splitlines()
aln_out = subprocess.check_output([str(B / "stage2-dynamic"), "aligned"], text=True).strip().splitlines()
assert len(dyn_out) == 4 and len(aln_out) == 4
assert all("PASS" in line for line in dyn_out + aln_out)

df_line = subprocess.check_output(["df", "-BG", "/root/autodl-tmp"], text=True).splitlines()[-1].split()

g1 = load(B / "gold1_decode.json")
g2 = load(B / "gold2_conv.json")
g3_vis = load(B / "gold3_vision.json")
g3_pref = load(B / "gold3_prefill.json")
g4 = load(B / "gold4_add.json")
g5 = load(B / "gold5_vec_red.json")
g_dir = load(B / "gold_direct_opt.json")

# Attach direct-pointer wins cleanly to g2, g4, g5 summaries while keeping full original sweeps
for tag in ("packed_14x14364", "square_448x448"):
    nat_ms = g2[tag]["native"]["ms"]
    dc = g_dir["conv_direct"][tag]
    dc["speedup"] = nat_ms / dc["ms"]
    g2[tag]["direct_hoisted_best"] = dc

g4[0]["direct_row_best"] = g_dir["add_broadcast"]
g5["silu_and_mul"][2]["direct_row_best"] = g_dir["silu_702"]

summary = {
    "stage": "MTT S4000 Stage 2A (mtgpu Triton 3.2 Dynamic AOT & 5-Goldmine Prototypes)",
    "device": "Moore Threads MTT S4000 (48 GiB, mp_22, 56 MP, warp_size=128, 72 KiB SMEM/block)",
    "toolchain": {
        "triton": "3.2.0 (mtgpu backend)",
        "target": "GPUTarget(backend='musa', arch=22, warp_size=128)",
        "cxx11_abi": 1,
        "driver": "5.2.0-server",
    },
    "production_ops_unchanged": True,
    "ops_sha256": {
        "stage1_frozen": stage1_ops_sha,
        "installed": installed_sha,
        "packaged": packaged_sha,
    },
    "storage": {
        "mount": "/root/autodl-tmp",
        "size": df_line[1],
        "used": df_line[2],
        "avail": df_line[3],
    },
    "aot_contract": {
        "cc_unset_compile_ok": True,
        "default_divisibility": 16,
        "exp_input_or_bug_present": True,
        "exp_input_workaround": "in-process monkey-patch rewriting `if dt == fp16 or dt == bf16:` to `if/elif` (zero source edits)",
        "en_wmma_default": False,
        "en_wmma_finding": "en_wmma=True (or ENABLE_MUSA_MMA=true) activates mp_22 WMMA Tensor Cores: 1152x10260x588 BF16 GEMM drops from 4.707 ms (err 0.03125) to 1.182 ms (err 0.00000, 4.0x speedup, 16.6 KiB SMEM << 72 KiB)",
        "dynamic": load(B / "dynamic.json"),
        "aligned": load(B / "aligned.json"),
        "cpp_driver_checks": dyn_out + aln_out,
        "cpp_driver_ldd": [line.strip() for line in ldd_out.strip().splitlines()],
        "mubin_sha256": {
            "dynamic.mubin": sha(B / "dynamic.mubin"),
            "aligned.mubin": sha(B / "aligned.mubin"),
        },
    },
    "timing_protocol": "BF16, MUSA GPU Events (torch.musa.Event), 3 warmups + 9 repeats median, direct MUSA Driver .mubin launch via ABI=1 pybind11 harness",
    "goldmine1_paged_decode": g1,
    "goldmine2_patch_conv": g2,
    "goldmine3_vision_fa": g3_vis,
    "goldmine3_paged_prefill": g3_pref,
    "goldmine4_add": g4,
    "goldmine5_vector_reduction": g5,
    "estimated_e2e_impact": {
        "prefill_baseline_ttft_ms": 5242.30,
        "prefill_savings_breakdown_ms": {
            "patch_conv": round(2131.12 - g2["packed_14x14364"]["direct_hoisted_best"]["ms"], 2),
            "siglip_vision_fa_27L": round(1326.1 - g3_vis["best"]["ms_27l"], 2),
            "llm_paged_prefill_28L": round(280.8 - g3_pref[0]["best"]["ms_28l"], 2),
            "broadcast_and_res_add": round(526.12 * (1.0 - 1.0 / 3.56), 2),
            "silu_and_mul_prefill_28L": round(43.5 - g_dir["silu_702"]["ms"] * 28, 2),
        },
        "decode_baseline_tpot_ms": 81.34,
        "decode_savings_breakdown_ms": {
            "paged_decode_28L_L702": round(41.82 - g1["cases"][1]["best"]["ms_28l"], 2),
        },
    },
}

out = W / "platforms/moore/results/stage2a-proto-moore.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
print("Wrote", out, "sha256:", sha(out))
