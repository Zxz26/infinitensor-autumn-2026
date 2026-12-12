"""Validate the experiment matrix and project only the two disjoint vision hotspots."""

import hashlib
import json
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path

import a100_native
import torch
from aot import OUT

LOGS = Path("logs")
FROZEN = "7110662472afdfe5fc1011871f161e234867e8349ffabb46fe6389d6f69d8467"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def environment(commits):
    for project, expected in commits.items():
        git = ["git", "-C", "src/" + project]
        head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        if head != expected:
            raise ValueError(project)
        subprocess.run([*git, "diff", "--quiet", "HEAD"], check=True)

    mapped = {
        Path(line.split()[-1])
        for line in Path("/proc/self/maps").read_text().splitlines()
        if line.endswith("/libinfiniops.so")
    }
    (loaded,) = mapped
    paths = dict(
        installed=Path("install/lib/libinfiniops.so"),
        packaged=Path("src/InfiniLM/python/infinilm/_lib/libinfiniops.so"),
        mapped=loaded,
    )
    hashes = {name: sha256(path) for name, path in paths.items()}
    if set(hashes.values()) != {FROZEN}:
        raise ValueError(hashes)
    return dict(
        device=torch.cuda.get_device_name(0),
        arch="sm_80",
        warp_size=32,
        packages={pkg: version(pkg) for pkg in ("torch", "ninetoothed", "triton", "pybind11")},
        commits=commits,
        tracked_diff_clean=True,
        harness=Path(a100_native.__file__).name,
        cxx11_abi=1,
        production_sha256=hashes,
        mapped_path=str(loaded.relative_to(Path.cwd())),
        disk_free_gib=round(shutil.disk_usage(OUT).free / 2**30, 2),
    )


def contract():
    checks = (OUT / "checks.txt").read_text().splitlines()
    libs = [line.split()[0] for line in (OUT / "ldd.txt").read_text().splitlines()]
    if any("libpython" in lib or "libtorch" in lib for lib in libs) or "libcuda.so.1" not in libs:
        raise ValueError(libs)
    if len(set(checks)) != 8 or not all(line.endswith(" PASS") for line in checks):
        raise ValueError(checks)
    return dict(
        variants=json.loads((OUT / "contract.json").read_text()),
        driver_checks=checks,
        sentinel="0xffff",
        simultaneously_live_groups=2,
        ldd=libs,
    )


def best(row):
    return row["trials"][row["best"]]


def validate(rows):
    counts = dict(conv=24, vision=18, broadcast=12, layer=4, rms=4, rope=3)
    for row in rows:
        op = row["op"]
        if len(row["trials"]) != counts.get(op, 6):
            raise ValueError((op, row["shape"]))
        for trial in row["trials"].values():
            if not trial["valid"] or len(trial["samples_ms"]) != 7:
                raise ValueError(trial)
            if (
                op == "vision"
                and max(trial["max_abs"], trial["vs_native"], trial["vs_pytorch"]) >= 0.002
            ):
                raise ValueError(trial)
        row["saved_us"] = 1000 * (row["native"]["ms"] - best(row)["ms"])
        if op == "broadcast":
            row["best_by_layout"] = {
                kind: min(
                    (key for key in row["trials"] if key.startswith(kind)),
                    key=lambda key: row["trials"][key]["ms"],
                )
                for kind in ("flat", "row")
            }


def recheck(rows):
    """Compare the sweep winners with identical configurations in a fresh process."""
    repeated = json.loads((OUT / "recheck.json").read_text())
    validate(repeated)
    results = []
    for original, rerun in zip((rows[0], rows[4]), repeated, strict=True):
        if (original["op"], original["shape"]) != (rerun["op"], rerun["shape"]):
            raise ValueError(rerun["shape"])
        tag = original["best"]
        trials = rerun["trials"]
        results.append(
            dict(
                op=original["op"],
                shape=original["shape"],
                native=rerun["native"],
                pytorch=rerun["pytorch"],
                original_config=tag,
                original_config_rerun=trials[tag],
                identical_cubins=all(
                    trials[key]["cubin_sha256"] == trial["cubin_sha256"]
                    for key, trial in original["trials"].items()
                ),
                best=rerun["best"],
                config_ms={key: trial["ms"] for key, trial in trials.items()},
            )
        )
    return results


def projection(rows, trace, benchmarks):
    prefill = trace["steps"][0]
    times = {
        "conv": next(item["ms"] for item in prefill["families"] if item["name"] == "ConvKernel"),
        "vision": trace["attention_paths"]["siglip"]["sum_ms"],
    }
    speedups = {op: best(next(row for row in rows if row["op"] == op))["speedup"] for op in times}
    fraction = sum(ms * (1 - 1 / speedups[op]) for op, ms in times.items()) / prefill["kernel_ms"]
    estimates = []
    for run in benchmarks:
        ttft = run["ttft_ms"]["median"]
        total = run["total_ms"]["median"]
        estimates.append(
            dict(
                tokens=run["max_tokens"],
                baseline_ttft_ms=ttft,
                baseline_total_ms=total,
                estimated_ttft_ms=ttft * (1 - fraction),
                estimated_total_ms=total - ttft * fraction,
                estimated_total_reduction_pct=100 * ttft * fraction / total,
            )
        )
    return dict(
        method="Estimate only. Apply normalized Stage 1 kernel shares to TTFT. Keep decode "
        "and preprocessing fixed. No extra integration costs or vector gains modeled.",
        kernel_ms=prefill["kernel_ms"],
        stage1_ms=times,
        micro_speedup=speedups,
        estimated_ttft_reduction_pct=100 * fraction,
        estimates=estimates,
    )


def main():
    stage1 = json.loads((LOGS / "stage1-nvidia.json").read_text())
    baseline = json.loads((LOGS / "minicpmv-baseline-nvidia.json").read_text())
    rows = json.loads((OUT / "vision.json").read_text()) + json.loads(
        (OUT / "vector.json").read_text()
    )
    if len(rows) != 29:
        raise ValueError(len(rows))
    validate(rows)
    report = dict(
        reproduce="bash scripts/nvidia/stage2a/run.sh",
        environment=environment(stage1["commits"]),
        aot=contract(),
        method=dict(
            dtype="BF16",
            inputs="torch.manual_seed(421 + case index within group), BF16 randn * 0.25",
            timing="CUDA events, 3 warmups, median of 7 per-call means, one pair per batch. "
            "50 launches for small ops, 1 for conv and attention. In-place buffers reset "
            "before each batch. Accuracy checked after one call.",
            error="max_abs vs PyTorch FP32 for conv and attention, BF16 add and RoPE, "
            "FP32 rounded to BF16 for other ops. vs_native and vs_pytorch compare BF16.",
            speedup="slot 0 ms / NineToothed cubin ms. Best per shape, not a dispatch policy.",
            vision="Packed QKV, no mask. One layer of 3 Copy + Gemm + Softmax + Gemm + Copy. "
            "FlashAttnWithKvcache slot 0 accepts absent block table and lengths per "
            "native/cuda/nvidia/ops/flash_attn_with_kvcache/kernel.{h,cc}. "
            "Only descriptor construction checked. Fused native execution was not timed.",
            decode="Screen at 1.15x and consider absolute savings. No paged attention benchmarks.",
        ),
        projection=projection(rows, stage1["trace"], baseline["benchmarks"]),
        independent_recheck=recheck(rows),
        cases=rows,
    )
    target = LOGS / "stage2a-proto-nvidia.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(sha256(target), target)


if __name__ == "__main__":
    main()
