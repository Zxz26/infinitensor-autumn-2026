#!/usr/bin/env bash
# Run the official MiniCPM-V-2_6 evaluation sequentially on one L20.
set -euo pipefail

W="$(cd "$(dirname "$BASH_SOURCE")/../.." && pwd)"
source "$W/official_env.sh"
cd "$W"
mkdir -p "$W/tmp" "$W/cache/triton" "$W/logs/official-eval" "$W/results/official-eval"
export TMPDIR="$W/tmp" TRITON_CACHE_DIR="$W/cache/triton" CUDA_VISIBLE_DEVICES=0
probe="$W/scripts/official_probe"
result="$W/results/official-eval"
log="$W/logs/official-eval"
model="$W/models/MiniCPM-V-2_6"
bench="$W/src/InfiniLM/examples/bench.py"
args=(--bench-script "$bench" --model "$model" --tp 1 --monitor-vram)

python3 -u "$probe/run_bench8.py" "${args[@]}" --image "$model/assets/radar_final.png" \
  --out "$result/nvidia-bench8-image-final.json" | tee "$log/bench8-image.log"
python3 - "$result/nvidia-bench8-image-final.json" <<'PY'
import json
from pathlib import Path
import sys

data = json.loads(Path(sys.argv[1]).read_text())
points = data["points"]
if len(points) != 8 or points[-1]["point"] != 8:
    raise SystemExit("The formal image benchmark must contain all eight points")
for point in points:
    for variant in ("baseline", "optimized"):
        row = point[variant]
        if point["input_len"] == 32 and row["effective_input_len"] != 688:
            raise SystemExit(f"Point {point['point']} {variant}: expected 688 input tokens")
        peak = row["peak_vram_mib_per_card"][0]
        if not 0 < peak <= data["gpu"]["memory_total_mib"]:
            raise SystemExit(f"Point {point['point']} {variant}: invalid VRAM peak {peak}")
PY
python3 -u "$probe/run_bench8.py" "${args[@]}" \
  --out "$result/nvidia-bench8-text-final.json" | tee "$log/bench8-text.log"

python3 -u "$probe/run_mmlu_parallel.py" --gpus 0 \
  --out "$result/nvidia-mmlu-full57-final.json" | tee "$log/mmlu.log"
python3 - "$result/nvidia-mmlu-full57-final.json" <<'PY'
import json
from pathlib import Path
import sys

data = json.loads(Path(sys.argv[1]).read_text())
coverage = []
for mode in ("nt_off", "nt_on"):
    result = data[mode]
    subjects = {item["subject"]: item["total"] for item in result["subjects"]}
    if len(result["subjects"]) != len(subjects) or len(subjects) != 57:
        raise SystemExit(f"{mode}: expected exactly 57 distinct subjects")
    if sum(subjects.values()) != 14042 or result["overall"]["total"] != 14042:
        raise SystemExit(f"{mode}: expected exactly 14,042 test questions")
    if sum(item["correct"] for item in result["subjects"]) != result["overall"]["correct"]:
        raise SystemExit(f"{mode}: overall correct tally differs from the subject subtotals")
    coverage.append(subjects)
if coverage[0] != coverage[1]:
    raise SystemExit("MMLU OFF and ON must cover the same subjects and question counts")
if abs(data["nt_off"]["overall"]["correct"] - data["nt_on"]["overall"]["correct"]) * 100 > 14042:
    raise SystemExit("MMLU accuracy differs by more than 1 percentage point")
PY

ref="$log/nvidia-l20-nt-off-meta.json"
verifier="$W/scripts/verify-minicpmv-logits.py"
INFINI_OPS_DISABLE_NINETOOTHED=1 python3 -u "$verifier" dump_off --device cuda --out "$ref"
env -u INFINI_OPS_DISABLE_NINETOOTHED python3 -u "$verifier" compare_on --device cuda \
  --reference "$ref" --out "$result/nvidia-l20-logits-final.json"
