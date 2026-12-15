"""Aggregate Hygon BW1000 Stage 2B-1 smoke benchmark, A/B, Kineto, and Logits results."""

import argparse
import json
import subprocess
from pathlib import Path


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_run(summary: dict) -> dict:
    return {
        "total_ms": round(summary["total_ms"]["median"], 2),
        "preproc_ms": round(summary["preprocess_ms"]["median"], 2),
        "ttft_ms": round(summary["ttft_ms"]["median"], 2),
        "decode_ms": round(summary["decode_ms"]["median"], 2),
        "tpot_ms": round(summary["tpot_ms"]["median"], 2),
        "decode_tok_s": round(summary["decode_tps"]["median"], 2),
        "sample_text": summary.get("sample_text", ""),
        "sample_token_ids": summary.get("sample_token_ids", []),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--stage2b1-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sdir = args.stage2b1_dir
    du_out = subprocess.check_output(["du", "-sk", str(args.work_dir)], text=True)
    work_gib = round(int(du_out.split()[0]) / (1024.0 * 1024.0), 2)

    off_64 = _extract_run(_read_json(sdir / "bench-nt-off-64.json"))
    on_64 = _extract_run(_read_json(sdir / "bench-nt-on-64.json"))
    kineto = _read_json(sdir / "kineto-verify.json")
    ab_reg = _read_json(sdir / "ab-regression.json")
    lib_info = _read_json(sdir / "NT_ON" / "library.json")
    logits = _read_json(sdir / "logits-smoke-nt-on.json")

    s1_64 = {
        "total_ms": 1979.78,
        "preproc_ms": 191.02,
        "ttft_ms": 755.41,
        "decode_ms": 1032.94,
        "tpot_ms": 16.40,
        "decode_tok_s": 60.99,
    }

    def _ratio(base, cur):
        return round(base / cur, 3) if cur > 0 else None

    payload = {
        "platform": "hygon-bw1000",
        "arch": "gfx936",
        "stage": "2B-1",
        "work_dir_gib": work_gib,
        "libinfiniops": lib_info,
        "bench_64tok": {
            "stage1_native": s1_64,
            "nt_off": off_64,
            "nt_on": on_64,
            "speedup_vs_stage1": {
                "total": _ratio(s1_64["total_ms"], on_64["total_ms"]),
                "ttft": _ratio(s1_64["ttft_ms"], on_64["ttft_ms"]),
                "decode": _ratio(s1_64["decode_ms"], on_64["decode_ms"]),
                "tpot": _ratio(s1_64["tpot_ms"], on_64["tpot_ms"]),
            },
            "pure_nt_speedup_vs_nt_off": {
                "total": _ratio(off_64["total_ms"], on_64["total_ms"]),
                "ttft": _ratio(off_64["ttft_ms"], on_64["ttft_ms"]),
                "decode": _ratio(off_64["decode_ms"], on_64["decode_ms"]),
                "tpot": _ratio(off_64["tpot_ms"], on_64["tpot_ms"]),
            },
        },
        "kineto": kineto,
        "ab_regression": ab_reg,
        "logits_smoke": logits,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} (work_dir={work_gib} GiB)", flush=True)


if __name__ == "__main__":
    main()
