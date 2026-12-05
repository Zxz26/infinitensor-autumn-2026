"""Run a 64-token smoke test and fingerprint the libraries mapped during inference."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy


def fingerprint():
    paths = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
             if line.split()[-1].endswith(("/libinfiniops.so","/libinfinilm_runtime.so"))}
    if not any(p.endswith("/libinfiniops.so") for p in paths):
        raise RuntimeError("mapped InfiniOps library not found")
    result = {}
    for path in sorted(paths):
        with open(path, "rb") as f:
            result[path] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run=runpy.run_path("scripts/bench-minicpmv-baseline.py")["run_bench"]
    result=run(64,warmup=1,repeats=3,device="metax")
    result["libraries"]=fingerprint()
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
