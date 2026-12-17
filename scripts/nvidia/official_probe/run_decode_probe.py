"""Probe NVIDIA Decode candidates using the archived Stage 2A recipes and native slot 0."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def prepare(source, build_dir, infini_root):
    build_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "aot.py", "bench.py", "driver.hpp", "elementwise.py", "harness.cpp",
        "intrinsics.py", "normalization.py", "rotary.py", "vector.py",
    ):
        shutil.copy2(source / name, build_dir / name)

    def edit(name, changes):
        path = build_dir / name
        contents = path.read_text()
        for old, new in changes:
            if old not in contents:
                raise ValueError(f"{name}: missing Stage 2A source pattern {old!r}")
            contents = contents.replace(old, new)
        path.write_text(contents)

    edit("aot.py", [('("cuda", 80, 32)', '("cuda", 89, 32)')])
    edit("harness.cpp", [
        ('name != "torch.bfloat16" && name != "torch.int64"',
         'name != "torch.bfloat16" && name != "torch.float16" && name != "torch.int64"'),
        ('? DataType::kBFloat16 : DataType::kInt64',
         '? DataType::kBFloat16 : '
         '(name == "torch.float16" ? DataType::kFloat16 : DataType::kInt64)'),
    ])
    edit("bench.py", [
        ("import functools", "import functools\nimport os"),
        ("DTYPE = torch.bfloat16",
         'DTYPE = getattr(torch, os.environ["L20_PROBE_DTYPE"])'),
        ("    params = dict(",
         '    if DTYPE == torch.float16:\n'
         '        source = source.replace("ntl.bfloat16", "ntl.float16")\n'
         '    params = dict('),
        ("if rank < 0 else nt.bfloat16",
         'if rank < 0 else getattr(nt, os.environ["L20_PROBE_DTYPE"])'),
        ('if arg.dtype == torch.int64 else "*bf16"',
         'if arg.dtype == torch.int64 else ("*fp16" if DTYPE == torch.float16 else "*bf16")'),
        ("    for _ in range(3):\n", "    if reset:\n        loops = 1\n    for _ in range(3):\n"),
        ("        if loops == 50:\n", "        if loops == 50 or reset:\n"),
    ])
    edit("vector.py", [
        ("import torch\n", "import bench\nimport torch\n"),
        (".bfloat16()", ".to(bench.DTYPE)"),
        ("for block in (1024, 2048, 4096):",
         'for block in ((2048,) if name == "silu" else (1024,)):'),
        ("for warps in (4, 8):", "for warps in (8,):"),
    ])

    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    includes = subprocess.check_output(
        [sys.executable, "-m", "pybind11", "--includes"], text=True
    ).split()
    libraries = infini_root / "lib"
    subprocess.run([
        "g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-DNDEBUG",
        "-D_GLIBCXX_USE_CXX11_ABI=1", f"-I{cuda / 'include'}",
        f"-I{infini_root / 'include'}", *includes, str(build_dir / "harness.cpp"),
        f"-L{libraries}", f"-Wl,-rpath,{libraries}", "-linfiniops", "-linfinirt",
        "-lcuda", "-o", str(build_dir / "a100_native.so"),
    ], check=True)


def run_worker(build_dir, out):
    sys.path.insert(0, str(build_dir))
    import torch
    import vector

    torch.manual_seed(20261217)
    if torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("Decode probe requires NVIDIA sm_89")
    rows = []
    for count in (1, 16):
        for name, width in (("residual", 3584), ("silu", 18944)):
            rows.append(vector.elementwise(name, count, width))
    for count in range(1, 17):
        rows.append(vector.rms(count, 3584))
        rows.append(vector.rope(count, 28))
    out.write_text(json.dumps(rows, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2a", type=Path)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_worker(args.build_dir, args.out)
        return
    if not args.stage2a:
        parser.error("--stage2a is required")

    build = args.build_dir.resolve()
    prepare(args.stage2a.resolve(), build, Path(os.environ["INFINI_ROOT"]))
    results = {}
    for dtype in ("bfloat16", "float16"):
        intermediate = build / f"decode-{dtype}.json"
        env = {**os.environ, "L20_PROBE_DTYPE": dtype}
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()), "--worker",
            "--build-dir", str(build), "--out", str(intermediate),
        ]
        subprocess.run(cmd, cwd=build, env=env, check=True)
        results[dtype] = json.loads(intermediate.read_text())
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
