"""A100 acceptance probes for an activated $W with the installed NVIDIA Stage 2B library.

Run "python scripts/nvidia/stress_boundary_check.py scan" for the AOT, boundary and
two-token memchecks. Run "long" without memcheck. Run "context" and "short" once
with INFINI_OPS_DISABLE_NINETOOTHED=1 and once with the variable unset. For "collect",
place the patches, build.log and the existing suite's ab.json in logs/boundary.
"""

import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
import re
import runpy
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as functional

HERE = Path(__file__).resolve().parent
OUT = Path("logs/boundary")
MODEL = Path("models/MiniCPM-V-2_6")
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read(name):
    return json.loads((OUT / name).read_text())


def radar():
    """Use per-step launch deltas because memcheck and Kineto cannot share CUPTI."""
    from capture import LLMEngine, verify_library

    get_counts = ctypes.CDLL(None).read_launch_counts
    get_counts.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    get_counts.restype = None

    def snapshot():
        counts = (ctypes.c_uint64 * 3)()
        get_counts(counts)
        return list(counts)

    bench = runpy.run_path(str(HERE.parent / "bench-minicpmv-baseline.py"))
    original = LLMEngine.step
    steps = []

    def step(engine, *args, **kwargs):
        if not steps:
            verify_library(OUT)
        before = snapshot()
        result = original(engine, *args, **kwargs)
        torch.cuda.synchronize()
        delta = [end - start for start, end in zip(before, snapshot(), strict=True)]
        steps.append(dict(zip(("nt_total", "flash_main", "flash_combine"), delta, strict=True)))
        return result

    LLMEngine.step = step
    try:
        result = bench["run_bench"](2, warmup=0, repeats=1, device="cuda")
    finally:
        LLMEngine.step = original
    data = dict(warmup=0, max_tokens=2, token_ids=result["sample_token_ids"], steps=steps)
    print(data, flush=True)
    assert [item["nt_total"] for item in steps] == [251, 0]
    assert steps[0]["flash_main"] == 55
    save("radar.json", data)


def harness():
    """Compile an isolated copy of the upstream test adapter with variable stride and padding."""
    source = Path("src/InfiniOps/tests/nvidia/harness.cpp").read_text()
    source = source.replace(
        "bool has_bias) {",
        "bool has_bias, std::vector<int64_t> stride, std::vector<int64_t> pad) {",
    )
    source = source.replace("none, step,", "none, stride.empty() ? step : stride,")
    source = source.replace("zero, one, false, zero,", "pad, one, false, zero,")
    source = source.replace(
        'py::arg("has_bias") = false);',
        'py::arg("has_bias") = false, py::arg("stride") = std::vector<int64_t>{}, '
        'py::arg("pad") = std::vector<int64_t>{0, 0});',
    )
    sdk = Path(os.environ["INFINI_ROOT"])
    cuda = Path(os.getenv("CUDA_HOME", "/usr/local/cuda"))
    includes = subprocess.check_output([sys.executable, "-m", "pybind11", "--includes"], text=True)
    command = [
        "g++",
        "-std=c++17",
        "-O2",
        "-shared",
        "-fPIC",
        "-DNDEBUG",
        "-D_GLIBCXX_USE_CXX11_ABI=1",
        *includes.split(),
        f"-I{sdk}/include",
        f"-I{cuda}/include",
        "-x",
        "c++",
        "-",
        f"-L{sdk}/lib",
        f"-L{cuda}/lib64",
        f"-Wl,-rpath,{sdk}/lib:{cuda}/lib64",
        "-linfiniops",
        "-linfinirt",
        "-lcudart",
        "-o",
        str(OUT / "nvidia_ops_harness.so"),
    ]
    subprocess.run(command, input=source, text=True, check=True)


def adapter():
    path = OUT / "nvidia_ops_harness.so"
    spec = importlib.util.spec_from_file_location("nvidia_ops_harness", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def time_pair(auto, native):
    """Alternate order across seven pairs, with 50 launches between CUDA events."""
    for _ in range(3):
        auto()
        native()
    torch.cuda.synchronize()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples = {"slot9": [], "slot0": []}
    pair = [("slot9", auto), ("slot0", native)]
    for _ in range(7):
        for key, launch in pair:
            events[0].record()
            for _ in range(50):
                launch()
            events[1].record()
            events[1].synchronize()
            samples[key].append(events[0].elapsed_time(events[1]) / 50)
        pair.reverse()
    times = {key: statistics.median(values) for key, values in samples.items()}
    return dict(samples_ms=samples, median_ms=times, speedup=times["slot0"] / times["slot9"])


def check_case(
    module, op, inputs, reference, expected, tolerance, *, timed=False, offset=False, **options
):
    """Inspect automatic dispatch, then run Op::Call on the same tensor views."""
    dtype = inputs[0].dtype
    if offset:
        src = inputs[0]
        shifted = torch.empty(src.numel() + 1, dtype=dtype, device="cuda")[1:].view_as(src)
        inputs[0] = shifted.copy_(src)
        assert inputs[0].data_ptr() % 16 == 2
    out = torch.full(reference.shape, float("nan"), dtype=dtype, device="cuda")
    args = [*inputs, out]
    name = "add" if op in ("broadcast", "residual") else op
    implementation = module.bind(name, args, inspect=True, **options)()
    assert f"ELm{expected}E" in implementation, (op, out.shape, implementation)
    launch = module.bind(name, args, **options)
    launch()
    torch.cuda.synchronize()
    error = (out.float() - reference.float()).abs().max().item()
    assert error <= tolerance, (op, error, tolerance)
    row = dict(
        op=op,
        dtype=str(dtype),
        input_shape=list(inputs[0].shape),
        output_shape=list(out.shape),
        offset_bytes=2 if offset else 0,
        slot=expected,
        max_abs=error,
        tolerance=tolerance,
        **options,
    )
    if op == "conv":
        row["kernel"] = list(inputs[1].shape[-2:])
    if timed:
        native = module.bind(name, args, slot=0, **options)
        out.fill_(float("nan"))
        native()
        native_error = (out.float() - reference.float()).abs().max().item()
        assert native_error <= tolerance, (op, native_error)
        row.update(native_max_abs=native_error, **time_pair(launch, native))
        assert row["speedup"] > 1.0, row
    print(op, dtype, row["output_shape"], expected, error, row.get("speedup"), flush=True)
    return row


def rand(shape, dtype):
    return torch.randn(shape, dtype=dtype, device="cuda").mul_(0.25)


def pointwise(module, dtype, op, rows, width, slot, **options):
    shape = (rows, width)
    if op == "silu":
        source = rand((1, rows, 2 * width), dtype)
        gate, up = source.chunk(2, dim=-1)
        reference = (functional.silu(gate.float()) * up.float()).to(dtype)
        inputs = [source]
        tolerance = 0.008
    elif op == "gelu":
        source = rand(shape, dtype)
        reference = functional.gelu(source.float(), approximate="none").to(dtype)
        inputs = [source]
        tolerance = 0.008
    else:
        lhs = rand(shape, dtype)
        rhs = rand((width,) if op == "broadcast" else shape, dtype)
        inputs = [lhs, rhs]
        reference = lhs + rhs
        tolerance = 0.0
    return check_case(module, op, inputs, reference, slot, tolerance, **options)


def convolution(
    module,
    dtype,
    channels,
    *,
    rectangular=False,
    overlap=False,
    padding=0,
    offset=False,
    has_bias=True,
):
    shape = (2, 3, 28, 56) if rectangular else (1, 3, 28, 28)
    kernel = (7, 14) if rectangular else (14, 14)
    stride = (7, 7) if overlap else kernel
    image = rand(shape, dtype)
    weight = rand((channels, 3, *kernel), dtype)
    bias = rand((channels,), dtype) if has_bias else None
    reference = functional.conv2d(
        image.float(),
        weight.float(),
        bias.float() if has_bias else None,
        stride=stride,
        padding=padding,
    )
    inputs = [image, weight, bias] if has_bias else [image, weight]
    slot = 0 if overlap or padding or offset else 9
    return check_case(
        module,
        "conv",
        inputs,
        reference,
        slot,
        0.05,
        offset=offset,
        stride=stride,
        pad=(padding, padding),
        has_bias=has_bias,
    )


def edges():
    module = adapter()
    results = []
    for dtype in DTYPES.values():
        for channels in (1, 70, 129):
            results.append(convolution(module, dtype, channels))
        results.append(convolution(module, dtype, 65, rectangular=True))
        results.append(convolution(module, dtype, 70, has_bias=False))
        results.append(convolution(module, dtype, 70, overlap=True))
        results.append(convolution(module, dtype, 70, padding=1))
        results.append(convolution(module, dtype, 70, offset=True))
        positive = [
            ("broadcast", 256, 4304),
            ("broadcast", 256, 1152),
            ("residual", 256, 1152),
            ("gelu", 64, 4304),
            ("silu", 64, 18944),
        ]
        for case in positive:
            results.append(pointwise(module, dtype, *case, 9))
            results.append(pointwise(module, dtype, *case, 0, offset=True))
        for case in [
            ("broadcast", 256, 1153),
            ("broadcast", 256, 4305),
            ("gelu", 64, 4305),
            ("silu", 64, 18946),
            ("broadcast", 1, 17),
            ("residual", 1, 17),
            ("gelu", 1, 16),
            ("silu", 1, 18944),
        ]:
            results.append(pointwise(module, dtype, *case, 0))
    save("edges.json", results)


def long_sequence():
    module = adapter()
    shapes = {
        "broadcast": [(4096, 3584), (8192, 4304), (8192, 1152)],
        "residual": [(4096, 3584), (8192, 3584)],
        "gelu": [(4096, 4304), (8192, 4304)],
        "silu": [(4096, 18944), (8192, 18944)],
    }
    results = []
    for dtype in DTYPES.values():
        for op, sizes in shapes.items():
            for rows, width in sizes:
                results.append(pointwise(module, dtype, op, rows, width, 9, timed=True))
    save("long.json", results)


def technical_prompt(short_answer):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    paragraph = (
        "自回归推理分成预填充和逐词解码两个阶段。预填充并行处理提示词，生成各层的键和值，"
        "并把它们写入缓存。解码阶段只计算新增位置的查询、键和值，历史位置的键和值可以复用。"
        "分页注意力通过块表将逻辑序列映射到物理显存页，避免为每个请求预留最大长度的连续空间。"
        "当多个请求共享前缀时，服务端可复用相同的缓存块。写入新内容前需要保证共享的历史内容不被覆盖。"
        "测量首词延迟时需区分输入处理、模型执行和排队等待，评估解码吞吐时还要说明并发数与上下文长度。\n"
    )
    question = (
        "\n根据上文，只用一句简短的中文回答：KV 缓存可以避免重复计算什么？"
        if short_answer
        else "\n请用两句话说明 KV 缓存如何提升大模型推理速度，以及它需要占用什么资源。"
    )
    content = tokenizer.encode(paragraph * 48, add_special_tokens=False)

    def messages(size):
        text = tokenizer.decode(content[:size]) + question
        return [{"role": "user", "content": text}]

    overhead = len(tokenizer.apply_chat_template(messages(0), add_generation_prompt=True))
    return [messages(4096 - overhead - (0 if short_answer else 1))]


def context(short_answer=False):
    from infinilm.llm.llm import LLM
    from infinilm.llm.sampling_params import SamplingParams

    mode = "OFF" if os.getenv("INFINI_OPS_DISABLE_NINETOOTHED") == "1" else "ON"
    messages = technical_prompt(short_answer)
    model = LLM(
        model_path=str(MODEL),
        device="cuda",
        tensor_parallel_size=1,
        cache_type="paged",
        attn_backend="paged-attn",
        max_batch_size=1,
        max_tokens=16,
        num_blocks=64,
        block_size=256,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
        enable_prefix_caching=False,
        enable_graph=False,
    )
    sampling = SamplingParams(top_k=1, top_p=1.0, temperature=1.0, max_tokens=16, ignore_eos=True)
    original = model.engine.step
    steps = []

    def timed_step(*args, **kwargs):
        start = time.perf_counter()
        result = original(*args, **kwargs)
        steps.append((time.perf_counter() - start) * 1000)
        return result

    model.engine.step = timed_step
    runs = []
    try:
        for index in range(4):
            steps.clear()
            start = time.perf_counter()
            result = model.chat(messages=messages, sampling_params=sampling)
            total = (time.perf_counter() - start) * 1000
            answer = result[0].outputs[0]
            tokens = list(answer.token_ids)
            assert len(tokens) == len(steps) == 16
            if index:
                runs.append(
                    dict(
                        total_ms=total,
                        ttft_ms=steps[0],
                        decode_ms=sum(steps[1:]),
                        token_ids=tokens,
                        text=answer.text,
                    )
                )
    finally:
        model.close()

    # Copy logits only on a separate untimed replay of the same greedy output.
    trace = runpy.run_path(str(HERE.parent / "verify-minicpmv-logits.py"))["run_trace"]
    meta, _ = trace(mode, "text_4k", messages, 16, device="cuda")
    prompt = meta["prompt_ids"]
    assert 4050 <= len(prompt) <= 4150 and meta["all_finite"]
    assert all(item["token_ids"] == meta["token_ids"] for item in runs)
    medians = {
        key: statistics.median(item[key] for item in runs)
        for key in ("total_ms", "ttft_ms", "decode_ms")
    }
    record = dict(
        mode=mode,
        prompt_length=len(prompt),
        prompt_ids_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
        untimed_replay_all_finite=meta["all_finite"],
        runs=runs,
        median_ms=medians,
    )
    print(record, flush=True)
    prefix = "short" if short_answer else "context"
    save(f"{prefix}-{mode}.json", record)


def checked(command, log, **environment):
    with log.open("w") as stream:
        subprocess.run(
            command,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
            env={**os.environ, **environment},
        )


def scan():
    """Run the six independent checks without kernel filters or launch limits."""
    import tempfile

    python = [sys.executable, "-u", str(Path(__file__).resolve())]
    sanitizer = ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode=1"]
    with tempfile.TemporaryDirectory(dir=OUT) as temporary:
        target = Path(temporary) / "aot"
        checked(
            ["pytest", "-v", "src/NineToothed/tests/test_nvidia_aot.py", "--basetemp", target],
            OUT / "aot-scan.log",
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        )
        for name, count in (("test_dynamic_aot", 3), ("smem_gemm", 1)):
            binaries = [p for p in target.glob("*/" + name) if not p.parent.is_symlink()]
            assert len(binaries) == count
            for program in sorted(binaries):
                if name == "smem_gemm":
                    code = program.with_suffix(".inc").read_text()
                    shared = int(re.search(r"grid, \d+, (\d+), stream", code)[1])
                    assert shared > 48 * 1024
                    save("shared.json", shared)
                checked([*sanitizer, program], OUT / (program.parent.name + ".mem"))

    harness()
    checked([*sanitizer, *python, "edges"], OUT / "edges.mem", PYTORCH_NO_CUDA_MEMORY_CACHING="1")
    cuda = Path(os.getenv("CUDA_HOME", "/usr/local/cuda"))
    observer = (OUT / "count_launches.so").resolve()
    subprocess.run(
        [
            "g++",
            "-O2",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-D_GLIBCXX_USE_CXX11_ABI=1",
            f"-I{cuda}/include",
            HERE / "count_launches.cpp",
            f"-L{cuda}/lib64",
            "-lcudart",
            "-lcuda",
            "-ldl",
            "-o",
            observer,
        ],
        check=True,
    )
    preload = os.pathsep.join(filter(None, [str(observer), os.getenv("LD_PRELOAD")]))
    checked([*sanitizer, *python, "radar"], OUT / "model.mem", LD_PRELOAD=preload)


def compare_context(prefix):
    off, on = [read(f"{prefix}-{mode}.json") for mode in ("OFF", "ON")]
    assert off["prompt_ids_sha256"] == on["prompt_ids_sha256"]
    before, after = off["median_ms"], on["median_ms"]
    speedups = {name: before[name] / after[name] for name in ("ttft_ms", "total_ms")}
    matches = sum(
        a == b for a, b in zip(off["runs"][0]["token_ids"], on["runs"][0]["token_ids"], strict=True)
    )
    return dict(NT_OFF=off, NT_ON=on, speedup=speedups, matching_ids=matches)


def collect():
    logs = [
        *(f"test_nvidia_dynamic_aot_{stride}_0" for stride in ("None", "0", "1")),
        "test_nvidia_large_smem_mma_dot0",
        "edges",
        "model",
    ]
    summaries = {}
    for target in logs:
        log = (OUT / f"{target}.mem").read_text()
        (summary,) = [line for line in log.splitlines() if "ERROR SUMMARY" in line]
        assert summary.endswith("ERROR SUMMARY: 0 errors")
        assert "Target application returned an error" not in log
        summaries[target] = summary
    assert "7 passed" in (OUT / "aot-scan.log").read_text()
    assert "ALL NVIDIA INFINIOPS TESTS PASSED 100%" in (OUT / "build.log").read_text()
    materializer = Path("src/NineToothed/src/ninetoothed/backends/materializers/nvidia_aot.hpp")
    generated = Path("build/InfiniOps/src/ninetoothed/nvidia_aot.hpp")
    assert digest(materializer) == digest(generated)
    assert "#include <string>" in materializer.read_text()
    assert "#include <cstring>" not in materializer.read_text()
    library = read("library.json")
    for key, path in library["paths"].items():
        assert digest(Path(path)) == library["sha256"][key]
    assert len(set(library["sha256"].values())) == 1
    boundary = read("edges.json")
    sequence = read("long.json")
    regression = read("ab.json")
    pairs = [row for group in regression.values() for row in group]
    assert len(pairs) == 34 and min(row["speedup"] for row in pairs) > 1
    assert len(sequence) == 18 and all(row["slot"] == 9 and row["speedup"] > 1 for row in sequence)
    assert len(boundary) == 52 and all(row["max_abs"] <= row["tolerance"] for row in boundary)
    assert sum(row["slot"] == 9 for row in boundary) == 20
    inputs = [
        Path(__file__),
        HERE / "count_launches.cpp",
        HERE / "capture.py",
        HERE.parent / "bench-minicpmv-baseline.py",
        HERE.parent / "verify-minicpmv-logits.py",
    ]
    patches = [OUT / "ninetoothed-nvidia-triton-aot.patch", OUT / "infiniops-nvidia-full.patch"]
    version = subprocess.check_output(["compute-sanitizer", "--version"], text=True)
    report = dict(
        device=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        torch=torch.__version__,
        header=dict(
            source_sha256=digest(materializer),
            generated_sha256=digest(generated),
            string_included=True,
            cstring_included=False,
            pytest_pass=7,
        ),
        change="NVIDIA GELU now gates on the last dimension instead of the flattened element "
        "count. Aligned [64,4305] formerly selected slot 9 for BF16 and FP16.",
        library=library,
        original_ab_regression=regression,
        script_sha256={path.name: digest(path) for path in inputs},
        patch_sha256={path.name: digest(path) for path in patches},
        memcheck=dict(
            tool=version.strip(),
            command="compute-sanitizer --tool memcheck --error-exitcode=1",
            filters=None,
            error_summaries=summaries,
            smem_gemm_bytes=read("shared.json"),
            coverage="Three dynamic_add stride modes and one large-SMEM GEMM. One Op::Call per "
            "edge with PyTorch CUDA caching disabled. NT_ON radar_final.png, no warmup. "
            "Driver and Runtime API counters read before and after each engine step "
            "inside memcheck. Prefill and decode FlashAttention counts are separate.",
            radar=read("radar.json"),
        ),
        boundary=boundary,
        long_sequence=sequence,
        method=dict(
            seed=421,
            reference="FP32 conv, exact dtype Add, FP32 GELU and SiLU product "
            "rounded to output dtype. Inputs drawn from N(0, 0.25^2).",
            timing="CUDA events, 3 warmups, median of 7 alternating pairs of 50 launches.",
            model="MiniCPM-V-2_6 BF16, TP=1, greedy, paged KV 64x256, no graph or prefix "
            "cache, ignore_eos=True, 16 output tokens. 1 warmup + 3 repeats. "
            "TTFT is step 0. Full logits checked on a separate untimed replay "
            "with identical output IDs to all three runs.",
        ),
        context_4k=compare_context("context"),
        early_eos_control=compare_context("short"),
        free_gib=round(shutil.disk_usage(OUT).free / 2**30, 2),
    )
    save("nvidia-sanitizer-boundary.json", report)


def main():
    parser = argparse.ArgumentParser()
    actions = {
        "radar": radar,
        "harness": harness,
        "edges": edges,
        "long": long_sequence,
        "context": context,
        "short": lambda: context(short_answer=True),
        "collect": collect,
        "scan": scan,
    }
    parser.add_argument("task", choices=actions)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(OUT).free < 12 * 2**30:
        raise RuntimeError("Insufficient free disk space")
    if args.task not in ("context", "short") and os.getenv("INFINI_OPS_DISABLE_NINETOOTHED") == "1":
        raise RuntimeError("Expected NT_ON")
    torch.manual_seed(421)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    actions[args.task]()


if __name__ == "__main__":
    main()
