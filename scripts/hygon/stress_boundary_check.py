"""BW1000 acceptance suite. Run from $W after tests/hygon/run.sh.

Use "python scripts/hygon/stress_boundary_check.py all" with the LM package
on PYTHONPATH. Only the tight-allocation tests disable the caching allocator.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import statistics
import subprocess
import sys
import time

import torch
import torch.nn.functional as functional

HERE = Path(__file__).resolve().parent
OUT = Path("logs/b2")
MODEL = Path("models/MiniCPM-V-2_6")
GATE = "INFINI_OPS_DISABLE_NINETOOTHED"
NO_CACHE = "PYTORCH_NO_CUDA_MEMORY_CACHING"
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def rand(shape, dtype, shifted=False):
    # End exactly at the storage boundary, with a leading canary for shifted views.
    storage = torch.empty(math.prod(shape) + int(shifted), device="cuda", dtype=dtype)
    if shifted:
        storage[0] = 37
    view = storage[int(shifted):].view(shape)
    assert view.data_ptr() % 16 == 2 * int(shifted)
    return view.normal_(std=0.25)


def pointwise(kind, dtype, rows, width, shifted=False):
    source = rand((rows, width), dtype, shifted)
    out = torch.empty_like(source)
    if kind == "gelu":
        ref = functional.gelu(source.float()).to(dtype)
        return "gelu", [source, out], [(out, ref, 0.008)], {}
    shape = (width,) if kind == "broadcast" else source.shape
    other = rand(shape, dtype)
    return "add", [source, other, out], [(out, source + other, 0.0)], {}


def convolution(dtype, channels=70, kernel=(14, 14), stride=None, pad=0, shifted=False):
    source = rand((2, 3, 112, 112), dtype, shifted)
    weight = rand((channels, 3, *kernel), dtype).mul_(0.4)
    bias = rand((channels,), dtype)
    stride = stride or kernel
    ref = functional.conv2d(source.float(), weight.float(), bias.float(), stride, pad)
    out = torch.empty_like(ref, dtype=dtype)
    options = dict(stride=stride, padding=(pad, pad), has_bias=True)
    return "conv", [source, weight, bias, out], [(out, ref, 0.04)], options


def rms(dtype, width=3584, shifted=False):
    source = rand((1, 2, width), dtype, shifted)
    residual = rand(source.shape, dtype)
    weight = rand((width,), dtype).add_(1)
    summed = source + residual
    ref = functional.rms_norm(summed.float(), (width,), weight.float(), 1e-6).to(dtype)
    checks = [(source, ref, 0.016), (residual, summed, 0.0)]
    return "fused_add_rms_norm", [source, residual, weight], checks, {}


def rotary(dtype, tokens=4, shifted=False):
    positions = torch.arange(tokens, device="cuda")
    angles = rand((tokens, 64), torch.float32)
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(dtype)
    cosine, sine = cache[:, None].float().chunk(2, -1)
    query = rand((tokens, 28, 128), dtype, shifted)
    key = rand((tokens, 4, 128), dtype)
    checks = []
    for tensor in (query, key):
        left, right = tensor.float().chunk(2, -1)
        ref = torch.cat((left * cosine - right * sine, right * cosine + left * sine), -1)
        checks.append((tensor, ref.to(dtype), 0.008))
    return "rope", [positions, query, key, cache], checks, {}


def decode(dtype, lengths=(512,), page=256, shifted=False):
    # Each KV head serves seven query heads. Gather the permuted pages in FP32.
    batch = len(lengths)
    pitch = math.ceil(max(lengths) / page)
    pages = batch * pitch
    query = rand((batch, 1, 28, 128), dtype, shifted)
    key = rand((pages, page, 4, 128), dtype)
    value = rand(key.shape, dtype)
    sizes = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    table = torch.randperm(pages, device="cuda", dtype=torch.int32).view(batch, pitch)
    refs = []
    for index, length in enumerate(lengths):
        blocks = table[index].long()
        keys, values = (
            cache[blocks].view(-1, 4, 128)[:length].transpose(0, 1).cpu().float()
            for cache in (key, value)
        )
        heads = query[index].view(4, 7, 128).cpu().float()
        scores = (heads @ keys.transpose(1, 2)) / math.sqrt(128)
        refs.append((scores.softmax(-1) @ values).view(1, 28, 128))
    out = torch.empty_like(query)
    args = [query, key, value, sizes, table, out]
    return "paged_decode", args, [(out, torch.stack(refs).cuda(), 0.002)], dict(
        kv_bound=max(lengths)
    )


def evaluate(name, case, expected, timed=False):
    import hygon_ops_harness as harness
    from test_hygon_ops import measure_us

    op, args, checks, options = case
    rtti = harness.bind(op, args, inspect=True, **options)()
    assert f"ELm{expected}E" in rtti, (name, expected, rtti)
    auto = harness.bind(op, args, **options)
    for tensor, _, _ in checks:
        if tensor is args[-1]:
            tensor.fill_(float("nan"))
    auto()
    torch.cuda.synchronize()
    errors = []
    for tensor, ref, tolerance in checks:
        error = (tensor.float() - ref.float()).abs().max().item()
        assert error <= tolerance, (name, error, tolerance)
        errors.append(error)
    for tensor in args:
        if tensor.storage_offset() == 1:
            assert tensor.as_strided((1,), (1,), 0).item() == 37
    record = dict(name=name, slot=expected, max_abs=max(errors))
    if timed:
        slot = 16 if op == "paged_decode" else 0
        native = harness.bind(op, args, slot=slot, **options)
        native_us = measure_us(native, iters=20)
        nt_us = measure_us(auto, iters=20)
        record.update(native_slot=slot, native_us=native_us, nt_us=nt_us, speedup=native_us / nt_us)
        assert nt_us < native_us, record
    print(record, flush=True)
    return record


def edges():
    assert os.getenv(NO_CACHE) == "1"
    cases = []
    for tag, dtype in DTYPES.items():
        factories = {
            "conv": convolution,
            "broadcast": lambda dt, **kw: pointwise("broadcast", dt, 128, 1152, **kw),
            "residual": lambda dt, **kw: pointwise("residual", dt, 128, 3584, **kw),
            "gelu": lambda dt, **kw: pointwise("gelu", dt, 64, 4304, **kw),
            "rms": rms,
            "rope": rotary,
            "decode": decode,
        }
        for name, factory in factories.items():
            label = f"{tag}_{name}"
            cases.append(evaluate(label + "_warm", factory(dtype), 9))
            native = 16 if name == "decode" else 0
            cases.append(evaluate(label + "_offset2", factory(dtype, shifted=True), native))
        for channels in (1, 70, 129):
            cases.append(evaluate(f"{tag}_oc{channels}", convolution(dtype, channels), 9))
        for name, options, slot in (
            ("rectangular", dict(kernel=(7, 14)), 9),
            ("overlap", dict(stride=(7, 7)), 0),
            ("padding", dict(pad=1), 0),
        ):
            cases.append(evaluate(f"{tag}_{name}", convolution(dtype, **options), slot))
        for kind, width in (("broadcast", 1153), ("residual", 3585), ("gelu", 4305)):
            case = pointwise(kind, dtype, 128, width)
            cases.append(evaluate(f"{tag}_{kind}_{width}", case, 0))
        cases.append(evaluate(f"{tag}_rms_3585", rms(dtype, 3585), 0))
        cases.append(evaluate(f"{tag}_rope_16", rotary(dtype, 16), 0))
        for batch in (1, 2, 4, 8):
            for length in (1, 256, 257, 8192):
                case = decode(dtype, [length] * batch)
                cases.append(evaluate(f"{tag}_b{batch}_s{length}", case, 9))
        # The public contract requires page sizes divisible by 256.
        for page in (512, 1024):
            cases.append(evaluate(f"{tag}_b8_page{page}", decode(dtype, [513] * 8, page), 16))
    save("edges.json", cases)


def scratch_probe():
    """Trace first use, growth and steady state without any tensor creation inside the ranges."""
    import hygon_ops_harness as harness

    calls = []
    for batch in (1, 2, 4, 8):
        op, args, _, options = decode(torch.bfloat16, [8192] * batch)
        calls.append(harness.bind(op, args, **options))

    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=activities) as profile:
        with torch.profiler.record_function("initial"):
            calls[0]()
        with torch.profiler.record_function("grow"):
            calls[-1]()
        with torch.profiler.record_function("reuse"):
            for _ in range(4):
                for call in calls:
                    call()
        torch.cuda.synchronize()
    trace = OUT / "scratch-trace.json"
    profile.export_chrome_trace(str(trace))
    events = json.loads(trace.read_text())["traceEvents"]
    counts = {}
    for label in ("initial", "grow", "reuse"):
        span = next(event for event in events if event.get("name") == label)
        start = span["ts"]
        names = [
            event["name"] for event in events
            if event.get("ph") == "X" and start <= event["ts"] < start + span["dur"]
        ]
        counts[label] = {
            api: sum(api in name for name in names) for api in ("hipMalloc", "hipFree")
        }
    print(counts, flush=True)
    assert counts["initial"]["hipMalloc"] and counts["grow"]["hipMalloc"]
    assert not any(counts["reuse"].values())
    save("scratch.json", counts)


def long_sequence():
    cases = []
    for tag, dtype in DTYPES.items():
        for kind, widths in (
            ("broadcast", (3584, 4304)),
            ("residual", (3584, 3584)),
            ("gelu", (4304, 4304)),
        ):
            for rows, width in zip((4096, 8192), widths):
                case = pointwise(kind, dtype, rows, width)
                cases.append(evaluate(f"{tag}_{kind}_{rows}x{width}", case, 9, timed=True))
        for lengths in ([4096], [8192], [512, 4096]):
            name = f"{tag}_decode_" + "_".join(map(str, lengths))
            cases.append(evaluate(name, decode(dtype, lengths), 9, timed=True))
    save("long.json", cases)


def technical_prompt():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    paragraph = (
        "自回归推理分成预填充和逐词解码两个阶段。预填充并行处理提示词，生成各层的键和值，"
        "并把它们写入缓存。解码阶段只计算新增位置的查询、键和值，历史位置的键和值可以复用。"
        "分页注意力通过块表将逻辑序列映射到物理显存页，避免为每个请求预留最大长度的连续空间。"
        "当多个请求共享前缀时，服务端可复用相同的缓存块。写入新内容前需要保证共享的历史内容不被覆盖。"
        "测量首词延迟时需区分输入处理、模型执行和排队等待，评估解码吞吐时还要说明并发数与上下文长度。\n"
    )
    question = "\n请用两句话说明 KV 缓存如何提升大模型推理速度，以及它需要占用什么资源。"
    content = tokenizer.encode(paragraph * 48, add_special_tokens=False)

    def messages(size):
        text = tokenizer.decode(content[:size]) + question
        return [{"role": "user", "content": text}]

    overhead = len(tokenizer.apply_chat_template(messages(0), add_generation_prompt=True))
    return [messages(4096 - overhead - 1)]


def context():
    from capture_trace import verify_library
    from infinilm.llm.llm import LLM
    from infinilm.llm.sampling_params import SamplingParams

    mode = "OFF" if os.getenv(GATE) == "1" else "ON"
    library_dir = OUT / f"context-{mode}"
    library_dir.mkdir(parents=True, exist_ok=True)
    verify_library(library_dir)
    messages = technical_prompt()
    model = LLM(
        model_path=str(MODEL),
        device="hygon",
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
                        tpot_ms=sum(steps[1:]) / 15,
                        token_ids=tokens,
                        text=answer.text,
                    )
                )
    finally:
        model.close()

    # Copy logits only on a separate untimed replay of the same greedy output.
    trace = runpy.run_path(str(HERE.parent / "verify-minicpmv-logits.py"))["run_trace"]
    meta, logits = trace(mode, "text_4k", messages, 16, device="hygon")
    prompt = meta["prompt_ids"]
    assert len(prompt) == 4096 and meta["all_finite"]
    assert all(item["token_ids"] == meta["token_ids"] for item in runs)
    medians = {
        key: statistics.median(item[key] for item in runs)
        for key in ("total_ms", "ttft_ms", "decode_ms", "tpot_ms")
    }
    record = dict(
        mode=mode,
        library=read(f"context-{mode}/library.json")["sha256"],
        prompt_length=len(prompt),
        prompt_ids_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
        replay_logits_shape=list(logits.shape),
        replay_token_ids=meta["token_ids"],
        untimed_replay_all_finite=meta["all_finite"],
        runs=runs,
        median_ms=medians,
    )
    print(record, flush=True)
    save(f"context-{mode}.json", record)


def collect():
    off, on = (read(f"context-{mode}.json") for mode in ("OFF", "ON"))
    assert off["prompt_ids_sha256"] == on["prompt_ids_sha256"]
    assert off["library"] == on["library"]
    matches = sum(
        left == right for left, right in zip(off["replay_token_ids"], on["replay_token_ids"])
    )
    speedups = {key: value / on["median_ms"][key] for key, value in off["median_ms"].items()}
    save(
        "hygon-boundary-longctx.json",
        dict(
            device="Hygon BW1000 gfx936",
            tight_allocations={NO_CACHE: 1, "cases": read("edges.json")},
            scratch_hip_calls=read("scratch.json"),
            hip_event=dict(warmup=3, repeats=7, iters=20, cases=read("long.json")),
            context=dict(
                model=str(MODEL),
                dtype="bf16",
                num_blocks=64,
                block_size=256,
                ignore_eos=True,
                max_tokens=16,
                warmup=1,
                repeats=3,
                NT_OFF=off,
                NT_ON=on,
                token_matches=matches,
                speedups=speedups,
            ),
        ),
    )


def run_all():
    tasks = [(name, False) for name in ("edges", "long", "scratch")]
    for action, off in tasks + [("context", True), ("context", False)]:
        env = os.environ.copy()
        env.pop(GATE, None)
        env.pop(NO_CACHE, None)
        if off:
            env[GATE] = "1"
        if action == "edges":
            env[NO_CACHE] = "1"
        subprocess.run([sys.executable, __file__, action], env=env, check=True)
    collect()


def main():
    actions = dict(
        edges=edges,
        long=long_sequence,
        scratch=scratch_probe,
        context=context,
        collect=collect,
        all=run_all,
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=actions)
    action = parser.parse_args().action
    if action in ("edges", "long", "scratch"):
        OUT.mkdir(parents=True, exist_ok=True)
        assert os.getenv(GATE) != "1"
        build = Path(os.environ.get("TMPDIR", "/tmp")) / "infiniops-hygon-tests"
        sys.path.insert(0, os.environ.get("HYGON_TEST_BUILD_DIR", str(build)))
        sys.path.insert(0, str(Path("src/InfiniOps/tests/hygon").resolve()))
        torch.manual_seed(936)
    actions[action]()


if __name__ == "__main__":
    main()
