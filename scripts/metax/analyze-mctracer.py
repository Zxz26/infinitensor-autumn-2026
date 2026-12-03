"""Summarize the four marked mcTracer steps from the frozen single-C500 run."""
import argparse
import gzip
import hashlib
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "platforms/metax/results"
SYNC = "mcStreamSynchronize"


def end(event):
    return event["ts"] + event["dur"]


def merge(intervals):
    merged = []
    for start, stop in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    return merged


def occupancy(windows, busy):
    """Union both axes so overlapping calls, kernels and DMA count once."""
    windows = merge(windows)
    total = sum(b - a for a, b in windows)
    overlap = sum(max(0, min(b, d) - max(a, c))
                  for a, b in windows for c, d in busy)
    return {"window_ms": total / 1e6, "busy_ms": overlap / 1e6,
            "idle_ms": (total - overlap) / 1e6}


def family(name):
    if name.startswith("mcblas__Mck_bf16gemm"):
        return "mcBLAS GEMM"
    if name.startswith("memcpy "):
        return name.split("(")[0]
    op = name.removeprefix("void ").split("<")[0].split("::")[-1]
    if op in {"DeviceReduceKernel", "DeviceReduceSingleTileKernel", "StoreIndex"}:
        return "ArgMax" if "ArgMax" in name or op == "StoreIndex" else op
    return op


def ranking(events, key, kernel_total):
    counts = Counter()
    times = Counter()
    for e in events:
        label = key(e["name"])
        counts[label] += 1
        times[label] += e["dur"]
    total = sum(times.values())
    rows = []
    for name, ns in times.most_common():
        rows.append({"name": name, "calls": counts[name], "total_ns": ns,
                     "total_ms": ns / 1e6, "mean_us": round(ns / counts[name] / 1000, 6),
                     "pct_listed_activity": round(100 * ns / total, 6),
                     "pct_kernel_time": (round(100 * ns / kernel_total, 6)
                                         if not name.startswith("memcpy ") else None)})
    return rows


def kernel_events(device):
    return [e for e in device if not e["name"].startswith("memcpy ")]


def prefill(marker, device):
    kernels = kernel_events(device)
    kernel_ns = sum(e["dur"] for e in kernels)
    families = ranking(device, family, kernel_ns)
    cumulative = 0
    total = sum(r["total_ns"] for r in families)
    for rank, row in enumerate(families, 1):
        cumulative += row["total_ns"]
        if cumulative * 100 >= 95 * total:
            break
    return {"marker": marker["name"], "wall_ms": marker["dur"] / 1e6,
            "activity_calls": len(device), "activity_sum_ms": total / 1e6,
            "kernel_calls": len(kernels), "kernel_sum_ms": kernel_ns / 1e6,
            "families_to_95pct": rank, "families": families}


def decode_hotspots(device):
    kernels = kernel_events(device)
    gemv = [e for e in kernels if e["name"].removeprefix("void ").startswith("b16gemvt")]
    others = [e for e in kernels if not e["name"].removeprefix("void ").startswith("b16gemvt")]
    kernel_ns = sum(e["dur"] for e in kernels)
    ranks = ranking(others, str, kernel_ns)
    return {"marker": "stage1-step-6", "kernel_calls": len(kernels),
            "kernel_ms": kernel_ns / 1e6, "gemv_calls": len(gemv),
            "gemv_ms": sum(e["dur"] for e in gemv) / 1e6,
            "non_gemv_ms": sum(r["total_ns"] for r in ranks) / 1e6,
            "threshold_ns_exclusive": 50000,
            "kernels": [r for r in ranks if r["total_ns"] > 50000]}


def sync_report(marker, runtime, device, symbols):
    origin = marker["ts"]
    busy = merge((e["ts"], end(e)) for e in device)
    by_id = {e["args"]["co_id"]: e for e in device}
    if len(by_id) != len(device):
        raise ValueError("Expected one device activity per correlation ID in this trace")
    threads = defaultdict(list)
    for e in runtime:
        threads[e["tid"]].append(e)
    records = []
    positions = defaultdict(list)
    layer_gaps = []
    for tid, apis in threads.items():
        submitted = [i for i, api in enumerate(apis) if api["args"]["co_id"] in by_id]
        last_wait = -1
        for i, sync in enumerate(apis):
            if sync["name"] != SYNC:
                continue
            j = bisect_left(submitted, i)
            before = submitted[j - 1] if j else None
            after = submitted[j] if j < len(submitted) else None

            def submission(index):
                if index is None:
                    return None
                api = apis[index]
                co_id = api["args"]["co_id"]
                dev = by_id[co_id]
                ref = {"api": api["name"], "co_id": co_id, "symbol": symbols[dev["name"]]}
                if "bytes" in dev["args"]:
                    ref["bytes"] = dev["args"]["bytes"]
                return ref

            prev = by_id[apis[before]["args"]["co_id"]] if before is not None else None
            nxt = by_id[apis[after]["args"]["co_id"]] if after is not None else None
            prev_name = prev["name"] if prev else ""
            next_name = nxt["name"] if nxt else ""
            group = "unclassified"
            if "flash_fwd_splitkv_combine_kernel<" in prev_name and "transpose12_half_copy" in next_name:
                group = "linked_flash_attention"
                if end(prev) <= nxt["ts"]:
                    layer_gaps.append((end(prev), nxt["ts"]))
            elif prev_name.startswith("memcpy HTOD") and before > last_wait:
                group = "input_htod"
            elif prev_name.startswith("memcpy DTOH"):
                group = "output_dtoh" if before > last_wait else "worker_final_wait"

            a, b = sync["ts"], end(sync)
            positions[group].append((a, b))
            finished = max((e for e in device if end(e) <= a), key=end, default=None)
            following = next((e for e in device if e["ts"] >= b), None)
            records.append({"offset_ns": a - origin, "duration_ns": b - a, "tid": tid,
                            "stream": sync["args"]["streamId"], "group": group,
                            "prev_api": apis[i - 1]["name"] if i else None,
                            "next_api": apis[i + 1]["name"] if i + 1 < len(apis) else None,
                            "prev_submission": submission(before), "next_submission": submission(after),
                            "last_device_end_before_wait": symbols[finished["name"]] if finished else None,
                            "first_device_start_after_wait": symbols[following["name"]] if following else None,
                            "idle_ms": occupancy([(a, b)], busy)["idle_ms"]})
            last_wait = i
    records.sort(key=lambda r: r["offset_ns"])
    for i, record in enumerate(records, 1):
        record["ordinal"] = i
    all_waits = [window for group in positions.values() for window in group]
    return {"marker": marker["name"], "wall": occupancy([(origin, end(marker))], busy),
            "count": len(records), "sync": occupancy(all_waits, busy),
            "by_group": {g: {"count": len(w), **occupancy(w, busy)} for g, w in positions.items()},
            "combine_end_to_transpose_start": {"pairs": len(layer_gaps), **occupancy(layer_gaps, busy)},
            "calls": records}


def analyze(path):
    compressed = path.read_bytes()
    raw = gzip.decompress(compressed)
    events = sorted((e for e in json.loads(raw)["traceEvents"] if e["ph"] == "X"),
                    key=lambda e: e["ts"])
    names = sorted({e["name"] for e in events if e["pid"] in (2, 3)})
    symbols = {name: i for i, name in enumerate(names)}
    report = {"trace": path.name, "sha256_gzip": hashlib.sha256(compressed).hexdigest(),
              "sha256_json": hashlib.sha256(raw).hexdigest(),
              "method": {
                  "time": "Integer ns and half-open intervals. Offsets relative to MCTX step start.",
                  "occupancy": "Union of PID 2 and 3 activity across streams, including all copies. Idle within host waits and combine-to-transpose gaps may overlap; neither measures a causal speedup.",
                  "ranking": "Summed device durations. Prefill includes both tracks and separately reports kernel-only shares. Decode groups by exact symbol, excluding memcpy and b16gemvt*. Percentages of listed activity use all events before thresholding.",
                  "neighbors": "Within marker: adjacent PID 1 APIs and nearest device-correlated submissions on the sync thread (co_id). Physical device neighbors use completion before wait start and start after wait end, across tracks. Null marks no neighbor in step. Symbol integers index device_symbols.",
                  "groups": "From observed adjacent submissions. Layer attribution follows the repeated linked FA sequence; trace has no stack for the individual sync caller."},
              "device_symbols": names, "decode_sync": []}
    for n in (4, 5, 6, 7):
        marker_name = f"stage1-step-{n}"
        markers = [e for e in events if e["pid"] == 5 and e["name"] == marker_name]
        if len(markers) != 1:
            raise ValueError(f"Expected one {marker_name} marker, found {len(markers)}")
        marker = markers[0]
        selected = [e for e in events if e["pid"] in (1, 2, 3)
                    and e["ts"] < end(marker) and end(e) > marker["ts"]]
        if any(e["ts"] < marker["ts"] or end(e) > end(marker) for e in selected):
            raise ValueError(f"An activity straddles {marker_name}; cannot assign it to one step")
        device = [e for e in selected if e["pid"] in (2, 3)]
        if n == 4:
            report["prefill"] = prefill(marker, device)
        else:
            runtime = [e for e in selected if e["pid"] == 1]
            report["decode_sync"].append(sync_report(marker, runtime, device, symbols))
        if n == 6:
            report["decode_non_gemv"] = decode_hotspots(device)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=RESULTS / "minicpmv-metax-mctracer.json.gz")
    parser.add_argument("--out", type=Path, default=RESULTS / "stage2a1-offline-metax.json")
    args = parser.parse_args()
    result = analyze(args.trace)
    with args.out.open("w", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
