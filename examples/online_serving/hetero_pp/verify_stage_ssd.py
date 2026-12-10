# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure saturated direct reads or intersect actual KV reads and forward kernels."""

import argparse
import json
import os
import time
from decimal import Decimal
from pathlib import Path


def union(spans):
    result = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def overlap_us(reads, kernels, uncertainty):
    # Erode kernel spans by the stated relative clock-error bound. Count each
    # microsecond only once, even when multiple compute engines were active.
    kernels = union((a + uncertainty, b - uncertainty) for a, b in union(kernels))
    reads = union(reads)
    i = j = total = 0
    while i < len(reads) and j < len(kernels):
        a, b = reads[i]
        c, d = kernels[j]
        total += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total


def read_bytes():
    return int(
        dict(
            line.split(":") for line in Path("/proc/self/io").read_text().splitlines()
        )["read_bytes"]
    )


def bench(root, rate, mib):
    from vllm.distributed.hetero_pp.stage_ssd import PageStore

    page = 1024**2
    payload = bytes(range(256)) * (page // 256)
    with PageStore(root, page, rate * page) as store:
        offsets = [store.put(payload) for _ in range(mib)]
        store.check_writes(wait=True)
        os.fsync(store.fd)
        before = read_bytes()
        start = time.monotonic()
        # Keep the queue backlogged. Bound outstanding host staging buffers.
        for i in range(0, len(offsets), 16):
            jobs = [store.get(off) for off in offsets[i : i + 16]]
            if any(job.result() != payload for job in jobs):
                raise ValueError("incorrect data on SSD readback")
        elapsed = time.monotonic() - start
        physical = read_bytes() - before
    measured = mib / elapsed
    ok = physical >= mib * page and (not rate or 0.90 * rate <= measured <= 1.10 * rate)
    return dict(
        passed=bool(ok),
        read_mib_s=measured,
        target_mib_s=rate,
        requested_bytes=mib * page,
        process_storage_read_bytes=physical,
    )


def compare(io_path, npu_path, rank, clock_error):
    try:
        from .verify_overlap import trace_batches
    except ImportError:
        from verify_overlap import trace_batches
    with io_path.open() as f:
        events = [json.loads(line) for line in f]
    io_ranks = {e["rank"] for e in events}
    if len(io_ranks) != 1:
        raise ValueError("expected one nonempty worker KV trace")
    reads = [
        (Decimal(e["start_ns"]) / 1000, Decimal(e["end_ns"]) / 1000)
        for e in events
        if e["op"] == "pread"
    ]
    trace = json.loads(npu_path.read_text(), parse_float=Decimal)
    npu_rank, batches = trace_batches(
        trace if isinstance(trace, list) else trace["traceEvents"],
        Decimal(0),
        Decimal("Infinity"),
    )
    if rank != npu_rank:
        raise ValueError(f"expected stage {rank}, got {npu_rank} in NPU trace")
    kernels = [(a, b) for group in batches.values() for a, b, _ in group]
    duration = overlap_us(reads, kernels, clock_error)
    return dict(
        passed=duration > 0,
        read_stage=io_ranks.pop(),
        compute_stage=rank,
        overlapping_us=float(duration),
        read_calls=len(reads),
        marked_compute_kernels=len(kernels),
        clock_error_us=clock_error,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    probe = modes.add_parser("bench")
    probe.add_argument("directory", type=Path)
    probe.add_argument("--mib-s", type=int, required=True)
    probe.add_argument("--mib", type=int, default=128)
    overlap = modes.add_parser("overlap")
    overlap.add_argument("io_jsonl", type=Path)
    overlap.add_argument("trace_view", type=Path)
    overlap.add_argument("--compute-rank", type=int, required=True)
    overlap.add_argument("--clock-error-us", required=True, type=int)
    args = cli.parse_args()
    if args.mode == "bench":
        if args.mib_s < 0 or args.mib <= 0:
            cli.error("invalid speed or test size")
        report = bench(args.directory, args.mib_s, args.mib)
    else:
        if args.clock_error_us < 0:
            cli.error("invalid relative clock uncertainty")
        report = compare(
            args.io_jsonl, args.trace_view, args.compute_rank, args.clock_error_us
        )
    print(json.dumps(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
