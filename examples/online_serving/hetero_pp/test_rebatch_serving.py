# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay staggered streaming completions, one disconnect, and a single-request tail."""

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def run(url, output, reference, ttft_ms, tpot_ms):
    # offset (s), prompt tokens, output tokens, close after first token.
    arrivals = [
        (0, 11, 7, False),
        (0, 80, 4, False),
        (0.02, 45, 6, False),
        (0.04, 125, 5, False),
        (0.07, 64, 32, True),
        (0.09, 21, 8, False),
    ]
    start = time.monotonic()

    def infer(i, case):
        offset, prompt, n, cancel = case
        time.sleep(max(0, start + offset - time.monotonic()))
        body = dict(
            model="hetero-model",
            request_id=f"replay-{i}",
            prompt=[40 + (j + i) % 60 for j in range(prompt)],
            temperature=0,
            stream=True,
            max_tokens=n,
            ignore_eos=True,
            return_token_ids=True,
            vllm_xargs=dict(pp_ttft_ms=ttft_ms, pp_tpot_ms=tpot_ms),
        )
        req = urllib.request.Request(
            url + "/v1/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        sent = time.monotonic()
        tokens = []
        arrivals_ms = []
        with urllib.request.urlopen(req, timeout=180) as resp:
            for line in resp:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                data = json.loads(line[6:])
                for choice in data["choices"]:
                    ids = choice.get("token_ids") or []
                    tokens.extend(ids)
                    arrivals_ms.extend([(time.monotonic() - sent) * 1000] * len(ids))
                if cancel and tokens:
                    break
        if (cancel and not 0 < len(tokens) < n) or (not cancel and len(tokens) != n):
            raise RuntimeError(f"request {i}: unexpected streamed token count")
        tpot = (
            (arrivals_ms[-1] - arrivals_ms[0]) / (len(tokens) - 1)
            if len(tokens) > 1
            else None
        )
        return dict(
            id=i,
            prompt=prompt,
            requested=n,
            cancelled=cancel,
            tokens=tokens,
            sent_s=sent - start,
            arrival_ms=arrivals_ms,
            ttft_ms=arrivals_ms[0],
            tpot_ms=tpot,
        )

    with ThreadPoolExecutor(len(arrivals)) as pool:
        futures = [pool.submit(infer, i, case) for i, case in enumerate(arrivals)]
        rows = [f.result() for f in futures]
    duration = time.monotonic() - start
    rows.append(infer(len(rows), (0, 9, 3, False)))
    completed = [r for r in rows[:-1] if not r["cancelled"]]
    report = dict(
        ttft_target_ms=ttft_ms,
        tpot_target_ms=tpot_ms,
        rows=rows,
        cohort_elapsed_s=duration,
        completed_output_tok_s=sum(len(r["tokens"]) for r in completed) / duration,
        attained=sum(
            r["ttft_ms"] <= ttft_ms and r["tpot_ms"] <= tpot_ms for r in completed
        ),
        completed=len(completed),
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    if reference:
        baseline = json.loads(reference.read_text())
        if [r["tokens"] for r in rows] != [r["tokens"] for r in baseline["rows"]]:
            raise RuntimeError("streamed token IDs differ from the reference")
    print(f"{len(completed)} completed in cohort, one disconnected, tail completed")


def witness(url, output, reference):
    """Keep all twelve prefill chunks below one physical KV page."""

    def infer(i):
        body = dict(
            request_id=f"rb-witness-{i}",
            model="hetero-model",
            prompt=[40 + (i + j) % 60 for j in range(18 + i)],
            temperature=0,
            max_tokens=5,
            ignore_eos=True,
            return_token_ids=True,
            vllm_xargs={"pp_ttft_ms": 60000, "pp_tpot_ms": 10000},
        )
        req = urllib.request.Request(
            url + "/v1/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as reply:
            return json.load(reply)["choices"][0]["token_ids"]

    with ThreadPoolExecutor(12) as pool:
        rows = list(pool.map(infer, range(12)))
    if not all(len(row) == 5 for row in rows):
        raise RuntimeError("incomplete witness generation")
    output.write_text(json.dumps(rows) + "\n")
    if reference and rows != json.loads(reference.read_text()):
        raise RuntimeError("witness token IDs differ from fixed batching")
    print("12 requests completed with 60 token IDs")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:18781")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--ttft-ms", type=float, default=1000)
    p.add_argument("--tpot-ms", type=float, default=250)
    p.add_argument(
        "--witness", action="store_true", help="run the 12-request cross-batch workload"
    )
    args = p.parse_args()
    if args.witness:
        witness(args.url, args.output, args.reference)
        return
    run(args.url, args.output, args.reference, args.ttft_ms, args.tpot_ms)


if __name__ == "__main__":
    main()
