# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare a live vLLM deployment against a completed finite TTFT benchmark."""

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import aiohttp

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from examples.online_serving.hetero_pp.select_measured_ttft import total_ns
from examples.online_serving.hetero_pp.ttft_lower_bound import TTFTLowerBound


def workload_key(model, prompts, concurrency):
    if not model or not prompts or type(concurrency) is not int or concurrency < 1:
        raise ValueError("model, prompts and positive concurrency required")
    inputs = []
    identities = set()
    for spec in prompts:
        ids, length = spec["ids"], spec["output"]
        identity = json.dumps(spec["source"], sort_keys=True, allow_nan=False)
        if (
            identity in identities
            or type(length) is not int
            or length < 1
            or not isinstance(ids, list)
            or not ids
            or any(type(i) is not int or i < 0 for i in ids)
        ):
            raise ValueError("invalid request tokens, length or duplicate source")
        identities.add(identity)
        inputs.append([identity, ids, length])
    definition = [1, model, concurrency, inputs]
    return hashlib.sha256(json.dumps(definition, allow_nan=False).encode()).hexdigest()


def full_sum(rows, prompts, c):
    if [r["source"] for r in rows] != [p["source"] for p in prompts]:
        raise ValueError("request identities or order differ")
    lengths = [
        SimpleNamespace(prompt=len(p["ids"]), output=p["output"]) for p in prompts
    ]
    return total_ns(rows, lengths, len(prompts), concurrency=c)


def load_reference(directory, model, prompts, concurrency):
    raw_receipt = (directory / "receipt.json").read_bytes()
    receipt = json.loads(raw_receipt)
    if receipt["status"] != "complete":
        raise ValueError("incumbent must be a complete workload")
    if receipt["workload_sha256"] != workload_key(model, prompts, concurrency):
        raise ValueError("incumbent workload differs")
    raw = (directory / "requests.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt["raw_sha256"]:
        raise ValueError("incumbent request SHA mismatch")
    total = full_sum(json.loads(raw), prompts, concurrency)
    if receipt["sum_ns"] != total:
        raise ValueError("incumbent sum differs from its raw requests")
    return dict(sum_ns=total, receipt_sha256=hashlib.sha256(raw_receipt).hexdigest())


async def measure(
    directory,
    session,
    url,
    model,
    prompts,
    concurrency,
    reference=None,
    *,
    shadow=False,
):
    fingerprint = workload_key(model, prompts, concurrency)
    directory.mkdir(parents=True, exist_ok=False)
    state = TTFTLowerBound(len(prompts))
    origin = perf_counter_ns()
    rows = []
    certificate = None

    def check(t):
        nonlocal certificate
        lower = state.lower_bound_ns(t)
        if reference and certificate is None and lower > reference["sum_ns"]:
            certificate = dict(
                at_ns=t,
                lower_bound_ns=lower,
                incumbent_sum_ns=reference["sum_ns"],
                issued=state.sent_requests,
                first_tokens=state.first_tokens,
            )

    async def worker():
        while state.sent_requests < len(prompts):
            i = state.sent_requests
            spec = prompts[i]
            length = spec["output"]
            body = dict(
                model=model,
                prompt=spec["ids"],
                min_tokens=length,
                max_tokens=length,
                ignore_eos=True,
                temperature=0,
                return_token_ids=True,
                stream=True,
                stream_options={"include_usage": True},
            )
            a = perf_counter_ns() - origin
            check(a)
            if certificate and not shadow:
                return
            state.sent(i, a)
            first = reason = usage = None
            tokens = []
            done = False
            async with session.post(url, json=body) as response:
                response.raise_for_status()
                async for line in response.content:
                    if not line.startswith(b"data:"):
                        continue
                    t = perf_counter_ns() - origin
                    payload = line[5:].strip()
                    if done:
                        raise ValueError("data after terminal SSE marker")
                    if payload == b"[DONE]":
                        done = True
                        continue
                    event = json.loads(payload)
                    usage = event.get("usage") or usage
                    for choice in event["choices"]:
                        new = choice.get("token_ids") or []
                        if new and first is None:
                            first = t
                            state.first(i, t)
                            check(t)
                        tokens.extend(new)
                        reason = choice.get("finish_reason") or reason
            d = perf_counter_ns() - origin
            if not (
                done
                and reason == "length"
                and first is not None
                and a <= first <= d
                and usage
                and usage["prompt_tokens"] == len(spec["ids"])
                and len(tokens) == usage["completion_tokens"] == length
            ):
                raise ValueError(f"incomplete or unexpected output for request {i}")
            rows.append(
                dict(
                    i=i,
                    source=spec["source"],
                    input_tokens=len(spec["ids"]),
                    a=a / 1e6,
                    f=first / 1e6,
                    d=d / 1e6,
                    tokens=tokens,
                )
            )
            check(d)

    tasks = [
        asyncio.create_task(worker()) for _ in range(min(concurrency, len(prompts)))
    ]
    failure = None
    try:
        await asyncio.gather(*tasks)
    except BaseException as exc:
        failure = exc
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    rows.sort(key=lambda r: r["i"])
    raw = json.dumps(rows, allow_nan=False).encode()
    (directory / "requests.json").write_bytes(raw)
    info = dict(
        workload_sha256=fingerprint,
        raw_sha256=hashlib.sha256(raw).hexdigest(),
        sent_requests=state.sent_requests,
        completed_responses=len(rows),
        planned_requests=len(prompts),
        concurrency=concurrency,
        model=model,
        reference=reference,
        certificate=certificate,
        shadow=shadow,
    )
    try:
        if failure is not None:
            raise failure
        if len(rows) != state.sent_requests or len(rows) != state.first_tokens:
            raise ValueError("in-flight requests failed to drain")
        if len(rows) == len(prompts):
            total = full_sum(rows, prompts, concurrency)
            if certificate and total < certificate["lower_bound_ns"]:
                raise ValueError("measured total fell below its prefix bound")
            info.update(
                status="complete", sum_ns=total, mean_ttft_ms=total / (len(rows) * 1e6)
            )
        elif certificate is not None:
            info["status"] = "excluded_on_ttft"
        else:
            raise ValueError("missing requests without a strict exclusion")
    except BaseException as exc:
        info.update(status="failed", error=repr(exc))
        (directory / "failure.json").write_text(json.dumps(info, indent=2))
        raise
    (directory / "receipt.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    return info


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="OpenAI completions URL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--workload", required=True, type=Path)
    parser.add_argument("--concurrency", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--incumbent", type=Path, help="Directory of a complete run")
    parser.add_argument(
        "--shadow",
        action="store_true",
        help="Record the first exclusion but send the full workload to verify it",
    )
    parser.add_argument("--request-timeout", type=int, default=180)
    args = parser.parse_args()
    if args.request_timeout <= 0:
        parser.error("positive request timeout required")
    prompts = json.loads(args.workload.read_bytes())
    reference = (
        load_reference(args.incumbent, args.model, prompts, args.concurrency)
        if args.incumbent
        else None
    )
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=args.request_timeout),
        connector=aiohttp.TCPConnector(limit=args.concurrency + 2),
    ) as session:
        result = await measure(
            args.output,
            session,
            args.url,
            args.model,
            prompts,
            args.concurrency,
            reference,
            shadow=args.shadow,
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    asyncio.run(main())
