# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Drive fixed token prompts against an existing PP server and check exact outputs."""

import argparse
import concurrent.futures
import json
import urllib.request
from pathlib import Path


def post(url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else b""
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as reply:
        return reply.read()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="hetero-model")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--prompt-tokens", type=int, default=126)
    p.add_argument("--output-tokens", type=int, default=8)
    p.add_argument("--requests", type=int, default=6)
    args = p.parse_args()

    def infer(i):
        prompt = [40 + (i + j) % 60 for j in range(args.prompt_tokens)]
        body = dict(
            model=args.model,
            prompt=prompt,
            temperature=0,
            max_tokens=args.output_tokens,
            ignore_eos=True,
            return_token_ids=True,
        )
        result = json.loads(post(args.url + "/v1/completions", body))
        tokens = result["choices"][0]["token_ids"]
        if len(tokens) != args.output_tokens:
            raise ValueError("incomplete model output")
        return tokens

    if args.profile:
        post(args.url + "/start_profile")
    try:
        with concurrent.futures.ThreadPoolExecutor(args.requests) as executor:
            tokens = list(executor.map(infer, range(args.requests)))
    finally:
        if args.profile:
            post(args.url + "/stop_profile")
    args.output.write_text(json.dumps(tokens) + "\n")
    if args.reference and tokens != json.loads(args.reference.read_text()):
        raise SystemExit("KV paging output differs from the reference token IDs")
    print(f"{len(tokens)} complete outputs, {sum(map(len, tokens))} tokens")


if __name__ == "__main__":
    main()
