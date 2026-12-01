# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve the online API's batch limits without loading weights or starting workers."""

import json
import os
import sys

from vllm.distributed.pp_memory import (
    minimum_fixed_blocks,
    validate_fixed_block_capacity,
)
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.openai.cli_args import make_arg_parser
from vllm.usage.usage_lib import UsageContext
from vllm.utils.argparse_utils import FlexibleArgumentParser


def serving_limits(transport: str, argv: list[str]) -> tuple[int, int]:
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(argv)
    if args.model_tag is not None:
        args.model = args.model_tag
    if transport == "gloo":
        from vllm.distributed.hetero_pp.serve import configure_executor

        configure_executor(args)
    config = AsyncEngineArgs.from_cli_args(args).create_engine_config(
        usage_context=UsageContext.OPENAI_API_SERVER, headless=args.headless
    )
    return (
        config.scheduler_config.max_num_batched_tokens,
        config.scheduler_config.max_num_seqs,
    )


def profile_blocks(
    length: int, block_size: int, seqs: int, override: str | None
) -> int:
    if override:
        count = int(override)
    else:
        count = max(64, minimum_fixed_blocks(block_size, length, seqs))
    validate_fixed_block_capacity(count, block_size, length, seqs)
    return count


def main() -> None:
    transport, length, block_size, *standalone_argv = sys.argv[1:]
    argv = os.environ.get("PROFILE_SERVE_ARGV")
    tokens, seqs = serving_limits(
        transport, json.loads(argv) if argv else standalone_argv
    )
    blocks = profile_blocks(
        int(length), int(block_size), seqs, os.environ.get("PROFILE_NUM_GPU_BLOCKS")
    )
    print(f"PP_BATCH_LIMITS {tokens} {seqs} {blocks}")


if __name__ == "__main__":
    main()
