# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Start Ascend PP in existing containers, with optional EdgeShard profiling.

Run inside each already working container. No Docker, package installation,
device remapping or global Ray stop is performed. Explicit profile mode runs
the finite internal collection workload instead of an HTTP service.
"""

import argparse
import errno
import ipaddress
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from contextlib import suppress
from fractions import Fraction
from pathlib import Path

from check_cpu_gloo import (
    ROOT,
    capture,
    choose_network,
    discover_runtime,
    install_signal_handlers,
    ipv4_interfaces,
    owned_family,
    prepare_environment,
    remember_family,
    stop_process,
    write_json,
)


def argument_parser():
    parser = argparse.ArgumentParser(
        description="Ascend PP 与 EdgeShard：PP4、Gloo PP3、原生或 vNPU PP2、单卡部署"
    )
    parser.add_argument("--head", help="主端 IPv4；单机可省略")
    parser.add_argument("--peer", help="另一个节点 IPv4；单机省略")
    parser.add_argument("--middle", help="三机 Gloo PP3 的中间节点 IPv4")
    parser.add_argument(
        "--gloo-links",
        type=parse_gloo_links,
        help="PP3 两段数据链路的 IPv4，按 A、B左、B右、C 排列；三个节点地址用于管理网",
    )
    parser.add_argument("--pp-size", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument(
        "--two-plus-one",
        action="store_true",
        help="Gloo PP3 双机部署，head 两卡，peer 一卡",
    )
    parser.add_argument(
        "--transport",
        choices=("gloo", "hccl"),
        help="PP3/PP4 默认 gloo；PP2 默认 hccl。HCCL 使用原生 mp 和 910B。",
    )
    parser.add_argument(
        "--head-soc",
        type=str.lower,
        choices=("910b", "310p"),
        help="head 型号，PP3 默认 310p，其他默认 910b",
    )
    parser.add_argument("--middle-soc", type=str.lower, choices=("910b", "310p"))
    parser.add_argument(
        "--peer-soc",
        type=str.lower,
        choices=("910b", "310p"),
        default=None,
        help="末端型号；双机 PP4 Gloo 默认 310p，其他默认 910b",
    )
    parser.add_argument(
        "--model", required=True, type=Path, help="各节点同路径的完整模型"
    )
    parser.add_argument(
        "--layers", help="各 stage 层数；原 910B→310P 默认 18,18,6,6，其他组合均分"
    )
    parser.add_argument("--vnpu-fractions", type=parse_npu_core_fractions)
    parser.add_argument(
        "--simulate-hbm-bandwidth",
        help="实测 GB/s，按整卡、半卡、四分之一卡的顺序，逗号分隔",
    )
    parser.add_argument(
        "--npu-core-fractions",
        type=parse_npu_core_fractions,
        help="按 stage 设置核心比例，例如 PP2 用 1,1/2",
    )
    parser.add_argument("--python", help="已有 NPU Python，默认沿用环境探测")
    parser.add_argument("--cann-env", help="可选，本机已有 CANN set_env.sh")
    parser.add_argument(
        "--chat-template",
        help="codellama-instruct 或模板文件路径；省略时使用 tokenizer 自带模板",
    )
    parser.add_argument(
        "--devices", help="当前 runtime 的本地逻辑卡号；默认不更改可见性"
    )
    parser.add_argument("--interface", help="本机 Gloo 网卡，默认自动选择")
    parser.add_argument(
        "--node-ip", help="可选，明确本机 IP；dry-run 时可用于预览任一角色"
    )
    parser.add_argument("--ray-port", type=int, default=16379)
    parser.add_argument(
        "--master-port",
        type=int,
        default=29501,
        help="HCCL/mp 主端端口，默认 29501；两边一致",
    )
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument(
        "--startup-timeout", type=float, default=1200, help="每项启动/等节点上限秒数"
    )
    parser.add_argument(
        "--max-model-len", type=int, help="可选，普通服务沿用 vLLM 默认"
    )
    parser.add_argument(
        "--max-num-batched-tokens", type=int, help="可选，普通服务沿用 vLLM 默认"
    )
    parser.add_argument("--max-num-seqs", type=int, help="可选，普通服务沿用 vLLM 默认")
    parser.add_argument(
        "--gpu-memory-utilization", type=float, help="可选，普通服务沿用 vLLM 默认"
    )
    parser.add_argument("--block-size", type=int, help="可选，显式 KV block token 数")
    parser.add_argument(
        "--num-gpu-blocks-override", type=int, help="可选，固定 KV block 数"
    )
    parser.add_argument(
        "--async-scheduling",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="HCCL 普通服务可显式开启异步调度，默认同步",
    )
    parser.add_argument(
        "--enable-chunked-prefill",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="HCCL 普通服务可显式选择，默认开启",
    )
    parser.add_argument(
        "--model-runner-v1", action="store_true", help="HCCL 使用 V1 runner（默认）"
    )
    parser.add_argument("--seed", type=int, help="HCCL 普通服务的模型随机种子")
    parser.add_argument(
        "--expected-checkpoint-sha256",
        help="HCCL 回测使用，要求本机模型内容与指定 SHA256 一致",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="采集并生成 EdgeShard DP 推荐，不启动 API",
    )
    parser.add_argument(
        "--device-selection",
        action="store_true",
        help="与 --profile 同用，按 prefill latency 联合选卡和分层",
    )
    parser.add_argument(
        "--profile-ttft",
        type=int,
        metavar="C",
        help="按客户端并发 C 做闭环 TTFT 分层（默认 P90）",
    )
    parser.add_argument(
        "--profile-mixed",
        action="store_true",
        help="Gloo 宽批与混合批采集，预算 4096，默认每请求每步最多预填充 512 token",
    )
    parser.add_argument(
        "--profile-mixed-chunk",
        type=int,
        choices=(0, 512),
        help="混合采样的每请求预填充上限，0 表示只限制整批预算",
    )
    parser.add_argument(
        "--profile-dataset",
        type=Path,
        help="含 question 的训练 JSONL，TTFT 采样时按自然 EOS 停止",
    )
    parser.add_argument("--ttft-metric", choices=("p90", "p99", "mean"))
    parser.add_argument(
        "--profile-requests", type=int, help="TTFT 规划请求数，默认 150"
    )
    parser.add_argument(
        "--profile-closed-loop",
        metavar="C:N",
        help="采集批次耗时，并按并发 C、总请求数 N 做闭环分层",
    )
    parser.add_argument(
        "--output-tokens", type=int, help="闭环采集及规划的固定输出长度"
    )
    parser.add_argument(
        "--verify-overlap",
        action="store_true",
        help="Gloo 在线验证；head 自动发请求并检查 Stage 0/1 NPU kernel 重叠",
    )
    parser.add_argument(
        "--trace-root", type=Path, help="可选，profiling 本地结果根目录，无需共享存储"
    )
    parser.add_argument(
        "--profile-timeout",
        type=float,
        default=3600,
        help="profiling 全流程上限秒数，默认 3600",
    )
    parser.add_argument(
        "--profile-compute-timing",
        choices=("event", "host-sync"),
        help="profiling 计算计时；host-sync 为所有 stage 使用逐层同步 CPU 计时",
    )
    parser.add_argument(
        "--output", type=Path, help="全新日志目录；默认 output/hetero_pp_start_*"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="只预览，不导入 Torch/Ray 或启动服务"
    )
    return parser


def parse_npu_core_fractions(value):
    try:
        fractions = [Fraction(part.strip()) for part in value.split(",")]
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError(
            "--npu-core-fractions 需要四个（PP4）、三个、两个或一个有效比例"
        ) from None
    if len(fractions) not in (1, 2, 3, 4) or any(
        not 0 < ratio <= 1 for ratio in fractions
    ):
        raise argparse.ArgumentTypeError(
            "--npu-core-fractions 需要四个（PP4）、三个、两个或一个比例，"
            "每项满足 0 < x <= 1"
        )
    return tuple(map(str, fractions))


def _valid_sha256(value: str) -> bool:
    return len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def node_layout(args):
    """Return ordered (address, SoC, number of local stages) entries."""
    if args.two_plus_one:
        return [(args.head, args.head_soc, 2), (args.peer, args.peer_soc, 1)]
    if args.pp_size == 3:
        return [
            (args.head, args.head_soc, 1),
            (args.middle, args.middle_soc, 1),
            (args.peer, args.peer_soc, 1),
        ]
    if args.peer is None:
        return [(args.head, args.head_soc, args.pp_size)]
    return [
        (args.head, args.head_soc, args.pp_size // 2),
        (args.peer, args.peer_soc, args.pp_size // 2),
    ]


def parse_gloo_links(value):
    parts = value.split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--gloo-links 需要 A、B左、B右、C 四个 IPv4")
    try:
        return [str(ipaddress.IPv4Address(part)) for part in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def validate_options(args):
    if args.profile_closed_loop is not None:
        parts = args.profile_closed_loop.split(":")
        if len(parts) != 2 or any(
            not x.isascii() or not x.isdigit() or int(x) < 1 for x in parts
        ):
            raise ValueError("--profile-closed-loop 需要 并发数:总请求数，例如 24:96")
        if args.profile_ttft is not None or (
            args.output_tokens is not None and args.output_tokens < 1
        ):
            raise ValueError("闭环采集需要正整数输出长度，且不能与 --profile-ttft 同用")
        args.profile_closed_loop = ":".join(str(int(x)) for x in parts)
        args.profile = True
    elif args.output_tokens is not None and args.profile_ttft is None:
        raise ValueError("--output-tokens 需要 --profile-ttft 或 --profile-closed-loop")
    if args.profile_ttft is None and (
        args.ttft_metric or args.profile_requests is not None
    ):
        raise ValueError("--ttft-metric 和 --profile-requests 需要 --profile-ttft")
    if args.profile_ttft is not None:
        if any(
            v is not None and v < 1
            for v in (args.profile_ttft, args.profile_requests, args.output_tokens)
        ):
            raise ValueError("--profile-ttft 的并发数、请求数和输出长度须为正整数")
        args.profile = True
    if args.profile_mixed_chunk is not None and not args.profile_mixed:
        raise ValueError("--profile-mixed-chunk 需要 --profile-mixed")
    if args.profile_mixed and (
        not args.profile
        or args.profile_ttft is not None
        or args.profile_closed_loop
        or args.profile_dataset
        or args.transport != "gloo"
    ):
        raise ValueError("--profile-mixed 仅支持 Gloo 合成数据的普通 --profile")
    if args.device_selection and (
        not args.profile or args.profile_ttft is not None or args.profile_closed_loop
    ):
        raise ValueError("--device-selection 仅与普通 --profile 同用")
    if args.profile_dataset is not None:
        if not args.profile or args.profile_closed_loop or args.chat_template:
            raise ValueError(
                "--profile-dataset 需要 --profile 或 --profile-ttft 和模型原生模板"
            )
        args.profile_dataset = args.profile_dataset.expanduser().resolve(strict=True)
        if not args.profile_dataset.is_file():
            raise ValueError("--profile-dataset 需要 JSONL 文件")
        if args.profile_ttft is not None and args.output_tokens is None:
            args.output_tokens = 1024
    if args.vnpu_fractions:
        if (
            args.pp_size not in (2, 3, 4)
            or len(args.vnpu_fractions) != args.pp_size
            or not set(args.vnpu_fractions) <= {"1", "1/2", "1/4"}
            or all(f == "1" for f in args.vnpu_fractions)
        ):
            raise ValueError("--vnpu-fractions 按各 stage 指定 1、1/2 或 1/4")
        if args.pp_size == 3 and not (
            args.profile
            and not args.two_plus_one
            and args.head_soc == "910b"
            and (args.middle_soc or "910b") == "910b"
            and args.peer_soc == "310p"
            and tuple(args.vnpu_fractions) == ("1", "1/2", "1")
        ):
            raise ValueError("三机 vNPU 需要 910B、半卡 910B、310P 的 Gloo profiling")
        hybrid = (
            args.pp_size == 4
            and args.vnpu_fractions == ("1", "1", "1/2", "1")
            and args.npu_core_fractions == ("1", "1", "1", "1/4")
            and args.simulate_hbm_bandwidth is not None
        )
        if not hybrid and (args.pp_size == 4 or (args.pp_size == 2 and not args.peer)):
            for i in range(0, args.pp_size, 2):
                if args.vnpu_fractions[i : i + 2].count("1") == 1:
                    raise ValueError("同一台机器不能同时挂载整卡与 vNPU")
        if (args.npu_core_fractions and not hybrid) or args.transport == "hccl":
            raise ValueError("vNPU 使用 Gloo，不能在同一个 stage 叠加 CANN 限核")
        args.transport = "gloo"
        args.peer_soc = args.peer_soc or "910b"
        if args.pp_size != 3 and (args.head_soc or "910b", args.peer_soc) != (
            "910b",
            "910b",
        ):
            raise ValueError("vNPU 模板需要 910B")
    if args.simulate_hbm_bandwidth is not None:
        ratios = args.npu_core_fractions
        physical = (
            (
                (
                    args.pp_size in (2, 4)
                    and (args.head_soc or "910b") == (args.peer_soc or "910b") == "910b"
                )
                or (
                    args.pp_size == 3
                    and not args.two_plus_one
                    and args.head_soc == (args.middle_soc or "910b") == "910b"
                    and args.peer_soc == "310p"
                    and tuple(ratios or ()) == ("1", "1/2", "1")
                )
            )
            and args.transport in (None, "gloo")
            and ratios
            and set(ratios) <= {"1", "1/2", "1/4"}
            and any(f != "1" for f in ratios)
        )
        if not (args.vnpu_fractions or physical) or (
            args.profile_ttft or args.profile_closed_loop
        ):
            raise ValueError("HBM 补时需 vNPU 或 Gloo 限核，服务或普通 --profile")
        if physical:
            args.transport = "gloo"
            args.peer_soc = args.peer_soc or "910b"
        speeds = tuple(map(float, args.simulate_hbm_bandwidth.split(",")))
        if len(speeds) != 3 or not all(math.isfinite(x) and x > 0 for x in speeds):
            raise ValueError("--simulate-hbm-bandwidth 需要三个正数，单位 GB/s")
    args.transport = args.transport or ("hccl" if args.pp_size <= 2 else "gloo")
    if args.two_plus_one:
        if (
            args.pp_size != 3
            or args.transport != "gloo"
            or not args.head
            or not args.peer
            or args.middle
            or args.middle_soc
            or args.gloo_links
            or args.profile
        ):
            raise ValueError("--two-plus-one 仅用于双机 Gloo PP3 部署")
        args.head_soc = args.head_soc or "910b"
    if args.pp_size == 1 and (args.peer or args.transport != "hccl" or args.profile):
        raise ValueError("单卡仅支持本机 910B 部署")
    if args.gloo_links and (args.pp_size != 3 or args.transport != "gloo"):
        raise ValueError("--gloo-links 仅用于三机 Gloo PP3")
    if args.pp_size == 3 and not args.two_plus_one:
        if args.transport != "gloo" or not all((args.head, args.middle, args.peer)):
            raise ValueError("三机 PP3 需要 Gloo 和 --head、--middle、--peer")
        args.middle_soc = args.middle_soc or "910b"
        if args.verify_overlap:
            raise ValueError("--verify-overlap 需要 stage0/1 位于同一台机器")
    elif args.middle or args.middle_soc:
        raise ValueError("--middle 和 --middle-soc 仅用于三机 PP3")
    args.head_soc = args.head_soc or ("310p" if args.pp_size == 3 else "910b")
    quota = args.vnpu_fractions or args.simulate_hbm_bandwidth
    if args.pp_size == 2 and args.transport != "hccl" and not quota:
        raise ValueError("PP2 使用原生 HCCL")
    if (args.pp_size == 4 or args.peer) and (not args.head or not args.peer):
        raise ValueError("双机模式需要 --head 和 --peer")
    if (
        args.npu_core_fractions is not None
        and len(args.npu_core_fractions) != args.pp_size
    ):
        expected = {1: "一个", 2: "两个", 3: "三个", 4: "四个"}[args.pp_size]
        raise ValueError(f"--npu-core-fractions 需要{expected}比例，与 PP stage 数一致")
    if args.verify_overlap and (args.profile or args.transport != "gloo"):
        raise ValueError("--verify-overlap 仅用于 Gloo 在线验证")
    if (
        args.verify_overlap
        and args.max_model_len is not None
        and args.max_model_len < 392
    ):
        raise ValueError("--verify-overlap 需要至少 392 token 的模型上下文")
    if args.peer_soc is None:
        args.peer_soc = (
            "910b" if args.transport == "hccl" or args.pp_size == 3 else "310p"
        )
    if args.transport == "hccl" and (args.head_soc, args.peer_soc) != ("910b", "910b"):
        raise ValueError("HCCL 模式当前只支持 910B；310P/910B 混用请用 Gloo")
    if args.transport != "hccl" and (
        args.async_scheduling is not None
        or args.enable_chunked_prefill is not None
        or args.model_runner_v1
        or args.seed is not None
        or args.expected_checkpoint_sha256 is not None
    ):
        raise ValueError(
            "调度、runner、seed、checkpoint SHA 开关仅供 HCCL 启动入口使用"
        )
    if args.profile and (
        args.async_scheduling is True or args.enable_chunked_prefill is False
    ):
        raise ValueError("profiling 要求关闭异步调度并开启 chunked prefill")
    if args.profile and args.seed not in (None, 7):
        raise ValueError("profiling 固定使用 --seed 7")
    if args.expected_checkpoint_sha256 is not None and not _valid_sha256(
        args.expected_checkpoint_sha256
    ):
        raise ValueError("--expected-checkpoint-sha256 需要 64 位小写十六进制 SHA256")
    if args.profile_compute_timing is None:
        has_310p = "310p" in (args.head_soc, args.middle_soc, args.peer_soc)
        args.profile_compute_timing = (
            "host-sync" if args.profile and args.pp_size == 3 and has_310p else "event"
        )
    if not args.profile and args.profile_compute_timing != "event":
        raise ValueError("--profile-compute-timing 仅用于 --profile")
    if args.profile:
        args.trace_root = (
            args.trace_root or Path.home() / "vllm_hetero_pp_logs/profiles"
        )
        if not args.trace_root.is_absolute():
            raise ValueError("--trace-root 需要本地目录的绝对路径")
        if args.trace_root.exists() and not args.trace_root.is_dir():
            raise ValueError("--trace-root 不是目录")
    elif args.trace_root is not None:
        raise ValueError("--trace-root 仅用于 --profile")
    if (
        not math.isfinite(args.profile_timeout)
        or not 30 <= args.profile_timeout <= 86400
    ):
        raise ValueError("profile-timeout 需在 30..86400 秒")
    for value in (args.block_size, args.num_gpu_blocks_override):
        if value is not None and value <= 0:
            raise ValueError("KV block 参数必须为正整数")
    for name in ("head", "middle", "peer"):
        value = getattr(args, name)
        if value is None:
            continue
        address = ipaddress.IPv4Address(value)
        if address.is_loopback or address.is_multicast or address.is_unspecified:
            raise ValueError("head/peer 必须是两端互通的非回环 IPv4")
        setattr(args, name, str(address))
    if args.peer is not None and args.head == args.peer:
        raise ValueError("head 和 peer 不能相同")
    if args.middle and args.middle in (args.head, args.peer):
        raise ValueError("三机 PP3 需要三个不同的 IP")
    if (
        args.head
        and args.node_ip
        and args.node_ip not in (args.head, args.middle, args.peer)
    ):
        raise ValueError("本机 IP 必须属于配置的节点")
    coordination_port = args.master_port if args.transport == "hccl" else args.ray_port
    if (
        not 1024 <= coordination_port <= 65535
        or not 1024 <= args.api_port <= 65535
        or (args.peer is not None and coordination_port == args.api_port)
    ):
        raise ValueError("主端通信/API 端口需不同且在 1024..65535")
    if (
        not math.isfinite(args.startup_timeout)
        or not 30 <= args.startup_timeout <= 1800
    ):
        raise ValueError("startup-timeout 需在 30..1800 秒")
    capacities = (args.max_model_len, args.max_num_batched_tokens, args.max_num_seqs)
    if any(value is not None and value < 1 for value in capacities):
        raise ValueError("上下文、token budget、并发上限必须为正整数")
    if args.gpu_memory_utilization is not None and not (
        0 < args.gpu_memory_utilization < 1
    ):
        raise ValueError("gpu-memory-utilization 需在 0 和 1 之间")
    args.model = args.model.expanduser().resolve(strict=True)
    config = json.loads((args.model / "config.json").read_text())
    architecture = config.get("architectures")
    args.language_only = architecture == ["Qwen2VLForConditionalGeneration"]
    if args.language_only:
        if args.transport != "hccl" and not quota:
            raise ValueError("Qwen2-VL 当前支持原生 HCCL PP")
        text = config.get("text_config") or config
        total = text.get("num_hidden_layers", config.get("num_hidden_layers"))
    elif architecture in (["LlamaForCausalLM"], ["Qwen2ForCausalLM"]):
        total = config.get("num_hidden_layers")
    else:
        raise ValueError("当前入口只支持 LlamaForCausalLM/Qwen2ForCausalLM/Qwen2-VL")
    if type(total) is not int or total < args.pp_size:
        raise ValueError("模型 num_hidden_layers 必须为整数且至少等于 PP stage 数")
    if args.layers is None:
        if args.pp_size == 4 and (args.head_soc, args.peer_soc) == ("910b", "310p"):
            args.layers = "18,18,6,6"
        else:
            base, remainder = divmod(total, args.pp_size)
            args.layers = ",".join(
                str(base + (rank < remainder)) for rank in range(args.pp_size)
            )
    counts = args.layers.split(",")
    if len(counts) != args.pp_size or not all(
        s.isascii() and s.isdigit() and int(s) > 0 for s in counts
    ):
        expected = {1: "一个", 2: "两个", 3: "三个", 4: "四个"}[args.pp_size]
        raise ValueError(f"layers 需为{expected}正整数，与 PP stage 数一致")
    if sum(map(int, counts)) != total:
        raise ValueError("stage 层数之和必须等于模型 num_hidden_layers")


def select_network(head, peer, interfaces, route_ip, interface=None, middle=None):
    network = choose_network(head, interfaces, route_ip, interface)
    addresses = (head, middle, peer) if middle else (head, peer)
    if network["node_ip"] not in addresses:
        raise ValueError(
            "自动选择的本机地址不属于配置的节点；请核对 IP 或指定 --interface"
        )
    network["node_rank"] = addresses.index(network["node_ip"])
    return network


def resolve_chat_template(value):
    """Resolve an explicit template on the API host without guessing model identity."""
    if value is None:
        return None
    path = (
        Path(__file__).with_name("codellama_instruct.jinja")
        if value == "codellama-instruct"
        else Path(value).expanduser()
    )
    if not path.is_file() or not path.read_text(encoding="utf-8").strip():
        raise ValueError(f"对话模板文件不存在或为空：{path}")
    return str(path.resolve())


def make_launch(args, node_ip, python, environment, output=None):
    validate_options(args)
    if args.peer is None:
        args.head = args.head or node_ip
    role = "head" if node_ip == args.head else "worker"
    layout = node_layout(args)
    placement = [(ip, soc.upper()) for ip, soc, count in layout for _ in range(count)]
    per_node = next(count for ip, _, count in layout if ip == node_ip)
    plan = {
        "timeout_s": args.startup_timeout,
        "stages": [
            {"node_ip": ip, "soc": soc, "layers": int(count)}
            for (ip, soc), count in zip(placement, args.layers.split(","), strict=True)
        ],
    }
    if args.npu_core_fractions is not None:
        for stage, ratio in zip(plan["stages"], args.npu_core_fractions, strict=True):
            if ratio != "1":
                stage["npu_core_fraction"] = ratio
    if args.vnpu_fractions:
        for stage, ratio in zip(plan["stages"], args.vnpu_fractions, strict=True):
            if ratio == "1":
                continue
            stage["vnpu_fraction"] = ratio
    if args.simulate_hbm_bandwidth:
        full, half, quarter = map(float, args.simulate_hbm_bandwidth.split(","))
        for stage in plan["stages"]:
            ratio = stage.get("vnpu_fraction", stage.get("npu_core_fraction", "1"))
            if ratio != "1":
                stage["hbm_gbps"] = [full, half if ratio == "1/2" else quarter]
    if args.pp_size == 2 and args.transport == "gloo":
        plan["validation_mode"] = "gloo_pp2"
    elif args.pp_size <= 2:
        plan["validation_mode"] = f"910b_pp{args.pp_size}"
    elif args.two_plus_one:
        plan["validation_mode"] = "gloo_two_plus_one"
    elif args.pp_size == 3:
        plan["validation_mode"] = "gloo_pp3"
        if args.gloo_links:
            plan["gloo_links"] = args.gloo_links
    elif (args.head_soc, args.peer_soc) != ("910b", "310p"):
        plan["validation_mode"] = (
            "910b_only" if args.head_soc == args.peer_soc == "910b" else "explicit"
        )
    if args.transport == "hccl":
        return make_native_launch(args, node_ip, python, environment, plan, role)
    updates = {
        "VLLM_HOST_IP": node_ip,
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_HETERO_PP_PLAN": json.dumps(plan),
        "RAY_ADDRESS": f"{args.head}:{args.ray_port}",
    }
    for key in ("ASCEND_RT_VISIBLE_DEVICES", "GLOO_SOCKET_IFNAME"):
        if key in environment:
            updates[key] = environment[key]
    ray = [
        python,
        "-m",
        "ray.scripts.scripts",
        "start",
        "--num-cpus=4",
        "--num-gpus=0",
        f'--resources={{"NPU":{per_node}}}',
        "--object-store-memory=268435456",
        "--disable-usage-stats",
        # Ray CLI's default 10002..19999 worker range includes our GCS port.
        # Explicit zeros let workers bind OS-selected ports on both nodes.
        "--min-worker-port=0",
        "--max-worker-port=0",
        f"--node-ip-address={node_ip}",
    ]
    if role == "head":
        ray += ["--head", f"--port={args.ray_port}", "--include-dashboard=false"]
    else:
        ray += [f"--address={args.head}:{args.ray_port}"]
    serve = None
    if role == "head":
        serve = [
            python,
            "-m",
            "vllm.distributed.hetero_pp.serve",
            "--model",
            str(args.model),
            "--served-model-name",
            "hetero-model",
            "--pipeline-parallel-size",
            str(args.pp_size),
            "--tensor-parallel-size",
            "1",
            "--dtype",
            "float16",
            "--enforce-eager",
            "--no-async-scheduling",
            "--enable-chunked-prefill",
            "--no-enable-prefix-caching",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.api_port),
        ]
        if args.vnpu_fractions or args.language_only:
            serve.append("--language-model-only")
        # Omitted options must reach vLLM as omitted, so model/platform defaults
        # remain authoritative instead of duplicating them in this launcher.
        options = {
            name: getattr(args, name)
            for name in (
                "max_model_len",
                "max_num_batched_tokens",
                "max_num_seqs",
                "gpu_memory_utilization",
            )
        }
        if args.verify_overlap:
            updates["VLLM_HETERO_PP_VERIFY_OVERLAP"] = "1"
            options.update(max_num_batched_tokens=128, max_num_seqs=4)
            trace_root = (output or args.output or ROOT / "output/preview").absolute()
            serve += [
                "--profiler-config",
                json.dumps(
                    {
                        "profiler": "torch",
                        "torch_profiler_dir": str(trace_root / "overlap_traces"),
                        "torch_profiler_with_stack": False,
                        "ignore_frontend": True,
                    }
                ),
            ]
        for name, value in options.items():
            if value is not None:
                serve += ["--" + name.replace("_", "-"), str(value)]
        template = resolve_chat_template(args.chat_template)
        if template:
            serve += ["--chat-template", template]
        if args.block_size is not None:
            serve += ["--block-size", str(args.block_size)]
        if args.num_gpu_blocks_override is not None:
            serve += ["--num-gpu-blocks-override", str(args.num_gpu_blocks_override)]
    profile_command, profile_environment = profile_head_command(args, role)
    if profile_command:
        profile_environment["PROFILE_SERVE_ARGV"] = json.dumps(serve[3:])
        serve = None
    return dict(
        transport="gloo",
        role=role,
        plan=plan,
        environment=updates,
        ray_command=ray,
        serve_command=serve,
        profile_command=profile_command,
        profile_environment=profile_environment,
    )


_PROFILE_OPTIONS = (
    ("max_model_len", 512, "PROFILE_MAX_MODEL_LEN"),
    ("max_num_batched_tokens", None, "PROFILE_MAX_NUM_BATCHED_TOKENS"),
    ("max_num_seqs", None, "PROFILE_MAX_NUM_SEQS"),
    ("gpu_memory_utilization", 0.8, "PROFILE_GPU_MEMORY_UTILIZATION"),
    ("block_size", 128, "PROFILE_BLOCK_SIZE"),
    ("num_gpu_blocks_override", None, "PROFILE_NUM_GPU_BLOCKS"),
)


def profile_head_command(args, role):
    if not args.profile or (role != "head" and args.transport != "hccl"):
        return None, {}
    environment = {
        "MODEL": str(args.model),
        "TRACE_ROOT": str(args.trace_root),
        "PROFILE_COMPUTE_TIMING": args.profile_compute_timing,
        "PROFILE_TRANSPORT": args.transport,
        "PROFILE_NNODES": str(len(node_layout(args))),
        "PROFILE_PP_SIZE": str(args.pp_size),
        "PROFILE_DEVICE_SELECTION": "1" if args.device_selection else "0",
    }
    environment.update(
        {
            key: str(getattr(args, name) or default or "")
            for name, default, key in _PROFILE_OPTIONS
        }
    )
    if args.vnpu_fractions:
        environment["PROFILE_VNPU"] = "1"
    elif args.simulate_hbm_bandwidth and args.language_only:
        environment["PROFILE_LANGUAGE_ONLY"] = "1"
    if args.profile_dataset is not None:
        environment["PROFILE_DATASET"] = str(args.profile_dataset)
    if args.profile_mixed:
        environment["PROFILE_MIXED"] = "1"
        if args.profile_mixed_chunk is not None:
            environment["PROFILE_MIXED_CHUNK"] = str(args.profile_mixed_chunk)
    if args.profile_ttft is not None:
        environment["PROFILE_TTFT_CONCURRENCY"] = str(args.profile_ttft)
        environment["PROFILE_TTFT_METRIC"] = args.ttft_metric or "p90"
        environment["PROFILE_TTFT_REQUESTS"] = str(args.profile_requests or 150)
        environment["PROFILE_OUTPUT_TOKENS"] = str(args.output_tokens or 1)
    if args.profile_closed_loop is not None:
        environment["PROFILE_CLOSED_LOOP"] = args.profile_closed_loop
        environment["PROFILE_OUTPUT_TOKENS"] = str(args.output_tokens or 1)
    return ["bash", str(Path(__file__).with_name("profile_edgeshard.sh"))], environment


def make_native_launch(args, node_ip, python, environment, plan, role):
    """Use native MP/HCCL with optional worker-local quotas and profiling."""
    updates = {
        "VLLM_HOST_IP": node_ip,
        "HCCL_IF_IP": node_ip,
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_PP_LAYER_PARTITION": args.layers,
        "VLLM_HETERO_PP_PLAN": json.dumps(plan),
        "HETERO_PP_RUN_MODE": "profile" if args.profile else "serve",
    }
    interface = args.interface or environment.get("GLOO_SOCKET_IFNAME")
    if interface:
        updates.update(GLOO_SOCKET_IFNAME=interface, TP_SOCKET_IFNAME=interface)
    if "ASCEND_RT_VISIBLE_DEVICES" in environment:
        updates["ASCEND_RT_VISIBLE_DEVICES"] = environment["ASCEND_RT_VISIBLE_DEVICES"]
    command = [
        python,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(args.model),
        "--served-model-name",
        "hetero-model",
        "--distributed-executor-backend",
        "mp",
        "--tensor-parallel-size",
        "1",
        "--pipeline-parallel-size",
        str(args.pp_size),
        "--nnodes",
        "2" if args.peer else "1",
        "--node-rank",
        "0" if role == "head" else "1",
        "--master-addr",
        args.head,
        "--master-port",
        str(args.master_port),
        "--dtype",
        "float16",
        "--enforce-eager",
        "--async-scheduling" if args.async_scheduling else "--no-async-scheduling",
        "--no-enable-chunked-prefill"
        if args.enable_chunked_prefill is False
        else "--enable-chunked-prefill",
        "--no-enable-prefix-caching",
        "--worker-cls",
        "vllm.distributed.hetero_pp.native_worker.Native910BWorker",
    ]
    peer_profile_command = [*command, "--headless", "--seed", "7"]
    if args.seed is not None:
        command += ["--seed", str(args.seed)]
    if role == "head":
        # The peer checks this API for a bounded startup, then remains attached
        # to its own headless worker process. Health is not inference validation.
        command += ["--host", "0.0.0.0", "--port", str(args.api_port)]
        template = resolve_chat_template(args.chat_template)
        if template:
            command += ["--chat-template", template]
    elif role == "worker":
        command.append("--headless")
    for name, default, _ in _PROFILE_OPTIONS:
        value = getattr(args, name)
        option = "--" + name.replace("_", "-")
        if value is not None:
            command += [option, str(value)]
        if default is not None:
            peer_profile_command += [
                option,
                str(value if value is not None else default),
            ]
    profile_command, profile_environment = profile_head_command(args, role)
    if args.profile:
        updates["HETERO_PP_PROFILE_COMPUTE_TIMING"] = args.profile_compute_timing
        profile_environment.update(
            PROFILE_MASTER_ADDR=args.head,
            PROFILE_MASTER_PORT=str(args.master_port),
            PROFILE_SERVE_ARGV=json.dumps(command[4:]),
        )
        if role == "worker":
            profile_command += ["--native-profile-peer", *peer_profile_command]
    return dict(
        transport="hccl",
        role=role,
        plan=plan,
        environment=updates,
        unset_environment=[
            "HETERO_PP_RUN_MODE",
            "HETERO_PP_CHECKPOINT_SHA256",
            "HETERO_PP_PROFILE_COMPUTE_TIMING",
            "VLLM_HETERO_PP_PLAN",
            "VLLM_PP_STAGE_TRACE",
            "VLLM_PP_TRACE_SESSION",
            "VLLM_PP_COMPUTE_MODEL",
            "VLLM_PP_COMPUTE_TIMING",
            "VLLM_PP_COMM_TIMING",
            "RAY_ADDRESS",
            "VLLM_USE_V2_MODEL_RUNNER",
        ],
        ray_command=None,
        serve_command=None if args.profile else command,
        profile_command=profile_command,
        profile_environment=profile_environment,
    )


def profile_foreground(command, environment, log, timeout):
    """Stream finite profiling output; interrupt only this owned child tree."""
    with log.open("w") as writer, log.open() as reader:
        process = subprocess.Popen(
            command,
            env=environment,
            stdout=writer,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        family = owned_family(process.pid)
        deadline = time.monotonic() + timeout
        try:
            while process.poll() is None:
                remember_family(family, process.pid)
                print(reader.read(), end="", flush=True)
                if time.monotonic() >= deadline:
                    raise TimeoutError("profiling 超过时间上限；仅清理本轮子进程")
                time.sleep(0.2)
            print(reader.read(), end="", flush=True)
            return process.returncode
        except BaseException:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGINT)
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=30)
            stop_process(process, family)
            raise


def run_overlap_verifier(python, environment, output, port):
    verifier = Path(__file__).with_name("verify_overlap.py")
    receipt = output / "overlap_verification.json"
    print("开始采集 Stage 0/1 的 NPU 批次重叠……", flush=True)
    try:
        result, text = capture(
            [python, str(verifier), "--port", str(port), "--output", str(output)],
            environment,
            600,
        )
    except subprocess.TimeoutExpired:
        result, text = 2, "重叠验证超过 600 秒\n"
    if not receipt.exists():
        result = 2
        write_json(receipt, {"status": "inconclusive", "reason": text.strip()})
    (output / "overlap_verification.log").write_text(text)
    print(text, end="", flush=True)
    return result


def serve_foreground(
    command,
    environment,
    log,
    startup_timeout,
    api_port,
    *,
    health_host="127.0.0.1",
    headless=False,
    verify_overlap=False,
):
    """Supervise a local server/worker until exit, bounding API readiness waits."""
    with log.open("w") as writer, log.open() as reader:
        process = subprocess.Popen(
            command,
            env=environment,
            stdout=writer,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        family = owned_family(process.pid)
        deadline = time.monotonic() + startup_timeout
        ready = False
        next_check = 0
        http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            while process.poll() is None:
                remember_family(family, process.pid)
                print(reader.read(), end="", flush=True)
                if not ready and time.monotonic() >= next_check:
                    try:
                        with http.open(
                            f"http://{health_host}:{api_port}/health", timeout=1
                        ) as response:
                            ready = response.status == 200
                    except (OSError, urllib.error.URLError):
                        pass
                    next_check = time.monotonic() + 1
                    if ready:
                        write_json(
                            log.parent
                            / ("head_api_ready.json" if headless else "api_ready.json"),
                            {
                                "health_http_status": 200,
                                "model_inference_validated": False,
                            },
                        )
                        print(
                            "head API 已就绪；本端原生 worker 持续运行。"
                            if headless
                            else "API 已就绪；请发请求核对结果。Ctrl+C 停止本端服务。",
                            flush=True,
                        )
                        if verify_overlap:
                            result = run_overlap_verifier(
                                command[0], environment, log.parent, api_port
                            )
                            if process.poll() is not None:
                                raise RuntimeError("重叠验证期间 API 异常退出")
                            os.killpg(process.pid, signal.SIGINT)
                            api_rc = process.wait(timeout=30)
                            print(reader.read(), end="", flush=True)
                            write_json(
                                log.parent / "server_exit.json",
                                {
                                    "returncode": api_rc,
                                    "overlap_verification_returncode": result,
                                    "ray_left_running": True,
                                },
                            )
                            return result
                if not ready and time.monotonic() >= deadline:
                    raise TimeoutError(f"模型 API 启动超时；见 {log.name}")
                time.sleep(0.2)
            print(reader.read(), end="", flush=True)
            if process.returncode == 0 and not ready:
                raise RuntimeError(f"API 未就绪即退出；见 {log.name}")
            return process.returncode
        except BaseException:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGINT)
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=30)
            stop_process(process, family)
            raise


def start_services(args, launch, environment, output, python):
    """Start native MP or join Ray before serving, preserving startup failures."""
    environment = dict(environment)
    environment.pop("VLLM_HETERO_PP_VERIFY_OVERLAP", None)
    for name in launch.get("unset_environment", []):
        environment.pop(name, None)
    environment = dict(environment, **launch["environment"])
    if launch["transport"] == "hccl":
        headless = launch["role"] == "worker"
        if args.profile:
            profile_env = dict(environment, **launch["profile_environment"])
            profile_env.update(PY=python, PLAN=str(output / "plan.json"))
            log = output / "profile.log"
            print(f"启动 HCCL EdgeShard，角色={launch['role']}；日志 {log}", flush=True)
            rc = profile_foreground(
                launch["profile_command"], profile_env, log, args.profile_timeout
            )
            write_json(
                output / "profile_exit.json",
                {
                    "returncode": rc,
                    "transport": "hccl",
                    "role": launch["role"],
                    "profile_and_planning_completed": rc == 0 and not headless,
                },
            )
            return rc if rc >= 0 else 128 - rc
        log = output / ("worker.log" if headless else "api.log")
        print(f"启动原生 HCCL/mp，角色={launch['role']}；日志 {log}", flush=True)
        rc = serve_foreground(
            launch["serve_command"],
            environment,
            log,
            args.startup_timeout,
            args.api_port,
            health_host=args.head if headless else "127.0.0.1",
            headless=headless,
        )
        write_json(
            output / "server_exit.json",
            {
                "returncode": rc,
                "transport": "hccl",
                "role": launch["role"],
                "model_inference_validated": False,
                "ray_started": False,
            },
        )
        return rc if rc >= 0 else 128 - rc
    rc, text = capture(launch["ray_command"], environment, args.startup_timeout)
    (output / "ray_start.log").write_text(text)
    if rc:
        raise RuntimeError(
            f"Ray 启动失败（exit={rc}）；不会停止现有 Ray；见 ray_start.log"
        )
    write_json(
        output / "ray_started.json",
        {
            "role": launch["role"],
            "model_inference_validated": False,
            "ray_left_running": True,
        },
    )
    if launch["role"] == "worker":
        print(
            "peer 已加入 Ray；本端不启动 API/采集，请在 head 端查看日志。", flush=True
        )
        print("Ray 保持运行；这不是模型推理通过回执。", flush=True)
        return 0
    required = {ip: count for ip, _, count in node_layout(args)}
    print(f"head Ray 已启动，等待各节点 NPU：{required}", flush=True)
    code = """
import json, sys, time
import ray
address, required_json, seconds = sys.argv[1:]
required = json.loads(required_json)
ray.init(address=address)
try:
    deadline = time.monotonic() + float(seconds)
    while True:
        nodes = {n['NodeManagerAddress']: n for n in ray.nodes() if n['Alive']}
        if all(ip in nodes and nodes[ip]['Resources'].get('NPU', 0) >= count
               for ip, count in required.items()):
            print(json.dumps({'ready_nodes': list(required)}))
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f'等待节点 NPU 资源超时：{required}')
        time.sleep(1)
finally:
    ray.shutdown()
"""
    command = [
        python,
        "-c",
        code,
        environment["RAY_ADDRESS"],
        json.dumps(required),
        str(max(1, args.startup_timeout - 20)),
    ]
    rc, text = capture(command, environment, args.startup_timeout)
    (output / "cluster_wait.log").write_text(text)
    if rc:
        raise RuntimeError("Ray 集群未就绪；不启动模型，见 cluster_wait.log")
    if args.profile:
        profile_env = dict(
            environment,
            **launch["profile_environment"],
            PY=python,
            PLAN=str(output / "plan.json"),
        )
        print(
            "Ray 已就绪，开始本地采集并自动回收 peer 记录；"
            f"日志 {output / 'profile.log'}",
            flush=True,
        )
        rc = profile_foreground(
            launch["profile_command"],
            profile_env,
            output / "profile.log",
            args.profile_timeout,
        )
        write_json(
            output / "profile_exit.json",
            {
                "returncode": rc,
                "profile_and_planning_completed": rc == 0,
                "measured_performance_improvement": False,
                "trace_off_validation_required": True,
                "ray_left_running": True,
            },
        )
        return rc if rc >= 0 else 128 - rc
    print(
        f"开始加载模型；API http://127.0.0.1:{args.api_port}；"
        f"日志 {output / 'api.log'}",
        flush=True,
    )
    rc = serve_foreground(
        launch["serve_command"],
        environment,
        output / "api.log",
        args.startup_timeout,
        args.api_port,
        **({"verify_overlap": True} if args.verify_overlap else {}),
    )
    if not args.verify_overlap:
        write_json(
            output / "server_exit.json",
            {
                "returncode": rc,
                "model_inference_validated": False,
                "ray_left_running": True,
            },
        )
    return rc if rc >= 0 else 128 - rc


def check_startup_port(address, port, service):
    """Permit restart after a closed connection, while detecting live listeners."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        # Skip reusable TIME_WAIT sockets, but never join an active SO_REUSEPORT
        # listener (vLLM's HTTP server enables that option).
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((address, port))
        except OSError as error:
            if error.errno != errno.EADDRINUSE:
                raise
            raise OSError(
                error.errno,
                f"{service} 预检无法绑定 {address}:{port}；"
                f"在 head 宿主机查看：ss -ltnp 'sport = :{port}'",
            ) from error


def main(argv=None):
    parser = argument_parser()
    args = parser.parse_args(argv)
    try:
        validate_options(args)
        if args.dry_run and (args.node_ip or args.head):
            node_ip = args.node_ip or args.head
            network = {"node_ip": node_ip, "interface": args.interface}
        elif args.peer is None:
            interface = args.interface or os.environ.get("GLOO_SOCKET_IFNAME")
            interfaces = ipv4_interfaces()
            address = args.head or args.node_ip
            if not address:
                address = next(
                    (
                        ip
                        for name, addresses in interfaces.items()
                        if name != "lo" and interface in (None, name)
                        for ip in addresses
                        if not ipaddress.IPv4Address(ip).is_loopback
                    ),
                    None,
                )
            if not address:
                raise ValueError("找不到本机非回环 IPv4，请指定 --head/--interface")
            network = choose_network(address, interfaces, address, interface)
            node_ip = network["node_ip"]
            if node_ip != address:
                raise ValueError("--head/--node-ip 必须属于本机所选网卡")
        else:
            interfaces = ipv4_interfaces()
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
                port = args.master_port if args.transport == "hccl" else args.ray_port
                route.connect((args.head, port))
                route_ip = args.node_ip or route.getsockname()[0]
            network = select_network(
                args.head,
                args.peer,
                interfaces,
                route_ip,
                args.interface or os.environ.get("GLOO_SOCKET_IFNAME"),
                args.middle,
            )
            node_ip = network["node_ip"]
            if args.node_ip and node_ip != args.node_ip:
                raise ValueError("--node-ip 不属于本机所选网卡")
        if args.peer is None:
            args.head = node_ip
        if node_ip == args.head and not args.profile:
            resolve_chat_template(args.chat_template)
        local_soc, local_devices = next(
            (soc, count) for ip, soc, count in node_layout(args) if ip == node_ip
        )
        env = prepare_environment(
            ROOT, os.environ, args.devices, device_count=local_devices
        )
        if network["interface"]:
            env["GLOO_SOCKET_IFNAME"] = network["interface"]
        if args.dry_run:
            launch = make_launch(args, node_ip, args.python or sys.executable, env)
            print(
                json.dumps(dict(launch, network=network), ensure_ascii=False, indent=2)
            )
            return 0
    except (OSError, ValueError) as error:
        parser.error(str(error))
    output = (
        (
            args.output
            or ROOT
            / "output"
            / (
                "hetero_pp_start_"
                + time.strftime("%Y%m%d_%H%M%S_")
                + uuid.uuid4().hex[:8]
            )
        )
        .expanduser()
        .absolute()
    )
    output.mkdir(parents=True, exist_ok=False)
    print(f"本机日志目录：{output}", flush=True)
    try:
        if node_ip == args.head:
            if args.peer:
                if args.transport == "hccl":
                    check_startup_port(node_ip, args.master_port, "HCCL master")
                else:
                    check_startup_port(node_ip, args.ray_port, "Ray GCS")
            if not args.profile:
                host = "0.0.0.0" if args.transport == "hccl" else "127.0.0.1"
                check_startup_port(host, args.api_port, "vLLM API")
        python, env, inventory = discover_runtime(
            args,
            output,
            time.monotonic() + args.startup_timeout,
            local_devices,
        )
        expected = local_soc.upper()
        if inventory["soc"] != expected:
            raise ValueError(
                f"本机应为 {expected}，实际是 {inventory['soc']}；"
                "请核对节点 IP 和对应的 SoC 参数"
            )
        env["GLOO_SOCKET_IFNAME"] = network["interface"]
        launch = make_launch(args, node_ip, python, env, output)
        write_json(output / "local_preflight.json", dict(inventory, network=network))
        write_json(output / "plan.json", launch["plan"])
        if args.transport == "hccl":
            print("校验本机模型文件内容，用于 PP rank 启动比对……", flush=True)
            helper = ROOT / "vllm/distributed/hetero_pp/checkpoint_identity.py"
            rc, result = capture(
                [python, "-S", str(helper), str(args.model)], env, args.startup_timeout
            )
            digest = result.strip()
            if rc or not _valid_sha256(digest):
                raise ValueError(f"模型文件校验失败：{result.strip()}")
            expected_digest = args.expected_checkpoint_sha256
            if expected_digest is not None and digest != expected_digest:
                raise ValueError(
                    "本机 checkpoint 与回测引用的模型内容不同："
                    f"实际 {digest}，要求 {expected_digest}"
                )
            launch["environment"]["HETERO_PP_CHECKPOINT_SHA256"] = digest
        write_json(output / "launch.json", launch)
        print(
            f"本机 {expected}，角色={launch['role']}，网卡={network['interface']}",
            flush=True,
        )
        return start_services(args, launch, env, output, python)
    except BaseException as error:
        write_json(
            output / "failure.json", {"type": type(error).__name__, "error": str(error)}
        )
        print(
            f"启动未完成：{error}\n仅管理本轮子进程，已有 Ray 不变。日志：{output}",
            file=sys.stderr,
        )
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == "__main__":
    install_signal_handlers()
    sys.exit(main())
