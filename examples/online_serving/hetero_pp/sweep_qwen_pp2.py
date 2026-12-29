# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sweep Qwen2.5-7B PP2 on two hosts using the project's GSM8K EvalScope client."""

from __future__ import annotations

import argparse
import csv
import errno
import fcntl
import hashlib
import ipaddress
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import closing, contextmanager, suppress
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONCURRENCY = (12, 96)
METRICS = ("mean_ms", "p50_ms", "p90_ms", "p99_ms")
SERVING_DEFAULTS = {
    "api_port": 8000,
    "master_port": 29501,
    "max_num_batched_tokens": None,
    "max_num_seqs": None,
    "max_model_len": None,
    "gpu_memory_utilization": None,
    "npu_core_fractions": None,
    "block_size": None,
    "num_gpu_blocks_override": None,
}


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=["head", "peer", "plan"])
    p.add_argument("--head", type=ipaddress.IPv4Address, help="head 的完整 IPv4")
    p.add_argument("--peer", type=ipaddress.IPv4Address, help="peer 的完整 IPv4")
    p.add_argument("--model", type=Path, help="本机的 Qwen2.5-7B 模型目录")
    p.add_argument("--devices", default="0", help="本机一张卡的宿主机设备号")
    p.add_argument("--image", help="本机镜像，默认沿用部署脚本")
    p.add_argument("--interface", help="本机网卡，默认沿用部署脚本")
    p.add_argument("--control-port", type=int, default=29601)
    p.add_argument("--startup-timeout", type=int, default=1200)
    p.add_argument("--bench-timeout", type=int, default=7200)
    p.add_argument(
        "--out",
        type=Path,
        default=Path.home() / "vllm_hetero_pp_logs" / "qwen_pp2_sweep",
    )
    p.add_argument("--client", help="head 上运行中的 EvalScope 容器名，默认自动识别")
    p.add_argument("--number", type=int, default=150)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--allow-eos", action="store_true", help="允许在输出上限前结束")
    p.add_argument("--warmup-12", type=int, default=0)
    p.add_argument("--warmup-96", type=int, default=0)
    p.add_argument(
        "--skip",
        nargs="+",
        default=[],
        metavar="SPLIT[@C]",
        help="手测已完成，例 14,14 或 20,8@12",
    )
    p.add_argument(
        "--import-result",
        action="append",
        default=[],
        metavar="SPLIT@C=DIR",
        help="导入同配置的旧 EvalScope 单档报告目录",
    )
    for name in SERVING_DEFAULTS:
        kind = {"npu_core_fractions": str, "gpu_memory_utilization": float}.get(
            name, int
        )
        p.add_argument(
            "--" + name.replace("_", "-"), default=argparse.SUPPRESS, type=kind
        )
    args = p.parse_args(argv)
    args.explicit_serving = SERVING_DEFAULTS.keys() & vars(args).keys()
    for name, default in SERVING_DEFAULTS.items():
        vars(args).setdefault(name, default)
    if args.role != "plan" and (
        not args.head or not args.peer or args.head == args.peer or not args.model
    ):
        p.error("两机各一卡需填写不同的 --head、--peer IPv4 和本机 --model")
    if args.model:
        args.model = args.model.expanduser().resolve()
    if not (
        args.devices.isascii()
        and args.devices.isdecimal()
        and (args.devices == "0" or not args.devices.startswith("0"))
    ):
        p.error("--devices 只填本机一张卡的设备号")
    if (
        args.number < 96
        or min(args.max_tokens, args.bench_timeout, args.startup_timeout) < 1
    ):
        p.error("--number 至少 96；输出长度和超时必须为正")
    for c in CONCURRENCY:
        warm = getattr(args, f"warmup_{c}")
        if warm != 0 and warm < c:
            p.error(f"--warmup-{c} 为 0 或至少 {c}")
    if not 1024 <= args.control_port <= 65535:
        p.error("控制端口需在 1024 至 65535 之间")
    return args


def serving(args):
    return {name: getattr(args, name) for name in SERVING_DEFAULTS}


def launch_argv(args, config, left, name, log_dir):
    if (
        set(config) != set(SERVING_DEFAULTS)
        or type(left) is not int
        or not 1 <= left <= 27
    ):
        raise ValueError("无效 PP2 服务配置或层数")
    if args.role == "peer":
        for key in args.explicit_serving:
            if getattr(args, key) != config[key]:
                raise ValueError(f"peer 参数 {key} 与 head 的 {config[key]} 不一致")
    ports = [args.control_port, config["api_port"], config["master_port"]]
    if len(set(ports)) != 3 or any(not 1024 <= p <= 65535 for p in ports):
        raise ValueError("控制、API 和 HCCL 主端口必须不同且在 1024 至 65535 之间")
    cmd = [
        "bash",
        str(HERE / "start_hetero_pp_docker.sh"),
        "--pp-size",
        "2",
        "--transport",
        "hccl",
        "--head",
        str(args.head),
        "--peer",
        str(args.peer),
        "--model",
        str(args.model),
        "--devices",
        args.devices,
        "--layers",
        f"{left},{28 - left}",
        "--name",
        name,
        "--log-dir",
        str(log_dir),
        "--startup-timeout",
        str(args.startup_timeout),
    ]
    for key, value in {
        **config,
        "image": args.image,
        "interface": args.interface,
    }.items():
        if value is not None:
            # Values from the head are individual option values, never further flags.
            if not str(value) or str(value).startswith("-"):
                raise ValueError(f"{key} 取值无效")
            cmd += ["--" + key.replace("_", "-"), str(value)]
    return cmd


def points(specs):
    result = set()
    for spec in specs:
        split, sep, level = spec.partition("@")
        first, _, second = split.partition(",")
        if (
            not first.isdecimal()
            or not second.isdecimal()
            or (sep and level not in ("12", "96"))
        ):
            raise ValueError(f"无效测点 {spec}，示例 14,14 或 20,8@12")
        left, right = int(first), int(second)
        if min(left, right) < 1 or left + right != 28:
            raise ValueError(f"切分 {spec} 的两端均须至少一层，合计 28 层")
        levels = (int(level),) if sep else CONCURRENCY
        result.update((left, c) for c in levels)
    return result


def pending(finished):
    todo = []
    for left in range(1, 28):
        missing = [c for c in CONCURRENCY if (left, c) not in finished]
        if missing:
            todo.append((left, missing))
    return todo


def ttft(folder, concurrency, number):
    """Read the native EvalScope summary, including versions reporting seconds."""

    def load(name):
        return json.loads((folder / name).read_text())

    def field(row, *names):
        for name in names:
            if name in row:
                return row[name]
        raise ValueError(f"{folder} 缺少字段 {names[0]}")

    def milliseconds(row, *names):
        for name in names:
            if name in row:
                value = float(row[name]) * (1000 if name.endswith("(s)") else 1)
                if math.isfinite(value) and value >= 0:
                    return value
        raise ValueError(f"{folder} 缺少有效 TTFT 或时间单位")

    summary = {k.lower(): v for k, v in load("benchmark_summary.json").items()}
    counts = (
        field(summary, "concurrency", "number of concurrency"),
        field(summary, "total requests"),
        field(summary, "success requests", "succeed requests"),
        field(summary, "failed requests"),
    )
    if tuple(map(int, counts)) != (concurrency, number, number, 0):
        raise ValueError(f"{folder} 的并发、总数、成功数、失败数为 {counts}")
    result = {
        "mean_ms": milliseconds(
            summary, "avg ttft (ms)", "average time to first token (s)", "avg ttft (s)"
        )
    }
    for row in load("benchmark_percentile.json"):
        level = str(field(row, "Percentiles", "Percentile")).rstrip("%")
        if level in ("50", "90", "99"):
            result[f"p{level}_ms"] = milliseconds(row, "TTFT (ms)", "TTFT (s)")
    if set(result) != set(METRICS):
        raise ValueError(f"{folder} 缺少 P50/P90/P99 TTFT")
    return result


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def write_summary(out, records, skipped):
    path = out / "summary.csv"
    with path.with_suffix(".tmp").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("head_layers", "peer_layers", "parallel", "status", *METRICS, "report")
        )
        for left in range(1, 28):
            for c in CONCURRENCY:
                row = records.get((left, c), {})
                status = row.get("status", "pending")
                if (left, c) in skipped and status not in ("measured", "imported"):
                    status = "skipped"
                writer.writerow(
                    (
                        left,
                        28 - left,
                        c,
                        status,
                        *(row.get(k, "") for k in METRICS),
                        row.get("report", ""),
                    )
                )
    os.replace(path.with_suffix(".tmp"), path)


def report_dir(root):
    paths = list(root.rglob("benchmark_summary.json"))
    if len(paths) != 1:
        raise ValueError(f"{root} 预期一份 EvalScope 最终报告，找到 {len(paths)} 份")
    return paths[0].parent


def print_best(records):
    for c in CONCURRENCY:
        rows = {
            left: row
            for (left, parallel), row in records.items()
            if parallel == c and row["status"] in ("imported", "measured")
        }
        best = []
        for label, key in (("mean", "mean_ms"), ("P90", "p90_ms"), ("P99", "p99_ms")):
            if rows:
                value = min(row[key] for row in rows.values())
                splits = "/".join(
                    f"{left},{28 - left}"
                    for left in sorted(rows)
                    if rows[left][key] == value
                )
                best.append(f"{label} {splits} ({value:g} ms)")
        winners = "，".join(best) or "无"
        print(f"并发 {c} 已收录实测 {len(rows)}/27，最低值 {winners}")


def check_import_settings(folder, args, concurrency):
    path = folder / "benchmark_args.json"
    if not path.is_file():
        return
    saved = json.loads(path.read_text())
    expected = dict(
        max_tokens=args.max_tokens,
        warmup_num=getattr(args, f"warmup_{concurrency}"),
        seed=42,
        temperature=0,
        stream=True,
        dataset="openqa",
        open_loop=False,
        dataset_offset=0,
    )
    if "extra_args" in saved:
        overrides = saved["extra_args"] or {}
        if isinstance(overrides, str):
            overrides = json.loads(overrides)
        saved.update(overrides)
        expected["ignore_eos"] = not args.allow_eos
        saved.setdefault("ignore_eos", False)
    for key, value in expected.items():
        if key in saved and saved[key] != value:
            raise ValueError(f"{path} 压测参数 {key}={saved[key]!r}，本轮为 {value!r}")


class Book:
    """Persist each concurrency as soon as its own EvalScope report is complete."""

    def __init__(self, args, preview=False):
        self.out = args.out.expanduser().resolve()
        self.preview = preview
        self.path = self.out / "state.json"
        data = (HERE / "data/gsm8k/test.jsonl").read_bytes()
        settings = {
            "serving": serving(args),
            "number": args.number,
            "max_tokens": args.max_tokens,
            "allow_eos": args.allow_eos,
            "warmup_12": args.warmup_12,
            "warmup_96": args.warmup_96,
            "seed": 42,
            "dataset_sha256": hashlib.sha256(data).hexdigest(),
        }
        self.state = {"settings": settings, "records": {}, "skip": []}
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
            if self.state["settings"] != settings:
                raise ValueError(
                    "原结果目录的服务或压测参数不同；新配置请指定新的 --out"
                )
        self.skipped = points(self.state["skip"]) | points(args.skip)
        self.records = {
            next(iter(points([key]))): value
            for key, value in self.state["records"].items()
        }
        for (left, c), row in list(self.records.items()):
            if row["status"] == "running":
                try:
                    folder = report_dir(Path(row["report"]))
                    metrics = ttft(folder, c, args.number)
                except (OSError, ValueError):
                    continue
                self.records[left, c] = dict(
                    status="measured", report=str(folder), **metrics
                )
        for spec in args.import_result:
            point, sep, source = spec.partition("=")
            if not sep or "@" not in point:
                raise ValueError("--import-result 格式为 20,8@12=/报告目录")
            left, c = next(iter(points([point])))
            folder = report_dir(Path(source).expanduser().resolve())
            for key, old in self.records.items():
                if key != (left, c) and old.get("report") == str(folder):
                    raise ValueError(
                        f"{folder} 已经用于 {key[0]},{28 - key[0]}@{key[1]}"
                    )
            check_import_settings(folder, args, c)
            metrics = ttft(folder, c, args.number)
            row = self.records.get((left, c), {})
            if row.get("status") in ("imported", "measured"):
                if row["report"] != str(folder) or any(
                    row[k] != v for k, v in metrics.items()
                ):
                    raise ValueError(f"{point} 已登记了另一份测量结果")
            else:
                self.records[left, c] = dict(
                    status="imported", report=str(folder), **metrics
                )
        self.flush()

    def flush(self):
        if self.preview:
            return
        self.out.mkdir(parents=True, exist_ok=True)
        self.state["skip"] = [
            f"{left},{28 - left}@{c}" for left, c in sorted(self.skipped)
        ]
        self.state["records"] = {
            f"{left},{28 - left}@{c}": row for (left, c), row in self.records.items()
        }
        save(self.path, self.state)
        write_summary(self.out, self.records, self.skipped)

    def todo(self):
        done = {
            p
            for p, r in self.records.items()
            if r["status"] in ("measured", "imported")
        }
        return pending(done | self.skipped)

    def record(self, left, c, status, metrics, report):
        self.records[left, c] = dict(status=status, report=str(report), **metrics)
        self.flush()


def identify(args):
    model = args.model.expanduser().resolve()
    config = json.loads((model / "config.json").read_text())
    if config.get("model_type") != "qwen2" or config.get("num_hidden_layers") != 28:
        raise ValueError(f"{model} 需要 28 层 Qwen2.5-7B checkpoint")
    return {
        "model": str(model),
        "devices": args.devices,
        "interface": args.interface,
        "image": args.image or os.environ.get("IMAGE") or os.environ.get("IMAGE_910B"),
        "config_sha256": hashlib.sha256(
            json.dumps(config, sort_keys=True).encode()
        ).hexdigest(),
    }


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True, timeout=45).strip()


class Service:
    def __init__(self, args, config, left):
        self.name = f"qwen-pp2-{args.role}-{uuid.uuid4().hex}"
        self.left = left
        self.ready = False
        self.marker = "api_ready.json" if args.role == "head" else "head_api_ready.json"
        parent = args.out.expanduser().resolve() / "services"
        parent.mkdir(parents=True, exist_ok=True)
        self.folder = Path(tempfile.mkdtemp(prefix=f"{left}-{28 - left}-", dir=parent))
        cmd = launch_argv(args, config, left, self.name, self.folder)
        print(f"{args.role} 启动 {left},{28 - left}，日志 {self.folder}", flush=True)
        with (self.folder / "launch.log").open("w") as log:
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def status(self):
        if self.proc.poll() is not None:
            return f"启动进程退出 {self.proc.returncode}，见 {self.folder}/launch.log"
        if not self.ready:
            marker = next(self.folder.glob(f"hetero_pp_*/start/{self.marker}"), None)
            if marker is not None:
                plan = json.loads((marker.parent / "plan.json").read_text())
                if [s["layers"] for s in plan["stages"]] != [self.left, 28 - self.left]:
                    return f"实际启动的分层不符，见 {marker.parent}/plan.json"
                self.ready = True
        return "ready" if self.ready else "starting"

    def stop(self):
        # The launcher execs docker run --rm. Stop only this invocation's container.
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        match = ("ps", "-aq", "--no-trunc", "--filter", f"name=^/{self.name}$")
        container = docker(*match)
        if container:
            try:
                docker("stop", "-t", "12", container)
            except subprocess.CalledProcessError:
                if docker(*match):  # --rm may already have completed.
                    raise
        deadline = time.monotonic() + 20
        while docker(*match):
            if time.monotonic() >= deadline:
                raise RuntimeError(f"本轮容器 {self.name} 尚未退出，已停止遍历")
            time.sleep(0.5)


def send(stream, msg):
    stream.write(json.dumps(msg).encode() + b"\n")
    stream.flush()


def receive(stream):
    line = stream.readline(16384)
    if not line:
        return None
    if not line.endswith(b"\n"):
        raise ValueError("控制消息过长或不完整")
    return json.loads(line)


def rpc(stream, op, **values):
    send(stream, {"op": op, **values})
    reply = receive(stream)
    if reply is None or "ok" not in reply:
        raise ConnectionError(f"peer {op} 未完成：{reply}")
    return reply["ok"]


def serve_peer(stream, args, factory=Service):
    service = None
    try:
        while (request := receive(stream)) is not None:
            op = request["op"]
            if op == "identify":
                reply = identify(args)
            elif op == "start" and service is None:
                try:
                    service = factory(args, request["config"], request["left"])
                except (OSError, ValueError) as error:
                    send(stream, {"error": str(error)})
                    continue
                reply = "started"
            elif op == "status" and service is not None:
                reply = service.status()
            elif op == "stop":
                if service is not None:
                    service.stop()
                    service = None
                reply = "stopped"
            elif op == "quit" and service is None:
                send(stream, {"ok": "bye"})
                return
            else:
                raise ValueError(f"peer 不接受当前状态下的操作 {op}")
            send(stream, {"ok": reply})
    finally:
        if service is not None:
            service.stop()


@contextmanager
def control(args):
    address = (str(args.head), args.control_port)
    deadline = time.monotonic() + args.startup_timeout
    if args.role == "head":
        with socket.create_server(address, backlog=1) as server:
            print(
                f"等待 peer {args.peer} 连接 {args.head}:{args.control_port}",
                flush=True,
            )
            while True:
                server.settimeout(max(0.1, deadline - time.monotonic()))
                conn, source = server.accept()
                if source[0] == str(args.peer):
                    break
                conn.close()
                if time.monotonic() >= deadline:
                    raise TimeoutError("等待指定 peer 超时")
    else:
        print(f"连接 head {args.head}:{args.control_port}", flush=True)
        while True:
            try:
                conn = socket.create_connection(
                    address, timeout=4, source_address=(str(args.peer), 0)
                )
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(2)
    with conn:
        conn.settimeout(180)
        with conn.makefile("rwb") as stream:
            yield stream


# Closing docker exec's stdin also cancels the CLI and its EvalScope children
# inside the existing client container. Keep the interactive client itself alive.
CLIENT_WATCH = """
import os, select, signal, subprocess, sys
p = subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL, start_new_session=True)
try:
    while p.poll() is None:
        if select.select([0], [], [], 1)[0] and not os.read(0, 1):
            break
finally:
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
sys.exit(p.returncode)
"""


class EvalScope:
    def __init__(self, args):
        self.args = args
        self.name = args.client
        if not self.name:
            candidates = [
                n
                for n in docker("ps", "--format", "{{.Names}}").splitlines()
                if n.startswith("evalscope-client")
            ]
            if len(candidates) != 1:
                raise ValueError("请用 --client 指定 head 上运行中的 EvalScope 容器名")
            self.name = candidates[0]
        info = json.loads(docker("inspect", "--type", "container", self.name))[0]
        if not info["State"]["Running"] or info["HostConfig"]["NetworkMode"] != "host":
            raise ValueError("请使用 head 上运行中的 host 网络 EvalScope 客户端容器")
        mount = next(
            (
                m
                for m in info["Mounts"]
                if m["Destination"] == "/results" and m["Type"] == "bind" and m["RW"]
            ),
            None,
        )
        if not mount:
            raise ValueError("EvalScope 容器需有可写的 /results 宿主机绑定目录")
        self.version = docker(
            "exec",
            self.name,
            "python",
            "-c",
            "from importlib.metadata import version; print(version('evalscope'))",
        )
        self.root = Path(tempfile.mkdtemp(dir=mount["Source"], prefix="qwen-pp2-"))
        self.inside = Path("/results") / self.root.name
        shutil.copyfile(HERE / "benchmark_gsm8k.sh", self.root / "benchmark.sh")
        data = self.root / "data/gsm8k"
        data.mkdir(parents=True)
        shutil.copyfile(HERE / "data/gsm8k/test.jsonl", data / "test.jsonl")
        docker(
            "exec", self.name, "test", "-r", str(self.inside / "data/gsm8k/test.jsonl")
        )
        help_text = docker("exec", self.name, "evalscope", "perf", "--help")
        needed = ["--warmup-num", "--parallel", "--number", "--outputs-dir", "--stream"]
        if not args.allow_eos:
            needed += ["--min-tokens", "--extra-args"]
        if any(flag not in help_text for flag in needed):
            raise ValueError(f"EvalScope {self.version} 缺少本次压测需要的 perf 参数")

    def path(self, left, c):
        return self.root / f"cut_{left}_{28 - left}_c{c}"

    def run(self, left, c, path, check):
        a = self.args
        cmd = [
            "docker",
            "exec",
            "-i",
            self.name,
            "python",
            "-c",
            CLIENT_WATCH,
            "bash",
            str(self.inside / "benchmark.sh"),
            "--url",
            f"http://127.0.0.1:{a.api_port}",
            "--parallel",
            str(c),
            "--number",
            str(a.number),
            "--warmup-num",
            str(getattr(a, f"warmup_{c}")),
            "--max-tokens",
            str(a.max_tokens),
            "--output-dir",
            str(self.inside / path.name),
        ]
        if not a.allow_eos:
            cmd.append("--fixed-output")
        log = path.with_suffix(".log")
        print(f"EvalScope {left},{28 - left} 并发 {c}，实时日志 {log}", flush=True)
        with log.open("w") as stream:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                deadline = time.monotonic() + a.bench_timeout
                while proc.poll() is None:
                    check()
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"压测超时，见 {log}")
                    with suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=3)
            finally:
                proc.stdin.close()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired as error:
                    proc.kill()
                    proc.wait(timeout=5)
                    raise RuntimeError(
                        f"EvalScope 执行退出未获确认，已停止遍历，见 {log}"
                    ) from error
        if proc.returncode:
            raise ValueError(f"EvalScope 退出码 {proc.returncode}，见 {log}")
        return report_dir(path)


class ServiceFailure(RuntimeError):
    pass


def wait_for_ports(args):
    # Match the launcher's actual bind, including the wildcard HTTP listener.
    deadline = time.monotonic() + min(90, args.startup_timeout)
    for address in (("0.0.0.0", args.api_port), (str(args.head), args.master_port)):
        while True:
            try:
                with closing(socket.socket()) as probe:
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    probe.bind(address)
                break
            except OSError as error:
                if error.errno != errno.EADDRINUSE:
                    raise
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"head 无法绑定 {address[0]}:{address[1]}，"
                        f"查看监听：ss -ltnp 'sport = :{address[1]}'"
                    ) from error
                time.sleep(1)


def measure(args, book, client, stream, factory=Service):
    config = serving(args)
    for left, levels in book.todo():
        wait_for_ports(args)
        local = factory(args, config, left)
        try:
            rpc(stream, "start", left=left, config=config)

            def ready(service=local):
                states = [service.status(), rpc(stream, "status")]
                for state in states:
                    if state not in ("ready", "starting"):
                        raise ServiceFailure(state)
                return states == ["ready", "ready"]

            until = time.monotonic() + args.startup_timeout
            while not ready():
                if time.monotonic() >= until:
                    raise ServiceFailure(f"等待两端服务就绪超时，见 {local.folder}")
                time.sleep(2)
            for c in levels:
                path = client.path(left, c)
                book.record(left, c, "running", {}, path)
                try:
                    folder = client.run(left, c, path, ready)
                    metrics = ttft(folder, c, args.number)
                    book.record(left, c, "measured", metrics, folder)
                    print(f"{left},{28 - left} C{c} TTFT (ms) {metrics}", flush=True)
                except (ValueError, FileNotFoundError, TimeoutError) as error:
                    if isinstance(error, TimeoutError) and not ready():
                        raise ServiceFailure("服务已停止") from error
                    book.record(left, c, "failed", {"error": str(error)}, path)
                    print(
                        f"{left},{28 - left} C{c} 失败：{error}",
                        file=sys.stderr,
                        flush=True,
                    )
        except ServiceFailure as error:
            print(f"{left},{28 - left} 部署失败：{error}", file=sys.stderr, flush=True)
            for c in levels:
                row = book.records.get((left, c), {})
                if row.get("status") != "measured":
                    book.record(
                        left,
                        c,
                        "failed",
                        {"error": str(error)},
                        row.get("report", str(local.folder)),
                    )
        finally:
            try:
                rpc(stream, "stop")
            finally:
                local.stop()


def main(argv=None):
    args = parse(argv)
    if args.role == "plan":
        for left, levels in Book(args, preview=True).todo():
            print(f"{left},{28 - left}  并发 {' '.join(map(str, levels))}")
        return 0
    local = identify(args)
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / f".{args.role}.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.role == "peer":
            with control(args) as stream:
                serve_peer(stream, args)
            return 0
        book = Book(args)
        if not book.todo():
            print(f"没有待测点，见 {out / 'summary.csv'}", flush=True)
            print_best(book.records)
            return 0
        client = EvalScope(args)
        with control(args) as stream:
            peer = rpc(stream, "identify")
            if peer["config_sha256"] != local["config_sha256"]:
                raise ValueError("两端 Qwen 模型 config.json 不一致")
            identity = dict(
                head=str(args.head),
                peer=str(args.peer),
                nodes=[local, peer],
                evalscope=client.version,
            )
            if book.state.get("environment", identity) != identity:
                raise ValueError("两端环境或 EvalScope 版本变了，请使用新 --out")
            book.state["environment"] = identity
            book.flush()
            measure(args, book, client, stream)
            rpc(stream, "quit")
        print(f"TTFT 汇总 {out / 'summary.csv'}", flush=True)
        print_best(book.records)
        return int(bool(book.todo()))


if __name__ == "__main__":
    # Let Ctrl+C and the usual service-stop signals unwind both local and peer cleanup.
    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"遍历未完成：{exc}")
