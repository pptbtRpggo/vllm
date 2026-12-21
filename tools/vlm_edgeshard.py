# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local Windows driver for two Qwen2-VL text tests. No queue commands."""

import hashlib
import io
import json
import os
import secrets
import subprocess
import sys
import tarfile
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "2baf56f7d71878f91cd414adf30ebed607cb4dcc"
DATA = "812e5d91ee77afeed4bf81b9ce4483c09699821c"
REPO = "https://github.com/MrPumpkinsss/sow-benchmark-dataset.git"
HASHES = {
    "train_600.jsonl": (
        "ed0892a24dced589001e29201679dfd188c0f31468ed07d3f020d3a6dbcdc3da"
    ),
    "eval_400.jsonl": (
        "9a244b32e99414440a7a397f6cb789aad094eb3f9e74032dbffb410d9d01ba47"
    ),
}
PAIRS = {"local": [(8, 12), (16, 24)], "pair": [(8, 12), (64, 96)]}
EQUAL = "14,14"


def git(directory, *args):
    return subprocess.check_output(["git", "-C", str(directory), *args], timeout=300)


def dataset():
    paths = [ROOT.parent / "sow-benchmark-dataset" / "mixed_v2", ROOT / "mixed_v2"]
    if os.getenv("SOW_DIR"):
        paths.insert(0, Path(os.environ["SOW_DIR"]))
    for path in paths:
        if all((path / name).is_file() for name in HASHES):
            files = {name: (path / name).read_bytes() for name in HASHES}
            break
    else:
        with tempfile.TemporaryDirectory() as directory:
            git(directory, "init", "--bare", "--quiet")
            git(directory, "fetch", "--no-tags", "--depth=1", REPO, DATA)
            files = {n: git(directory, "show", DATA + ":mixed_v2/" + n) for n in HASHES}
    for name, digest in HASHES.items():
        files[name] = files[name].replace(b"\r\n", b"\n")
        if hashlib.sha256(files[name]).hexdigest() != digest:
            raise ValueError("Unexpected SOW version: " + name)
    return files


def package():
    git(ROOT, "fetch", "--no-tags", "origin", "ysy/hetero-pp-v023")
    files = dataset()
    files["node.sh"] = (
        Path(__file__)
        .with_name("vlm_edge_node.sh")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    files["source.tar"] = git(
        ROOT,
        "-c",
        "core.autocrlf=false",
        "archive",
        "--format=tar",
        SOURCE,
        "vllm",
        "examples/online_serving/hetero_pp",
        "tools",
    )
    result = io.BytesIO()
    with tarfile.open(fileobj=result, mode="w:gz", compresslevel=3) as archive:
        for name, raw in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(raw)
            archive.addfile(entry, io.BytesIO(raw))
    return result.getvalue()


def layers(raw):
    counts = [s["layers"] for s in json.loads(raw)["stages"]]
    if (
        len(counts) != 2
        or any(type(n) is not int or n < 1 for n in counts)
        or sum(counts) != 28
    ):
        raise ValueError("Invalid 28-layer PP2 plan")
    return ",".join(map(str, counts))


def cases(mode, plan):
    pairs = PAIRS[mode]
    yield "equal", EQUAL, sorted({c for pair in pairs for c in pair})
    if plan != EQUAL:
        yield "edge", plan, [c for _, c in pairs]


def cards(info, size):
    free = []
    for line in info.splitlines():
        _, marker, tail = line.partition(b"No running processes found in NPU ")
        if marker and tail.strip(b"| ").strip() in [str(i).encode() for i in range(8)]:
            free.append(tail.strip(b"| ").strip())
    found = sorted(set(free))
    if len(found) < size:
        raise ValueError("Insufficient idle NPUs or unknown npu-smi format")
    return b",".join(found[:size]).decode()


class Experiment:
    def __init__(self, state, head, peer):
        self.targets = {"53": head, "55": peer}
        self.run = "vlm-" + secrets.token_hex(6)
        self.out = state / "outbox"
        self.out.mkdir(parents=True, exist_ok=True)
        self.work = state / self.run
        self.work.mkdir()
        self.devices = {}
        self.plans = {}
        self.unverified = []

    def publish(self, key, data):
        path = self.out / (self.run + "-" + key)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(path)

    def status(self, phase, **details):
        print(self.run, phase, details, flush=True)
        record = dict(
            run=self.run,
            source=SOURCE,
            data=DATA,
            phase=phase,
            timestamp=time.time(),
            plans=self.plans,
            npus=self.devices,
            **details,
        )
        self.publish(phase + ".json", json.dumps(record, indent=2).encode())

    def command(self, host, cmd):
        return [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ConnectTimeout=12",
            "-o",
            "ServerAliveInterval=10",
            "-o",
            "ServerAliveCountMax=2",
            self.targets[host],
            cmd,
        ]

    def remote(self, host, cmd, timeout=90, payload=b""):
        return subprocess.check_output(
            self.command(host, cmd), input=payload, timeout=timeout
        )

    def node(self, host, mode, action, args="", timeout=90):
        cmd = f"cd {self.run} && bash node.sh {action} {host} {mode} {args}"
        return self.remote(host, cmd, timeout)

    def upload(self, host, blob):
        sha = hashlib.sha256(blob).hexdigest()
        cmd = (
            f"umask 077 && mkdir {self.run} && cd {self.run} && cat > bundle.tgz && "
            f"echo '{sha}  bundle.tgz' | sha256sum -c - && "
            "tar xzf bundle.tgz && tar xf source.tar"
        )
        self.remote(host, cmd, 480, blob)

    def archive(self, host, key, paths):
        cmd = f"cd {self.run} && tar czf - {paths}"
        if paths.startswith("results/"):
            _, mode, *subdir = paths.split("/")
            path = subdir[0] if subdir else "."
            cmd = f"cd {self.run} && bash node.sh export {host} {mode} {path}"
        raw = self.remote(host, cmd, 600)
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
            if not archive.getnames():
                raise ValueError("Empty archive")
        self.publish(key + "-" + host + ".tar.gz", raw)

    @contextmanager
    def running(self, mode, action, split=EQUAL):
        procs = {}
        key = mode + "-" + action + "-" + split.replace(",", "-")
        hosts = ["53", "55"] if mode == "pair" and action != "client" else ["53"]
        stop = "stopclient" if action == "client" else "stop"
        clean = True
        try:
            for host in hosts:
                args = (
                    "" if action == "client" else self.devices[mode][host] + " " + split
                )
                cmd = f"cd {self.run} && bash node.sh {action} {host} {mode} {args}"
                log = self.work / f"{key}-{host}.log"
                with log.open("wb") as output:
                    proc = subprocess.Popen(
                        self.command(host, cmd),
                        stdin=subprocess.DEVNULL,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                    )
                    procs[host] = (proc, log)
            if action == "profile":
                deadline = time.monotonic() + 3900
                while any(proc.poll() is None for proc, _ in procs.values()):
                    if any(p.poll() not in (None, 0) for p, _ in procs.values()):
                        break
                    if time.monotonic() > deadline:
                        raise TimeoutError(key)
                    time.sleep(3)
                if any(p.poll() != 0 for p, _ in procs.values()):
                    raise RuntimeError(key + " failed")
            else:
                self.node(
                    "53",
                    mode,
                    "prepare" if action == "client" else "ready",
                    timeout=1650,
                )
                if any(p.poll() is not None for p, _ in procs.values()):
                    raise RuntimeError(key + " exited early")
            yield
        finally:
            for host, (proc, log) in procs.items():
                try:
                    self.node(host, mode, stop)
                except (OSError, subprocess.SubprocessError):
                    clean = False
                    print("Check cleanup", self.run, host, mode)
                try:
                    proc.wait(timeout=70)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
                    clean = False
                self.publish(log.name, log.read_bytes())
            if not clean:
                raise RuntimeError("Cleanup not confirmed for " + key)

    def profile(self, mode):
        hosts = ["53"] if mode == "local" else ["53", "55"]
        self.devices[mode] = {
            host: cards(self.node(host, mode, "check"), 2 if mode == "local" else 1)
            for host in hosts
        }
        self.status(mode + "-profiling")
        with self.running(mode, "profile"):
            self.plans[mode] = layers(self.node("53", mode, "plan"))
        self.status(mode + "-recommendation", layers=self.plans[mode])
        for host in hosts:
            self.archive(host, mode + "-profile", f"results/{mode}/profile-14-14")

    def bench(self, mode, label, width):
        key = f"{mode}-{label}-{width}"
        self.status(key + "-started")
        try:
            log = self.node("53", mode, "bench", f"{label} {width}", timeout=14500)
        except subprocess.CalledProcessError as exc:
            self.publish(key + "-failed.log", exc.output)
            raise
        self.publish(key + ".log", log)
        self.archive("53", key, f"client/{key}-warmup client/{key}-eval")
        totals = {line.replace(b" ", b"").strip(b"|") for line in log.splitlines()}
        ok = all(
            any(line.endswith(f"{n}/{n}/0".encode()) for line in totals)
            for n in (100, 400)
        )
        if not ok:
            self.unverified.append(key)
        self.status(key + "-recorded", counts_verified=ok)

    def execute(self):
        self.status("started")
        try:
            print("Preparing pinned vLLM and SOW files")
            blob = package()
            for host in self.targets:
                print("Deploying", host)
                self.upload(host, blob)
            self.status("uploaded", sha256=hashlib.sha256(blob).hexdigest())
            for mode in PAIRS:
                self.profile(mode)
            with self.running("local", "client"):
                for mode, plan in self.plans.items():
                    for label, split, widths in cases(mode, plan):
                        with self.running(mode, "serve", split):
                            for width in widths:
                                self.bench(mode, label, width)
                        for host in self.devices[mode]:
                            self.archive(
                                host,
                                mode + "-" + label + "-service",
                                f"results/{mode}/serve-{split.replace(',', '-')}",
                            )
            self.status(
                "needs-review" if self.unverified else "finished",
                unverified=self.unverified,
            )
        except BaseException as exc:
            self.status(
                "failed",
                error=type(exc).__name__,
                code=getattr(exc, "returncode", None),
            )
            for mode, hosts in self.devices.items():
                for host in hosts:
                    try:
                        self.archive(host, f"{mode}-diagnostics", f"results/{mode}")
                    except (OSError, subprocess.SubprocessError, tarfile.TarError):
                        print("No diagnostics", mode, host)
            raise


if __name__ == "__main__":
    root = Path(os.environ["LOCALAPPDATA"]) / "vllm-experiment-worker"
    # An OS lock is released even if the window is closed.
    import msvcrt

    root.mkdir(parents=True, exist_ok=True)
    with (root / "vlm.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise SystemExit("Another EdgeShard experiment is running") from exc
        Experiment(root, *sys.argv[1:]).execute()
