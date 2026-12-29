# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed Qwen2-VL and CodeLlama experiments for local or installed Windows use."""

import argparse
import hashlib
import io
import json
import os
import re
import random
import secrets
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from itertools import product
from pathlib import Path

if __package__:
    from .run_experiment_queue import lock_worker
else:
    from run_experiment_queue import lock_worker

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "4640839f3975e935d1e3b2eddf5de58252c0f65f"
DATA = "812e5d91ee77afeed4bf81b9ce4483c09699821c"
ENTRY = "examples/online_serving/hetero_pp"
TREES = [
    b"9adf6a6137ce7f193af127cdb233ffea2d0258a8",
    b"16d525ce8afa4d2909a0ca56cc4667976d14e02c",
]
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
DEFAULT_CORES = "1/7,1/14"
CORE_PAIRS = (DEFAULT_CORES, "1/4,1/14", "1/6,1/14")
CANN_PP4 = "1,1,1/2,1/4"
HYBRID_CORES = "1,1,1,1/4"
HYBRID_HBM = [1233.8, 1118.1, 1233.8]
PP4_CORES = {"hccl": "1,1,1/4,1/8", "gloo": "1,1,1/3,1/6"}
PP3_HOSTS = ("55", "53", "63")
PP3_CORES = "1,1/6,1"
PP3_CHAT = (
    "{% if messages[0]['role'] != 'system' %}"
    "{{ '<|im_start|>system\\nYou are a helpful assistant.<|im_end|>\\n' }}"
    "{% endif %}{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content']"
    " + '<|im_end|>\\n' }}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)
PP3_LINKS = ["192.168.23.29", "192.168.23.28", "192.168.24.25", "192.168.24.35"]
# Shared PP2/PP4 input lengths, including the longest original tokenization.
PP2_INPUT_8192 = "bcd2887966ecfa17540131ba0a550bae2bcb5f6bc72c8edbdba3c46e16e8ccc3"
PP4_INPUT_8192 = "68bc100add212716bb934d855e4b73d541aa84151ca951a312b7f4a83b249f59"
PP4_TEXT_8192 = "384293789faef56310400d6a98a71fedbafea809086f23a8bd086148ac767e07"
PP4_INPUT_128 = "99897aaa129122c3410aed6ec0dc03417289feb49614f900428f32fca0acc4fe"
PP4_INPUT = "ca1b540dc48207dcd2d88019615b1e33eded306b060d2e99695afda87df3b235"
SAMPLE_SHA = "a5144ae3562c1b0ff1351bb5c2c68002b392a69b49e375dbc5e77fd7b9e21bb8"


def eval_lines(source):
    """Read evaluation rows only from the pinned SOW source."""
    with tarfile.open(fileobj=io.BytesIO(source), mode="r:") as archive:
        path = f"{ENTRY}/data/mixed_v2/eval_400.jsonl"
        raw = archive.extractfile(path).read()
    if hashlib.sha256(raw).hexdigest() != HASHES["eval_400.jsonl"]:
        raise ValueError("Wrong 400-row source")
    return raw.splitlines()


def validate_eval_indices(indices):
    if (
        not isinstance(indices, list)
        or len(indices) != 150
        or any(type(i) is not int or not 0 <= i < 400 for i in indices)
        or len(set(indices)) != 150
    ):
        raise ValueError("Expected 150 distinct zero-based SOW evaluation indices")


def sample_150(source, indices=None):
    """Replay an ordered selection or use the original stratified sample."""
    lines = eval_lines(source)
    rows = [json.loads(line) for line in lines]
    if indices is not None:
        validate_eval_indices(indices)
        return (
            b"".join(lines[i] + b"\n" for i in indices),
            [rows[i]["id"] for i in indices],
        )
    rng = random.Random(42)
    chosen = []
    for name, count in (
        ("cnn_dailymail", 38),
        ("gsm8k", 38),
        ("pubmed", 37),
        ("sharegpt_v3", 37),
    ):
        pool = [i for i, row in enumerate(rows) if row["source"] == name]
        if len(pool) != 100:
            raise ValueError("Unexpected source size")
        chosen.extend(rng.sample(pool, count))
    chosen.sort()
    data = b"".join(lines[i] + b"\n" for i in chosen)
    ids = [rows[i]["id"] for i in chosen]
    if len(set(ids)) != 150 or hashlib.sha256(data).hexdigest() != SAMPLE_SHA:
        raise ValueError("Fixed sample mismatch")
    return data, ids


def console_lines(text):
    """Remove ANSI color/cursor codes and split carriage-return progress bars."""
    first, *parts = text.split("\x1b[")
    return (first + "".join(p.lstrip("0123456789;?")[1:] for p in parts)).splitlines()


def clean_tail(text):
    """Bound the private heartbeat and omit credential-bearing lines."""
    sensitive = (
        "authorization",
        "password",
        "apikey",
        "api-key",
        "api_key",
        "bearer ",
        "@",
    )
    return "\n".join(
        line
        for line in console_lines(text)[-12:]
        if line.strip() and not any(key in line.lower() for key in sensitive)
    )[-1024:]


def benchmark_progress(text, expected):
    """Keep a progress bar distinct from EvalScope's final success count."""
    latest = None
    for line in reversed(console_lines(text)):
        # EvalScope table cells use either ASCII or Unicode vertical rules.
        cell = line.replace("│", "|").strip(" \t|").rsplit("|", 1)[-1]
        fields = [part.strip() for part in cell.split("/")]
        if (
            len(fields) == 3
            and fields[0] == str(expected)
            and all(x.isdecimal() and len(x) <= 3 for x in fields[1:])
        ):
            ok, failed = map(int, fields[1:])
            if ok + failed == expected:
                return dict(
                    source="summary", completed=expected, success=ok, failed=failed
                )
        if latest is None and "%" in line:
            for token in line.replace("|", " ").split():
                count, _, total = token.partition("/")
                if (
                    total == str(expected)
                    and count.isdecimal()
                    and len(count) <= 3
                    and int(count) <= expected
                ):
                    latest = dict(source="progress_bar", completed=int(count))
                    break
    return latest


def git(directory, *args):
    return subprocess.check_output(["git", "-C", str(directory), *args], timeout=300)


def validate_data(source):
    with tarfile.open(fileobj=io.BytesIO(source), mode="r:") as archive:
        for name, digest in HASHES.items():
            member = archive.extractfile(f"{ENTRY}/data/mixed_v2/{name}")
            if member is None or hashlib.sha256(member.read()).hexdigest() != digest:
                raise ValueError("Unexpected SOW version: " + name)


def package(step=None):
    if step:
        step.status("source")
    # A shallow checkout can lack the merge parent. Its trees must still match.
    ref = SOURCE
    if subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "-e", SOURCE + "^{commit}"],
        stderr=subprocess.DEVNULL,
        timeout=30,
    ).returncode:
        ref = git(ROOT, "rev-parse", "HEAD").decode().strip()
        trees = git(ROOT, "rev-parse", f"{ref}:vllm", f"{ref}:{ENTRY}").splitlines()
        if trees != TREES:
            raise ValueError("Unexpected vLLM version. Update the worker checkout.")
    if step:
        step.status("packing")
    files = {}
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
        ref,
        "vllm",
        ENTRY,
    )
    validate_data(files["source.tar"])
    if "eval_400.jsonl" in HASHES:
        files["eval_150.jsonl"], ids = sample_150(files["source.tar"])
        files["sample_ids.json"] = json.dumps(ids).encode()
    return pack_files(files)


def pack_files(files):
    result = io.BytesIO()
    with tarfile.open(fileobj=result, mode="w:gz", compresslevel=3) as archive:
        for name, raw in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(raw)
            archive.addfile(entry, io.BytesIO(raw))
    return result.getvalue()


def extended_rows(raw, counts=None, *, tokens=False, shared_qwen=False):
    """Add records measured in 64-token units or exact Qwen2 text tokens."""
    lines = raw.splitlines()
    if counts is None:
        counts = [32] * len(lines)
    result = []
    for line, count in zip(lines, counts, strict=True):
        if not count:
            result.append(line.decode("utf-8"))
            continue
        row = json.loads(line)
        records = []
        # Qwen2 splits decimal digits individually. Pad the numeric station
        # identifiers evenly, preserving the record values and question.
        n, tail = divmod(count, 64) if tokens else (count, 0)
        if not n:
            # A short numeric header separated from the original question.
            # A lone newline merges with the Qwen chat template's newline.
            # The list marker adds one token on the pinned shared inputs.
            if shared_qwen and tail == 1:
                records.append("- ")
            else:
                records.append("0" * (tail - 1) + "\n")
        zeros, remainder = divmod(tail, n or 1)
        for i in range(n):
            width = 3 + zeros + int(i < remainder)
            key = hashlib.sha256(f"{row['id']}:{i}".encode()).digest()
            numbers = [
                100 + int.from_bytes(key[j : j + 2], "big") % 900
                for j in range(0, 16, 2)
            ]
            station, count, zone, interval, *readings, archive = numbers
            low, mid, high = sorted(readings)
            records.append(
                f"Station {station:0{width}d} recorded {count} samples in zone {zone} "
                f"during interval {interval}. The minimum reading was {low} "
                f"units, the median was {mid} units and the peak was {high} "
                f"units. The station sent the report to archive {archive}.\n"
            )
        # Do not retain stale token counts or hashes from the original JSONL.
        entry = {k: row[k] for k in ("id", "source", "split")}
        entry["question"] = "".join(records) + row["question"]
        result.append(json.dumps(entry, ensure_ascii=False, sort_keys=True))
    return ("\n".join(result) + "\n").encode()


PAIR_PORTS = {
    1: (18087, 29687),
    2: (18187, 29787),
    3: (18287, 29887),
    4: (18387, 29987),
}


def length_trial_source(raw, chunk):
    """Set the same prefill cap in both native MP commands in a private copy."""
    entries = source_entries(raw)
    key = f"{ENTRY}/start_hetero_pp.py"
    mode, launcher = entries[key]
    marker = b'    peer_profile_command = [*command, "--headless", "--seed", "7"]'
    if launcher.count(marker) != 1:
        raise ValueError("Unknown MP launcher")
    option = f'    command += ["--long-prefill-token-threshold", "{chunk}"]\n'
    entries[key] = (mode, launcher.replace(marker, option.encode() + marker))
    return canonical_source(entries), source_digest(entries)


def pp4_chunk_source(raw, transport, chunk):
    """Apply the per-request cap to the transport's serving command."""
    if transport == "hccl":
        return length_trial_source(raw, chunk)
    entries = source_entries(raw)
    key = f"{ENTRY}/start_hetero_pp.py"
    mode, launcher = entries[key]
    marker = b'            "--enable-chunked-prefill",\n'
    if transport != "gloo" or launcher.count(marker) != 1:
        raise ValueError("Unknown PP4 serving command")
    option = f'            "--long-prefill-token-threshold", "{chunk}",\n'
    entries[key] = (mode, launcher.replace(marker, marker + option.encode()))
    return canonical_source(entries), source_digest(entries)


def pp4_scheduler_trace_source(raw):
    """Instrument only the pinned PP4 replay, without changing scheduling."""
    entries = source_entries(raw)
    key = "vllm/v1/core/sched/scheduler.py"
    mode, src = entries[key]
    # Store compact host events in memory until the wave drains. No device
    # calls, request payloads, per-step printing or synchronous file writes.
    hooks = [
        ("        self.current_step = 0\n", """        self._pp4_events = []
        self._pp4_steps = {}
""", False),
        ("            self.requests[request.request_id] = request\n", """            self._pp4_events.append((
                "add", time.monotonic_ns(), request.request_id, request.num_prompt_tokens
            ))
""", False),
        ("        self.current_step += 1\n", """        _pp4_tick = time.monotonic_ns()
        _pp4_queue = (len(self.waiting), len(self.running), len(self.skipped_waiting))
""", True),
        ('        with record_function_or_nullcontext("schedule: update_after_schedule"):\n', """        if num_scheduled_tokens:
            self._pp4_steps[id(scheduler_output)] = self.current_step
            self._pp4_events.append((
                "schedule", self.current_step, _pp4_tick, time.monotonic_ns(),
                _pp4_queue, num_scheduled_tokens.copy(),
                [r.request_id for r in scheduled_new_reqs],
                [r.request_id for r in preempted_reqs],
            ))
""", True),
        ("        sampled_token_ids = model_runner_output.sampled_token_ids\n", """        _pp4_ready = time.monotonic_ns()
""", True),
        ("        return engine_core_outputs\n", """        _pp4_step = self._pp4_steps.pop(id(scheduler_output), None)
        if _pp4_step is not None:
            self._pp4_events.append((
                "result", _pp4_step, _pp4_ready, time.monotonic_ns(),
                [(o.request_id, len(o.new_token_ids), o.finish_reason is not None)
                 for group in outputs.values() for o in group],
            ))
        if not self.requests and self._pp4_events:
            import json as _pp4_json
            with open("/work/hetero_logs/start/pp4_scheduler.jsonl",
                      "a", encoding="utf-8") as _pp4_log:
                _pp4_log.write(_pp4_json.dumps(
                    self._pp4_events, separators=(",", ":")
                ) + "\\n")
            self._pp4_events.clear()
""", True),
    ]
    for marker, snippet, before in hooks:
        if src.count(marker.encode()) != 1:
            raise ValueError(f"Unknown PP4 Scheduler hook: {marker.strip()}")
        added = snippet + marker if before else marker + snippet
        src = src.replace(marker.encode(), added.encode())
    compile(src, key, "exec")
    entries[key] = mode, src
    return canonical_source(entries), source_digest(entries)


def pp4_rpc_diagnostics(raw):
    """Log the first Ray error before a later PP future reports shutdown."""
    entries = source_entries(raw)
    key = "vllm/v1/executor/hetero_pp_executor.py"
    mode, executor = entries[key]
    marker = (
        b"            return self.ray.get(refs, timeout=max(0, deadline - time.monotonic()))\n"
        b"        except BaseException:\n"
    )
    cleanup = b"            self._kill_owned()\n            raise\n"
    if executor.count(marker + cleanup) != 1:
        raise ValueError("Unknown PP4 RPC failure handler")
    diagnostic = (
        b"            with suppress(Exception):\n"
        b"                import traceback\n"
        b"                traceback.print_exc()\n"
    )
    entries[key] = (mode, executor.replace(marker, marker + diagnostic))
    return canonical_source(entries), source_digest(entries)


def pp4_gloo_source(raw, *, triple=False):
    """Separate Ray node identity from the Gloo data NIC in this job only."""
    entries = source_entries(raw)
    key = f"{ENTRY}/start_hetero_pp.py"
    mode, launcher = entries[key]
    marker = (
        b'    ray = [\n        python,\n        "-m",\n        "ray.scripts.scripts",'
    )
    if launcher.count(marker) != 1:
        raise ValueError("Unknown PP4 Ray launcher")
    patch = b"""    updates["GLOO_SOCKET_IFNAME"] = "enp61s0f3"
    if role == "worker":
        lib = "/work/vllm/pp4-net/pin.so"
        if not Path(lib).is_file():
            raise ValueError("Missing PP4 data interface binding")
        prior = environment.get("LD_PRELOAD")
        updates["LD_PRELOAD"] = lib + (":" + prior if prior else "")
"""
    if triple:
        # PP3 has separate adjacent data channels. Preserve the management
        # interface, and pin only 55's data connection to 53 as in PP4.
        patch = b'    if role == "head":\n' + patch.split(b"\n", 2)[2]
        link = "vllm/distributed/hetero_pp/data_links.py"
        perm, channels = entries[link]
        connect = b"        route.connect((peer_ip, 9))"
        lookup = b'[ip_tool, "-j", "-4", "route", "get", peer_ip, "from", local_ip]'
        if channels.count(connect) != 1 or channels.count(lookup) != 1:
            raise ValueError("Unknown PP3 interface checks")
        pin = b"""        pinned = (local_ip, peer_ip) == (
            "192.168.23.29", "192.168.23.28")
        if pinned:
            if interface != "enp61s0f3":
                raise ValueError("Wrong PP3 interface on 55")
            route.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE,
                             interface.encode() + bytes(1))
"""
        channels = channels.replace(connect, pin + connect).replace(
            lookup, lookup + b' + (["oif", interface] if pinned else [])'
        )
        entries[link] = (perm, channels)
    entries[key] = (mode, launcher.replace(marker, patch + marker))
    return canonical_source(entries), source_digest(entries)


def qwen_triple_serve(raw):
    """Permit the same profiled 910B/half-910B/310P layout in serving mode."""
    entries = source_entries(raw)
    key = f"{ENTRY}/start_hetero_pp.py"
    mode, src = entries[key]
    marker = b"            args.profile\n            and not args.two_plus_one\n"
    if src.count(marker) != 1:
        raise ValueError("Unknown triple vNPU launcher")
    src = src.replace(marker, b"            not args.two_plus_one\n")
    entries[key] = (mode, src.replace(b"Gloo profiling", b"Gloo PP3", 1))

    # The host checks the topology before it can create a temporary vNPU.
    # Apply the same change to the outer launcher, only in the PP3 SLO bundle.
    shell = f"{ENTRY}/start_hetero_pp_docker.sh"
    perm, script = entries[shell]
    guard = b'[[ "$profile" == true && "$two_plus_one" == false && "$head_soc" == 910b &&'
    if script.count(guard) != 1:
        raise ValueError("Unknown triple vNPU Docker launcher")
    script = script.replace(guard, guard.replace(b'"$profile" == true && ', b""))
    entries[shell] = (perm, script.replace(b"Gloo profiling", b"Gloo PP3", 1))
    return canonical_source(entries)


def workload_bundle(
    blob, budget, extra, lane=None, length_trial=None, pp4=None, pp3=None,
    *, vnpu=False, scheduler_trace=False, slo_qwen=None,
):
    """Prepare identical training, warmup and evaluation inputs for both hosts."""
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as pkg:
        files = {
            name: pkg.extractfile(name).read()
            for name in ("source.tar", "node.sh", "sample_ids.json", "eval_150.jsonl")
        }
    with tarfile.open(fileobj=io.BytesIO(files["source.tar"]), mode="r:") as src:
        train = src.extractfile(f"{ENTRY}/data/mixed_v2/train_600.jsonl").read()
    sample = files["eval_150.jsonl"]
    if (
        hashlib.sha256(train).hexdigest() != HASHES["train_600.jsonl"]
        or hashlib.sha256(sample).hexdigest() != SAMPLE_SHA
    ):
        raise ValueError("Unexpected base dataset")
    metadata = {}
    if slo_qwen is not None:
        validate_slo_qwen(slo_qwen)
        if not vnpu or pp3 or pp4 or scheduler_trace:
            raise ValueError("Unexpected Qwen SLO mode")
        mode = slo_qwen["topology"]
        files["slo_qwen"] = mode.encode()
        if mode != "local":
            files["vnpu_profile"] = mode.encode()
        if mode == "triple":
            files["pp3.json"] = b"{}"
            files["source.tar"] = qwen_triple_serve(files["source.tar"])
        metadata.update(slo_mode=mode, transport="gloo", max_num_seqs=96,
                        matrix=slo_qwen["runs"])
    if length_trial is not None:
        if "eval_indices" in length_trial:
            sample, ids = sample_150(files["source.tar"], length_trial["eval_indices"])
            files["eval_150.jsonl"] = sample
            files["sample_ids.json"] = json.dumps(ids).encode()
        chunk = length_trial["chunk"]
        warm = length_trial["warmup"]
        exact = length_trial.get("unit") == "tokens"
        train = extended_rows(train, [0] * 500 + warm, tokens=exact)
        if pp3:
            files["pp3.json"] = json.dumps(pp3).encode()
            # Reuse all PP2 question bytes, including the 22 long prompts.
            # Qwen2.5's default system turn adds ten tokens vs the PP2 template.
            sample = extended_rows(sample, length_trial["eval"], tokens=exact)
            files["pp3_chat.jinja"] = PP3_CHAT.encode()
            files["source.tar"], sha = pp4_gloo_source(files["source.tar"], triple=True)
            metadata.update(
                pp3="gloo",
                chat_template_sha256=hashlib.sha256(
                    files["pp3_chat.jinja"]
                ).hexdigest(),
                long_prefill_token_threshold=0,
                trial_source_sha256=sha,
                gloo_links=PP3_LINKS,
            )
        elif pp4:
            # Retokenize on the host with the exact checkpoint and serving template.
            files["pp4.json"] = json.dumps(pp4).encode()
            if vnpu:
                # Share the same read-only 53 probe with the inventory query.
                script = Path(__file__).with_name("experiment_status.sh").read_text()
                snippet = script.split("# BEGIN PP4 DSMI\n")[1].split("# END PP4 DSMI")[0]
                files["node.sh"] = snippet.encode() + files["node.sh"]
            metadata.update(pp4=pp4["transport"], long_prefill_token_threshold=chunk)
            if "max_output_tokens" in pp4:
                files["source.tar"], sha = pp4_chunk_source(
                    files["source.tar"], pp4["transport"], chunk
                )
                preset = SLO_TRIALS.get(slo_key(length_trial, pp4["lengths"]))
                if preset:
                    metadata["slo_input"] = dict(total=preset[2], sha256=preset[3])
                metadata.update(
                    trial_source_sha256=sha,
                    max_output_tokens=pp4["max_output_tokens"],
                    ignore_eos=False,
                    latency_cut_source="fresh-profile" if vnpu else "previous-profile",
                )
            if pp4["transport"] == "gloo":
                files["source.tar"], sha = pp4_gloo_source(files["source.tar"])
                if vnpu and budget == 8192 and pp4.get("max_output_tokens") == 80:
                    files["source.tar"], sha = pp4_rpc_diagnostics(files["source.tar"])
                metadata.update(
                    trial_source_sha256=sha,
                    data_interface="enp61s0f3",
                    data_addresses={"53": "192.168.23.28", "55": "192.168.23.29"},
                )
        else:
            sample = extended_rows(
                sample,
                length_trial["eval"],
                tokens=exact,
                shared_qwen=bool(slo_qwen) or (vnpu and budget == 8192 and chunk == 4096),
            )
            files["source.tar"], sha = pp4_chunk_source(
                files["source.tar"], "gloo" if vnpu else "hccl", chunk
            )
            metadata.update(long_prefill_token_threshold=chunk, trial_source_sha256=sha)
    elif extra == 2048:
        train, sample = extended_rows(train), extended_rows(sample)
    elif extra != 0:
        raise ValueError("Unsupported input extension")
    train_sha = hashlib.sha256(train).hexdigest()
    eval_sha = hashlib.sha256(sample).hexdigest()
    if slo_qwen:
        preset = SLO_TRIALS[slo_key(length_trial, slo_qwen["slo_qwen"])]
        if (budget, chunk, eval_sha) != (preset[0], preset[1], preset[4]):
            raise ValueError("Qwen SLO input changed")
    files["train_bench.jsonl"] = train
    files["eval_bench.jsonl"] = sample
    files["bench.conf"] = f"{budget} {extra} {train_sha} {eval_sha}\n".encode()
    if lane is not None:
        api, master = PAIR_PORTS[lane]
        files["pair.ports"] = f"{api} {master}\n".encode()
    hybrid_bench = vnpu and pp4 and pp4.get("max_output_tokens") == 256
    if scheduler_trace:
        if not (hybrid_bench and pp4["transport"] == "gloo" and budget == 4096):
            raise ValueError("Scheduler trace requires the hybrid PP4 replay")
        files["source.tar"], sha = pp4_scheduler_trace_source(files["source.tar"])
        metadata.update(scheduler_trace=True, trial_source_sha256=sha)
    return pack_files(files), dict(
        **metadata,
        token_budget=budget,
        extra_input_tokens=None if length_trial else extra,
        max_model_len=8192 if hybrid_bench or slo_qwen else 4608,
        kv_blocks=(1536 if pp4 and not hybrid_bench else None) if vnpu else 3456,
        train_sha256=train_sha,
        base_eval_sha256=hashlib.sha256(files["eval_150.jsonl"]).hexdigest(),
        eval_sha256=eval_sha,
    )


def lower_hex(value, length=64):
    return (
        isinstance(value, str)
        and len(value) == length
        and not set(value).difference("0123456789abcdef")
    )


def valid_parent(name):
    return (
        isinstance(name, str)
        and name.startswith("job-")
        and 5 <= len(name) <= 66
        and not set(name).difference("abcdefghijklmnopqrstuvwxyz0123456789-")
    )


class Cancelled(Exception):
    """Stop this run through its normal service and client cleanup."""


def pp4_runs(transport, cut=None):
    """Deduplicate uniform controls if latency recommends the same cut."""
    base = [8, 16, 32, 64] if transport == "hccl" else [16]
    high = [w * 3 // 2 for w in base]
    uniform = [12] * 4
    runs = [dict(layers=uniform, parallel=sorted(base + high))]
    if cut is not None and cut != uniform:
        runs.append(dict(layers=cut, parallel=high))
    return runs


def vnpu_pp4_matrix(params):
    """Restrict the paired service to the profiled splits and matched loads."""
    runs = params.get("runs")
    if (
        params.get("measure_only") is not True
        or params.get("vnpu_baseline") != "17,16,11,4"
        or not isinstance(runs, list)
        or not 1 <= len(runs) <= 3
    ):
        raise ValueError("Expected a profiled PP4 benchmark")
    seen = set()
    widths = set()
    for run in runs:
        if not isinstance(run, dict) or set(run) != {"layers", "parallel"}:
            raise ValueError("Bad PP4 run")
        cut, sweep = run["layers"], run["parallel"]
        if (
            cut not in ([17, 16, 11, 4], [18, 17, 9, 4], [21, 25, 1, 1])
            or any(type(n) is not int for n in cut)
            or tuple(cut) in seen
            or not isinstance(sweep, list)
            or not sweep
            or any(type(n) is not int for n in sweep)
            or len(sweep) != len(set(sweep))
            or widths.intersection(sweep)
        ):
            raise ValueError("Invalid or duplicate PP4 measurement")
        allowed = {8, 16, 32, 64} if cut == [17, 16, 11, 4] else {12, 24, 48, 96}
        if not set(sweep) <= allowed:
            raise ValueError("Wrong concurrency for PP4 split")
        widths.update(sweep)
        seen.add(tuple(cut))
    return runs


HYBRID_TRIAL = "0263e6a0b7f08a3ea0d28969497c6bf2431858ba8626506baa799ef7e431a592"
HYBRID_TEXT = "6c52c4390f57df18703f2d3f1dc4566459b30615ee586f9d932fe47eb6f7d2da"


# Frozen trials. Only digests are shipped in the worker, never the requests.
# Each entry pins the budget, prefill cap, total, CodeLlama and Qwen input digests.
SLO_TRIALS = {
    "b4d42a236cd65be1f8dd4bac83d05a7d2c0c888a0d41e2bb5cf1a701334f160d": (
        2048, 528, 117558,
        "5b33b3696ba335bdd5ca84570e6e2f9a6350425cb9831c036aeb51f70b204ffd",
        "10ea8e0a04a406a490168446e51f2a31e22058257ed03be53ad6d713280a0a50",
    ),
    "1992814199c9656bdd7e4b51656c854442dc36b3c620573bfee6d268286137f0": (
        2048, 512, 117942,
        "e9925f1b1bb9c56be6f069cbb116c77afc795437d853923c61b2ac1e374d13f2",
        "50a2221a537fe1ea39a69ecd2dbd59e9d471bdc62a26ae1cf86ce858d5093b35",
    ),
    "fa61a566335163d8f9ced49b7e0f1ad04212ad23458ab61142ef788c3877d9df": (
        4096, 1056, 121615,
        "20503161fe4b8feaace4792b0ebd477398906211b5b7b0d57c3a7bce51620161",
        "445e0af89c532ae07f2b721c48e8a549a200e737b691f2635c6f465c0c20e2bc",
    ),
    "6804f3755d805945a0798d8d8e1f9d5c87dbd1dbe24b10759e9886a7e64f632e": (
        1024, 256, 121252,
        "2e558f8fe486585735d1ab200608dd5174ffed5c8077e6c24cda1ddbadd14b1d",
        "9b1fb04f25b33f19e5b0c576d18ee8f5cfa31d839bbb2fee01ccd969b73cfb40",
    ),
    "c4d85a4efacaac70dc6a427d158d741e28abeeeeba394ca50bfd1ef5bfa290e5": (
        2048, 496, 121596,
        "9f83409ade089b2b100a2fd42d6895d1ca078fef0408042bb9382573409e2049",
        "4216026627938cd0a5b3e7632f75774f6225a5ba7eeed71ba45c2ee64d4f4f97",
    ),
}


def slo_key(trial, lengths):
    payload = json.dumps([trial, lengths], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def hybrid_matrix(params):
    """Allow the frozen four-card trial and non-duplicated partial retries."""
    runs = params.get("runs")
    allowed = {(12, 12, 12, 12): {32, 64}, (18, 16, 9, 5): {48, 96}}
    if slo_key(params["length_trial"], params["pp4"]["lengths"]) in SLO_TRIALS:
        allowed = {
            (12, 12, 12, 12): {8, 16, 32, 64},
            (18, 16, 9, 5): {12, 24, 48, 96},
            (20, 26, 1, 1): {12, 24, 48, 96},
        }
    if "scheduler_fill_rounds" in params:
        rounds = params["scheduler_fill_rounds"]
        if (
            params.get("scheduler_trace") is not True
            or type(rounds) is not int
            or not 2 <= rounds <= 10
            or runs != [dict(layers=[12] * 4, parallel=[32, 48])]
        ):
            raise ValueError("Expected paired equal-split PP4 fill probes")
        allowed = {(12, 12, 12, 12): {32, 48}}
    if not isinstance(runs, list) or not 1 <= len(runs) <= 2:
        raise ValueError("Expected hybrid baseline or throughput runs")
    for run in runs:
        if not isinstance(run, dict) or set(run) != {"layers", "parallel"}:
            raise ValueError("Invalid hybrid PP4 run")
        cut, widths = run["layers"], run["parallel"]
        if (
            not isinstance(cut, list)
            or not isinstance(widths, list)
            or not widths
            or any(type(i) is not int for i in cut + widths)
            or len(widths) != len(set(widths))
            or not set(widths) <= allowed.pop(tuple(cut), set())
        ):
            raise ValueError("Unexpected hybrid PP4 layers or concurrency")
    return runs


def validate_pp4(params):
    """Validate the fixed-output study or the separate pinned-cut EOS trial."""
    cfg = params["pp4"]
    if (
        not isinstance(cfg, dict)
        or set(cfg) - {"resume", "max_output_tokens", "checkpoint"}
        != {"transport", "lengths"}
        or not isinstance(cfg["transport"], str)
        or "length_trial" not in params
        or not isinstance(params.get("devices"), dict)
    ):
        raise ValueError("Missing PP4 input or device configuration")
    transport = cfg["transport"]
    eos = "max_output_tokens" in cfg
    hybrid_bench = params.get("hybrid_pp4") is True and "measure_only" in params
    serving = hybrid_bench or ("vnpu55" in params and "measure_only" in params)
    mixed = (
        ("vnpu55" in params or "cann_hbm" in params)
        and not serving and params.get("token_budget") == 4096
    )
    pin = slo_key(params["length_trial"], cfg["lengths"])
    preset = SLO_TRIALS.get(pin) if hybrid_bench else None
    compact = bool(preset) or mixed or (serving and params.get("token_budget") == 4096)
    uniform = not preset and serving and params.get("token_budget") == 8192
    if eos:
        if (
            type(cfg["max_output_tokens"]) is not int
            or (not compact and cfg["max_output_tokens"] != (80 if uniform else 512))
            or "resume" in cfg
            or "checkpoint" not in cfg
            or (transport == "hccl" and not lower_hex(cfg["checkpoint"]))
            or (transport == "gloo" and cfg["checkpoint"] is not None)
        ):
            raise ValueError("Invalid PP4 EOS controls")
    elif "checkpoint" in cfg:
        raise ValueError("Unexpected PP4 checkpoint")
    if "resume" in cfg:
        resume = cfg["resume"]
        if (
            not isinstance(resume, dict)
            or set(resume) != {"parent", "archives"}
            or not valid_parent(resume["parent"])
            or not resume["parent"].startswith(f"job-plan-pp4-lat-{transport}-")
            or not lower_hex(resume["archives"])
        ):
            raise ValueError("Invalid PP4 continuation")
    trial = params["length_trial"]
    if serving or mixed:
        if (
            not isinstance(trial, dict)
            or (mixed and (trial.get("chunk"), cfg.get("max_output_tokens")) != (512, 180))
            or type(trial.get("chunk")) is not int
            or not 0 <= trial["chunk"] <= 4096
            or (uniform and trial["chunk"] != 4096)
            or (
                hybrid_bench
                and (trial["chunk"], cfg.get("max_output_tokens")) != (preset[1] if preset else 768, 256)
            )
            or (
                compact and not hybrid_bench
                and (trial["chunk"], cfg.get("max_output_tokens"))
                not in ((512, 180), (128, 376), (105, 377))
            )
        ):
            raise ValueError("Invalid PP4 prefill chunk")
        # The old digest pins the entire dataset and order, including a
        # default chunk of 128. Only the per-request chunk is variable.
        if not uniform and not hybrid_bench:
            trial = dict(trial, chunk=128)
    frozen = json.dumps(
        [trial, cfg["lengths"]], sort_keys=True, separators=(",", ":")
    )
    schedule = PP4_INPUT_8192 if uniform else PP4_INPUT_128 if eos else PP4_INPUT
    if hybrid_bench:
        schedule = pin if preset else HYBRID_TRIAL
        if preset and ("scheduler_trace" in params or "cann_hbm" not in params):
            raise ValueError("Use the normal hybrid worker for pinned SLO runs")
    if (
        transport not in PP4_CORES
        or hashlib.sha256(frozen.encode()).hexdigest() != schedule
        or type(params.get("pair_lane")) is not int
        or params["pair_lane"] not in PAIR_PORTS
    ):
        raise ValueError("Wrong PP4 input schedule or lane")
    devices = params["devices"]
    if set(devices) != {"53", "55"} or any(
        not isinstance(ids, list)
        or not (2 <= len(ids) <= (8 if (h == "53" and "vnpu55" in params) or "cann_hbm" in params else 2))
        or any(type(i) is not int or i not in range(8) for i in ids)
        or len(set(ids)) != len(ids)
        for h, ids in devices.items()
    ):
        raise ValueError("PP4 requires two distinct cards on each host")
    expected = dict(
        action="vlm_edgeshard",
        topology="pair",
        stage="matrix",
        core_fractions=PP4_CORES[transport],
        fixed_output_tokens=32,
        eval_count=150,
        token_budget=preset[0] if preset else 8192 if uniform else 4096 if compact else 16384,
        extra_input_tokens=0,
        runs=pp4_runs(transport),
        devices=devices,
        pair_lane=params["pair_lane"],
        pp4=cfg,
        length_trial=params["length_trial"],
    )
    if eos:
        del expected["fixed_output_tokens"]
        expected["runs"] = pp4_runs(transport, [17, 17, 13, 1])
    if "cann_hbm" in params:
        if not (compact and eos and transport == "gloo"
                and lower_hex(params.get("source_sha256"))):
            raise ValueError("Expected fresh full-device Gloo sampling")
        expected.update(
            cann_hbm=True, core_fractions=CANN_PP4, hbm_gbps=[1233.8] * 3,
            source_sha256=params["source_sha256"], runs=[],
        )
        if params.get("hybrid_pp4") is True:
            expected.update(
                hybrid_pp4=True, core_fractions=HYBRID_CORES, hbm_gbps=HYBRID_HBM,
            )
            if hybrid_bench:
                expected.update(measure_only=True, runs=hybrid_matrix(params))
                if params.get("scheduler_trace") is True:
                    expected["scheduler_trace"] = True
                    if "scheduler_fill_rounds" in params:
                        expected["scheduler_fill_rounds"] = params["scheduler_fill_rounds"]
    elif "vnpu55" in params:
        cut = params.get("vnpu_baseline")
        rates = params.get("hbm_gbps")
        if (
            not eos
            or transport != "gloo"
            or cut not in ("16,16,11,5", "17,16,11,4", "17,17,10,4")
            or not lower_hex(params.get("source_sha256"))
            or not isinstance(rates, list)
            or len(rates) != 3
            or not all(type(x) in (float, int) and 10 <= x <= 10000 for x in rates)
        ):
            raise ValueError("Expected the Gloo PP4 vNPU latency profile")
        del expected["core_fractions"]
        expected.update(
            vnpu55=devices["55"], vnpu_baseline=cut, hbm_gbps=rates,
            source_sha256=params["source_sha256"], runs=[],
        )
        if serving:
            expected.update(measure_only=True, runs=vnpu_pp4_matrix(params))
    if json.dumps(params, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("Wrong PP4 project controls")


def pp3_runs(uniform, cut=None):
    runs = [dict(layers=uniform, parallel=[8, 12, 16, 24, 32, 48])]
    if cut is not None and cut != uniform:
        runs.append(dict(layers=cut, parallel=[12, 24, 48]))
    return runs


def validate_pp3(params):
    cfg = params.get("pp3")
    if (
        not isinstance(cfg, dict)
        or set(cfg) - {"idle_peer_sha256"} != {"uniform", "lengths"}
        or cfg["uniform"] not in ([10, 9, 9], [10, 10, 8])
        or not all(type(i) is int for i in cfg["uniform"])
    ):
        raise ValueError("Invalid PP3 equal split")
    frozen = json.dumps(
        [params.get("length_trial"), cfg["lengths"]],
        sort_keys=True,
        separators=(",", ":"),
    )
    if hashlib.sha256(frozen.encode()).hexdigest() != PP4_INPUT:
        raise ValueError("Wrong PP3 input schedule")
    devices = params.get("devices")
    if (
        not isinstance(devices, dict)
        or set(devices) != set(PP3_HOSTS)
        or any(
            not isinstance(ids, list)
            or len(ids) != 1
            or type(ids[0]) is not int
            or ids[0] not in range(8)
            for ids in devices.values()
        )
    ):
        raise ValueError("PP3 requires one card on each host")
    if "idle_peer_sha256" in cfg and (
        devices["63"] != [7] or not lower_hex(cfg["idle_peer_sha256"])
    ):
        raise ValueError("PP3 peer retirement requires a pinned idle worker on NPU 7")
    expected = dict(
        action="vlm_edgeshard",
        topology="triple",
        stage="matrix",
        core_fractions=PP3_CORES,
        fixed_output_tokens=32,
        eval_count=150,
        token_budget=16384,
        extra_input_tokens=0,
        runs=pp3_runs(cfg["uniform"]),
        devices=devices,
        pp3=cfg,
        length_trial=params["length_trial"],
    )
    if json.dumps(params, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("Wrong PP3 project controls")


def validate_selected(params):
    """Allow only the measured source ranks and their frozen workloads."""
    devices = params.get("devices")
    lane = params.get("pair_lane")
    digest = params.get("source_sha256")
    if (
        not lower_hex(digest)
        or type(lane) is not int
        or lane not in PAIR_PORTS
        or not isinstance(devices, dict)
    ):
        raise ValueError("Selected devices need pinned source, hosts and a lane")
    pp4 = "pp4" in params
    pp3 = "pp3" in params
    head = params.get("local_host")
    sizes = {"53": 2, "55": 1} if pp4 else {head: 1}
    if set(devices) != set(sizes) or any(
        not isinstance(ids, list)
        or len(ids) != sizes[host]
        or any(type(i) is not int or i not in range(8) for i in ids)
        or len(set(ids)) != len(ids)
        for host, ids in devices.items()
    ):
        raise ValueError("Unexpected selected card allocation")
    expected = dict(
        action="vlm_edgeshard",
        stage="matrix",
        topology="pair" if pp4 else "local",
        selected_ranks=[0, 1, 2] if pp4 else [0],
        eval_count=150,
        source_sha256=digest,
        devices=devices,
        pair_lane=lane,
        token_budget=16384,
        extra_input_tokens=0,
        length_trial=params.get("length_trial"),
    )
    if pp4:
        cfg = params["pp4"]
        if not isinstance(cfg, dict) or "lengths" not in cfg:
            raise ValueError("Missing CodeLlama prompt lengths")
        expected.update(
            pp4=dict(
                transport="gloo",
                lengths=cfg["lengths"],
                checkpoint=None,
                max_output_tokens=512,
            ),
            runs=[dict(layers=[17, 17, 14], parallel=[24])],
            core_fractions="1,1,1/3",
        )
    else:
        if head not in ("53", "55") or (pp3 and head != "55"):
            raise ValueError("Invalid single-card host")
        if pp3:
            cfg = params["pp3"]
            if not isinstance(cfg, dict) or "lengths" not in cfg:
                raise ValueError("Missing Qwen prompt lengths")
            expected["pp3"] = dict(uniform=[10, 9, 9], lengths=cfg["lengths"])
        widths = [12, 24, 48] if pp3 else ([12, 24] if head == "55" else [12, 96])
        requested = params.get("runs")
        if (
            not isinstance(requested, list)
            or len(requested) != 1
            or not isinstance(requested[0], dict)
        ):
            raise ValueError("Expected one single-card deployment")
        subset = requested[0].get("parallel")
        if (
            not isinstance(subset, list)
            or not subset
            or [n for n in widths if n in subset] != subset
        ):
            raise ValueError("Unknown single-card concurrency")
        expected.update(
            local_host=head,
            fixed_output_tokens=32,
            core_fractions="1" if pp3 else "1/7",
            runs=[dict(layers=[28], parallel=subset)],
        )
    length = expected["length_trial"]
    if pp4 or pp3:
        frozen = json.dumps(
            [length, cfg["lengths"]], sort_keys=True, separators=(",", ":")
        )
        target = PP4_INPUT_128 if pp4 else PP4_INPUT
    else:
        frozen = json.dumps(length, sort_keys=True)
        target = "2c9df9bced275209a3d2a4ad08ca46a288673843eb303c389f08560ec3d338b9"
    if hashlib.sha256(frozen.encode()).hexdigest() != target or json.dumps(
        params, sort_keys=True
    ) != json.dumps(expected, sort_keys=True):
        raise ValueError("Changed selected-rank experiment controls")


def validate_slo_qwen(params):
    """Restrict Qwen requests to the matched PP4 inputs and profiled layouts."""
    mode = params.get("topology")
    hosts = {"local": ("55",), "pair": ("53", "55"), "triple": PP3_HOSTS}
    required = {"local": {8, 16}, "pair": {8, 64}, "triple": {8, 16, 32}}
    if not isinstance(mode, str) or mode not in hosts:
        raise ValueError("Unknown Qwen deployment")
    preset = SLO_TRIALS.get(slo_key(params.get("length_trial"), params["slo_qwen"]))
    cards = params.get("devices")
    if (
        not preset or not lower_hex(params.get("source_sha256"))
        or not isinstance(cards, dict) or set(cards) != set(hosts[mode])
    ):
        raise ValueError("Missing frozen Qwen source, inputs or hosts")
    for devices in cards.values():
        if (not isinstance(devices, list) or len(devices) != (2 if mode == "local" else 1)
                or any(type(n) is not int or n not in range(8) for n in devices)
                or len(set(devices)) != len(devices)):
            raise ValueError("Invalid Qwen card allocation")
    runs = params.get("runs")
    if not isinstance(runs, list) or not 1 <= len(runs) <= 2:
        raise ValueError("Expected one or two Qwen splits")
    base = required[mode]
    high = {3 * width // 2 for width in base}
    allowed = (
        {(10, 9, 9): base, (16, 9, 3): high, (26, 1, 1): high}
        if mode == "triple"
        else {(14, 14): base, (19, 9): high, (27, 1): high}
    )
    seen = set()
    for run in runs:
        if not isinstance(run, dict) or set(run) != {"layers", "parallel"}:
            raise ValueError("Unexpected Qwen run")
        split, widths = run["layers"], run["parallel"]
        if (not isinstance(split, list) or not isinstance(widths, list) or not widths
                or any(type(n) is not int for n in split + widths)
                or len(set(widths)) != len(widths) or seen.intersection(widths)
                or not set(widths) <= allowed.pop(tuple(split), set())):
            raise ValueError("Invalid Qwen split or concurrency")
        seen.update(widths)
    expected = dict(
        action="vlm_edgeshard", topology=mode, stage="matrix",
        source_sha256=params["source_sha256"],
        devices=cards, length_trial=params["length_trial"], runs=runs,
        slo_qwen=params["slo_qwen"], eval_count=150, fixed_output_tokens=32,
        token_budget=preset[0], extra_input_tokens=0,
        hbm_gbps=[1233.8, 1118.1, 801.8],
    )
    if mode == "local":
        expected.update(local_host="55", vnpu55=cards["55"])
    else:
        expected.update(vnpu_nodes={h: c[0] for h, c in cards.items()})
    if "recover_slo" in params:
        prior = params["recover_slo"]
        if (
            mode != "pair"
            or runs[0]["layers"] != [14, 14]
            or not isinstance(prior, dict)
            or set(prior) != {"parent", "53", "55"}
            or not valid_parent(prior["parent"])
            or not prior["parent"].startswith("job-plan-qwen-slo-")
            or not all(lower_hex(prior[h], 12) for h in ("53", "55"))
        ):
            raise ValueError("Invalid failed pair or container identities")
        expected["recover_slo"] = prior
    if json.dumps(params, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("Unexpected Qwen SLO controls")


def validate_matrix(params):
    """Check the PP2 workload before allocating a server or contacting SSH."""
    if "slo_qwen" in params:
        return validate_slo_qwen(params)
    if "selected_ranks" in params:
        return validate_selected(params)
    if "pp3" in params or params.get("topology") == "triple":
        return validate_pp3(params)
    if "pp4" in params:
        return validate_pp4(params)
    mode = params.get("topology")
    runs = params.get("runs")
    head = params.get("local_host", "53")
    if head not in ("53", "55") or ("local_host" in params and mode != "local"):
        raise ValueError("Select a single installed host for local PP2")
    # A single-host trial uses the serial queue and the two local NPU probes.
    local_trial = mode == "local" and "length_trial" in params
    if local_trial and ("pair_lane" in params or "devices" not in params):
        raise ValueError("Local input trials require two local devices and no lane")
    if "profile_after" in params and (
        params["profile_after"] is not True or not local_trial
    ):
        raise ValueError("Post-run profiling requires a local length trial")
    if "recover_profile_from" in params and (
        not params.get("profile_after")
        or runs != []
        or not valid_parent(params["recover_profile_from"])
        or not params["recover_profile_from"].startswith("job-plan-")
    ):
        raise ValueError("Expected a failed profile parent and no benchmark runs")
    # Replay an already profiled plan without adding newly ranked partitions.
    if "measure_only" in params and (
        params["measure_only"] is not True
        or (not local_trial and "pair_lane" not in params)
        or "token_budget" not in params
        or any(key in params for key in ("ttft", "edgeshard", "compare_edgeshard"))
        or ("source_sha256" in params and "vnpu55" not in params)
        or (
            "vnpu55" in params
            and (params.get("devices") != {"55": params["vnpu55"]} or not local_trial)
        )
    ):
        raise ValueError("Measurement-only runs require a pinned PP2 matrix")
    if "length_trial" in params:
        trial = params["length_trial"]
        if not isinstance(trial, dict):
            raise ValueError("Expected a workload length trial")
        unit = trial.get("unit", "records")
        limit = 4480 if unit == "tokens" else 70
        budget = params.get("token_budget")
        if (
            not params.get("measure_only")
            or type(budget) is not int
            or budget
            not in (
                512,
                768,
                1024,
                1536,
                2048,
                2304,
                2560,
                3072,
                3584,
                4096,
                8192,
                16384,
            )
            or params.get("extra_input_tokens") != 0
            or type(params.get("extra_input_tokens")) is not int
            or mode not in ("pair", "local")
            or params.get("fixed_output_tokens") not in (1, 2, 4, 8, 16, 32)
            or unit not in ("records", "tokens")
            or set(trial) - {"unit", "eval_indices"} != {"chunk", "warmup", "eval"}
            or type(trial["chunk"]) is not int
            or not 0 <= trial["chunk"] < budget
            or any(
                not isinstance(trial[part], list)
                or len(trial[part]) != size
                or any(type(v) is not int or not 0 <= v <= limit for v in trial[part])
                for part, size in (("warmup", 100), ("eval", 150))
            )
        ):
            raise ValueError("Invalid PP2 input length trial")
        if "eval_indices" in trial:
            validate_eval_indices(trial["eval_indices"])
    elif ("token_budget" in params or "extra_input_tokens" in params) and (
        mode != "pair"
        or not (params.get("ttft") or params.get("measure_only"))
        or params.get("fixed_output_tokens") not in (16, 32)
        or type(params.get("token_budget")) is not int
        or params["token_budget"] not in (8192, 16384)
        or type(params.get("extra_input_tokens")) is not int
        or params["extra_input_tokens"] not in (0, 2048)
    ):
        raise ValueError("Invalid fixed-output PP2 input or budget")
    if "pair_lane" in params and (
        type(params["pair_lane"]) is not int
        or params["pair_lane"] not in PAIR_PORTS
        or "devices" not in params
        or "token_budget" not in params
    ):
        raise ValueError("Parallel PP2 requires a lane and explicit devices")
    if "ttft" in params and (
        params["ttft"] is not True
        or params.get("edgeshard", False)
        or params.get("fixed_output_tokens", 32) not in (16, 32)
    ):
        raise ValueError("Project TTFT expects PP2 and fixed 16/32 or natural EOS")
    if "ttft_only_new" in params and (
        params["ttft_only_new"] is not True or not params.get("ttft")
    ):
        raise ValueError("Only TTFT replay can skip the supplied control runs")
    if params.get("core_fractions", DEFAULT_CORES) not in CORE_PAIRS:
        raise ValueError("Unsupported PP2 core fractions")
    if type(params.get("edgeshard", False)) is not bool:
        raise ValueError("Expected a boolean edgeshard option")
    if "fixed_output_tokens" in params:
        length = params["fixed_output_tokens"]
        if type(length) is not int or not 1 <= length <= 1024:
            raise ValueError("Expected a fixed output length in [1, 1024]")
    if (
        mode not in ("local", "pair")
        or params.get("eval_count") != 150
        or type(params["eval_count"]) is not int
        or not isinstance(runs, list)
        or (not runs and "recover_profile_from" not in params)
    ):
        raise ValueError("Expected a local or paired 150-sample experiment")
    if "devices" in params:
        devices = params["devices"]
        sizes = {head: 2} if mode == "local" else {"53": 1, "55": 1}
        if not isinstance(devices, dict) or devices.keys() != sizes.keys():
            raise ValueError("Devices do not match the topology")
        for host, ids in devices.items():
            if (
                not isinstance(ids, list)
                or len(ids) != sizes[host]
                or any(type(i) is not int or i not in range(8) for i in ids)
                or len(ids) != len(set(ids))
            ):
                raise ValueError("Invalid physical NPU selection")
    splits = set()
    for run in runs:
        if not isinstance(run, dict) or run.keys() != {"layers", "parallel"}:
            raise ValueError("Expected layers and parallel for each deployment")
        split, widths = run["layers"], run["parallel"]
        if (
            not isinstance(split, list)
            or len(split) != 2
            or any(type(i) is not int or i < 1 for i in split)
            or sum(split) != 28
            or tuple(split) in splits
        ):
            raise ValueError("Expected distinct positive PP2 splits of 28 layers")
        splits.add(tuple(split))
        if (
            not isinstance(widths, list)
            or not widths
            or any(type(i) is not int or not 1 <= i <= 100 for i in widths)
            or len(widths) != len(set(widths))
        ):
            raise ValueError("Concurrency must fit the 100-request warmup")
    if "compare_edgeshard" in params and (
        params["compare_edgeshard"] is not True
        or "pair_lane" not in params
        or "ttft_only_new" in params
        or "source_sha256" in params
    ):
        raise ValueError("Expected a pinned, fixed-output PP2 comparison")
    if "link_candidates" in params:
        candidates = params["link_candidates"]
        if (
            not params.get("compare_edgeshard")
            or "ttft_from" in params
            or not isinstance(candidates, dict)
            or candidates.keys() != {"53", "55"}
        ):
            raise ValueError("Link selection requires a fresh paired comparison")
        for host, ids in candidates.items():
            if (
                not isinstance(ids, list)
                or not 2 <= len(ids) <= 8
                or any(type(i) is not int or i not in range(8) for i in ids)
                or len(ids) != len(set(ids))
                or ids[:1] != params["devices"][host]
            ):
                raise ValueError("Expected ordered spare cards and a fallback pair")
    for key in ("ttft_from", "prefill_from"):
        if key in params and (
            not params.get("compare_edgeshard")
            or not valid_parent(params[key])
            or not params[key].startswith("job-plan-")
        ):
            raise ValueError("Invalid comparison parent")
    if params.get("edgeshard") or params.get("compare_edgeshard"):
        widths = sorted({c for pair in PAIRS[mode] for c in pair})
        if runs != [{"layers": [14, 14], "parallel": widths}]:
            raise ValueError("EdgeShard needs the full equal-split baseline only")


def validate_job(job):
    """Only allow installed experiments and pinned, local profile receipts."""
    params = job["parameters"]
    keys = {"action", "topology", "stage"}
    if "source_sha256" in params:
        if (
            not job["id"].startswith("job-plan-")
            or params.get("stage") not in ("profile", "matrix")
            or not lower_hex(job["commit"], 40)
            or not lower_hex(params["source_sha256"])
        ):
            raise ValueError("Invalid project source pin")
        keys.add("source_sha256")
    elif job["commit"] != SOURCE:
        raise ValueError("Expected the installed source or an explicit source digest")
    if "slo_qwen" in params:
        validate_slo_qwen(params)
        return params
    if "cann_nodes" in params:
        cards = params["cann_nodes"]
        mode = params.get("topology")
        nodes = {"local": {"55"}, "pair": {"53", "55"}, "triple": set(PP3_HOSTS)}
        if "local_host" in params:
            if mode != "local" or params["local_host"] != "55":
                raise ValueError("Physical local Qwen profiling runs on 55")
            keys.add("local_host")
        if (
            set(params) != keys | {"cann_nodes"}
            or "source_sha256" not in params
            or params.get("action") != "vlm_edgeshard"
            or params.get("stage") != "profile"
            or not isinstance(mode, str)
            or mode not in nodes
            or not isinstance(cards, dict)
            or set(cards) != nodes[mode]
            or any(
                not isinstance(lst, list)
                or len(lst) < (2 if mode == "local" else 1)
                or any(type(i) is not int or not 0 <= i <= 7 for i in lst)
                or len(set(lst)) != len(lst)
                for lst in cards.values()
            )
        ):
            raise ValueError("Expected pinned full-card Qwen profiling candidates")
        return params
    if "vnpu_nodes" in params:
        cards = params["vnpu_nodes"]
        if "mixed_profile" in params:
            if params["mixed_profile"] is not True or "recover_peer" in params:
                raise ValueError("Expected a new mixed vNPU profile")
            keys.add("mixed_profile")
        if "recover_peer" in params:
            old = params["recover_peer"]
            if (
                not valid_parent(old) or not old.startswith("job-plan-")
                or old == job["id"] or params.get("topology") != "pair"
            ):
                raise ValueError("Expected a failed distributed vNPU profile")
            keys.add("recover_peer")
        nodes = PP3_HOSTS if params.get("topology") == "triple" else ("53", "55")
        if (
            set(params) != keys | {"vnpu_nodes"}
            or "source_sha256" not in params
            or params.get("action") != "vlm_edgeshard"
            or params.get("stage") != "profile"
            or params.get("topology") not in ("pair", "triple")
            or not isinstance(cards, dict)
            or set(cards) != set(nodes)
            or any(type(i) is not int or not 0 <= i <= 7 for i in cards.values())
        ):
            raise ValueError("Expected a pinned one-card-per-host vNPU profile")
        return params
    if ("vnpu55" in params or "cann_hbm" in params) and "pp4" in params:
        validate_pp4(params)
        return params
    if "vnpu55" in params:
        cards = params["vnpu55"]
        if (
            params.get("stage") not in ("profile", "matrix")
            or params.get("topology") != "local"
            or params.get("local_host") != "55"
            or "source_sha256" not in params
            or not isinstance(cards, list)
            or len(cards) != 2
            or not all(type(card) is int and 0 <= card <= 7 for card in cards)
            or cards[0] == cards[1]
        ):
            raise ValueError("Expected two distinct physical cards for 55 profiling")
        keys.update(("vnpu55", "local_host"))
        if "mixed_profile" in params:
            if params["stage"] != "profile" or params["mixed_profile"] is not True:
                raise ValueError("Expected a Gloo PP2 mixed profile")
            keys.add("mixed_profile")
        if "hbm_gbps" in params:
            values = params["hbm_gbps"]
            if (
                not isinstance(values, list)
                or len(values) != 3
                or not all(type(x) in (float, int) and 10 <= x <= 10000 for x in values)
            ):
                raise ValueError("Expected three bandwidths in GB/s")
            keys.add("hbm_gbps")
    if params.get("stage") == "matrix":
        if "vnpu55" in params:
            expected = keys | {
                "measure_only",
                "devices",
                "runs",
                "length_trial",
                "eval_count",
                "token_budget",
                "extra_input_tokens",
                "fixed_output_tokens",
            }
            if (
                set(params) != expected
                or params.get("measure_only") is not True
                or not isinstance(params.get("length_trial"), dict)
                or params.get("fixed_output_tokens") != 32
                or params.get("token_budget") not in (4096, 8192, 16384)
                or params["length_trial"].get("chunk")
                != (4096 if params.get("token_budget") == 8192 else 0)
            ):
                raise ValueError("Expected the local vNPU PP2 benchmark")
            if params["token_budget"] == 8192:
                frozen = json.dumps(
                    params["length_trial"], sort_keys=True, separators=(",", ":")
                )
                if hashlib.sha256(frozen.encode()).hexdigest() != PP2_INPUT_8192:
                    raise ValueError("Changed PP2 benchmark input schedule")
        validate_matrix(params)
        if "vnpu55" in params and any(
            run["layers"] not in ([14, 14], [27, 1]) for run in params["runs"]
        ):
            raise ValueError("Expected equal or profiled Qwen PP2 split")
        keys.update(("runs", "eval_count"))
        keys.update(
            params.keys()
            & {
                "devices",
                "pp3",
                "pp4",
                "selected_ranks",
                "fixed_output_tokens",
                "core_fractions",
                "edgeshard",
                "local_host",
                "ttft",
                "ttft_only_new",
                "token_budget",
                "extra_input_tokens",
                "pair_lane",
                "measure_only",
                "profile_after",
                "recover_profile_from",
                "length_trial",
                "compare_edgeshard",
                "link_candidates",
                "ttft_from",
                "prefill_from",
            }
        )
    if params.get("stage") == "resume":
        keys.update(("resume_from", "archives"))
        if type(params.get("eval_count")) is int and params["eval_count"] == 150:
            keys.add("eval_count")
            if "completed" in params:
                keys.add("completed")
                validate_completed(params["completed"])
        digests = params.get("archives")
        parent = params.get("resume_from")
        if (
            params.get("topology") != "both"
            or not valid_parent(parent)
            or not isinstance(digests, dict)
            or digests.keys() != PAIRS.keys()
            or not all(lower_hex(d) for d in digests.values())
        ):
            raise ValueError("Expected a previous job and two profile SHA-256 values")
    if (
        set(params) != keys
        or params["action"] != "vlm_edgeshard"
        or (
            params["topology"] not in ("local", "pair", "both")
            and not (params["topology"] == "triple" and params["stage"] == "matrix")
        )
        or params["stage"] not in ("check", "profile", "full", "resume", "matrix")
    ):
        raise ValueError("Invalid installed EdgeShard job")
    return params


def validate_completed(completed, plans=None):
    """Only allow explicit prior jobs and checksums for known measurement groups."""
    allowed = {
        f"{mode}-{label}-{width}"
        for mode in PAIRS
        for label, _, widths in cases(mode, plans[mode] if plans else None)
        for width in widths
    }
    if not isinstance(completed, dict) or not completed:
        raise ValueError("Missing completed groups")
    for parent, groups in completed.items():
        if (
            not valid_parent(parent)
            or not isinstance(groups, dict)
            or not groups
            or not groups.keys() <= allowed
            or not all(lower_hex(d) for d in groups.values())
        ):
            raise ValueError("Invalid or duplicate completed group")
        allowed.difference_update(groups)


def prepare(directory):
    """Freeze the experiment once during local installation, never on a poll."""
    blob = package()
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / f"vlm-{SOURCE}.tgz"
    tmp = path.with_suffix(".part")
    tmp.write_bytes(blob)
    tmp.replace(path)
    path.with_suffix(".sha256").write_text(hashlib.sha256(blob).hexdigest(), "ascii")


def installed(directory):
    path = directory / f"vlm-{SOURCE}.tgz"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != path.with_suffix(".sha256").read_text(
        "ascii"
    ):
        raise ValueError("Installed EdgeShard bundle has changed")
    return data


def source_entries(raw):
    """Read regular files from the two project directories without extraction."""
    entries = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
        for info in archive:
            if info.isdir():
                continue
            name = info.name
            if not info.isfile() or name in entries or not project_file(name):
                raise ValueError("Unsafe or duplicate project member")
            mode = "100755" if info.mode & 0o111 else "100644"
            entries[name] = (mode, archive.extractfile(info).read())
    return entries


def project_file(name):
    return (
        name.startswith(("vllm/", ENTRY + "/"))
        and not set(name).intersection("\\\x00\r\n:")
        and not {"", ".", "..", ".git"}.intersection(name.split("/"))
    )


def source_digest(entries):
    """Hash canonical paths, executable bits and bytes, ignoring tar metadata."""
    rows = [
        (name, mode, hashlib.sha256(data).hexdigest())
        for name, (mode, data) in sorted(entries.items())
    ]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def canonical_source(entries):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:") as out:
        for name, (mode, data) in sorted(entries.items()):
            if not project_file(name) or mode not in ("100644", "100755"):
                raise ValueError("Invalid project tree")
            info = tarfile.TarInfo(name)
            info.mode = int(mode[-3:], 8)
            info.size = len(data)
            out.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def source_for_plan(api, original, commit, digest, check_cancel):
    """Reuse unchanged files and fetch only public project blobs at the pin."""
    if __package__:
        from . import experiment_github as gh
    else:
        import experiment_github as gh

    if not lower_hex(commit, 40) or not lower_hex(digest):
        raise ValueError("Invalid project version")

    def read(path):
        for attempt in range(3):
            check_cancel()
            try:
                return api.call(path)[0]
            except gh.ApiError as exc:
                if attempt == 2 or exc.status not in (0, 502, 503, 504):
                    raise
                time.sleep(2**attempt)

    root = f"repos/{gh.CODE}"
    api.check_private()
    for base, tip in ((SOURCE, commit), (commit, "ysy%2Fhetero-pp-v023")):
        comparison = read(f"{root}/compare/{base}...{tip}?per_page=1")
        if comparison["behind_by"] or comparison["status"] not in (
            "ahead",
            "identical",
        ):
            raise ValueError("Source outside the vLLM experiment branch")
    tree = read(f"{root}/git/trees/{commit}?recursive=1")
    if tree["truncated"]:
        raise ValueError("Incomplete GitHub source tree")
    base_files = source_entries(original)
    by_blob = {gh.blob_id(data): data for _, data in base_files.values()}
    files = {}
    total = 0
    for item in tree["tree"]:
        path = item["path"]
        if item["type"] == "tree" or not path.startswith(("vllm/", ENTRY + "/")):
            continue
        oid = item["sha"]
        if (
            not project_file(path)
            or path in files
            or item["type"] != "blob"
            or item["mode"] not in ("100644", "100755")
            or not lower_hex(oid, 40)
            or not 0 <= item["size"] <= 16 * 1024 * 1024
        ):
            raise ValueError("Invalid source tree entry")
        total += item["size"]
        if total > 128 * 1024 * 1024:
            raise ValueError("Unexpected source size")
        if oid not in by_blob:
            obj = read(f"{root}/git/blobs/{oid}")
            if obj["sha"] != oid:
                raise ValueError("Wrong GitHub blob")
            by_blob[oid] = gh.decode_blob(obj)
        if len(by_blob[oid]) != item["size"]:
            raise ValueError("Source file size mismatch")
        files[path] = item["mode"], by_blob[oid]
    if source_digest(files) != digest:
        raise ValueError("Source hash mismatch; deployment blocked")
    result = canonical_source(files)
    validate_data(result)
    return result


def updated_bundle(directory, api, job, check_cancel):
    """Build a job-private source archive without modifying the installed copy."""
    params = validate_job(job)
    with tarfile.open(fileobj=io.BytesIO(installed(directory)), mode="r:gz") as pkg:
        files = {
            name: pkg.extractfile(name).read()
            for name in ("source.tar", "eval_150.jsonl", "sample_ids.json")
        }
    files["source.tar"] = source_for_plan(
        api, files["source.tar"], job["commit"], params["source_sha256"], check_cancel
    )
    sample, ids = sample_150(files["source.tar"])
    if sample != files["eval_150.jsonl"] or ids != json.loads(files["sample_ids.json"]):
        raise ValueError("Frozen evaluation sample changed")
    files["node.sh"] = (
        (directory / "vlm_edge_node.sh").read_bytes().replace(b"\r\n", b"\n")
    )
    if "cann_nodes" in params:
        mode = params["topology"]
        if mode != "local":
            script = (directory / "experiment_status.sh").read_text()
            snippet = script.split("# BEGIN PP4 DSMI\n")[1].split("# END PP4 DSMI")[0]
            files["node.sh"] = snippet.encode() + files["node.sh"]
            files["source.tar"], _ = pp4_gloo_source(
                files["source.tar"], triple=mode == "triple"
            )
        files["cann_profile"] = mode.encode()
        if mode == "triple":
            files["pp3.json"] = b"{}"
    elif "vnpu_nodes" in params:
        triple = params["topology"] == "triple"
        files["source.tar"], _ = pp4_gloo_source(files["source.tar"], triple=triple)
        files["vnpu_profile"] = params["topology"].encode()
        if triple:
            files["pp3.json"] = b"{}"
    check_cancel()
    return pack_files(files)


def plan_bundle(directory):
    """Use the release's node launcher for new plans only, retaining pinned data."""
    original = installed(directory)
    node = (directory / "vlm_edge_node.sh").read_bytes().replace(b"\r\n", b"\n")
    result = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(original), mode="r:gz") as source:
        if source.extractfile("node.sh").read() == node:
            return original
        with tarfile.open(fileobj=result, mode="w:gz", compresslevel=3) as updated:
            for name in ("source.tar", "eval_150.jsonl", "sample_ids.json"):
                updated.addfile(source.getmember(name), source.extractfile(name))
            entry = tarfile.TarInfo("node.sh")
            entry.size = len(node)
            updated.addfile(entry, io.BytesIO(node))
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


def read_pp4(archive, transport, addresses, *, pp3_uniform=None, vnpu_plan=None):
    """Read a verified latency profile on the project topology."""

    def read(name):
        (member,) = (m for m in archive if m.isfile() and m.name.endswith("/" + name))
        return json.load(archive.extractfile(member))

    exit_info = read("profile_exit.json")
    meta = read("profile_manifest.json")
    dp = read("latency_plan.json")
    stages = read("recommended_hetero_plan.json")["stages"]
    observed = meta["hetero_plan"]["stages"]
    cfg = meta["engine_config"]
    triple = pp3_uniform is not None
    uniform = pp3_uniform if triple else [12] * 4
    cores = PP3_CORES if triple else PP4_CORES[transport]
    nodes = PP3_HOSTS if triple else ("53", "53", "55", "55")
    if triple and (
        transport != "gloo"
        or meta["hetero_plan"].get("gloo_links") != PP3_LINKS
        or [s["soc"] for s in observed] != ["910B", "910B", "310P"]
    ):
        raise ValueError("Wrong PP3 topology")
    limits = dict(
        num_layers=sum(uniform),
        max_model_len=4608,
        max_num_batched_tokens=16384,
        max_num_seqs=96,
        block_size=128,
        num_gpu_blocks_override=3456,
    )
    work = meta["workload"]
    cut = [s["layers"] for s in stages]
    ips = [addresses[h] for h in nodes]
    reports = meta["startup_reports"]
    mixed = vnpu_plan is not None and vnpu_plan.get("token_budget") == 4096
    if mixed:
        limits["max_num_batched_tokens"] = 4096
        if work.get("mixed_chunk_size") != 512 or not work.get("staggered"):
            raise ValueError("Missing wide mixed Gloo profile")
    if vnpu_plan is not None and vnpu_plan.get("hybrid_pp4"):
        cores = HYBRID_CORES
        limits.update(max_num_seqs=42, num_gpu_blocks_override=1536)
        rates = [None, None, HYBRID_HBM[:2], [HYBRID_HBM[0], HYBRID_HBM[2]]]
        if (
            triple or transport != "gloo" or not mixed or len(reports) != 4
            or not vnpu_plan.get("cann_hbm")
            or vnpu_plan.get("hbm_gbps") != HYBRID_HBM
            or any(
                [r.get("vnpu_fraction", "1") for r in rows] != ["1", "1", "1/2", "1"]
                or [r.get("hbm_gbps") for r in rows] != rates
                for rows in (observed, stages, reports)
            )
            or [r.get("hbm_target_gbps") for r in reports[2:]] != [616.9, 308.45]
            or reports[2].get("vnpu_cube_cores") != 10
            or not 24 * 2**30 <= reports[2].get("vnpu_memory_bytes", 0) <= 32 * 2**30
            or any(r.get("npu_core_limit") for r in reports[:3])
            or reports[3].get("npu_core_limit", {}).get("original")
            != {"cube_core_num": 20, "vector_core_num": 40}
            or reports[3].get("npu_core_limit", {}).get("effective")
            != {"cube_core_num": 5, "vector_core_num": 10}
        ):
            raise ValueError("Unverified hybrid PP4 template, CANN limits or HBM pacing")
    elif vnpu_plan is not None and vnpu_plan.get("cann_hbm"):
        cores = CANN_PP4
        limits.update(max_num_seqs=42, num_gpu_blocks_override=1536)
        rates = [None, None, [1233.8, 1233.8], [1233.8, 1233.8]]
        if (
            triple or transport != "gloo" or not mixed or len(reports) != 4
            or any(
                any(r.get("vnpu_fraction", "1") != "1" for r in rows)
                or [r.get("hbm_gbps") for r in rows] != rates
                for rows in (observed, stages, reports)
            )
            or [r.get("hbm_target_gbps") for r in reports[2:]] != [616.9, 308.45]
            or [r.get("npu_core_limit", {}).get("effective") for r in reports[2:]]
            != [dict(cube_core_num=n, vector_core_num=2*n) for n in (10, 5)]
        ):
            raise ValueError("Unverified PP4 CANN quotas or HBM pacing")
    elif vnpu_plan is not None:
        uniform = list(map(int, vnpu_plan["vnpu_baseline"].split(",")))
        cores = "1,1,1,1"
        limits.update(max_num_seqs=42, num_gpu_blocks_override=1536)
        full, half, quarter = vnpu_plan["hbm_gbps"]
        if (
            triple or transport != "gloo"
            or [r.get("vnpu_cube_cores") for r in reports[2:]] != [10, 5]
            or any(
                [r.get("vnpu_fraction", "1") for r in rows] != ["1","1","1/2","1/4"]
                or [r.get("hbm_gbps") for r in rows[2:]] != [[full, half], [full, quarter]]
                for rows in (observed, stages, reports)
            )
        ):
            raise ValueError("Unverified PP4 vNPU configuration")
    if (
        not exit_info["profile_and_planning_completed"]
        or exit_info["returncode"]
        or not meta["complete"]
        or len(reports) != len(uniform)
        or meta["transport"] != {"hccl": "native_hccl", "gloo": "cpu_gloo"}[transport]
        or any(cfg[k] != value for k, value in limits.items())
        or cfg["enable_prefix_caching"] is not False
        or work["max_tokens"] != (6 if mixed else 1)
        or (not mixed and sum(map(len, work["iteration_prompts"])) != 64)
        or (mixed and len(work["iteration_prompts"]) != 34)
        or sum(map(len, work["warmup_iteration_prompts"])) != 32
        or [s["layers"] for s in observed] != uniform
        or any(
            [s["node_ip"] for s in rows] != ips
            or [s.get("npu_core_fraction", "1") for s in rows] != cores.split(",")
            for rows in (observed, stages)
        )
        or dp["objective"] != "latency"
        or dp["workload"] != "prefill"
        or not dp["memory_feasibility_checked"]
        or dp["partitions"] != cut
        or any(type(i) is not int or i <= 0 for i in cut)
        or sum(cut) != sum(uniform)
    ):
        raise ValueError(
            "Invalid PP3 latency profile"
            if triple
            else "Invalid CodeLlama PP4 latency profile"
        )
    checkpoint = None
    if transport == "hccl":
        (checkpoint,) = {r["checkpoint_sha256"] for r in reports}
        if not lower_hex(checkpoint):
            raise ValueError("Invalid checkpoint")
    return cut, checkpoint


def read_profile(
    path, mode, digest, fractions=DEFAULT_CORES, head="53", *, settings=None
):
    """Read a verified head archive without extracting files or running old code."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Profile archive mismatch for {mode}")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:

        def read(name):
            (item,) = (m for m in archive if m.isfile() and m.name.endswith("/" + name))
            return json.load(archive.extractfile(item))

        receipt = read("profile_exit.json")
        manifest = read("profile_manifest.json")
        plan = read("recommended_hetero_plan.json")
    hosts = [head, "55" if mode == "pair" else head]
    workload = manifest["workload"]
    dataset = HASHES["train_600.jsonl"]
    if settings:
        dataset = settings["train_sha256"]
        config = manifest["engine_config"]
        if (
            config["max_num_batched_tokens"] != settings["token_budget"]
            or config["max_model_len"] != settings["max_model_len"]
            or config["num_gpu_blocks_override"] != settings["kv_blocks"]
            or config["max_num_seqs"] != 96
            or config["block_size"] != 128
            or config["enable_prefix_caching"] is not False
            or workload["ttft_calibration"]
            or sum(map(len, workload["iteration_prompts"])) != 64
            or sum(map(len, workload["warmup_iteration_prompts"])) != 32
        ):
            raise ValueError("Incompatible pure prefill calibration")
    if (
        receipt["role"] != "head"
        or receipt["returncode"] != 0
        or receipt["profile_and_planning_completed"] is not True
        or manifest["complete"] is not True
        or manifest["transport"] != "native_hccl"
        or workload["dataset_sha256"] != dataset
        or workload["max_tokens"] != 1
        or [s["node_ip"] for s in plan["stages"]]
        != [f"141.147.135.{host}" for host in hosts]
        or [s["npu_core_fraction"] for s in plan["stages"]] != fractions.split(",")
    ):
        raise ValueError(f"Incomplete or incompatible {mode} profile")
    digests = [r["checkpoint_sha256"] for r in manifest["startup_reports"]]
    if len(digests) != 2 or len(set(digests)) != 1 or not lower_hex(digests[0]):
        raise ValueError("Inconsistent checkpoint in profile")
    return layers(json.dumps(plan)), digests[0]


def comparison_runs(recommendations, covered):
    """Merge identical (split, concurrency) cells, never pool different loads."""
    seen = {(tuple(r["layers"]), w) for r in covered for w in r["parallel"]}
    pending: dict[tuple[int, int], list[int]] = {}

    def add(cut, width):
        if (
            not isinstance(cut, list)
            or len(cut) != 2
            or any(type(i) is not int or i < 1 for i in cut)
            or sum(cut) != 28
        ):
            raise ValueError("Invalid PP2 comparison partition")
        key = (cut[0], cut[1])
        if (key, width) not in seen:
            pending.setdefault(key, []).append(width)
            seen.add((key, width))

    for base, high in PAIRS["pair"]:
        add([14, 14], base)
        add([14, 14], high)
    for width, metric in ((12, "p99"), (96, "p90")):
        for goal in (f"{metric}-{width}", "latency", "throughput"):
            add(recommendations[goal], width)
    return [dict(layers=list(k), parallel=sorted(v)) for k, v in pending.items()]


def cases(mode, plan):
    pairs = PAIRS[mode]
    yield "equal", EQUAL, sorted({c for pair in pairs for c in pair})
    if plan != EQUAL:
        yield "edge", plan, [c for _, c in pairs]


def idle_cards(info):
    free = []
    for line in info.splitlines():
        if re.fullmatch(rb"PP4_DSMI_PROBE [0-7]", line):
            free.append(line[-1:])
            continue
        _, marker, tail = line.partition(b"No running processes found in NPU ")
        if marker and tail.strip(b"| ").strip() in [str(i).encode() for i in range(8)]:
            free.append(tail.strip(b"| ").strip())
    return sorted({i.decode() for i in free})


class Experiment:
    def __init__(self, state, head, peer, *, job_dir=None):
        self.job_dir = job_dir
        self.source = SOURCE
        self.source_sha256 = None
        self.targets = {"53": head, "55": peer}
        self.head = "53"
        self.run = "vlm-" + secrets.token_hex(6)
        self.out = state / "outbox"
        self.out.mkdir(parents=True, exist_ok=True)
        self.work = state / self.run
        self.work.mkdir()
        self.devices = {}
        self.plans = {}
        self.checkpoint = None
        self.unverified = []
        self.service_logs = []
        self.eval_count = 400
        self.fixed_output_tokens = None
        self.core_fractions = DEFAULT_CORES
        self.recommendations = {}
        self.workload = {}
        self.pair_lane = None
        self.comparison_info = {}

    def publish(self, key, data):
        path = self.out / (self.run + "-" + key)
        tmp = path.with_suffix(path.suffix + ".part")
        # The concurrent Windows uploader may briefly have this file open.
        for attempt in range(8):
            try:
                tmp.write_bytes(data)
                tmp.replace(path)
                return
            except PermissionError:
                if attempt == 7:
                    if key.endswith("-tail.log"):
                        print("Skipped locked log preview", key, flush=True)
                        return
                    raise
                time.sleep(0.1)

    def status(self, phase, **details):
        self.phase = phase
        print(self.run, phase, details, flush=True)
        record = dict(
            run=self.run,
            source=self.source,
            data=DATA,
            phase=phase,
            timestamp=time.time(),
            plans=self.plans,
            core_fractions=(
                None if "vnpu_fractions" in self.workload else self.core_fractions
            ),
            recommendations=self.recommendations,
            npus=self.devices,
            head=self.head,
            eval_count=self.eval_count,
            eval_sha256=SAMPLE_SHA
            if self.eval_count == 150
            else HASHES["eval_400.jsonl"],
            **details,
        )
        record.update(self.workload)
        if self.pair_lane is not None:
            api, master = PAIR_PORTS[self.pair_lane]
            record.update(pair_lane=self.pair_lane, api_port=api, master_port=master)
        if self.source_sha256:
            record["source_sha256"] = self.source_sha256
        if self.fixed_output_tokens is not None:
            record.update(fixed_output_tokens=self.fixed_output_tokens, ignore_eos=True)
        if self.job_dir:
            record["job_id"] = self.job_dir.name
            tmp = self.job_dir / "experiment.tmp"
            tmp.write_text(json.dumps(record, indent=2), "utf-8")
            # A Windows heartbeat reader can briefly hold the previous receipt.
            for attempt in range(5):
                try:
                    tmp.replace(self.job_dir / "experiment.json")
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05)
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

    def check_pp4_network(self):
        """Test both directions on the Gloo lane without loading the model."""
        script = Path(__file__).with_name("experiment_status.sh").read_bytes()
        script = script.replace(b"\r\n", b"\n")

        def command(node, role):
            return self.command(
                node, f"timeout 40s bash -s -- pp4_network {node} {role}"
            )

        # Only start a client after our own listener has secured the port.
        # Repeat with a device-bound listener to isolate the return path.
        failed = False
        for server, client, role in (
            ("53", "55", "listen"),
            ("55", "53", "listen"),
            ("55", "53", "pinned"),
        ):
            print(f"client={client} server={server} mode={role}", flush=True)
            with subprocess.Popen(
                command(server, role),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            ) as proc:
                try:
                    proc.stdin.write(script)
                    proc.stdin.close()
                    ready = False
                    for line in proc.stdout:
                        print(line.decode(errors="replace").rstrip(), flush=True)
                        if not ready and line.strip() == b"PP4_READY":
                            ready = True
                            result = subprocess.run(
                                command(client, "connect"), input=script, timeout=35
                            )
                            failed |= result.returncode != 0
                    failed |= proc.wait(timeout=10) != 0 or not ready
                finally:
                    if proc.poll() is None:
                        proc.terminate()
        if failed:
            return 1
        return self.check_pp4_collective()

    def check_pp4_collective(self):
        """Use the real data path, even when the NPU driver is unavailable."""
        if not self.run.startswith("vlm-") or not lower_hex(self.run[4:], 12):
            raise ValueError("Unexpected network check directory")
        raw = Path(__file__).with_name("vlm_edge_node.sh").read_bytes()

        def run(node):
            cmd = (
                f"umask 077 && mkdir {self.run} && cd {self.run} && "
                f"timeout 135s bash -s -- pp4-network-only {node} pair"
            )
            return subprocess.run(
                self.command(node, cmd),
                input=raw.replace(b"\r\n", b"\n"),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=150,
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(run, ("53", "55")))
        for result in results:
            print(result.stdout.decode("utf-8", "replace"), flush=True)
        return int(
            any(
                r.returncode or b"PP4_GLOO_OK" not in r.stdout.splitlines()
                for r in results
            )
        )

    def check_cancel(self):
        if self.job_dir and (self.job_dir / "cancel.json").is_file():
            raise Cancelled(self.job_dir.name)

    def wait_ssh(self, cmd, path, timeout):
        """Interrupt only this SSH client. running() owns remote cleanup."""
        with (
            path.open("wb") as out,
            subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT
            ) as proc,
        ):
            deadline = time.monotonic() + timeout
            try:
                while proc.poll() is None:
                    self.check_cancel()
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise subprocess.TimeoutExpired(cmd, timeout)
                    try:
                        proc.wait(timeout=min(2, left))
                    except subprocess.TimeoutExpired:
                        continue
                if proc.returncode:
                    raise subprocess.CalledProcessError(proc.returncode, cmd)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=10)
        return path.read_bytes()

    def remote(self, host, cmd, timeout=90, payload=b""):
        return subprocess.check_output(
            self.command(host, cmd), input=payload, timeout=timeout
        )

    def node(self, host, mode, action, args="", timeout=90, *, log=None):
        cmd = f"cd {self.run} && bash node.sh {action} {host} {mode} {args}"
        if action in (
            "pp4-input",
            "pp4-info",
            "pp4-gloo-probe",
            "pp3-info",
            "pp3-input",
            "pp3-link",
            "pp3-retire-idle",
            "recover-peer",
            "check-slo",
            "recover-slo",
        ):
            cmd += " 2>&1"
            try:
                return self.remote(host, cmd, timeout)
            except subprocess.CalledProcessError as exc:
                self.publish(f"{action}-{host}-failed.log", exc.output)
                print(exc.output[-1500:].decode(errors="replace"), flush=True)
                raise
        if self.job_dir and action in ("ready", "prepare", "wait-ports", "bench"):
            self.check_cancel()
            path = log or self.work / f"{mode}-{action}.log"
            try:
                return self.wait_ssh(self.command(host, cmd), path, timeout)
            except (OSError, subprocess.SubprocessError, Cancelled):
                if log is None and path.is_file():
                    self.publish(path.name, path.read_bytes())
                raise
        if log is not None:
            with log.open("wb") as out:
                subprocess.run(
                    self.command(host, cmd),
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                    check=True,
                )
            return log.read_bytes()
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
        return hashlib.sha256(raw).hexdigest()

    @contextmanager
    def running(self, mode, action, split=EQUAL):
        self.check_cancel()
        procs = {}
        key = mode + "-" + action + "-" + split.replace(",", "-")
        hosts = ["53", "55"] if mode == "pair" and action != "client" else [self.head]
        if mode == "triple":
            hosts = PP3_HOSTS
        stop = "stopclient" if action == "client" else "stop"
        clean = True
        logs = [f"{key}-{host}.log" for host in hosts]
        profiling = action in ("profile", "ttft")
        if profiling:
            self.status(key + "-profiling", logs=logs)
        elif action == "client":
            self.status("client-preparing", logs=logs)
        else:
            self.status(key + "-starting", layers=split, logs=logs)
            # Wait before starting either host. Otherwise the ready probe may
            # time out while the head waits for the old TCP sockets to close.
            self.node(self.head, mode, "wait-ports", timeout=160)
        try:
            for host in hosts:
                args = (
                    "" if action == "client" else self.devices[mode][host] + " " + split
                )
                if action == "serve" and self.checkpoint:
                    args += " " + self.checkpoint
                env = ""
                if action == "serve" or profiling:
                    valid = self.core_fractions in CORE_PAIRS or (
                        self.core_fractions == PP4_CORES.get(self.workload.get("pp4"))
                    )
                    if mode == "triple":
                        valid = "vnpu_nodes" in self.workload or self.core_fractions == PP3_CORES
                    if self.workload.get("selected_ranks"):
                        valid = self.core_fractions == (
                            "1,1,1/3"
                            if self.workload.get("pp4")
                            else "1"
                            if self.workload.get("pp3")
                            else "1/7"
                        )
                    if self.workload.get("cann_hbm"):
                        valid = (mode == "pair" and action == "profile"
                                 and split == "12,12,12,12"
                                 and self.core_fractions == (
                                     HYBRID_CORES if self.workload.get("hybrid_pp4")
                                     else CANN_PP4
                                 ))
                    if "cann_nodes" in self.workload:
                        valid = (
                            action == "profile"
                            and split == ("10,9,9" if mode == "triple" else EQUAL)
                            and self.core_fractions == (
                                "1,1/2,1" if mode == "triple" else "1/2,1/4"
                            )
                        )
                    if self.workload.get("hybrid_pp4") and action == "serve":
                        valid = (
                            mode == "pair" and self.core_fractions == HYBRID_CORES
                            and split in self.workload.get("profiled_splits", [])
                        )
                    if not valid:
                        raise ValueError("Unsupported PP2 core fractions")
                    env = f"NPU_CORE_FRACTIONS={self.core_fractions} "
                    if "vnpu_nodes" in self.workload:
                        expected = {"pair": EQUAL, "triple": "10,9,9"}
                        serving = (
                            action == "serve" and self.workload.get("slo_mode") == mode
                            and split in [
                                ",".join(map(str, row["layers"]))
                                for row in self.workload["matrix"]
                            ]
                        )
                        if not serving and (action != "profile" or expected.get(mode) != split):
                            raise ValueError("Unexpected dual-host vNPU execution")
                        env = "PP2_MIXED=1 " if self.workload.get("mixed_profile") else ""
                    if "vnpu55" in self.workload:
                        if self.workload.get("pp4"):
                            allowed = self.workload.get("profiled_splits")
                            if mode != "pair" or (
                                (action != "serve" or split not in allowed)
                                if allowed
                                else (action != "profile"
                                      or split != self.workload["vnpu_baseline"])
                            ):
                                raise ValueError("Unapproved PP4 phase or split")
                        elif (
                            action not in ("profile", "serve")
                            or mode != "local"
                            or host != "55"
                        ):
                            raise ValueError("Only 55 local vNPU PP2 is supported")
                        rates = self.workload.get("hbm_gbps", [])
                        env = "VNPU55=" + (",".join(map(str, rates)) or "native") + " "
                        if self.workload.get("mixed_profile"):
                            env += "PP2_MIXED=1 "
                    if action == "ttft":
                        args += " " + str(self.fixed_output_tokens or 1024)
                cmd = (
                    f"cd {self.run} && {env}bash node.sh {action} {host} {mode} {args}"
                )
                log = self.work / f"{key}-{host}.log"
                with log.open("wb") as output:
                    proc = subprocess.Popen(
                        self.command(host, cmd),
                        stdin=subprocess.DEVNULL,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                    )
                    procs[host] = (proc, log)
            if profiling:
                # Only the head writes the plan. The headless MP peer can wait
                # forever for another RPC until we stop our own container.
                head = procs[self.head][0]
                deadline = time.monotonic() + 3900
                next_update = 0
                last = {}
                while head.poll() is None:
                    self.check_cancel()
                    if any(
                        p.poll() not in (None, 0)
                        for h, (p, _) in procs.items()
                        if h != self.head
                    ):
                        raise RuntimeError(key + " peer failed")
                    if time.monotonic() >= next_update:
                        for host, (_, log) in procs.items():
                            try:
                                with log.open("rb") as reader:
                                    reader.seek(max(0, log.stat().st_size - 4096))
                                    tail = reader.read(4096)
                            except OSError:
                                continue
                            if tail and last.get(host) != tail:
                                self.publish(log.stem + "-tail.log", tail)
                                last[host] = tail
                        next_update = time.monotonic() + 30
                    if time.monotonic() > deadline:
                        raise TimeoutError(key)
                    time.sleep(3)
                for host, (proc, _) in procs.items():
                    if proc.poll() not in (None, 0):
                        raise RuntimeError(key + " failed on " + host)
            else:
                self.node(
                    self.head,
                    mode,
                    "prepare" if action == "client" else "ready",
                    timeout=1650,
                )
                if any(p.poll() is not None for p, _ in procs.values()):
                    raise RuntimeError(key + " exited early")
                if action == "serve":
                    self.service_logs = logs
                self.status(key + "-ready", logs=logs)
            yield
        finally:
            if action == "serve":
                self.service_logs = []
            for host, (proc, log) in reversed(procs.items()):
                try:
                    self.node(host, mode, stop)
                    # If the head fails while Docker on a peer is still starting,
                    # the first inspect can precede container creation.
                    if {"vnpu_nodes", "cann_nodes"} & self.workload.keys():
                        for _ in range(6):
                            if proc.poll() is not None:
                                break
                            time.sleep(2)
                            if proc.poll() is None:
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
                raw = log.read_bytes()
                self.publish(log.name, raw)
                if action != "client" and host in self.workload.get("vnpu_nodes", {}) and (
                    mode == "pair" or host == "53"
                ):
                    vid = 100 + 16 * self.workload["vnpu_nodes"][host]
                    if f"已回收本轮 vNPU {vid}".encode() not in raw:
                        clean = False
                        print("Check vNPU cleanup", host, vid, flush=True)
                if host == "55" and self.workload.get("hybrid_pp4"):
                    card = int(self.devices[mode][host].split(",")[0])
                    vid = 100 + 16 * card
                    if (f"已回收本轮 vNPU {vid}".encode() not in raw
                            or f"已创建并核对本轮 vNPU {vid} (vir10_3c_32g)".encode() not in raw):
                        clean = False
                        print("Check hybrid vNPU creation and cleanup", host, vid, flush=True)
                if (host == "55" and "vnpu55" in self.workload
                        and (action == "serve" or self.workload.get("pp4"))):
                    for card in self.workload["vnpu55"]:
                        vid = 100 + 16 * card
                        if (f"Destroy vnpu {vid} success".encode() not in raw
                                and f"已回收本轮 vNPU {vid}".encode() not in raw):
                            clean = False
                            print("Check vNPU cleanup", host, vid, flush=True)
            if not clean:
                raise RuntimeError("Cleanup not confirmed for " + key)

    def select_devices(self, host, mode, required=None):
        count = 2 if mode == "local" or self.workload.get("pp4") else 1
        if self.workload.get("selected_ranks"):
            count = 2 if self.workload.get("pp4") and host == "53" else 1
        info = self.node(host, mode, "check")
        selected = []
        available = idle_cards(info)
        if host == "63":
            available = [
                str(i)
                for i in range(8)
                if f"PP3_IDLE_DEVICE {i}".encode() in info.splitlines()
            ]
            self.publish("triple-inventory-63.log", info)
        cards = available if required is None else required.split(",")
        if "cann_nodes" in self.workload:
            if host != "63":
                self.publish(f"{mode}-inventory-{host}.log", info)
            cards = [c for c in cards if c in available]
        elif mode == "pair" and (
            (self.workload.get("vnpu_baseline") and host == "53")
            or self.workload.get("cann_hbm")
        ):
            self.publish(f"pair-inventory-{host}.log", info)
            # Every candidate is locked by paired_cards for this experiment.
            cards = [c for c in cards if c in available]
        elif required is not None and (
            len(cards) != count
            or len(set(cards)) != count
            or not set(cards).issubset(available)
        ):
            raise RuntimeError(f"Profile devices unavailable on {host}: {required}")
        for card in cards:
            key = f"{mode}-probe-{host}-{card}.log"
            try:
                raw = self.node(
                    host, mode, "probe", card, timeout=210 if host == "63" else 150
                )
            except subprocess.CalledProcessError as exc:
                self.publish(key, exc.output)
                if exc.returncode != 4:
                    raise
                print("Skipped unavailable NPU", host, card)
                continue
            self.publish(key, raw)
            if b"NPU_OPEN_OK" not in raw.splitlines():
                raise RuntimeError("Missing probe receipt")
            selected.append(card)
            if len(selected) == count:
                return ",".join(selected)
        raise RuntimeError(f"Not enough usable idle NPUs on {host}")

    def recover_peer(self, parent, cards):
        """Match the failed job and creation receipt before stopping its own peer."""
        record = json.loads((self.out.parent / parent / "experiment.json").read_bytes())
        run = record["run"]
        if (
            record["job_id"] != parent or record["phase"] != "failed"
            or record["failed_step"] != "pair-profile-14-14-profiling"
            or record.get("vnpu_nodes") != cards
            or record.get("npus") != {"pair": {h: str(i) for h, i in cards.items()}}
            or not run.startswith("vlm-") or not lower_hex(run[4:], 12)
        ):
            raise ValueError("Wrong previous profile")
        log = self.out.parent / run / "pair-profile-14-14-55.log"
        raw = log.read_bytes()
        vid = 100 + 16 * cards["55"]
        if f"已创建并核对本轮 vNPU {vid} (vir05_1c_16g)".encode() not in raw:
            raise ValueError("Unverified virtual device owner")
        self.status("verifying-previous-peer", previous_run=run)
        self.node("55", "pair", "recover-peer", f"{run} {cards['55']}", timeout=125)

    def recover_slo(self, params):
        """Retry only a matching failed PP2 startup, checking both hosts first."""
        original = params.copy()
        prior = original.pop("recover_slo")
        parent = prior["parent"]
        directory = self.out.parent / parent
        receipt = json.loads((directory / "status.json").read_bytes())
        record = json.loads((directory / "experiment.json").read_bytes())
        run = record["run"]
        cards = original["vnpu_nodes"]
        if (
            receipt["id"] != parent
            or receipt["status"] != "failed"
            or receipt["commit"] != self.source
            or receipt["parameters"] != original
            or receipt["experiment"] != record
            or record["job_id"] != parent
            or record["phase"] != "failed"
            or record["failed_step"] != "pair-serve-14-14-starting"
            or record["vnpu_nodes"] != cards
            or record["npus"] != {"pair": {h: str(i) for h, i in cards.items()}}
            or not re.fullmatch(r"vlm-[0-9a-f]{12}", run)
            or run == self.run
            or any(self.out.glob(run + "-pair-split-*-recorded.json"))
        ):
            raise ValueError("Unverified failed PP2 startup")
        for host, template in (("53", "vir10_3c_16g"), ("55", "vir05_1c_16g")):
            log = self.out.parent / run / f"pair-serve-14-14-{host}.log"
            vid = 100 + 16 * cards[host]
            raw = log.read_bytes()
            expected = f"已创建并核对本轮 vNPU {vid} ({template})".encode()
            if expected not in raw.splitlines() or "已回收本轮".encode() in raw:
                raise ValueError("Missing exclusive PP2 creation evidence")
        for action in ("check-slo", "recover-slo"):
            self.status(action, previous_run=run)
            for host in ("53", "55"):
                self.check_cancel()
                args = f"{run} {cards[host]} {prior[host]}"
                result = self.node(host, "pair", action, args, timeout=185)
                self.publish(f"{action}-{host}.log", result)

    def profile(self, mode):
        hosts = [self.head] if mode == "local" else ["53", "55"]
        if mode == "triple":
            hosts = PP3_HOSTS
        self.status(mode + "-checking")
        if "cann_nodes" in self.workload:
            self.devices[mode] = {
                h: self.select_devices(
                    h, mode, required=",".join(map(str, self.workload["cann_nodes"][h]))
                )
                for h in hosts
            }
        elif "vnpu_nodes" in self.workload:
            cards = self.workload["vnpu_nodes"]
            self.devices[mode] = {
                h: self.select_devices(h, mode, required=str(cards[h])) for h in hosts
            }
        elif "vnpu55" in self.workload:
            required = ",".join(map(str, self.workload["vnpu55"]))
            self.devices[mode] = {
                self.head: self.select_devices(self.head, mode, required=required)
            }
        else:
            self.devices[mode] = {h: self.select_devices(h, mode) for h in hosts}
        split = "10,9,9" if mode == "triple" else EQUAL
        if {"vnpu_nodes", "cann_nodes"} & self.workload.keys():
            self.node(self.head, mode, "wait-ports", timeout=160)
        with self.running(mode, "profile", split):
            raw = self.node(self.head, mode, "plan")
            if "cann_nodes" in self.workload:
                stages = json.loads(raw)["stages"]
                cut = [s["layers"] for s in stages]
                if (
                    len(cut) != (3 if mode == "triple" else 2)
                    or any(type(n) is not int or n < 1 for n in cut)
                    or sum(cut) != 28
                    or any(s.get("vnpu_fraction", "1") != "1" for s in stages)
                    or [s.get("npu_core_fraction", "1") for s in stages]
                    != self.core_fractions.split(",")
                ):
                    raise ValueError("Invalid physical Qwen plan")
                self.plans[mode] = ",".join(map(str, cut))
            elif mode == "triple":
                stages = json.loads(raw)["stages"]
                cut = [s["layers"] for s in stages]
                if (
                    len(cut) != 3 or any(type(n) is not int or n < 1 for n in cut)
                    or sum(cut) != 28
                    or [s.get("vnpu_fraction", "1") for s in stages] != ["1","1/2","1"]
                ):
                    raise ValueError("Invalid virtual PP3 plan")
                self.plans[mode] = ",".join(map(str, cut))
            else:
                self.plans[mode] = layers(raw)
        self.status(mode + "-recommendation", layers=self.plans[mode])
        for host in hosts:
            self.archive(host, mode + "-profile", f"results/{mode}/profile-{split.replace(',', '-')}")

    def resume_profiles(self, params):
        """Recover both plans before allocating a service or launching EvalScope."""
        parent = params["resume_from"]
        report = json.loads((self.out.parent / parent / "experiment.json").read_bytes())
        run = report["run"]
        if (
            not run.startswith("vlm-")
            or not lower_hex(run[4:], 12)
            or report["job_id"] != parent
            or report["source"] != SOURCE
            or report["data"] != DATA
            or report["phase"] != "failed"
            or report["failed_step"] != "pair-profiling"
        ):
            raise ValueError("Expected a failed paired profile before benchmarking")
        for mode, kind in (("local", "profile"), ("pair", "diagnostics")):
            archive = self.out / f"{run}-{mode}-{kind}-53.tar.gz"
            plan, checkpoint = read_profile(archive, mode, params["archives"][mode])
            if self.checkpoint and checkpoint != self.checkpoint:
                raise ValueError("Local and paired profiles used different weights")
            self.checkpoint = checkpoint
            self.plans[mode] = plan
        for mode in PAIRS:
            hosts = ("53", "55") if mode == "pair" else ("53",)
            self.devices[mode] = {
                host: self.select_devices(host, mode, report["npus"][mode][host])
                for host in hosts
            }
        self.status("profiles-reused", parent=parent, archives=params["archives"])

    def _verify_receipt(self, expected, phase, **fields):
        path = self.out / f"{expected['run']}-{phase}.json"
        record = json.loads(path.read_bytes())
        required = dict(expected, phase=phase, **fields)
        if any(record.get(k) != val for k, val in required.items()):
            raise ValueError(f"Incompatible receipt: {expected['job_id']} {phase}")

    def verified_groups(self, params):
        """Skip only measured groups from a matching fixed-sample experiment."""
        completed = params["completed"]
        validate_completed(completed, self.plans)
        reused = {}
        for parent, groups in completed.items():
            previous = self.out.parent / parent / "experiment.json"
            report = json.loads(previous.read_bytes())
            run = report["run"]
            if (
                self.eval_count != 150
                or not run.startswith("vlm-")
                or not lower_hex(run[4:], 12)
                or report["phase"] not in ("failed", "needs-review", "finished")
                or report["job_id"] != parent
            ):
                raise ValueError("Incompatible previous experiment")
            expected = dict(
                job_id=parent,
                run=run,
                source=SOURCE,
                data=DATA,
                plans=self.plans,
                npus=self.devices,
                eval_count=150,
                eval_sha256=SAMPLE_SHA,
            )

            self._verify_receipt(
                expected,
                "profiles-reused",
                parent=params["resume_from"],
                archives=params["archives"],
            )
            for group, digest in groups.items():
                for stage, n in (("warmup", 100), ("eval", 150)):
                    self._verify_receipt(
                        expected,
                        f"{group}-{stage}-done",
                        counts_verified=True,
                        progress=dict(
                            source="summary", completed=n, success=n, failed=0
                        ),
                    )
                self._verify_receipt(
                    expected, group + "-recorded", counts_verified=True
                )
                archive = self.out / f"{run}-{group}-53.tar.gz"
                if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Archive mismatch: {parent} {group}")
                reused[group] = dict(job_id=parent, run=run, sha256=digest)
        self.status("groups-reused", groups=reused)
        return reused

    def fill_probes(self, rounds):
        """Collect paired one-token bursts on one warm, even PP4 deployment."""
        self.workload.update(
            scheduler_fill_rounds=rounds, probe_output_tokens=1, probe_ignore_eos=True
        )
        # One training-set warmup. Each subsequent client sees precisely
        # the first C inputs and no replacements for completed requests.
        waves = [(0, 32)]
        for i in range(1, rounds + 1):
            widths = (32, 48) if i % 2 else (48, 32)
            waves.extend((i, c) for c in widths)
        for i, width in waves:
            self.check_cancel()
            phase = f"pair-fill-{i:02d}-{width}"
            count = width if i else 100
            path = self.work / (phase + ".log")
            self.status(phase, expected=count, logs=[path.name, *self.service_logs])
            try:
                raw = self.node(
                    self.head, "pair", "bench",
                    f"split-12-12-12-12 {width} fill-{i:02d}", timeout=900, log=path,
                )
                marker = f"Verified fixed output on {count} requests, 1 tokens each"
                if marker.encode() not in raw:
                    raise ValueError(f"{phase}: missing one-token verification")
            except (OSError, subprocess.SubprocessError, Cancelled, ValueError):
                if path.is_file():
                    self.publish(phase + "-failed.log", path.read_bytes())
                raise
        self.archive(self.head, "pair-fill", "client/pair-split-12-12-12-12-*-fill-*")
        self.status("pair-fill-recorded", counts_verified=True, probes=2 * rounds)

    def bench(self, mode, label, width):
        self.check_cancel()
        key = f"{mode}-{label}-{width}"
        self.status(key + "-started")
        parts = []
        ok = True
        for part, expected in (("warmup", 100), ("eval", self.eval_count)):
            phase = key + "-" + part
            path = self.work / (phase + ".log")
            self.status(phase, expected=expected, logs=[path.name, *self.service_logs])
            suffix = " 150" if expected == 150 else ""
            if self.fixed_output_tokens is not None:
                suffix = f" {expected} {self.fixed_output_tokens}"
            try:
                log = self.node(
                    self.head,
                    mode,
                    "bench",
                    f"{label} {width} {part}{suffix}",
                    timeout=7250,
                    log=path,
                )
            except (OSError, subprocess.SubprocessError, Cancelled):
                if path.is_file():
                    parts.append(path.read_bytes())
                self.publish(key + "-failed.log", b"\n".join(parts))
                raise
            parts.append(log)
            progress = benchmark_progress(log.decode("utf-8", "replace"), expected)
            verified = bool(progress and progress.get("success") == expected)
            ok &= verified
            self.status(phase + "-done", counts_verified=verified, progress=progress)
        self.publish(key + ".log", b"\n".join(parts))
        self.archive(self.head, key, f"client/{key}-warmup client/{key}-eval")
        if not ok:
            self.unverified.append(key)
        self.status(key + "-recorded", counts_verified=ok)

    def profiled_runs(self, mode, baseline):
        """Compute both objectives from one trace under the selected core limits."""
        self.node(self.head, mode, "wait-ports", timeout=160)
        with self.running(mode, "profile"):
            self.check_cancel()
        self.status(mode + "-planning")
        key = mode + "-profile"
        for host in self.devices[mode]:
            digest = self.archive(host, key, f"results/{mode}/profile-14-14")
            if host == self.head:
                latency, checkpoint = read_profile(
                    self.out / f"{self.run}-{key}-{host}.tar.gz",
                    mode,
                    digest,
                    self.core_fractions,
                    head=host,
                    **({"settings": self.workload} if self.workload else {}),
                )
                if self.checkpoint not in (None, checkpoint):
                    raise ValueError("EdgeShard and TTFT checkpoints differ")
                self.checkpoint = checkpoint
        data = self.node(self.head, mode, "policies", timeout=180)
        self.publish(mode + "-policies.json", data)
        policies = json.loads(data)
        runs = [baseline]
        for goal in ("latency", "throughput"):
            plan = policies[goal]
            counts = plan["partitions"]
            if (
                plan["objective"] != goal
                or not isinstance(counts, list)
                or len(counts) != 2
                or any(type(n) is not int or n < 1 for n in counts)
                or sum(counts) != 28
                or not plan["memory_feasibility_checked"]
            ):
                raise ValueError("Invalid profiled split for " + goal)
            if goal == "latency" and ",".join(map(str, counts)) != latency:
                raise ValueError("Inconsistent latency recommendation")
            self.recommendations[goal] = counts
            if not any(row["layers"] == counts for row in runs):
                runs.append({"layers": counts, "parallel": [b for _, b in PAIRS[mode]]})
        self.status(mode + "-recommendations", runs=runs)
        return runs

    def ttft_runs(self, mode, baseline, only_new=False):
        """Replay one capture, then measure each distinct target cut once."""
        self.node(self.head, mode, "wait-ports", timeout=160)
        with self.running(mode, "ttft"):
            self.check_cancel()
        self.status("ttft-replaying")
        cap = self.fixed_output_tokens or 1024
        data = self.node(self.head, mode, "rank", str(cap), timeout=700)
        result = json.loads(data)
        if self.workload and (
            result["sample_sha256"] != self.workload["eval_sha256"]
            or result["token_budget"] != self.workload["token_budget"]
        ):
            raise ValueError("TTFT replay does not match the benchmark workload")
        self.publish("ttft-ranking.json", data)
        checkpoint = result["checkpoint"]
        if (
            not lower_hex(checkpoint, 64)
            or self.checkpoint not in (None, checkpoint)
            or result["fractions"] != self.core_fractions.split(",")
            or result["cap"] != cap
        ):
            raise ValueError("Inconsistent TTFT calibration")
        self.checkpoint = checkpoint
        # A control can only cover the same partition AND tested concurrency.
        prior = {(tuple(r["layers"]), c) for r in baseline for c in r["parallel"]}
        runs = (
            []
            if only_new
            else [dict(layers=r["layers"], parallel=r["parallel"][:]) for r in baseline]
        )
        targets = []
        metrics = {
            c: metric for pair, metric in zip(PAIRS[mode], ("p99", "p90")) for c in pair
        }
        high = {c for _, c in PAIRS[mode]}
        for width, metric in metrics.items():
            label = f"{metric}-{width}"
            rows = result["rankings"][label]
            cut = rows[0]["partition"]
            if (
                not isinstance(cut, list)
                or len(cut) != 2
                or any(type(n) is not int or n < 1 for n in cut)
                or sum(cut) != 28
                or rows[0][metric] != min(row[metric] for row in rows)
            ):
                raise ValueError("Invalid TTFT recommendation")
            self.recommendations[label] = cut
            if width in high and (tuple(cut), width) not in prior:
                targets.append((cut, width))
        for cut, width in targets:
            existing = next((r for r in runs if r["layers"] == cut), None)
            if existing is None:
                runs.append(dict(layers=cut, parallel=[width]))
            elif width not in existing["parallel"]:
                existing["parallel"].append(width)
        self.status(
            "ttft-recommendations", runs=runs, controls=baseline if only_new else []
        )
        for host in self.devices[mode]:
            self.archive(host, mode + "-ttft", f"results/{mode}/ttft-14-14")
        return runs

    def previous_comparison(self, name, *, prefill=False):
        """Use only completed local runs matching the pinned hardware and inputs."""
        parent = self.out.parent / name
        state = json.loads((parent / "status.json").read_bytes())
        rec = state["experiment"]
        run = rec["run"]
        if (
            state["id"] != name
            or state["status"] != "passed"
            or rec["job_id"] != name
            or rec["phase"] != "finished"
            or rec["unverified"]
            or not run.startswith("vlm-")
            or not lower_hex(run[4:], 12)
            or rec["source"] != self.source
            or rec.get("source_sha256") is not None
            or rec["data"] != DATA
            or rec["head"] != self.head
            or rec["npus"] != self.devices
            or rec["core_fractions"] != self.core_fractions
            or rec["eval_count"] != 150
            or rec["ignore_eos"] is not True
            or any(rec[k] != v for k, v in self.workload.items())
            or (not prefill and rec["fixed_output_tokens"] != self.fixed_output_tokens)
        ):
            raise ValueError("Previous measurement does not match this comparison")
        return rec

    def comparison(self, params):
        """Profile both objectives once and measure only missing cells."""
        mode = "pair"
        controls = []
        ttft_from = params.get("ttft_from")
        if ttft_from:
            previous = self.previous_comparison(ttft_from)
            ranking = json.loads(
                (self.out / (previous["run"] + "-ttft-ranking.json")).read_bytes()
            )
            self.checkpoint = ranking["checkpoint"]
            if (
                not lower_hex(self.checkpoint)
                or ranking["cap"] != self.fixed_output_tokens
                or ranking["sample_sha256"] != self.workload["eval_sha256"]
                or ranking["token_budget"] != self.workload["token_budget"]
                or ranking["fractions"] != self.core_fractions.split(",")
            ):
                raise ValueError("Wrong TTFT parent ranking")
            for key in ("p99-12", "p90-96"):
                cut = ranking["rankings"][key][0]["partition"]
                if previous["recommendations"][key] != cut:
                    raise ValueError("Parent TTFT partition mismatch")
                self.recommendations[key] = cut
            controls = previous["runs"]
        else:
            self.ttft_runs(mode, params["runs"])
        prefill_from = params.get("prefill_from")
        if prefill_from:
            try:
                cached = self.previous_comparison(prefill_from, prefill=True)
                if cached["checkpoint"] != self.checkpoint or cached["prefill_from"]:
                    raise ValueError("Wrong prefill profile source")
                goals = {
                    k: cached["recommendations"][k] for k in ("latency", "throughput")
                }
            except (OSError, KeyError, ValueError, TypeError) as exc:
                print("Collecting fresh prefill profile:", exc, flush=True)
                prefill_from = None
            else:
                self.recommendations.update(goals)
        if not prefill_from:
            self.profiled_runs(mode, params["runs"][0])
        runs = comparison_runs(self.recommendations, controls)
        self.comparison_info = dict(
            checkpoint=self.checkpoint,
            ttft_from=ttft_from,
            prefill_from=prefill_from,
            controls=controls,
        )
        self.status("comparison-plan", runs=runs, **self.comparison_info)
        return runs

    def pair_options(self, params):
        """Prefer idle spares with link up. Keep the known pair as a unit."""
        candidates = params.get("link_candidates")
        if not candidates:
            yield params["devices"]
            return
        spare = {}
        for host, ids in candidates.items():
            raw = self.node(host, "pair", "links", ",".join(map(str, ids[:-1])))
            self.publish(f"pair-links-{host}.log", raw)
            spare[host] = [
                card
                for card in ids[:-1]
                if f"AVAILABLE {card}".encode() in raw.splitlines()
            ]
        for head, peer in product(spare["53"], spare["55"]):
            yield {"53": [head], "55": [peer]}
        yield {host: ids[-1:] for host, ids in candidates.items()}

    @contextmanager
    def paired_cards(self, params):
        """Lock actual physical cards across all lanes until all services exit."""
        while True:
            self.check_cancel()
            for devices in self.pair_options(params):
                with ExitStack() as stack:
                    try:
                        for host in sorted(devices):
                            for card in sorted(devices[host]):
                                path = self.work.parent / f"pp-{host}-{card}.lock"
                                lock_worker(stack.enter_context(path.open("a+b")))
                    except (PermissionError, BlockingIOError):
                        continue
                    yield devices
                    return
            self.status("waiting-for-devices", reason="pair reserved by other lane")
            for _ in range(10):
                self.check_cancel()
                time.sleep(3)

    def wait_pair_cards(self, devices):
        """Wait for all pinned physical cards without touching busy devices."""
        deadline = time.monotonic() + 1800
        while True:
            self.check_cancel()
            busy = [
                host
                for host, ids in devices.items()
                if not set(map(str, ids)).issubset(
                    idle_cards(self.node(host, "pair", "check"))
                )
            ]
            if not busy:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Selected devices are busy on {busy}")
            self.status("waiting-for-devices", busy_hosts=busy, devices=devices)
            for _ in range(10):
                self.check_cancel()
                time.sleep(3)

    def matrix(self, params):
        """Use the same installed model, dataset and measurement path as resume."""
        mode = params["topology"]
        validate_matrix(params)
        self.head = params.get("local_host", "53")
        hosts = ("53", "55") if mode == "pair" else (self.head,)
        if mode == "triple":
            self.head, hosts = "55", PP3_HOSTS
        devices = params.get("devices")
        if params.get("pair_lane"):
            with self.paired_cards(params) as selected:
                if mode == "pair" and "vnpu_baseline" not in params and not params.get("cann_hbm"):
                    self.wait_pair_cards(selected)
                return self.run_matrix(params, mode, hosts, selected)
        return self.run_matrix(params, mode, hosts, devices)

    def recover_profile(self, parent):
        """Check for a completed trace after a local profiling interruption."""
        record = json.loads((self.out.parent / parent / "experiment.json").read_bytes())
        run = record["run"]
        if (
            record["job_id"] != parent
            or record["phase"] != "failed"
            or record["failed_step"] != "local-profile-14-14-profiling"
            or not run.startswith("vlm-")
            or not lower_hex(run[4:], 12)
            or record["source"] != self.source
            or record["head"] != self.head
            or record["npus"] != self.devices
            or record["core_fractions"] != self.core_fractions
            or not self.workload
            or any(record.get(k) != v for k, v in self.workload.items())
        ):
            raise ValueError("Mismatched profile recovery parent")
        self.status("checking-previous-profile", parent=parent)
        path = self.work / "previous-profile.tar.gz"
        raw = self.remote(
            self.head,
            f"cd {run} && bash node.sh export {self.head} local profile-14-14",
            600,
        )
        path.write_bytes(raw)
        try:
            split, _ = read_profile(
                path,
                "local",
                hashlib.sha256(raw).hexdigest(),
                self.core_fractions,
                head=self.head,
                settings=self.workload,
            )
        except (KeyError, ValueError, tarfile.TarError) as exc:
            print("Previous profile incomplete:", type(exc).__name__, flush=True)
            return None
        self.publish(f"local-profile-{self.head}.tar.gz", raw)
        self.comparison_info["recovered_from"] = parent
        return split

    def pp4_resume(self, transport, resume):
        """Reuse verified controls only after a failed Latency service start."""
        parent = resume["parent"]
        report = json.loads((self.out.parent / parent / "experiment.json").read_bytes())
        run = report["run"]
        expected = dict(
            job_id=parent,
            run=run,
            source=self.source,
            data=DATA,
            npus=self.devices,
            core_fractions=self.core_fractions,
            pair_lane=self.pair_lane,
            eval_count=self.eval_count,
            fixed_output_tokens=self.fixed_output_tokens,
            ignore_eos=True,
            **self.workload,
        )
        if (
            not run.startswith("vlm-")
            or not lower_hex(run[4:], 12)
            or report["phase"] != "failed"
            or any(report.get(k) != val for k, val in expected.items())
        ):
            raise ValueError("Mismatched PP4 experiment")
        controls = pp4_runs(transport)[0]
        uniform = "pair-split-12-12-12-12"
        names = [f"pair-profile-{h}" for h in ("53", "55")]
        names += [f"{uniform}-service-{h}" for h in ("53", "55")]
        for width in controls["parallel"]:
            key = f"{uniform}-{width}"
            self._verify_receipt(
                expected,
                key + "-recorded",
                counts_verified=True,
                plans={"pair": "12,12,12,12"},
            )
            names.append(key + "-53")
        hashes = {}
        for name in names:
            path = self.out / f"{run}-{name}.tar.gz"
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        if digest != resume["archives"]:
            raise ValueError("PP4 archive mismatch")
        with tarfile.open(self.out / f"{run}-pair-profile-53.tar.gz", "r:gz") as src:
            cut, self.checkpoint = read_pp4(src, transport, self.workload["addresses"])
        suffix = "-".join(map(str, cut))
        if (
            cut == controls["layers"]
            or report["failed_step"] != f"pair-serve-{suffix}-starting"
            or report["recommendations"] != {"latency": cut}
            or any(self.out.glob(f"{run}-pair-split-{suffix}-*-started.json"))
        ):
            raise ValueError("Expected unstarted PP4 Latency measurements")
        self.recommendations["latency"] = cut
        all_runs = pp4_runs(transport, cut)
        self.workload["resumed_from"] = resume
        self.status("pair-latency-recommended", runs=all_runs, reused=[controls])
        return all_runs[1:]

    def pp4_profile(self, transport, resume=None, *, pinned=None):
        """Measure before choosing a split, keeping the two networks separate."""
        addresses = self.workload["addresses"]
        self.status("pair-tokenizing")
        raw = self.node("53", "pair", "pp4-input", timeout=360)
        self.publish("pair-tokenization.log", raw)
        prepared = json.loads(raw.splitlines()[-1])
        uniform = self.workload.get("max_output_tokens") == 80
        hybrid = self.workload.get("hybrid_pp4") and self.workload.get("profiled_splits")
        expected = self.workload.get("slo_input", {})
        if (
            not lower_hex(prepared["sha256"])
            or prepared["total"] != (expected.get("total", 121852) if hybrid else 75812 if uniform else 99011)
            or ((uniform or hybrid) and prepared.get("trimmed") != 0)
        ):
            raise ValueError("Wrong CodeLlama input lengths")
        self.workload.update(eval_sha256=prepared["sha256"], input_stats=prepared)
        self.node("53", "pair", "wait-ports", timeout=160)
        fresh = "vnpu55" in self.workload or self.workload.get("cann_hbm")
        if fresh and self.workload.get("profiled_splits"):
            if prepared["sha256"] != (
                expected.get("sha256", HYBRID_TEXT) if hybrid else PP4_TEXT_8192 if uniform else
                "77ca996da9fa4e123a817e318a942cf23906faf4544bde6c96ea697e55386a68"
            ):
                raise ValueError("Tokenized PP4 benchmark changed")
            self.status("pair-pinned-measurements", runs=self.workload["matrix"])
            return self.workload["matrix"]
        if pinned is not None and not fresh:
            # The two controls are rerun from scratch. Only the split is reused.
            self.checkpoint = pinned["checkpoint"]
            runs = (
                [dict(layers=[17, 17, 14], parallel=[24])]
                if self.workload.get("selected_ranks")
                else pp4_runs(transport, [17, 17, 13, 1])
            )
            self.status("pair-latency-pinned", runs=runs)
            return runs
        if resume:
            return self.pp4_resume(transport, resume)
        split = self.workload.get("vnpu_baseline", "12,12,12,12")
        self.plans["pair"] = split
        with self.running("pair", "profile", split):
            self.check_cancel()
        self.status("pair-reading-latency")
        for host in ("53", "55"):
            self.archive(host, "pair-profile", "results/pair/profile-" + split.replace(",", "-"))
        with tarfile.open(
            self.out / f"{self.run}-pair-profile-53.tar.gz", "r:gz"
        ) as src:
            cut, self.checkpoint = read_pp4(
                src, transport, addresses, vnpu_plan=self.workload if fresh else None
            )
        self.recommendations["latency"] = cut
        runs = [] if fresh else pp4_runs(transport, cut)
        self.status("pair-latency-recommended", runs=runs)
        return runs

    def pp3_preflight(self):
        """Prove both adjacent data paths before starting any model process."""
        self.status("triple-network-preflight")
        for host in PP3_HOSTS:
            raw = self.node(host, "triple", "pp3-info")
            self.publish(f"triple-info-{host}.log", raw)
        for edge, nodes in enumerate(zip(PP3_HOSTS, PP3_HOSTS[1:])):
            with ThreadPoolExecutor(max_workers=2) as pool:
                probes = {
                    h: pool.submit(
                        self.node, h, "triple", "pp3-link", str(edge), timeout=125
                    )
                    for h in nodes
                }
                for h, future in probes.items():
                    raw = future.result()
                    self.publish(f"triple-link-{edge}-{h}.log", raw)
                    if b"PP3_GLOO_OK" not in raw.splitlines():
                        raise ValueError(f"Unconfirmed Gloo link {edge} on {h}")
        if not {"vnpu_nodes", "cann_nodes"} & self.workload.keys():
            self.prepare_qwen_inputs("triple")

    def prepare_qwen_inputs(self, mode):
        self.status(mode + "-tokenizing")
        raw = self.node(self.head, mode, "pp3-input", timeout=360)
        self.publish("triple-tokenization.log", raw)
        inputs = json.loads(raw.splitlines()[-1])
        if not lower_hex(inputs["sha256"]) or inputs["total"] != 99011:
            raise ValueError("Wrong Qwen input lengths")
        self.workload.update(eval_sha256=inputs["sha256"], input_stats=inputs)

    def pp3_profile(self, uniform):
        mode = "triple"
        split = ",".join(map(str, uniform))
        self.node(self.head, mode, "wait-ports", timeout=160)
        with self.running(mode, "profile", split):
            self.check_cancel()
        self.status("triple-reading-latency")
        for h in PP3_HOSTS:
            self.archive(
                h, "triple-profile", f"results/triple/profile-{split.replace(',', '-')}"
            )
        addresses = {h: f"141.147.135.{h}" for h in PP3_HOSTS}
        with tarfile.open(
            self.out / f"{self.run}-triple-profile-55.tar.gz", "r:gz"
        ) as src:
            cut, _ = read_pp4(src, "gloo", addresses, pp3_uniform=uniform)
        self.recommendations["latency"] = cut
        runs = pp3_runs(uniform, cut)
        self.status("triple-latency-recommended", runs=runs)
        return runs

    def run_matrix(self, params, mode, hosts, devices):
        self.core_fractions = params.get("core_fractions", DEFAULT_CORES)
        runs = params["runs"]
        self.status("matrix-checking", runs=runs)
        self.devices[mode] = {}
        if "recover_profile_from" in params:
            for attempt in range(21):
                self.check_cancel()
                try:
                    self.node(self.head, mode, "check", timeout=40)
                    break
                except subprocess.CalledProcessError:
                    if attempt == 20:
                        raise
                    self.status("waiting-for-host-check", attempt=attempt + 1)
                    time.sleep(25)
        for host in hosts:
            self.check_cancel()
            cards = ",".join(map(str, devices[host])) if devices else None
            if (
                mode == "triple"
                and host == "63"
                and "idle_peer_sha256" in params.get("pp3", {})
            ):
                pin = params["pp3"]["idle_peer_sha256"]
                if not lower_hex(pin) or cards != "7":
                    raise ValueError("Unpinned PP3 peer")
                self.status("triple-checking-previous-peer")
                raw = self.node(host, mode, "pp3-retire-idle", pin, timeout=135)
                self.publish("triple-retirement.log", raw)
                if b"PP3_PREVIOUS_PEER_STOPPED" not in raw.splitlines():
                    raise RuntimeError("Unconfirmed previous peer stop")
                self.status("triple-previous-peer-stopped")
            self.devices[mode][host] = self.select_devices(host, mode, cards)
        if "pp4" in params:
            cfg = params["pp4"]
            runs = self.pp4_profile(
                cfg["transport"],
                cfg.get("resume"),
                pinned=cfg if "max_output_tokens" in cfg else None,
            )
        if mode == "triple" and "slo_qwen" not in params:
            runs = self.pp3_profile(params["pp3"]["uniform"])
        if params.get("edgeshard"):
            runs = self.profiled_runs(mode, runs[0])
        if params.get("compare_edgeshard"):
            runs = self.comparison(params)
            if not runs:
                self.status("finished", unverified=[], runs=[], **self.comparison_info)
                return
        elif params.get("ttft"):
            runs = self.ttft_runs(mode, runs, params.get("ttft_only_new", False))
            if not runs:
                self.status("finished", unverified=[], runs=[])
                return
        with self.running("local", "client") if runs else nullcontext():
            for run in runs:
                split = ",".join(map(str, run["layers"]))
                suffix = split.replace(",", "-")
                label = "split-" + suffix
                self.plans[mode] = split
                if self.workload.get("hybrid_pp4"):
                    # Match the frozen equal-split run's 263,936 token KV pool.
                    self.workload["kv_blocks"] = 2062 if split == "18,16,9,5" else None
                with self.running(mode, "serve", split):
                    if "scheduler_fill_rounds" in params:
                        self.fill_probes(params["scheduler_fill_rounds"])
                    else:
                        for width in run["parallel"]:
                            self.bench(mode, label, width)
                for host in hosts:
                    self.archive(
                        host,
                        f"{mode}-{label}-service",
                        f"results/{mode}/serve-{suffix}",
                    )
        recovered = None
        if "recover_profile_from" in params:
            self.plans[mode] = EQUAL
            recovered = self.recover_profile(params["recover_profile_from"])
        if recovered:
            self.recommendations["latency"] = [int(x) for x in recovered.split(",")]
        elif params.get("profile_after"):
            # Profile separately so instrumentation cannot affect the timed runs.
            self.plans[mode] = EQUAL
            self.node(self.head, mode, "wait-ports", timeout=160)
            with self.running(mode, "profile"):
                self.check_cancel()
            key = mode + "-profile"
            digest = self.archive(self.head, key, f"results/{mode}/profile-14-14")
            split, _ = read_profile(
                self.out / f"{self.run}-{key}-{self.head}.tar.gz",
                mode,
                digest,
                self.core_fractions,
                head=self.head,
                settings=self.workload,
            )
            self.recommendations["latency"] = [int(x) for x in split.split(",")]
        self.status(
            "needs-review" if self.unverified else "finished",
            unverified=self.unverified,
            runs=runs,
            **self.comparison_info,
        )

    def execute(
        self, topology="both", stage="full", bundle=None, resume=None, source_job=None
    ):
        if source_job:
            params = validate_job(source_job)
            self.source = source_job["commit"]
            self.source_sha256 = params["source_sha256"]
            if (
                self.job_dir is None
                or self.job_dir.name != source_job["id"]
                or params["stage"] != stage
                or params["topology"] != topology
                or (stage == "matrix" and params != resume)
                or bundle is not None
            ):
                raise ValueError("Source request does not match execution")
        self.eval_count = (resume or {}).get("eval_count", 400)
        if source_job and "cann_nodes" in params:
            self.head = "53" if topology == "pair" else "55"
            self.core_fractions = "1,1/2,1" if topology == "triple" else "1/2,1/4"
            self.workload.update(
                cann_nodes=params["cann_nodes"],
                hbm_gbps=[1233.8] * 3,
                transport="gloo",
                token_budget=4096,
                max_num_seqs=14,
                kv_blocks=512,
                max_model_len=4608,
                mixed_profile=True,
            )
        if source_job and "vnpu_nodes" in params:
            self.head = "55" if topology == "triple" else "53"
            self.workload.update(
                vnpu_nodes=params["vnpu_nodes"],
                vnpu_fractions="1,1/2,1" if topology == "triple" else "1/2,1/4",
                hbm_gbps=[1233.8, 1118.1, 801.8], transport="gloo",
                token_budget=8192, max_num_seqs=16, kv_blocks=512,
            )
            if params.get("mixed_profile"):
                self.workload.update(
                    mixed_profile=True, token_budget=4096, max_num_seqs=14,
                    profile_max_num_seqs=14, long_prefill_token_threshold=0,
                    max_model_len=4608,
                )
        if source_job and params.get("cann_hbm"):
            self.workload.update(cann_hbm=True, hbm_gbps=params["hbm_gbps"],
                                 profile_max_num_seqs=42)
            if params.get("hybrid_pp4"):
                self.workload.update(hybrid_pp4=True, hybrid_vnpu="1,1,1/2,1")
        if source_job and "vnpu55" in params:
            self.head = "55"
            self.workload.update(vnpu55=params["vnpu55"], vnpu_fractions="1/2,1/4")
            if params.get("mixed_profile"):
                self.workload.update(mixed_profile=True, profile_max_num_seqs=14,
                                     token_budget=4096, long_prefill_token_threshold=0,
                                     max_model_len=4608, kv_blocks=512)
            if "pp4" in params:
                self.workload.update(
                    vnpu_fractions="1,1,1/2,1/4",
                    vnpu_baseline=params["vnpu_baseline"],
                    profile_max_num_seqs=42,
                )
            if "hbm_gbps" in params:
                self.workload["hbm_gbps"] = params["hbm_gbps"]
        if stage == "matrix":
            self.head = "55" if topology == "triple" else resume.get("local_host", "53")
            self.pair_lane = resume.get("pair_lane")
            self.fixed_output_tokens = resume.get("fixed_output_tokens")
            self.core_fractions = resume.get("core_fractions", DEFAULT_CORES)
        modes = tuple(PAIRS) if topology == "both" else (topology,)
        self.status("started", topology=topology, stage=stage)
        try:
            self.check_cancel()
            if stage == "matrix":
                validate_matrix(resume)
                if topology != resume["topology"]:
                    raise ValueError("Conflicting experiment topologies")
            print("Preparing pinned vLLM and SOW files")
            if source_job:
                if __package__:
                    from .experiment_api import configure
                else:
                    from experiment_api import configure

                self.status("source-verifying")
                api = configure(self.job_dir.parent, False, "")
                blob = updated_bundle(
                    Path(__file__).parent, api, source_job, self.check_cancel
                )
                self.status(
                    "source-verified", bundle_sha256=hashlib.sha256(blob).hexdigest()
                )
            else:
                blob = package(self) if bundle is None else bundle
            custom = stage == "matrix" and "eval_indices" in resume.get(
                "length_trial", {}
            )
            if self.eval_count == 150 and not custom:
                with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as pkg:
                    sample = pkg.extractfile("eval_150.jsonl").read()
                    if hashlib.sha256(sample).hexdigest() != SAMPLE_SHA:
                        raise ValueError("Sample digest mismatch")
                    self.status(
                        "fixed-sample",
                        seed=42,
                        ids=json.load(pkg.extractfile("sample_ids.json")),
                    )
            if stage == "matrix" and "token_budget" in resume:
                blob, metadata = workload_bundle(
                    blob,
                    resume["token_budget"],
                    resume["extra_input_tokens"],
                    self.pair_lane,
                    resume.get("length_trial"),
                    resume.get("pp4"),
                    resume.get("pp3"),
                    vnpu=("vnpu55" in self.workload or "cann_hbm" in self.workload
                          or "slo_qwen" in resume),
                    slo_qwen=resume if "slo_qwen" in resume else None,
                    scheduler_trace=resume.get("scheduler_trace", False),
                )
                self.workload.update(metadata)
                if "pp4" in resume and resume.get("measure_only"):
                    hybrid = resume.get("hybrid_pp4")
                    runs = hybrid_matrix(resume) if hybrid else vnpu_pp4_matrix(resume)
                    self.workload.update(
                        matrix=runs,
                        profiled_splits=[",".join(map(str, r["layers"])) for r in runs],
                        kv_blocks=None,
                        max_num_seqs=96,
                        latency_cut_source=(
                            "prior-hybrid-profile" if hybrid else "prior-vnpu-profile"
                        ),
                    )
                    self.workload.pop("profile_max_num_seqs", None)
                if custom:
                    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as pkg:
                        self.status(
                            "fixed-sample",
                            ids=json.load(pkg.extractfile("sample_ids.json")),
                        )
                if "selected_ranks" in resume:
                    self.workload["selected_ranks"] = resume["selected_ranks"]
                    if "pp3" in resume:
                        self.workload["pp3"] = "single"
                        self.workload.pop("gloo_links", None)
                self.status("workload-ready")
            hosts = ("53", "55") if "pair" in modes else (self.head,)
            if topology == "triple":
                hosts = PP3_HOSTS
            for host in hosts:
                self.check_cancel()
                self.status("deploy-" + host)
                self.upload(host, blob)
            if source_job and "recover_peer" in params:
                self.recover_peer(params["recover_peer"], params["vnpu_nodes"])
            if source_job and "recover_slo" in params:
                self.recover_slo(params)
            if topology == "triple":
                self.pp3_preflight()
            elif self.workload.get("pp3") == "single":
                self.prepare_qwen_inputs("local")
            pair_vnpu = topology == "pair" and (
                "vnpu_nodes" in self.workload or "cann_nodes" in self.workload
            )
            if self.workload.get("pp4") or pair_vnpu:
                self.status("pair-checking-model-and-network")
                ips = {}
                for host in ("53", "55"):
                    raw = self.node(host, "pair", "pp4-info")
                    self.publish(f"pair-network-{host}.log", raw)
                    ips[host] = raw.decode().splitlines()[-1]
                self.workload["addresses"] = ips
                if pair_vnpu or self.workload["pp4"] == "gloo":
                    if ips != {h: f"141.147.135.{h}" for h in ("53", "55")}:
                        raise ValueError("Unexpected Ray node addresses")
                    self.status("pair-testing-gloo-interface")
                    # Verify the actual torch data sockets before loading any NPU.
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        checks = {
                            h: pool.submit(
                                self.node, h, "pair", "pp4-gloo-probe", timeout=105
                            )
                            for h in ("53", "55")
                        }
                        for host, future in checks.items():
                            raw = future.result()
                            self.publish(f"pair-gloo-probe-{host}.log", raw)
                            if b"PP4_GLOO_OK" not in raw.splitlines():
                                raise ValueError(f"Failed Gloo probe on {host}")
            self.status("uploaded", sha256=hashlib.sha256(blob).hexdigest())
            self.check_cancel()
            if stage == "matrix":
                self.matrix(resume)
                return
            if stage == "resume":
                self.status("verifying-profiles")
                self.resume_profiles(resume)
            else:
                for mode in modes:
                    self.profile(mode)
            if stage == "profile":
                self.status("profile-complete")
                return
            reused = (
                self.verified_groups(resume) if resume and "completed" in resume else {}
            )
            with self.running("local", "client"):
                for mode, plan in self.plans.items():
                    for label, split, widths in cases(mode, plan):
                        widths = [
                            c for c in widths if f"{mode}-{label}-{c}" not in reused
                        ]
                        if not widths:
                            continue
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
                reused=reused,
            )
        except Cancelled:
            self.status("cancelled", stopped_at=self.phase)
            raise
        except BaseException as exc:
            self.status(
                "failed",
                error=type(exc).__name__,
                failed_step=self.phase,
                code=getattr(exc, "returncode", None),
            )
            for mode, hosts in self.devices.items():
                for host in hosts:
                    try:
                        self.archive(host, f"{mode}-diagnostics", f"results/{mode}")
                    except (OSError, subprocess.SubprocessError, tarfile.TarError):
                        print("No diagnostics", mode, host)
            raise


def main():
    import msvcrt

    parser = argparse.ArgumentParser()
    parser.add_argument("head")
    parser.add_argument("peer")
    parser.add_argument("--third")
    parser.add_argument("--queued", type=Path)
    parser.add_argument("--check-pp4-network", action="store_true")
    args = parser.parse_args()
    if args.check_pp4_network and args.queued:
        parser.error("Network check cannot run an experiment")
    state = Path(os.environ["LOCALAPPDATA"]) / "vllm-experiment-worker"
    options = {}
    folder = None
    if args.queued:
        folder = args.queued.parent
        state = folder.parent
        job = json.loads(args.queued.read_text("utf-8"))
        params = validate_job(job)
        if job["id"] != folder.name or params["stage"] == "check":
            raise ValueError("Expected a matching execution job")
        options = dict(
            topology=params["topology"],
            stage=params["stage"],
            resume=params if params["stage"] in ("resume", "matrix") else None,
        )
        if "source_sha256" in params:
            options["source_job"] = job
        else:
            load = plan_bundle if params["stage"] == "matrix" else installed
            options["bundle"] = load(Path(__file__).parent)
    state.mkdir(parents=True, exist_ok=True)
    # For parallel jobs the dispatcher holds vlm.lock across all children,
    # excluding legacy and manual launches. Each child also owns its slot.
    lock_name = "vlm.lock"
    if args.queued and "pair_lane" in params:
        lock_name = f"vlm-pair-{params['pair_lane']}.lock"
    with (state / lock_name).open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise SystemExit("Another EdgeShard experiment is running") from exc
        experiment = Experiment(state, args.head, args.peer, job_dir=folder)
        if options.get("topology") == "triple":
            if not args.third:
                raise ValueError("Missing 310P target")
            experiment.targets["63"] = args.third
        if args.check_pp4_network:
            return experiment.check_pp4_network()
        try:
            experiment.execute(**options)
        except Cancelled:
            return 4
        return 3 if experiment.unverified else 0


if __name__ == "__main__":
    raise SystemExit(main())
