# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in layer timing and completed CPU/Gloo handoff observations.

Event mode uses no per-layer synchronization. Each execute/sample synchronizes
its stream and reads Event values on the recording thread; only numeric snapshots reach
the bounded file-writer queue. This profiling changes submission overlap and
host overhead; native performance still requires trace-off validation.
Explicit host-sync mode instead synchronizes the device at every timing boundary
and uses a CPU monotonic clock, including host submission and synchronization
cost. It never creates/reads profiling Events. All ranks must use one mode.
Execute and sample are separate compute intervals;
their sum deliberately excludes the host gap between the two RPCs. Host send
and receive windows include metadata, allocation, D2H/H2D and peer waiting.
They are effective handoff windows, never a measurement of physical wire rate.

Profiling alone waits for the local execute completion event before starting
the send window. Otherwise the send's blocking D2H copy could also include the
forward tail already measured by compute events. This readiness checkpoint can
remove native metadata/forward overlap; trace-off redeployment is required.

Opt-in ACK mode additionally exchanges READY and DONE. DONE is posted after
the receiver's H2D completes. Only sender-clock deltas become planner costs;
receiver-readiness waits are retained separately, never subtracted across hosts.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import threading
import time
import traceback
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from vllm.distributed.hetero_pp.worker import observe_method
from vllm.logger import init_logger

logger = init_logger(__name__)


class AckControl:
    """Bounded, identity-bound CPU control frames on reserved Gloo tags.

    Data uses header tag 0 and tensor tags 100..163. Profiling controls use
    17000/17001 on the same explicit CPU group, with no Ray serialization.
    """

    TAGS = {"READY": 17000, "DONE": 17001}

    def __init__(self, channel, rank, timeout_s):
        from datetime import timedelta

        self.channel, self.rank = channel, rank
        self.timeout = timedelta(seconds=timeout_s)

    @staticmethod
    def frame(kind, identity):
        encoded = json.dumps(
            dict(protocol="cpu-gloo-profile-ack-v1", kind=kind, **identity),
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return torch.tensor(
            list(hashlib.sha256(encoded).digest()), dtype=torch.uint8, device="cpu"
        )

    def _exchange(self, kind, peer, identity, *, sending):
        expected = self.frame(kind, identity)
        frame = expected if sending else torch.empty_like(expected, device="cpu")
        group = (
            self.channel.group_for(peer)
            if hasattr(self.channel, "group_for")
            else self.channel.group
        )
        try:
            work = (
                dist.isend(frame, dst=peer, group=group, tag=self.TAGS[kind])
                if sending
                else dist.irecv(frame, src=peer, group=group, tag=self.TAGS[kind])
            )
            if work.wait(self.timeout) is False:
                raise TimeoutError("control frame timed out")
        except Exception as exc:
            raise RuntimeError(
                f"{kind} acknowledgement with rank {peer}: {exc}"
            ) from exc
        if not sending and not torch.equal(frame, expected):
            raise ValueError(f"{kind} acknowledgement mismatch with rank {peer}")

    def send(self, kind, peer, identity):
        self._exchange(kind, peer, identity, sending=True)

    def receive(self, kind, peer, identity):
        self._exchange(kind, peer, identity, sending=False)


def monotonic_clock_domain():
    """Only equate clocks with the same boot, namespace, offsets and source."""
    try:
        parts = {
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "time_namespace": os.readlink("/proc/self/ns/time"),
            "offsets": Path("/proc/self/timens_offsets").read_text().strip(),
            "implementation": time.get_clock_info("perf_counter").implementation,
        }
    except OSError:
        return None
    return json.dumps(parts, sort_keys=True, separators=(",", ":"))


def tensor_bytes(values):
    return sum(
        t.numel() * t.element_size()
        for t in values.values()
        if isinstance(t, torch.Tensor)
    )


class _Capture:
    """Read fresh events on their recording thread before returning the RPC."""

    def __init__(self, profiler, kind):
        self.profiler, self.kind = profiler, kind
        self.pairs = {}
        self.order = []
        self.handles = []
        self.terminal_rows = None
        self.stream_ids: set[str] = set()
        self.record_thread_ids: set[int] = set()
        self._events = []
        self._stream = None
        self._elapsed_cache = None
        self.resolution_host_ms = 0.0
        self.resolved_by_thread_id = None
        self.event_handles = []
        self.host_record_order_ns = []
        self.step_id = profiler.pending.metadata["step"] if profiler.pending else None
        self.device_events = (
            profiler.backend is not None and profiler.compute_timing == "event"
        )

    def mark(self):
        self.record_thread_ids.add(threading.get_ident())
        backend = self.profiler.backend
        if not self.device_events:
            if backend is not None:
                backend.synchronize(self.profiler.device)
            self.stream_ids.add("host-sync" if backend is not None else "cpu")
            event = time.perf_counter_ns()
        else:
            event = backend.Event(enable_timing=True)
            stream = backend.current_stream(self.profiler.device)
            event.record(stream)
            if self._stream is None:
                self._stream = stream
            stream_id = getattr(stream, "npu_stream", None)
            self.stream_ids.add(str(stream_id) if stream_id is not None else "unknown")
            self.event_handles.append(getattr(event, "npu_event", None))
        marker = len(self._events)
        self.host_record_order_ns.append(time.perf_counter_ns())
        self._events.append(event)
        return marker

    def before(self, name, _module, _args):
        if name in self.pairs:
            raise ValueError("layer profiling does not support reentrant modules")
        self.pairs[name] = [self.mark(), None]

    def after(self, name, _module, _args, _output):
        self.pairs[name][1] = self.mark()
        if isinstance(name, int):
            self.order.append(name)

    def _terminal_timing(self):
        runner = self.profiler.tail_runner
        if runner is None:
            return nullcontext()
        if self.kind == "execute":
            owner, method, arg, key = (
                runner.model,
                "compute_logits",
                "hidden_states",
                "logits_compute",
            )
        else:
            owner, method, arg, key = runner, "_sample", "logits", "sampler_compute"
        if not callable(getattr(owner, method, None)):
            return nullcontext()

        def timed(original, *args, **kwargs):
            tensor = args[0] if args else kwargs[arg]
            self.before(key, None, ())
            output = original(*args, **kwargs)
            self.after(key, None, (), output)
            self.terminal_rows = int(tensor.shape[0])
            return output

        return observe_method(owner, method, timed)

    def run(self, fn):
        p = self.profiler
        try:
            for name, module in {**p.layers, **p.endpoints}.items():
                self.handles.append(
                    module.register_forward_pre_hook(partial(self.before, name))
                )
                self.handles.append(
                    module.register_forward_hook(partial(self.after, name))
                )
            with self._terminal_timing():
                self.host_start_ns = time.perf_counter_ns()
                self.start = self.mark()
                result = fn()
                self.end = self.mark()
                self.host_end_ns = time.perf_counter_ns()
            wanted = list(p.layers) if self.kind == "execute" else []
            if self.order != wanted:
                raise ValueError(
                    "profiling must observe every local decoder layer in order "
                    "during execute only"
                )
        finally:
            for handle in self.handles:
                handle.remove()
        self.freeze()
        return result

    def freeze(self):
        """Synchronize one capture stream, read numbers and release all events."""
        if len(self.stream_ids) != 1 or self.record_thread_ids != {
            threading.get_ident()
        }:
            raise ValueError("profile capture requires one recording thread and stream")
        begin = time.perf_counter_ns()
        if self._stream is not None:
            self._stream.synchronize()
        pairs = {"total_ms": (self.start, self.end)}
        for key, (a, b) in self.pairs.items():
            name = f"layer_compute_ms[{key}]" if isinstance(key, int) else f"{key}_ms"
            pairs[name] = (a, b)
            pairs[name + ".start"] = (self.start, a)
            pairs[name + ".end"] = (self.start, b)
        values = {}
        completed: dict[str, float] = {}
        for name, pair in pairs.items():
            if pair not in values:
                try:
                    values[pair] = self.elapsed(pair)
                except Exception as error:
                    # Do not query, rerecord or retry an invalid Event. Preserve
                    # the original API exception and already collected numbers.
                    detail = {
                        "pp_rank": self.profiler.rank,
                        "step": self.step_id,
                        "kind": self.kind,
                        "field": name,
                        "event_pair_indices": list(pair),
                        "event_pair_handles": [
                            self.event_handles[i] if i is not None else None
                            for i in pair
                        ]
                        if self.device_events
                        else None,
                        "event_count": len(self._events),
                        "stream_synchronized": self._stream is not None,
                        "stream_ids": sorted(self.stream_ids),
                        "record_thread_ids": sorted(self.record_thread_ids),
                        "read_thread_id": threading.get_ident(),
                        "completed_values_ms": completed,
                        "host_record_order_ns": self.host_record_order_ns,
                        "native_error": f"{type(error).__name__}: {error}",
                    }
                    raise RuntimeError(
                        f"PP Event read failed: pp_rank={self.profiler.rank} "
                        f"step={self.step_id} kind={self.kind} field={name}\n"
                        f"diagnostics={json.dumps(detail, sort_keys=True)}"
                    ) from error
            completed[name] = values[pair]
        self._elapsed_cache = values
        self.resolved_by_thread_id = threading.get_ident()
        self.resolution_host_ms = (time.perf_counter_ns() - begin) / 1e6
        self._events.clear()
        self._stream = None
        invalid = {
            name: values[pair]
            for name, pair in pairs.items()
            if not math.isfinite(values[pair]) or values[pair] < 0
        }
        total = values[(self.start, self.end)]
        for key, (a, b) in self.pairs.items():
            name = f"layer_compute_ms[{key}]" if isinstance(key, int) else f"{key}_ms"
            start, end, inner = (
                values[(self.start, a)],
                values[(self.start, b)],
                values[(a, b)],
            )
            if (
                end > total + 0.01
                or start > end + 0.01
                or abs(end - start - inner) > 0.01
            ):
                invalid[name + ".interval"] = dict(
                    start=start, end=end, inner=inner, total=total
                )
        if invalid:
            raise ValueError(
                "invalid device Event timing; "
                f"pp_rank={self.profiler.rank} step={self.step_id} kind={self.kind} "
                f"invalid_fields={invalid!r}; "
                f"diagnostics={json.dumps(self.diagnostics(), sort_keys=True)}"
            )

    def ready(self):
        return self._elapsed_cache is not None

    def elapsed(self, pair):
        a, b = pair
        if b is None:
            raise ValueError("module completion event is missing")
        if self._elapsed_cache is not None:
            return self._elapsed_cache[(a, b)]
        a, b = self._events[a], self._events[b]
        return float(a.elapsed_time(b)) if self.device_events else (b - a) / 1e6

    def diagnostics(self):
        """Compare endpoint offsets from one origin only after validation fails."""
        detail = {
            "kind": self.kind,
            "stream_ids": sorted(self.stream_ids),
            "record_thread_ids": sorted(self.record_thread_ids),
            "read_thread_id": threading.get_ident(),
            "resolved_by_thread_id": self.resolved_by_thread_id,
            "event_handles": self.event_handles,
            "host_record_order_ns": self.host_record_order_ns,
            "host_ms": (self.host_end_ns - self.host_start_ns) / 1e6,
            "endpoint_offsets_ms": {},
        }
        # A frozen capture uses cached numbers, including on failure. Diagnostic
        # formatting must not hide the original error.
        try:
            detail["origin_total_ms"] = self.elapsed((self.start, self.end))
            for name, (start, end) in self.pairs.items():
                if not isinstance(name, int):
                    detail["endpoint_offsets_ms"][name] = {
                        "start": self.elapsed((self.start, start)),
                        "end": self.elapsed((self.start, end)),
                    }
        except Exception as error:
            detail["diagnostic_error"] = f"{type(error).__name__}: {error}"
        return detail


@dataclass
class _Step:
    metadata: dict[str, Any]
    execute: _Capture | None = None
    sample: _Capture | None = None
    recv_start_ns: int | None = None
    recv_end_ns: int | None = None
    send_start_ns: int | None = None
    send_end_ns: int | None = None
    send_submit_start_ns: int | None = None
    send_ready_wait_start_ns: int | None = None
    send_ready_wait_end_ns: int | None = None
    send_ready_wait_ms: float = 0.0
    send_readiness_checkpoint: bool = False
    send_ack: dict | None = None
    recv_ack: dict | None = None
    recv_bytes: int | None = None
    send_bytes: int | None = None
    materialization: dict[str, dict[str, int]] = field(default_factory=dict)


class _TraceWork:
    def __init__(self, original, complete):
        self.original, self.complete = original, complete
        self.done = False

    def wait(self, *args, **kwargs):
        result = self.original.wait(*args, **kwargs)
        if not self.done:
            self.done = True
            self.complete()
        return result


class _TraceLink:
    def __init__(self, step, original):
        self.step, self.original = step, original

    def recv(self, sequence):
        self.step.recv_start_ns = time.perf_counter_ns()
        values = self.original.recv(sequence)
        self.step.recv_end_ns = time.perf_counter_ns()
        self.step.recv_bytes = tensor_bytes(values)
        return values

    def _compute_ready(self, values):
        self.step.send_submit_start_ns = time.perf_counter_ns()
        self.step.send_bytes = tensor_bytes(values)
        capture = self.step.execute
        if capture is not None and capture.profiler.backend is not None:
            self.step.send_readiness_checkpoint = True
            self.step.send_ready_wait_start_ns = time.perf_counter_ns()
            # The execute RPC already synchronized its stream and snapshotted
            # its events. This host checkpoint does not reread device events or
            # add its instrumentation wait to communication/compute costs.
            if not capture.ready():
                raise RuntimeError("execute events were not resolved before send")
            self.step.send_ready_wait_end_ns = time.perf_counter_ns()
            self.step.send_ready_wait_ms = (
                self.step.send_ready_wait_end_ns - self.step.send_ready_wait_start_ns
            ) / 1e6

    def send(self, values, sequence):
        self._compute_ready(values)
        self.step.send_start_ns = time.perf_counter_ns()
        works = self.original.send(values, sequence)
        remaining = len(works)

        def complete():
            nonlocal remaining
            remaining -= 1
            if remaining == 0:
                self.step.send_end_ns = time.perf_counter_ns()

        if not works:
            self.step.send_end_ns = time.perf_counter_ns()
        return [_TraceWork(work, complete) for work in works]


class _AckTraceLink(_TraceLink):
    """Profile-only ready/data/done exchange; only sender-clock deltas are costs."""

    def __init__(self, step, original, timeout_s):
        super().__init__(step, original)
        self.rank = original.rank
        self.control = AckControl(original.channel, self.rank, timeout_s)

    def _identity(self, sequence, src, dst, payload_bytes):
        if sequence != self.step.metadata["step"]:
            raise ValueError("ACK sequence does not match profiling step")
        return dict(
            session=self.step.metadata["trace_session"],
            step=sequence,
            batch_id=self.step.metadata["batch_id"],
            src_rank=src,
            dst_rank=dst,
            payload_bytes=payload_bytes,
        )

    def recv(self, sequence):
        peer = self.rank - 1
        identity = self._identity(sequence, peer, self.rank, 0)
        ready_start = time.perf_counter_ns()
        self.control.send("READY", peer, identity)
        ready_end = time.perf_counter_ns()
        values = super().recv(sequence)  # Returns only after all H2D copies finish.
        identity = self._identity(sequence, peer, self.rank, self.step.recv_bytes)
        done_start = time.perf_counter_ns()
        self.control.send("DONE", peer, identity)
        self.step.recv_ack = dict(
            protocol=1,
            identity=identity,
            ready_sent=True,
            done_sent=True,
            ready_start_ns=ready_start,
            ready_end_ns=ready_end,
            data_ready_ns=self.step.recv_end_ns,
            done_start_ns=done_start,
            done_end_ns=time.perf_counter_ns(),
        )
        return values

    def send(self, values, sequence):
        self._compute_ready(values)
        peer = self.rank + 1
        identity = self._identity(sequence, self.rank, peer, 0)
        ready_start = time.perf_counter_ns()
        self.control.receive("READY", peer, identity)
        ready_end = time.perf_counter_ns()
        self.step.send_start_ns = time.perf_counter_ns()
        works = self.original.send(values, sequence)
        for work in works:
            work.wait(self.control.timeout)
        self.step.send_end_ns = time.perf_counter_ns()
        identity = self._identity(sequence, self.rank, peer, self.step.send_bytes)
        self.control.receive("DONE", peer, identity)
        self.step.send_ack = dict(
            protocol=1,
            identity=identity,
            ready_received=True,
            done_received=True,
            ready_start_ns=ready_start,
            ready_end_ns=ready_end,
            start_ns=self.step.send_start_ns,
            end_ns=time.perf_counter_ns(),
        )
        # run_stage already drains sends before returning. This profiling mode
        # additionally drains DONE, and never exposes a partially completed hop.
        return []


class StageProfiler:
    """Finite background writer for real per-module timing observations."""

    def __init__(
        self,
        dump_dir,
        session,
        model,
        device,
        rank,
        pp_size,
        identity=None,
        timeout_s=60,
        comm_timing=None,
        compute_timing=None,
        transport="cpu_gloo",
    ):
        self.compute_timing = (
            compute_timing or os.environ.get("VLLM_PP_COMPUTE_TIMING") or "event"
        )
        if self.compute_timing not in ("event", "host-sync"):
            raise ValueError("unknown compute timing")
        decoder = getattr(model, "language_model", model)
        inner = getattr(decoder, "model", decoder)
        start, end = (
            getattr(inner, "start_layer", None),
            getattr(inner, "end_layer", None),
        )
        layers = getattr(inner, "layers", None)
        if (
            type(start) is not int
            or type(end) is not int
            or start < 0
            or end <= start
            or not isinstance(layers, torch.nn.ModuleList)
            or len(layers) < end
        ):
            raise ValueError("profiling requires global-indexed local decoder layers")
        self.layers = {i: layers[i] for i in range(start, end)}
        if len({id(m) for m in self.layers.values()}) != len(self.layers):
            raise ValueError("profiling does not support shared decoder modules")
        candidates = {
            "embedding": getattr(inner, "embed_tokens", None),
            "final_norm": getattr(inner, "norm", None),
        }
        # Do not install LogitsProcessor hooks. Its work is still enclosed by
        # execute/sample and retained in the stage residual, never treated as free.
        self.lm_head_timing = "included_in_stage_residual"
        self.endpoints = {
            k: m
            for k, m in candidates.items()
            if isinstance(m, torch.nn.Module) and type(m).__name__ != "PPMissingLayer"
        }
        self.device = torch.device(device)
        self.backend = (
            None
            if self.device.type == "cpu"
            else torch.get_device_module(self.device.type)
        )
        self.timeout_s = min(float(timeout_s), 60.0)
        self.comm_timing = (
            comm_timing or os.environ.get("VLLM_PP_COMM_TIMING") or "shared-clock"
        )
        if self.comm_timing not in ("shared-clock", "ack"):
            raise ValueError("unknown profiling communication timing")
        if transport not in ("cpu_gloo", "native_hccl"):
            raise ValueError("unknown profiling transport")
        if transport == "native_hccl" and self.comm_timing != "ack":
            raise ValueError("native HCCL profiling requires ACK timing")
        self.transport = transport
        self.rank, self.pp_size = rank, pp_size
        self.session = session
        self.clock_domain = monotonic_clock_domain()
        self.identity = json.loads(json.dumps(identity or {}))
        self.timing_metadata = {
            "compute_timing": self.compute_timing,
            "timing_source": (
                "synchronized_host_perf_counter"
                if self.compute_timing == "host-sync"
                else "device_events_and_host_perf_counter"
            ),
            "compute_interval_kind": (
                "sum_of_execute_and_sample_synchronized_host_intervals"
                if self.compute_timing == "host-sync"
                else "sum_of_execute_and_sample_device_intervals"
            ),
            "event_resolution": (
                "not_used_host_sync"
                if self.compute_timing == "host-sync"
                else "recording_thread_stream_synchronized"
            ),
        }
        self.provenance = {
            "schema_version": 2,
            "transport": self.transport,
            "trace_session": session,
            "clock_domain": self.clock_domain,
            "pp_rank": rank,
            "pp_size": pp_size,
            "loaded_layers": [start, end],
            "identity": self.identity,
            "device_id": self.identity.get("profile_device_id", rank),
            "local_device_id": self.identity.get("device_id"),
            **self.timing_metadata,
            "lm_head_timing": self.lm_head_timing,
            "communication_scope": (
                "ready_to_remote_npu_ready_plus_done_return"
                if self.comm_timing == "ack"
                else "completed_cpu_staged_handoff_including_peer_wait"
            ),
            "comm_timing": self.comm_timing,
            "send_readiness_instrumentation": (
                "execute_stream_synchronized_and_events_resolved_before_send"
            ),
            "readiness_wait_accounting": (
                "excluded_from_communication_and_not_added_to_planner_cost"
            ),
        }
        self.provenance_sha = hashlib.sha256(
            json.dumps(self.provenance, sort_keys=True).encode()
        ).hexdigest()
        directory = Path(dump_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"pp_stage_pp{rank}_tp0.jsonl"
        self.manifest_path = directory / f"pp_manifest_pp{rank}_tp0.json"
        self._fp = self.path.open("x", encoding="utf-8")
        self.is_warmup = False
        self.tail_runner = None
        self.pending = None
        self.zero_steps = self.unassociated_sample_calls = 0
        self.records = self.warmup_records = self.sample_records = 0
        self._error = None
        self.step_failure_reported = False
        self._failed_step = None
        self._failed_traceback = None
        self._event_reread = None
        self._diagnostic_lock = threading.Lock()
        self._closed = False
        self._final_receipt = None
        self._queue: queue.Queue[_Step | threading.Event | None] = queue.Queue(
            maxsize=8
        )
        self._thread = threading.Thread(
            target=self._write_loop, name="staged-profile-writer", daemon=True
        )
        self._thread.start()

    def begin(self, scheduler, runner, sequence):
        from vllm.distributed.pp_batch_shape import (
            scheduled_batch_id,
            scheduled_batch_shape,
        )

        self._check()
        if self._final_receipt is not None:
            if scheduler.total_num_scheduled_tokens:
                self._error = RuntimeError("profile received work after final flush")
                raise self._error
            return None
        self._finalize_pending()
        if not scheduler.total_num_scheduled_tokens:
            self.zero_steps += 1
            return None
        shape = scheduled_batch_shape(scheduler, runner)
        if shape["batch_shape"] is None:
            raise ValueError(
                "profiling batch shape is unknown; no decode assumption is allowed"
            )
        metadata = {
            "step": sequence,
            "sequence": sequence,
            "ts_unix": time.time(),
            "pp_rank": self.rank,
            "pp_size": self.pp_size,
            "tp_rank": 0,
            "tp_size": 1,
            "start_layer": min(self.layers),
            "end_layer": max(self.layers) + 1,
            "num_tokens": scheduler.total_num_scheduled_tokens,
            "num_reqs": len(scheduler.num_scheduled_tokens),
            **shape,
            "batch_id": scheduled_batch_id(scheduler),
            "is_warmup": bool(self.is_warmup),
            "trace_session": self.session,
            "trace_id": self.provenance_sha,
            "clock_domain": self.clock_domain,
            "profile_device_id": self.identity.get("profile_device_id", self.rank),
            # The legacy planner defines device_id as a global profiling ID.
            # Ray's node-local NPU indices may repeat on another node.
            "device_id": self.identity.get("profile_device_id", self.rank),
            "local_device_id": self.identity.get("device_id"),
            "compute_scale": 1.0,
            "comm_scale": 1.0,
            "compute_model": "layer-measured",
            "compute_delay_placement": "none",
            "compute_delay_ms": 0.0,
            "transport": self.transport,
            **self.timing_metadata,
            "lm_head_timing": self.lm_head_timing,
            "profile_provenance_sha256": self.provenance_sha,
            "comm_delay_in_window": False,
            "comm_timing": self.comm_timing,
        }
        self.pending = _Step(metadata)
        return self.pending

    def timed_link(self, step, original):
        if step is None:
            return original
        if self.comm_timing == "ack":
            return _AckTraceLink(step, original, self.timeout_s)
        return _TraceLink(step, original)

    def abort_step(self, step, error, *, phase):
        """Discard an incomplete step and retain the exception being raised."""
        if self.pending is step:
            self.pending = None
        self.step_failure_reported = True
        with self._diagnostic_lock:
            if self._error is not None:
                return
            self._error = error
            sequence = step.metadata["step"]
            logger.error(
                "PP profiling failed on stage %d, step %d during %s: %s",
                self.rank,
                sequence,
                phase,
                error,
            )
            try:
                self._failure(traceback.format_exc(), step=sequence, phase=phase)
            except OSError:
                logger.exception("Could not write PP profiling failure report")

    def execute(self, step, fn):
        if step is None:
            return fn()
        capture = _Capture(self, "execute")
        try:
            result = capture.run(fn)
        except BaseException as error:
            self.abort_step(step, error, phase="execute")
            raise
        step.execute = capture
        return result

    def sample(self, fn):
        self._check()
        step = self.pending
        if step is None:
            if self._final_receipt is None:
                self.unassociated_sample_calls += 1
            return fn()
        capture = _Capture(self, "sample")
        try:
            result = capture.run(fn)
        except BaseException as error:
            self.abort_step(step, error, phase="sample")
            raise
        step.sample = capture
        self._finalize_pending()
        return result

    def materialize(self, kind, output):
        if not hasattr(output, "get_output"):
            return output
        begin = time.perf_counter_ns()
        result = output.get_output()
        if self.pending is not None:
            self.pending.materialization[kind] = {
                "start_ns": begin,
                "end_ns": time.perf_counter_ns(),
            }
        return result

    def _finalize_pending(self):
        if self.pending is not None:
            if self.pending.execute is None:
                raise RuntimeError("profile step has no completed execute interval")
            self._queue.put(self.pending, timeout=self.timeout_s)
            self.pending = None

    def _resolve(self, step):
        row = dict(step.metadata)
        captures = [c for c in (step.execute, step.sample) if c is not None]
        durations = [c.elapsed((c.start, c.end)) for c in captures]
        modules = {}
        for capture in captures:
            for key, pair in capture.pairs.items():
                if key in modules:
                    raise ValueError("a model endpoint/layer executed in both RPCs")
                modules[key] = capture.elapsed(pair)
        wall = sum(durations)
        layers = {str(k): v for k, v in modules.items() if isinstance(k, int)}
        endpoints = {
            k + "_ms": modules.get(k) for k in ("embedding", "lm_head", "final_norm")
        }
        residual = wall - sum(layers.values())
        overhead = residual - sum(v or 0 for v in endpoints.values())
        invalid_fields = {
            **{f"{c.kind}_device_ms": v for c, v in zip(captures, durations)},
            **{
                f"layer_compute_ms[{k}]" if isinstance(k, int) else f"{k}_ms": v
                for k, v in modules.items()
            },
        }
        invalid_fields = {
            k: v for k, v in invalid_fields.items() if not math.isfinite(v) or v < 0
        }
        if (
            invalid_fields
            or not all(math.isfinite(v) for v in (wall, residual, overhead))
            or min(wall, *layers.values(), residual, overhead) < -0.01
        ):
            # Preserve the values that failed validation. The outer worker error
            # alone cannot distinguish an overlapping scope from event readings.
            detail = {
                "pp_rank": self.rank,
                "step": row["step"],
                "invalid_fields": invalid_fields,
                "device": str(self.device),
                "loaded_layers": self.provenance["loaded_layers"],
                "execute_device_ms": durations[0],
                "sample_device_ms": durations[1] if step.sample is not None else 0.0,
                "compute_wall_ms": wall,
                "layer_sum_ms": sum(layers.values()),
                "endpoint_sum_ms": sum(v or 0 for v in endpoints.values()),
                "non_layer_compute_ms": residual,
                "runner_overhead_ms": overhead,
                "layer_compute_ms": layers,
                "captures": [capture.diagnostics() for capture in captures],
                **endpoints,
            }
            raise ValueError(
                "module events exceed the measured compute intervals; "
                f"diagnostics={json.dumps(detail, sort_keys=True)}"
            )
        # Preserve conservation; tolerate only device event quantization noise.
        row["raw_non_layer_compute_ms"] = residual
        row["raw_runner_overhead_ms"] = overhead
        residual = max(0.0, residual)
        overhead = max(0.0, overhead)
        if "logits_compute" in modules or "sampler_compute" in modules:
            row.update(
                logits_rows=step.execute.terminal_rows,
                sampler_rows=step.sample.terminal_rows if step.sample else None,
                logits_compute_ms=modules.get("logits_compute"),
                sampler_compute_ms=modules.get("sampler_compute"),
            )
        row.update(
            send_ack=step.send_ack,
            recv_ack=step.recv_ack,
            layer_compute_ms=layers,
            **endpoints,
            compute_ms=wall,
            compute_base_ms=wall,
            compute_wall_ms=wall,
            non_layer_compute_ms=residual,
            runner_overhead_ms=overhead,
            execute_compute_ms=durations[0],
            sample_compute_ms=durations[1] if step.sample is not None else 0.0,
            execute_device_ms=(
                durations[0] if self.compute_timing == "event" else None
            ),
            sample_device_ms=(
                (durations[1] if step.sample is not None else 0.0)
                if self.compute_timing == "event"
                else None
            ),
            sample_called=step.sample is not None,
            output_materialization_windows=step.materialization,
        )
        row.update(
            send_submit_start_ns=step.send_submit_start_ns,
            send_ready_wait_start_ns=step.send_ready_wait_start_ns,
            send_ready_wait_end_ns=step.send_ready_wait_end_ns,
            send_ready_wait_ms=step.send_ready_wait_ms,
            send_readiness_checkpoint=step.send_readiness_checkpoint,
            readiness_wait_accounting="excluded_from_communication_and_not_added_to_planner_cost",
        )
        if step.send_submit_start_ns is not None and step.send_start_ns is None:
            raise ValueError("send readiness checkpoint did not complete")
        for kind, capture in (("execute", step.execute), ("sample", step.sample)):
            row[kind + "_event_resolution_host_ms"] = (
                capture.resolution_host_ms if capture else 0.0
            )
            row[kind + "_host_start_ns"] = capture.host_start_ns if capture else None
            row[kind + "_host_end_ns"] = capture.host_end_ns if capture else None
            row[kind + "_host_ms"] = (
                (capture.host_end_ns - capture.host_start_ns) / 1e6 if capture else 0.0
            )
        for kind in ("recv", "send"):
            begin, end = (
                getattr(step, kind + "_start_ns"),
                getattr(step, kind + "_end_ns"),
            )
            if begin is not None and end is None:
                raise ValueError("communication interval has unfinished work")
            if (
                self.comm_timing == "ack"
                and begin is not None
                and getattr(step, kind + "_ack") is None
            ):
                raise ValueError("communication interval has unfinished ACK")
            row[kind + "_start_ns"], row[kind + "_end_ns"] = begin, end
            row[kind + "_ms"] = (end - begin) / 1e6 if begin is not None else None
            row[kind + "_bytes"] = getattr(step, kind + "_bytes")
        return row

    def _write_row(self, row):
        self._fp.write(json.dumps(row, sort_keys=True) + "\n")
        self._fp.flush()
        self.records += 1
        self.warmup_records += int(row["is_warmup"])
        self.sample_records += int(row["sample_called"])

    def _failure(self, error, **fields):
        failure = self.manifest_path.with_name(
            f"pp_profile_failure_pp{self.rank}_tp0.json"
        )
        detail = {**self.provenance, **fields, "error": error}
        if self._event_reread is not None:
            detail["event_reread"] = self._event_reread
        failure.write_text(json.dumps(detail, indent=2))

    def _write_loop(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            if isinstance(item, threading.Event):
                item.set()
                continue
            if self._error is not None:
                continue
            step = item
            resolving = True
            try:
                if not all(
                    c.ready() for c in (step.execute, step.sample) if c is not None
                ):
                    raise RuntimeError("background writer received unresolved events")
                row = self._resolve(step)
                resolving = False
                self._write_row(row)
            except Exception as error:
                with self._diagnostic_lock:
                    if self._error is not None:
                        continue
                    # Keep the rejected numeric snapshot for diagnostics.
                    self._failed_step = step if resolving else None
                    self._failed_traceback = traceback.format_exc()
                    self._error = error
                    self._failure(self._failed_traceback)

    def _check(self):
        if self._error is not None:
            with self._diagnostic_lock:
                if self._failed_step is not None and self._event_reread is None:
                    self._reread_failed_events()
            raise RuntimeError("profile writer or capture failed") from self._error

    def _reread_failed_events(self):
        """Recheck the rejected numeric snapshot; no device API or publishing."""
        step = self._failed_step
        if step is None:
            return
        detail = {
            "step": step.metadata["step"],
            "read_thread_id": threading.get_ident(),
            "resolved": False,
            "diagnostic_only": True,
            "original_failure_retained": True,
            "published": False,
        }
        self._event_reread = detail  # Attempt once, including diagnostic failures.
        captures = [c for c in (step.execute, step.sample) if c is not None]
        try:
            # Captures now contain only immutable numeric Event snapshots.
            row = self._resolve(step)
            detail.update(
                resolved=True,
                compute_wall_ms=row["compute_wall_ms"],
                layer_compute_ms=row["layer_compute_ms"],
                lm_head_ms=row["lm_head_ms"],
            )
        except Exception as error:
            detail["error"] = f"{type(error).__name__}: {error}"
        detail["captures"] = [c.diagnostics() for c in captures]
        try:
            self._failure(self._failed_traceback)
        except Exception as error:
            # Preserve the original exception even if the diagnostic file fails.
            detail["write_error"] = f"{type(error).__name__}: {error}"
        print(
            f"PP cached timing check rank={self.rank} diagnostics="
            + json.dumps(detail, sort_keys=True),
            flush=True,
        )

    def flush(self, *, final=False):
        if self._closed:
            raise RuntimeError("profile writer is closed")
        self._check()
        if self._final_receipt is not None:
            return self._final_receipt
        self._finalize_pending()
        barrier = threading.Event()
        self._queue.put(barrier, timeout=self.timeout_s)
        if not barrier.wait(self.timeout_s):
            raise TimeoutError("profile writer flush timed out")
        self._check()
        receipt = {
            **self.provenance,
            "enabled": True,
            "record_count": self.records,
            "complete": True,
            "rank": self.rank,
            "session": self.session,
            "rows": self.records,
            "trace_path": str(self.path),
            "warmup_records": self.warmup_records,
            "measured_records": self.records - self.warmup_records,
            "sample_records": self.sample_records,
            "zero_steps": self.zero_steps,
            "unassociated_sample_calls": self.unassociated_sample_calls,
            "pending": 0,
            "errors": [],
            "trace_file": str(self.path),
            "trace_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
            "profile_provenance_sha256": self.provenance_sha,
        }
        self.manifest_path.write_text(json.dumps(receipt, indent=2))
        if final:
            # Export and shutdown must reuse the collection receipt, even when
            # EngineCore sends a later zero-token request cleanup step.
            self._final_receipt = receipt
        return receipt

    def close(self, raise_errors=True):
        if self._closed:
            return
        try:
            self.flush()
        except Exception:
            if raise_errors:
                raise
        finally:
            self._closed = True
            self._queue.put(None, timeout=self.timeout_s)
            self._thread.join(timeout=self.timeout_s)
            if self._thread.is_alive():
                raise TimeoutError("profile writer did not exit")
            self._fp.close()


def maybe_create_profiler(worker):
    dump_dir = os.environ.get("VLLM_PP_STAGE_TRACE")
    if not dump_dir:
        return None
    session = os.environ.get("VLLM_PP_TRACE_SESSION")
    if not session or os.environ.get("VLLM_PP_COMPUTE_MODEL") != "layer-measured":
        raise ValueError("staged profiling requires a session and layer-measured mode")
    cfg = worker.vllm_config
    if (
        not cfg.model_config.enforce_eager
        or cfg.parallel_config.tensor_parallel_size != 1
    ):
        raise ValueError("staged layer profiling requires eager TP=1")
    return StageProfiler(
        dump_dir,
        session,
        worker.model_runner.model,
        worker.device,
        worker.rank,
        worker.parallel_config.world_size,
        identity=getattr(worker, "_hetero_profile_identity", {}),
        timeout_s=worker._hetero_timeout_s,
    )


def describe_kv_cache(worker):
    """Describe actual cache tensor owners and native specs; never infer usage.

    Allocator peaks include the pool. A caller must not add this pool to an
    allocator peak again. Unknown tensor containers/specs remain explicit.
    """
    runner = worker.model_runner
    target = torch.device(worker.device).type
    tensors: list[dict[str, Any]] = []
    owners: dict[tuple[str, int], dict[str, Any]] = {}
    errors: list[dict[str, str]] = []

    def visit(value, path):
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            key = (str(value.device), storage.data_ptr())
            if key not in owners:
                owners[key] = {
                    "owner_id": len(owners),
                    "device": value.device.type,
                    "storage_nbytes": storage.nbytes(),
                }
            tensors.append(
                {
                    "path": path,
                    "owner_id": owners[key]["owner_id"],
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "device": str(value.device),
                    "logical_nbytes": value.numel() * value.element_size(),
                }
            )
        elif isinstance(value, dict):
            for key, child in value.items():
                visit(child, path + "/" + str(key))
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                visit(child, path + "/" + str(index))
        elif value is not None:
            errors.append({"path": path, "unknown_type": type(value).__name__})

    for name in ("kv_caches", "kv_cache_tensors", "kv_cache_by_layer"):
        if hasattr(runner, name):
            visit(getattr(runner, name), name)
    matching = [o for o in owners.values() if o["device"] == target]
    known = bool(matching) and not errors
    cache = getattr(worker, "cache_config", None)
    native_config = getattr(runner, "kv_cache_config", None)
    result = {
        "kv_cache_storage_bytes": sum(o["storage_nbytes"] for o in matching)
        if known
        else None,
        "kv_cache_storage_owners": len(matching),
        "kv_cache_storage_owner_descriptions": list(owners.values()),
        "kv_cache_tensors": tensors,
        "kv_cache_storage_observation": "complete" if known else "unknown",
        "kv_cache_observation_errors": errors,
        "num_gpu_blocks": getattr(native_config, "num_blocks", None)
        or getattr(cache, "num_gpu_blocks", None),
        "cache_config_num_gpu_blocks": getattr(cache, "num_gpu_blocks", None),
        "runner_kv_cache_num_blocks": getattr(native_config, "num_blocks", None),
        "includes_kv_pool": True,
    }
    specs: dict[str, dict[str, Any]] = {}
    try:
        for name, spec in worker.get_kv_cache_spec().items():
            row: dict[str, Any] = {"type": type(spec).__name__}
            for key in (
                "page_size_bytes",
                "block_size",
                "storage_block_size",
                "num_kv_heads",
                "head_size",
                "dtype",
                "page_size_padded",
            ):
                value = getattr(spec, key, None)
                row[key] = (
                    value
                    if value is None or type(value) in (bool, int, float, str)
                    else str(value)
                )
            specs[name] = row
        result["kv_cache_specs"] = specs
        result["kv_cache_spec_observation"] = "complete" if specs else "unknown"
    except Exception as error:
        result["kv_cache_specs"] = {}
        result["kv_cache_spec_observation"] = "unknown"
        result["kv_cache_spec_error"] = repr(error)
    native_tensors = getattr(native_config, "kv_cache_tensors", None)
    result["native_kv_cache_tensor_config"] = (
        [
            {
                "size": getattr(t, "size", None),
                "shared_by": getattr(t, "shared_by", None),
            }
            for t in native_tensors
        ]
        if native_tensors is not None
        else None
    )
    return result


def serving_config_observation(worker):
    """Raw target configuration, not a claim of untested partition safety."""
    cfg = worker.vllm_config
    groups = {
        "model": (
            cfg.model_config,
            (
                "model",
                "revision",
                "dtype",
                "quantization",
                "max_model_len",
                "enforce_eager",
                "disable_cascade_attn",
            ),
        ),
        "cache": (
            cfg.cache_config,
            (
                "cache_dtype",
                "block_size",
                "gpu_memory_utilization",
                "num_gpu_blocks",
                "num_gpu_blocks_override",
                "kv_cache_memory_bytes",
                "enable_prefix_caching",
            ),
        ),
        "scheduler": (
            cfg.scheduler_config,
            (
                "max_num_seqs",
                "max_num_batched_tokens",
                "async_scheduling",
                "enable_chunked_prefill",
            ),
        ),
        "parallel": (
            cfg.parallel_config,
            ("pipeline_parallel_size", "tensor_parallel_size", "data_parallel_size"),
        ),
    }
    result: dict[str, dict[str, Any]] = {}
    for group, (obj, names) in groups.items():
        result[group] = {}
        for name in names:
            value = getattr(obj, name, None)
            result[group][name] = (
                value
                if value is None or type(value) in (bool, int, float, str)
                else str(value)
            )
    return result
