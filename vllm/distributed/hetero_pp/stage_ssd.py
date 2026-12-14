# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-local paging for eager, unshared, full-attention PP stages."""

import json
import mmap
import os
import socket
import tempfile
import time
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Lock, RLock


class StageTrace:
    def __init__(self, path):
        self.file = path.open("x", buffering=1)
        self.lock = Lock()

    def write(self, line):
        with self.lock:
            self.file.write(line)

    def close(self):
        with self.lock:
            self.file.close()


class PageStore:
    """One anonymous local SSD file per rank, one ordered direct-I/O queue."""

    def __init__(
        self,
        root: Path,
        page_bytes: int,
        read_bps: int,
        *,
        direct=True,
        trace=None,
        rank=0,
        write_bps=0,
        max_bytes=0,
    ):
        if page_bytes < 1 or min(read_bps, write_bps, max_bytes) < 0:
            raise ValueError("invalid KV page size or read rate")
        self.page_bytes = page_bytes
        self.stride = (page_bytes + 4095) // 4096 * 4096
        self.rate = read_bps
        self.write_bps = write_bps
        self.max_bytes = max_bytes
        self.rank = rank
        self.next_read = 0.0
        self.estimate_queue = False
        self.read_eta = 0.0
        self.read_service_s = self.stride / read_bps if read_bps else 0.001
        self.trace = trace
        self.host = socket.gethostname()
        # The fd lives until shutdown, including when the process exits abnormally.
        with tempfile.NamedTemporaryFile(dir=root) as tmp:
            flags = getattr(os, "O_DIRECT", 0)
            if direct and not flags:
                raise ValueError("direct KV paging requires Linux O_DIRECT")
            # Only the serial I/O thread uses this page-aligned staging buffer.
            # A read copies its result before the next operation can overwrite it.
            self._io_buffer = mmap.mmap(-1, self.stride)
            self.fd = os.open(tmp.name, os.O_RDWR | (flags if direct else 0))
        self.queue = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stage-kv-io")
        self.writes: deque[Future] = deque()
        self.free: list[int] = []
        self.high_water = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self.fd >= 0:
            self.queue.shutdown(wait=True)
            try:
                self.check_writes(wait=True)
            finally:
                os.close(self.fd)
                self.fd = -1
                self._io_buffer.close()

    def check_writes(self, *, wait=False):
        while self.writes and (wait or self.writes[0].done()):
            self.writes.popleft().result()

    def put(self, data, *, slot=None):
        if len(data) != self.page_bytes:
            raise ValueError("incomplete stage KV page")
        # Bound D2H snapshots even if the SSD cannot keep up.
        if len(self.writes) >= 2:
            self.writes.popleft().result()
        if slot is None and self.free:
            slot = self.free.pop()
        if slot is None:
            slot = self.high_water
            if self.max_bytes and (slot + 1) * self.stride > self.max_bytes:
                raise OSError("stage KV flash quota exhausted")
            self.high_water += 1
        self.writes.append(self.queue.submit(self._write, slot, data))
        return slot

    def _write(self, slot, data):
        start = time.monotonic_ns()
        with memoryview(self._io_buffer) as buf:
            buf[: self.page_bytes] = data
            offset = slot * self.stride
            n = (
                os.pwritev(self.fd, [buf], offset)
                if hasattr(os, "pwritev")
                else os.pwrite(self.fd, buf, offset)
            )
            if n != self.stride:
                raise OSError("short SSD KV write")
        if self.write_bps:
            self._finish_service("write", start, self.write_bps)

    def _finish_service(self, direction, start, bps):
        remaining = self.stride / bps - (time.monotonic_ns() - start) / 1e9
        if remaining > 0:
            time.sleep(remaining)
        end = time.monotonic_ns()
        if self.trace is not None:
            self.trace.write(
                json.dumps(
                    dict(
                        op="edge_io",
                        rank=self.rank,
                        direction=direction,
                        bytes=self.stride,
                        begin_ns=start,
                        end_ns=end,
                        elapsed_ns=end - start,
                    )
                )
                + "\n"
            )

    def get(self, slot, *, context=None):
        future = self.queue.submit(self._read, slot, context)
        if self.estimate_queue:
            self.read_eta = max(time.monotonic(), self.read_eta) + self.read_service_s
            future.estimated_ready = self.read_eta
        return future

    def _read(self, slot, context):
        began = time.monotonic()
        start = time.monotonic_ns()
        with memoryview(self._io_buffer) as buf:
            # One page-aligned burst at most. Count physical bytes incl. padding.
            burst = 1024**2
            for offset in range(0, self.stride, burst):
                size = min(self.stride - offset, burst)
                if self.rate:
                    delay = self.next_read - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    # Preserve deadlines across wake-up jitter. An idle queue
                    # earns at most one burst of credit.
                    now = time.monotonic()
                    period = size / self.rate
                    self.next_read = max(self.next_read, now - period) + period
                    if delay < -period:
                        self.next_read = now + period
                start_ns = time.time_ns()
                with buf[offset : offset + size] as dst:
                    address = slot * self.stride + offset
                    if hasattr(os, "preadv"):
                        got = os.preadv(self.fd, [dst], address)
                    else:  # Buffered portability path for macOS unit tests.
                        data = os.pread(self.fd, size, address)
                        got = len(data)
                        dst[:got] = data
                end_ns = time.time_ns()
                if got != size:
                    raise OSError("short SSD KV read")
                if self.trace is not None:
                    self.trace.write(
                        json.dumps(
                            dict(
                                op="pread",
                                rank=self.rank,
                                host=self.host,
                                start_ns=start_ns,
                                end_ns=end_ns,
                                bytes=got,
                                **(context or {}),
                            )
                        )
                        + "\n"
                    )
            if self.estimate_queue and not self.rate:
                self.read_service_s = 0.8 * self.read_service_s + 0.2 * (
                    time.monotonic() - began
                )
            data = bytearray(buf[: self.page_bytes])
        if self.max_bytes and self.rate:
            self._finish_service("read", start, self.rate)
        return data


class StagePager:
    """LRU across this stage's private request pages. Physical slot 0 is padding."""

    def __init__(self, tensors, capacity, store):
        self.lock = RLock()
        self.tensors = tensors
        self.capacity = capacity
        self.store = store
        self.resident = OrderedDict()
        self.disk = {}
        self.prefetched: dict[tuple[str, int], Future] = {}
        self.available = list(range(capacity, 0, -1))
        self.sizes = [t[0].numel() * t.element_size() for t in tensors]
        if not tensors or any(t.shape[0] != capacity + 1 for t in tensors):
            raise ValueError("unexpected physical stage KV shape")
        if sum(self.sizes) != store.page_bytes:
            raise ValueError("KV page size differs from backing file")

    @staticmethod
    def _pages(requests, block_size):
        return {
            req: [(req, i) for i in range((done + new + block_size - 1) // block_size)]
            for req, (done, new) in requests.items()
        }

    def cold_pages(self, requests, block_size):
        """Inspect SSD demand without touching LRU order or reserving device pages."""
        return tuple(
            key
            for row in self._pages(requests, block_size).values()
            for key in row
            if key in self.disk and key not in self.resident
        )

    def prefetch(
        self,
        requests,
        block_size,
        *,
        producer_sequence=None,
        decision=None,
        source_rank=None,
        generation=None,
    ):
        """Bound speculative host buffers to one stage working set."""
        for key in self.cold_pages(requests, block_size):
            if key not in self.prefetched and len(self.prefetched) < self.capacity:
                context = dict(
                    upstream_sequence=producer_sequence,
                    request_id=key[0],
                    logical_page=key[1],
                )
                if decision is not None:
                    context["decision"] = decision
                if source_rank is not None:
                    context.update(source_rank=source_rank, generation=generation)
                future = self.store.get(self.disk[key], context=context)
                if source_rank is not None and self.store.trace is not None:
                    future.read_ahead_context = context
                self.prefetched[key] = future

    def forget(self, request_ids):
        if not request_ids:
            return
        for key in list(self.resident):
            if key[0] in request_ids:
                self.available.append(self.resident.pop(key))
        for key in list(self.disk):
            if key[0] in request_ids:
                pending = self.prefetched.pop(key, None)
                if pending is not None:
                    pending.cancel()
                # The store serializes even uncancellable reads before slot reuse.
                self.store.free.append(self.disk.pop(key))

    def prepare(self, requests, block_size):
        import torch

        self.store.check_writes()
        pages = self._pages(requests, block_size)
        wanted = {key for row in pages.values() for key in row}
        if len(wanted) > self.capacity:
            raise ValueError("scheduled batch exceeds physical stage KV capacity")
        missing = [
            key for row in pages.values() for key in row if key not in self.resident
        ]
        # Submit the disk reads before receiving upstream activations or waiting
        # for previous NPU kernels. The single I/O queue orders reads after writes.
        reads = {}
        for key in missing:
            if key in self.disk:
                pending = self.prefetched.pop(key, None)
                context = getattr(pending, "read_ahead_context", None)
                if context is not None:
                    self.store.trace.write(
                        json.dumps(
                            dict(
                                op="read_ahead_used",
                                rank=self.store.rank,
                                time_ns=time.time_ns(),
                                ready=pending.done(),
                                **context,
                            )
                        )
                        + "\n"
                    )
                reads[key] = (
                    pending if pending is not None else self.store.get(self.disk[key])
                )
            elif key[1] * block_size < requests[key[0]][0]:
                raise RuntimeError("missing previously computed stage KV page")

        for key in (
            key for row in pages.values() for key in row if key in self.resident
        ):
            self.resident.move_to_end(key)
        for key in missing:
            if self.available:
                slot = self.available.pop()
            else:
                victim, slot = self.resident.popitem(last=False)
                assert victim not in wanted
                packed = torch.cat(
                    [
                        t[slot].contiguous().view(torch.uint8).flatten()
                        for t in self.tensors
                    ]
                )
                self.disk[victim] = self.store.put(
                    packed.cpu().numpy().tobytes(), slot=self.disk.get(victim)
                )
            self.resident[key] = slot
        rows = {
            req: [self.resident[key] for key in keys] for req, keys in pages.items()
        }
        return PageBatch(self, missing, reads, rows)


class PageBatch:
    def __init__(self, pager, missing, reads, rows):
        self.pager = pager
        self.missing = missing
        self.reads = reads
        self.rows = rows
        self.read_wait_ns = 0

    def finish(self):
        import torch

        p = self.pager
        for key in self.missing:
            slot = p.resident[key]
            if key not in self.reads:
                for t in p.tensors:
                    t[slot].zero_()
                continue
            future = self.reads[key]
            if future.done():
                data = future.result()
            else:
                before = time.monotonic_ns()
                data = future.result()
                self.read_wait_ns += time.monotonic_ns() - before
            p.store.check_writes()
            packed = torch.frombuffer(data, dtype=torch.uint8).to(p.tensors[0].device)
            offset = 0
            for tensor, size in zip(p.tensors, p.sizes):
                dst = tensor[slot]
                dst.copy_(
                    packed[offset : offset + size].view(dst.dtype).view(dst.shape)
                )
                offset += size
            with p.lock:
                p.store.free.append(p.disk.pop(key))
        self.missing.clear()
        return self.rows
