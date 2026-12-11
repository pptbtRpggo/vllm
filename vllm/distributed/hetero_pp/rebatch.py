# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-addressable activation storage on one pipeline edge."""

from dataclasses import dataclass
from threading import RLock

import torch


@dataclass(frozen=True)
class Work:
    request_id: str
    generation: int
    start: int
    count: int

    def __post_init__(self):
        if self.start < 0 or self.count <= 0 or self.generation < 0:
            raise ValueError("invalid pipeline token interval")


class ActivationInbox:
    """One receiver. Credits include reserved transfers and unconsumed rows."""

    def __init__(self, max_items: int, max_bytes: int, bytes_per_token: int):
        if min(max_items, max_bytes, bytes_per_token) <= 0:
            raise ValueError("invalid activation capacity")
        self.lock = RLock()
        self.max_items = max_items
        self.max_bytes = max_bytes
        self.bytes_per_token = bytes_per_token
        self.pending: dict[int, tuple[Work, ...]] = {}
        self.ready: dict[Work, dict[str, torch.Tensor]] = {}
        self.cancelled: set[Work] = set()
        self.next_sequence = 0
        self.schema: dict | None = None

    def reserve(self, sequence: int, keys: tuple[Work, ...]):
        with self.lock:
            if (
                sequence != self.next_sequence
                or not keys
                or len(set(keys)) != len(keys)
            ):
                raise ValueError("invalid activation transfer sequence or members")
            used = set(self.ready)
            for group in self.pending.values():
                used.update(group)
            if used.intersection(keys):
                raise ValueError("duplicate activation reservation")
            used.update(keys)
            if (
                len(used) > self.max_items
                or sum(k.count for k in used) * self.bytes_per_token > self.max_bytes
            ):
                raise BufferError("activation inbox credit exhausted")
            self.pending[sequence] = keys
            self.next_sequence += 1

    def deliver(self, sequence: int, layout: tuple[Work, ...], tensors: dict):
        with self.lock:
            keys = self.pending.get(sequence)
            if keys is None or len(layout) != len(keys) or set(layout) != set(keys):
                raise ValueError("unexpected activation transfer")
            rows = sum(k.count for k in layout)
            if not tensors or any(
                t.ndim < 1 or t.shape[0] < rows for t in tensors.values()
            ):
                raise ValueError("short activation payload")
            schema = {
                name: (t.shape[1:], t.dtype, t.device) for name, t in tensors.items()
            }
            width = sum(t[0].numel() * t.element_size() for t in tensors.values())
            if width != self.bytes_per_token or (
                self.schema is not None and schema != self.schema
            ):
                raise ValueError("activation tensor schema or row width changed")
            incoming = {}
            offset = 0
            for key in layout:
                if key not in self.cancelled:
                    # Copy only the live rows. A deferred request must not retain
                    # the storage of a whole upstream batch or runner scratch buffer.
                    incoming[key] = {
                        name: t.narrow(0, offset, key.count).clone()
                        for name, t in tensors.items()
                    }
                offset += key.count
            self.ready.update(incoming)
            self.schema = schema
            del self.pending[sequence]
            self.cancelled.difference_update(layout)

    def cancel(self, key: Work):
        with self.lock:
            self.ready.pop(key, None)
            if any(key in keys for keys in self.pending.values()):
                self.cancelled.add(key)

    def take(
        self,
        layout: tuple[Work, ...],
        padded_rows: int | None = None,
        *,
        consumer_stream=None,
    ):
        with self.lock:
            if not layout or len(set(layout)) != len(layout):
                raise ValueError("expected distinct nonempty activation selection")
            pieces = [self.ready[k] for k in layout]
            rows = sum(k.count for k in layout)
            size = rows if padded_rows is None else padded_rows
            if size < rows:
                raise ValueError("runner row budget below selected token count")
            tensors = {}
            for name, first in pieces[0].items():
                chunks = [piece[name] for piece in pieces]
                if consumer_stream is not None:
                    # cat can still be reading RX allocations after take returns.
                    for chunk in chunks:
                        chunk.record_stream(consumer_stream)
                if size > rows:
                    chunks.append(first.new_zeros((size - rows, *first.shape[1:])))
                tensors[name] = torch.cat(chunks)
            for key in layout:
                del self.ready[key]
            return tensors


def stage_batch(members):
    """Build the native V1 runner input for the chosen text-generation intervals."""
    from vllm.v1.core.sched.output import SchedulerOutput

    out = SchedulerOutput.make_empty()
    out.num_common_prefix_blocks = [0]
    dst = out.scheduled_cached_reqs
    for rid, source in members:
        if rid in out.num_scheduled_tokens:
            raise ValueError("duplicate request in stage batch")
        n = source.num_scheduled_tokens[rid]
        out.num_scheduled_tokens[rid] = n
        out.total_num_scheduled_tokens += n
        new = next((r for r in source.scheduled_new_reqs if r.req_id == rid), None)
        if new is not None:
            out.scheduled_new_reqs.append(new)
            continue
        cached = source.scheduled_cached_reqs
        i = cached.req_ids.index(rid)
        dst.req_ids.append(rid)
        dst.new_token_ids.append(cached.new_token_ids[i])
        dst.new_block_ids.append(cached.new_block_ids[i])
        dst.num_computed_tokens.append(cached.num_computed_tokens[i])
        dst.num_output_tokens.append(cached.num_output_tokens[i])
        if rid in cached.resumed_req_ids:
            dst.resumed_req_ids.add(rid)
        if rid in cached.all_token_ids:
            dst.all_token_ids[rid] = cached.all_token_ids[rid]
    return out


def select_work(ready, cold, max_items, max_tokens, capacity, block_size, *, now):
    """Deterministic baseline. Expired deadlines beat locality and interleaving."""
    candidates = []
    for key, (source, arrived, deadline) in ready.items():
        pages = (key.start + key.count + block_size - 1) // block_size
        misses = sum((key.request_id, i) in cold for i in range(pages))
        candidates.append((key, source, arrived, deadline, pages, misses))
    selected: list[Work] = []
    used_sources: dict[int, int] = {}
    while candidates and len(selected) < max_items:
        feasible = [
            v for v in candidates if v[0].count <= max_tokens and v[4] <= capacity
        ]
        if not feasible:
            break

        def priority(item):
            _, source, arrived, deadline, _, misses = item
            if deadline <= now:
                return (0, deadline, arrived, 0, 0)
            return (1, used_sources.get(source, 0), misses, deadline, arrived)

        item = min(feasible, key=priority)
        key, source, _, _, pages, _ = item
        selected.append(key)
        used_sources[source] = used_sources.get(source, 0) + 1
        max_tokens -= key.count
        capacity -= pages
        candidates.remove(item)
    return tuple(selected)
