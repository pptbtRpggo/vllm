# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in native Ascend worker for HCCL PP core limits and EdgeShard timing."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from vllm.distributed.hetero_pp.config import PipelinePlan, worker_for_soc_name
from vllm.distributed.hetero_pp.worker import ProfileWorkerMixin, apply_npu_core_limit
from vllm.logger import init_logger

NATIVE_WORKER = __name__ + ".Native910BWorker"
logger = init_logger(__name__)


@contextmanager
def _observe_method(owner, name, observe):
    original = getattr(owner, name)
    overrides = vars(owner)
    inherited = name not in overrides
    setattr(owner, name, lambda *a, **kw: observe(original, *a, **kw))
    try:
        yield
    finally:
        if inherited:
            delattr(owner, name)
        else:
            setattr(owner, name, original)


class _NativeLink:
    """Give the shared ACK timer completed native tensor operations."""

    def __init__(self, group, synchronize):
        self.channel = SimpleNamespace(group=group.cpu_group)
        self.rank = group.rank_in_group
        self.synchronize = synchronize

    @staticmethod
    def validate_payload(values):
        import torch

        if not values or not any(
            isinstance(t, torch.Tensor) and t.numel() > 0 for t in values.values()
        ):
            raise ValueError("HCCL profile expected a nonempty activation payload")
        if any(
            isinstance(t, torch.Tensor) and t.device.type != "npu"
            for t in values.values()
        ):
            raise ValueError("HCCL profile received a non-NPU tensor")

    def receive(self, timed, original, *args, **kwargs):
        def recv(_sequence):
            values, handles, postprocess = original(*args, **kwargs)
            for handle in handles:
                handle.wait()
            for fn in postprocess:
                fn()
            self.synchronize()
            self.validate_payload(values)
            return values

        self.recv = recv
        return timed.recv(timed.step.metadata["step"]), [], []

    def transmit(self, timed, original, values, *args, **kwargs):
        self.validate_payload(values)

        def send(values, _sequence):
            for handle in original(values, *args, **kwargs):
                handle.wait()
            self.synchronize()
            return []

        self.send = send
        return timed.send(values, timed.step.metadata["step"])


def _native_layer_range(model, num_layers):
    for candidate in (
        getattr(model, "model", None),
        getattr(model, "transformer", None),
        model,
    ):
        start = getattr(candidate, "start_layer", None)
        end = getattr(candidate, "end_layer", None)
        if type(start) is int and type(end) is int:
            return start, end

    from torch import nn

    if not isinstance(model, nn.Module):
        return None

    from vllm.model_executor.models.utils import PPMissingLayer

    # The Transformers backend keeps the global layer indices by inserting
    # placeholders for every layer owned by another PP stage.
    ranges = set()
    for module in model.modules():
        if not isinstance(module, nn.ModuleList) or len(module) != num_layers:
            continue
        missing = [isinstance(layer, PPMissingLayer) for layer in module]
        if not any(missing):
            continue
        local = [i for i, absent in enumerate(missing) if not absent]
        if not local or local != list(range(local[0], local[-1] + 1)):
            raise ValueError("loaded PP layers must form a contiguous range")
        ranges.add((local[0], local[-1] + 1))
    return ranges.pop() if len(ranges) == 1 else None


class NativeWorkerMixin(ProfileWorkerMixin):
    # The concrete NPUWorker base is selected lazily in __getattr__.
    _hetero_profiler = None
    _profile_sequence = 0

    def _init_worker_distributed_environment(self):
        import torch

        from vllm.utils.network_utils import get_ip

        cfg = self.vllm_config
        parallel = cfg.parallel_config
        plan = PipelinePlan.from_dict(
            json.loads(os.environ["VLLM_HETERO_PP_PLAN"]),
            cfg.model_config.get_total_num_hidden_layers(),
        )
        pp_size = len(plan.stages)
        if (
            any(s.soc != "910B" for s in plan.stages)
            or parallel.nnodes != len(plan.nodes)
            or parallel.tensor_parallel_size != 1
            or parallel.pipeline_parallel_size != pp_size
            or parallel.world_size != pp_size
            or parallel.data_parallel_size != 1
            or plan.partition != os.environ.get("VLLM_PP_LAYER_PARTITION")
        ):
            raise ValueError("native HCCL requires a matching 910B PP plan and TP1")
        self._native_plan = plan
        stage = plan.stages[self.rank]
        self._native_node_ip = get_ip()
        self._native_device_name = torch.npu.get_device_name(self.local_rank)
        worker_for_soc_name(self._native_device_name)
        if stage.node_ip != self._native_node_ip or "910b" not in (
            self._native_device_name.lower()
        ):
            raise ValueError(f"native rank {self.rank} node/SoC does not match plan")
        if stage.npu_core_fraction != "1":
            self._hetero_npu_core_limit = apply_npu_core_limit(
                stage.soc, stage.npu_core_fraction
            )
        super()._init_worker_distributed_environment()  # type: ignore[misc]
        self._check_native_startup()

    def _check_native_startup(self):
        from vllm.distributed.hetero_pp.native_startup import check_native_startup

        self._native_checkpoint = check_native_startup(self, self._native_plan)
        if os.environ.get("HETERO_PP_RUN_MODE") == "profile":
            from vllm.distributed.hetero_pp.profile_memory import (
                validate_fixed_kv_capacity,
            )

            validate_fixed_kv_capacity(self.vllm_config)

    def _verified_native_layers(self, *, allow_unavailable=False):
        model = self.model_runner.model
        layers = _native_layer_range(model, self._native_plan.layer_ranges[-1][1])
        if layers is None and allow_unavailable:
            logger.warning("Cannot verify loaded PP layers for rank %d", self.rank)
            return None
        if layers is None:
            raise ValueError(f"rank {self.rank} does not expose its loaded PP layers")
        if layers != self._native_plan.layer_ranges[self.rank]:
            expected = self._native_plan.layer_ranges[self.rank]
            raise ValueError(
                f"rank {self.rank} loaded layers {layers} differ from native plan "
                f"{expected}"
            )
        return layers

    _ssd_pager = None
    _ssd_trace = None
    _stage_meter = None
    _stage_jobs = None
    _rolling_policy = False
    _ready_dispatch = False
    _copy_s = 0.0
    _ssd_sequence = 0
    _edge_stage = None

    def initialize_from_config(self, kv_cache_config):
        configured = os.environ.get("HETERO_PP_SSD_BLOCKS")
        profile = os.environ.get("HETERO_PP_EDGE_PROFILE")
        if profile and not configured:
            raise ValueError("edge profile requires the common stage pager")
        if not configured:
            return super().initialize_from_config(kv_cache_config)  # type: ignore[misc]

        from dataclasses import replace

        from vllm.distributed.hetero_pp.stage_ssd import (
            PageStore,
            StagePager,
            StageTrace,
        )
        from vllm.v1.kv_cache_interface import FullAttentionSpec

        cfg = self.vllm_config
        groups = kv_cache_config.kv_cache_groups
        if (
            len(groups) != 1
            or type(groups[0].kv_cache_spec) is not FullAttentionSpec
            or cfg.cache_config.enable_prefix_caching
            or cfg.kv_transfer_config
            or cfg.scheduler_config.async_scheduling
            or cfg.speculative_config
            or not cfg.model_config.enforce_eager
            or cfg.use_v2_model_runner
        ):
            raise ValueError(
                "stage SSD paging requires eager V1 full attention, "
                "private KV pages, synchronous scheduler and no speculation"
            )
        cap = int(configured.split(",")[self.rank])
        logical = kv_cache_config.num_blocks
        if not 0 < cap < logical:
            raise ValueError(f"stage SSD requires 1 <= resident pages < {logical}")
        self._ssd_block_size = groups[0].kv_cache_spec.block_size
        tensors = kv_cache_config.kv_cache_tensors
        if any(t.size % logical or len(t.shared_by) != 1 for t in tensors):
            raise ValueError("stage SSD needs private, equally sized pages per layer")
        physical = replace(
            kv_cache_config,
            num_blocks=cap + 1,
            kv_cache_tensors=[
                replace(t, size=(t.size // logical) * (cap + 1)) for t in tensors
            ],
        )
        super().initialize_from_config(physical)  # type: ignore[misc]
        caches = self.model_runner.kv_caches
        if not caches or any(len(pair) != 2 for pair in caches):
            raise ValueError("expected local K and V tensors for each attention layer")
        pages = [tensor for pair in caches for tensor in pair]
        size = sum(t[0].numel() * t.element_size() for t in pages)
        rate = int(os.environ["HETERO_PP_SSD_MIB_S"].split(",")[self.rank]) * 2**20
        root = Path(os.environ["HETERO_PP_SSD_DIR"])
        root.mkdir(parents=True, exist_ok=True)
        self._ssd_trace = StageTrace(root / f"kv-read-r{self.rank}-{os.getpid()}.jsonl")
        write_rates = os.environ.get("HETERO_PP_SSD_WRITE_MIB_S")
        quota = os.environ.get("HETERO_PP_SSD_QUOTA_BYTES")
        write_bps = int(write_rates.split(",")[self.rank]) * 2**20 if write_rates else 0
        max_bytes = int(quota) if quota else 0
        if profile:
            from .edge_resource import EdgeStage

            edge = EdgeStage.load(
                profile, os.environ["HETERO_PP_EDGE_SHA256"], self.rank, cfg, size
            )
            if (
                edge.resident_pages != cap
                or edge.read_mib_s * 2**20 != rate
                or (write_rates is not None and write_bps != edge.write_mib_s * 2**20)
                or (quota is not None and max_bytes != edge.spill_bytes)
                or self._native_plan.partition != "8,8,8,8"
            ):
                raise ValueError("launcher and edge profile disagree")
            self._edge_stage = edge
            write_bps, max_bytes = edge.write_mib_s * 2**20, edge.spill_bytes
        store = PageStore(
            root,
            size,
            rate,
            trace=self._ssd_trace,
            rank=self.rank,
            write_bps=write_bps,
            max_bytes=max_bytes,
        )
        self._ssd_pager = StagePager(pages, cap, store)
        self._rolling_policy = os.environ.get("HETERO_PP_REBATCH_POLICY") in (
            "lookahead",
            "rl",
        )
        self._ready_dispatch = (
            os.environ.get("HETERO_PP_REBATCH_DISPATCH") == "ready-rl"
        )
        store.estimate_queue = self._rolling_policy
        if self._rolling_policy or os.environ.get("HETERO_PP_STAGE_METER") == "1":
            import torch

            from .stage_meter import StageMeter

            self._stage_meter = StageMeter(
                self.rank, self._ssd_trace, lambda: torch.npu.Event(enable_timing=True)
            )
        logger.info(
            "PP SSD rank=%d logical=%d resident=%d bytes/page=%d "
            "read_Bps=%d write_Bps=%d quota_bytes=%d",
            self.rank,
            logical,
            cap,
            size,
            rate,
            write_bps,
            max_bytes,
        )

    def load_model(self):
        super().load_model()  # type: ignore[misc]
        profile = os.environ.get("HETERO_PP_RUN_MODE") == "profile"
        self._verified_native_layers(allow_unavailable=not profile)

    def start_native_pp_profile(self, directory, session, compute_timing):
        import torch
        import torch_npu

        import vllm
        from vllm.distributed.hetero_pp.profiling import (
            StageProfiler,
            serving_config_observation,
        )
        from vllm.distributed.parallel_state import get_pp_group

        if self._hetero_profiler is not None:
            raise ValueError("native profiling is already active")
        cfg = self.vllm_config
        group = get_pp_group()
        pp_size = len(self._native_plan.stages)
        backend = str(torch.distributed.get_backend(group.device_group))
        world_backend = str(torch.distributed.get_backend())
        if (
            backend != "hccl"
            or str(torch.distributed.get_backend(group.cpu_group)) != "gloo"
            or group.use_cpu_custom_send_recv
            or group.rank_in_group != self.rank
            or group.ranks != list(range(pp_size))
            or not cfg.model_config.enforce_eager
            or cfg.scheduler_config.async_scheduling is not False
            or cfg.use_v2_model_runner
            or cfg.speculative_config is not None
            or cfg.kv_transfer_config is not None
            or getattr(self.model_runner, "broadcast_pp_output", False)
        ):
            raise ValueError("profile requires native HCCL tensor P2P and eager PP")
        base = Path(__file__).parent
        sources = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in base.glob("*.py")
        }
        model = self.model_runner.model
        layers = self._verified_native_layers()
        self._hetero_profile_identity = {
            "rank": self.rank,
            "profile_device_id": self.rank,
            "identity": {"device_id": self.local_rank},
            "device_id": self.local_rank,
            "device_name": self._native_device_name,
            "node_ip": self._native_node_ip,
            "soc": "910B",
            "layers": layers,
            "vllm": str(vllm.__version__),
            "torch": str(torch.__version__),
            "torch_npu": str(torch_npu.__version__),
            "model_path": cfg.model_config.model,
            "model_config_sha256": hashlib.sha256(
                cfg.model_config.hf_config.to_json_string().encode()
            ).hexdigest(),
            "sources": sources,
            "world_backend": world_backend,
            "pp_tensor_backend": backend,
            "control_backend": "gloo",
            "checkpoint_sha256": self._native_checkpoint,
            "serving_config_observation": serving_config_observation(self),
        }
        core_limit = getattr(self, "_hetero_npu_core_limit", None)
        if core_limit is not None:
            self._hetero_profile_identity["npu_core_limit"] = core_limit
        self._hetero_profiler = StageProfiler(
            directory,
            session,
            model,
            self.device,
            self.rank,
            pp_size,
            identity=self._hetero_profile_identity,
            timeout_s=self._native_plan.timeout_s,
            transport="native_hccl",
            comm_timing="ack",
            compute_timing=compute_timing,
        )
        return self._hetero_profiler.identity

    _rebatch_inbox = None

    def _rebatch_state(self, *, samples=True):
        pager = self._ssd_pager
        if not self._rolling_policy:
            return set(pager.disk)
        import time

        now = time.monotonic()
        measured = []
        if samples:
            self._stage_meter.drain()
            measured = list(self._stage_meter.samples)
            self._stage_meter.samples.clear()
        with pager.lock:
            extra = {}
            if self._ready_dispatch:
                extra = dict(
                    snapshot_ns=time.monotonic_ns(),
                    buffered={k for k, f in pager.prefetched.items() if f.done()},
                )
            return dict(
                **extra,
                resident=tuple(pager.resident),
                disk=set(pager.disk),
                pending={
                    key: 0.0 if f.done() else max(0.0, f.estimated_ready - now)
                    for key, f in pager.prefetched.items()
                },
                read_s=pager.store.read_service_s,
                queue_s=max(0.0, pager.store.read_eta - now),
                copy_s=self._copy_s,
                samples=measured,
            )

    def _reserve_receive(self, sequence, keys):
        from vllm.distributed.hetero_pp.rebatch import ActivationInbox

        if self._rebatch_inbox is None:
            scratch = self.model_runner.intermediate_tensors
            width = sum(t[0].numel() * t.element_size() for _, t in scratch.items())
            cfg = self.vllm_config
            items = cfg.scheduler_config.max_num_seqs
            tokens = (
                cfg.scheduler_config.max_num_batched_tokens
                * cfg.parallel_config.pipeline_parallel_size
            )
            self._rebatch_inbox = ActivationInbox(items, tokens * width, width)
        self._rebatch_inbox.reserve(sequence, keys)

    def _read_members(self, sequence, keys, *, selected):
        work = {k.request_id: (k.start, k.count) for k in keys}
        assert self._ssd_pager is not None
        pager = self._ssd_pager
        with pager.lock:
            pager.prefetch(
                work,
                self._ssd_block_size,
                producer_sequence=None if selected else sequence,
                decision=sequence if selected else None,
            )

    def rebatch_receive(self, rank, sequence, keys):
        if self.rank != rank:
            return None
        self._reserve_receive(sequence, keys)
        self._read_members(sequence, keys, selected=False)
        self._receive_activation(sequence)
        return self._rebatch_state(), None

    def _receive_activation(self, sequence):
        from vllm.distributed.parallel_state import get_pp_group

        values = get_pp_group().recv_tensor_dict()
        if values is None:
            raise RuntimeError("missing native pipeline transfer")
        wire_seq, layout = values.pop("rebatch_layout")
        if wire_seq != sequence:
            raise RuntimeError("unexpected pipeline handoff sequence")
        self._rebatch_inbox.deliver(sequence, layout, values)

    def _finish_receive(self, sequence):
        import time

        import torch

        with torch.inference_mode():
            self._receive_activation(sequence)
            # Cross-thread delivery must include all asynchronous activation copies.
            torch.npu.current_stream().synchronize()
        if self._ssd_trace:
            self._ssd_trace.write(
                json.dumps(
                    dict(
                        op="activation_received",
                        rank=self.rank,
                        sequence=sequence,
                        mono_ns=time.monotonic_ns(),
                    )
                )
                + "\n"
            )
        return None, None

    def _run_stage_model(self, method, args):
        import torch

        with torch.inference_mode():
            return getattr(self, method)(self.rank, *args)

    def _prefetch_selected(self, decision, keys):
        self._read_members(decision, keys, selected=True)
        return self._rebatch_state(samples=False), None

    def _prefetch_status(self):
        return self._rebatch_state(samples=False), None

    def _read_ahead(self, decision, keys, source_rank, source_sequence):
        (key,) = keys
        pager = self._ssd_pager
        with pager.lock:
            pager.prefetch(
                {key.request_id: (key.start, key.count)},
                self._ssd_block_size,
                producer_sequence=source_sequence,
                decision=decision,
                source_rank=source_rank,
                generation=key.generation,
            )
        return self._rebatch_state(samples=False), None

    def rebatch_exchange(self, rank, commands):
        if self.rank != rank:
            return None
        import torch

        from .stage_exchange import StageJobs

        if self._stage_jobs is None:
            model_stream = torch.npu.current_stream()
            recv_stream = torch.npu.Stream(device=self.device)

            def bind(stream):
                torch.npu.set_device(self.device)
                torch.npu.set_stream(stream)

            self._stage_jobs = StageJobs(
                lambda: bind(model_stream), lambda: bind(recv_stream)
            )
        for ticket, method, args in commands:
            if method == "rebatch_receive":
                sequence, keys = args
                self._reserve_receive(sequence, keys)
                if os.environ.get("HETERO_PP_REBATCH_PREFETCH") == "upstream":
                    self._read_members(sequence, keys, selected=False)
                self._stage_jobs.submit(
                    ticket, "receive", self._finish_receive, (sequence,)
                )
            elif method == "rebatch_prefetch":
                self._stage_jobs.submit(
                    ticket, "control", self._prefetch_selected, args
                )
            elif method == "rebatch_kv_status":
                self._stage_jobs.submit(ticket, "control", self._prefetch_status, ())
            elif method == "rebatch_read_ahead":
                self._stage_jobs.submit(ticket, "control", self._read_ahead, args)
            elif method in ("rebatch_forward", "rebatch_cleanup"):
                self._stage_jobs.submit(
                    ticket, "compute", self._run_stage_model, (method, args)
                )
            else:
                raise ValueError(f"unknown stage command: {method}")
        return self._stage_jobs.collect()

    def rebatch_cleanup(self, rank, finished, preempted, stale):
        if self.rank != rank:
            return None
        import torch

        from vllm.v1.core.sched.output import SchedulerOutput

        if self._rebatch_inbox is not None:
            for key in stale:
                self._rebatch_inbox.cancel(key)
        assert self._ssd_pager is not None
        with self._ssd_pager.lock:
            self._ssd_pager.forget(finished | preempted)
        out = SchedulerOutput.make_empty()
        out.finished_req_ids = finished
        with torch.inference_mode():
            self.model_runner._update_states(out)
        return self._rebatch_state(), None

    def _run_profiled_forward(self, original, work, args, kwargs):
        if self._edge_stage is not None and work:
            return self._edge_stage.forward(
                original, work, self._ssd_trace, args, kwargs
            )
        return original(*args, **kwargs)

    def rebatch_forward(self, rank, sequence, keys, batch, origins):
        if self.rank != rank:
            return None
        import time
        from contextlib import ExitStack

        import torch

        from vllm.distributed.parallel_state import get_pp_group
        from vllm.sequence import IntermediateTensors

        runner = self.model_runner
        pager = self._ssd_pager
        group = get_pp_group()
        if pager is None or runner.broadcast_pp_output:
            raise RuntimeError("rebatching requires stage paging and rank-local logits")
        work = {k.request_id: (k.start, k.count) for k in keys}
        key_by_id = {k.request_id: k for k in keys}
        with pager.lock:
            pages = pager.prepare(work, self._ssd_block_size)

        def actual_layout():
            layout = tuple(key_by_id[rid] for rid in runner.input_batch.req_ids)
            if len(layout) != len(keys) or set(layout) != set(keys):
                raise RuntimeError("runner selected unexpected requests")
            return layout

        milestones = {}

        def install(original, out):
            result = original(out)
            reads = len(pages.reads)
            before = time.monotonic()
            rows = pages.finish()
            if self._rolling_policy and reads:
                per_page = (
                    time.monotonic() - before - pages.read_wait_ns / 1e9
                ) / reads
                self._copy_s = 0.8 * self._copy_s + 0.2 * max(0.0, per_page)
            for rid, ids in rows.items():
                runner.input_batch.block_table.add_row(
                    (ids,), runner.input_batch.req_id_to_index[rid]
                )
            milestones["kv_install_enqueued_ns"] = time.time_ns()
            return result

        def gather(original, num_tokens, intermediate_tensors, sync_self):
            assert self._rebatch_inbox is not None
            stream = (
                torch.npu.current_stream() if self._stage_jobs is not None else None
            )
            packed = self._rebatch_inbox.take(
                actual_layout(), num_tokens, consumer_stream=stream
            )
            return original(num_tokens, IntermediateTensors(packed), sync_self)

        def forward(original, *args, **kwargs):
            milestones["forward_enqueued_ns"] = time.time_ns()
            with torch.profiler.record_function(f"hetero_pp.forward.{rank}.{sequence}"):
                if self._stage_meter is not None and work:
                    from .lookahead import batch_shape

                    shape = batch_shape(keys) if self._rolling_policy else None
                    with self._stage_meter.forward(
                        tuple(work), pages.read_wait_ns, shape
                    ):
                        return self._run_profiled_forward(original, work, args, kwargs)
                return self._run_profiled_forward(original, work, args, kwargs)

        start = time.time_ns()
        with ExitStack() as stack:
            stack.enter_context(_observe_method(runner, "_update_states", install))
            if rank:
                stack.enter_context(
                    _observe_method(
                        runner, "sync_and_gather_intermediate_tensors", gather
                    )
                )
            stack.enter_context(_observe_method(runner.model, "forward", forward))
            result = runner.execute_model(
                batch, IntermediateTensors({}) if rank else None
            )
        layout = actual_layout()
        if group.is_last_rank:
            if result is not None:
                raise RuntimeError("expected native V1 generation logits")
            result = runner.sample_tokens(None)
        else:
            rows = batch.total_num_scheduled_tokens
            values = {k: t[:rows].contiguous() for k, t in result.tensors.items()}
            values["rebatch_layout"] = (sequence, layout)
            group.send_tensor_dict(values)
            result = None
        if self._ssd_trace is not None:
            provenance = dict(zip(keys, origins, strict=True))
            self._ssd_trace.write(
                json.dumps(
                    dict(
                        op="stage_batch",
                        rank=rank,
                        sequence=sequence,
                        start_ns=start,
                        end_ns=time.time_ns(),
                        **milestones,
                        members=[
                            [
                                k.request_id,
                                k.generation,
                                k.start,
                                k.count,
                                provenance[k],
                            ]
                            for k in layout
                        ],
                    )
                )
                + "\n"
            )
        return self._rebatch_state(), result

    def execute_model(self, scheduler_output):
        pager = self._ssd_pager
        if pager is None:
            return self._execute_native(scheduler_output)
        cached = scheduler_output.scheduled_cached_reqs
        pager.forget(
            scheduler_output.finished_req_ids
            | (scheduler_output.preempted_req_ids or set())
            | cached.resumed_req_ids
        )
        starts = {
            r.req_id: r.num_computed_tokens for r in scheduler_output.scheduled_new_reqs
        }
        starts.update(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
        work = {
            req: (starts[req], n)
            for req, n in scheduler_output.num_scheduled_tokens.items()
        }
        batch = pager.prepare(work, self._ssd_block_size)
        runner = self.model_runner

        def restore(original, output):
            result = original(output)
            rows = batch.finish()
            for req, ids in rows.items():
                row = runner.input_batch.req_id_to_index[req]
                runner.input_batch.block_table.add_row((ids,), row)
            return result

        import torch

        sequence = self._ssd_sequence
        self._ssd_sequence += 1

        def forward(original, *args, **kwargs):
            with torch.profiler.record_function(
                f"hetero_pp.forward.{self.rank}.{sequence}"
            ):
                if self._stage_meter is not None and work:
                    with self._stage_meter.forward(tuple(work), batch.read_wait_ns):
                        return self._run_profiled_forward(original, work, args, kwargs)
                return self._run_profiled_forward(original, work, args, kwargs)

        with (
            _observe_method(runner, "_update_states", restore),
            _observe_method(runner.model, "forward", forward),
        ):
            return self._execute_native(scheduler_output)

    def _execute_native(self, scheduler_output):
        execute = super().execute_model  # type: ignore[misc]
        profiler = self._hetero_profiler
        if profiler is None:
            return execute(scheduler_output)

        import torch

        from vllm.distributed.hetero_pp.profiling import _AckTraceLink
        from vllm.distributed.parallel_state import get_pp_group

        step = profiler.begin(
            scheduler_output, self.model_runner, self._profile_sequence
        )
        self._profile_sequence += 1
        if step is None:
            return execute(scheduler_output)

        phase = "execute"

        def handoff(operation, fn, *args, **kwargs):
            nonlocal phase
            phase = operation
            result = fn(timed, *args, **kwargs)
            phase = "execute"
            return result

        def compute(original, *args, **kwargs):
            return profiler.execute(step, lambda: original(*args, **kwargs))

        try:
            group = get_pp_group()
            link = _NativeLink(group, lambda: torch.npu.synchronize(self.device))
            timed = _AckTraceLink(step, link, profiler.timeout_s)
            with (
                _observe_method(
                    group,
                    "irecv_tensor_dict",
                    lambda *a, **kw: handoff("receive", link.receive, *a, **kw),
                ),
                _observe_method(
                    group,
                    "isend_tensor_dict",
                    lambda *a, **kw: handoff("send", link.transmit, *a, **kw),
                ),
                _observe_method(self.model_runner, "execute_model", compute),
            ):
                return execute(scheduler_output)
        except BaseException as error:
            profiler.abort_step(step, error, phase=phase)
            raise

    def sample_tokens(self, grammar_output):
        sample = super().sample_tokens  # type: ignore[misc]
        if self._hetero_profiler is None:
            return sample(grammar_output)
        return self._hetero_profiler.sample(lambda: sample(grammar_output))

    def shutdown(self):
        try:
            if self._stage_jobs is not None:
                self._stage_jobs.close()
            if self._ssd_pager is not None:
                try:
                    self._ssd_pager.store.close()
                finally:
                    if self._ssd_trace is not None:
                        self._ssd_trace.close()
            profiler = self._hetero_profiler
            if profiler is not None:
                profiler.close(raise_errors=not profiler.step_failure_reported)
        finally:
            super().shutdown()  # type: ignore[misc]


def __getattr__(name):
    if name != "Native910BWorker":
        raise AttributeError(name)
    from vllm_ascend.worker.worker import NPUWorker

    cls = type(name, (NativeWorkerMixin, NPUWorker), {"__module__": __name__})
    globals()[name] = cls
    return cls
