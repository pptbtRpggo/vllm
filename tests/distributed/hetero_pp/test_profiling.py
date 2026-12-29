# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real CPU module hooks, trace lifecycle, and staged-completion contracts."""

import importlib.util
import json
import sys
import tempfile
import threading
import time
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace as NS
from typing import TYPE_CHECKING
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[3]


def load_profiling():
    path = ROOT / "vllm/distributed/hetero_pp/profiling.py"
    if not path.exists():
        return None
    batch = ROOT / "vllm/distributed/pp_batch_shape.py"
    if batch.exists():
        name = "vllm.distributed.pp_batch_shape"
        spec = importlib.util.spec_from_file_location(name, batch)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    spec = importlib.util.spec_from_file_location("profile_contract", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TinyInner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.start_layer, self.end_layer = 0, 2
        self.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(2)])
        self.embed_tokens = torch.nn.Linear(2, 2)
        self.norm = torch.nn.Identity()

    def forward(self, x):
        x = self.embed_tokens(x)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = TinyInner()
        self.logits_processor = torch.nn.Linear(2, 2)

    def forward(self, x):
        return self.model(x)


def schedule():
    new = NS(
        req_id="r",
        num_computed_tokens=0,
        prompt_token_ids=[1, 2],
        prompt_embeds=None,
        mm_features=[],
    )
    return NS(
        total_num_scheduled_tokens=2,
        num_scheduled_tokens={"r": 2},
        scheduled_new_reqs=[new],
        scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[]),
        scheduled_spec_decode_tokens={},
    )


def event_backend(
    *,
    invalid_norm=None,
    invalid_offset=None,
    entered=None,
    release=None,
    read_error=None,
    failed_pair=None,
):
    """CPU Event double enforcing the device API ordering/thread contract."""
    state = NS(clock=0, synced=False, readers=[], syncs=[], references=[])

    class Stream:
        npu_stream = 1

        def synchronize(self):
            if entered is not None:
                entered.set()
                if not release.wait(2):
                    raise RuntimeError("stream completion was not released")
            state.syncs.append(threading.get_ident())
            state.synced = True

    class Event:
        def __init__(self, **_):
            state.references.append(weakref.ref(self))

        def record(self, stream):
            self.value = state.clock
            self.npu_event = 1000 + self.value
            self.owner = threading.get_ident()
            state.clock += 1
            state.synced = False

        def query(self):
            return True

        def elapsed_time(self, other):
            if not state.synced:
                raise RuntimeError("event read before stream synchronization")
            if threading.get_ident() != self.owner:
                raise RuntimeError("event read outside recording thread")
            state.readers.append(threading.get_ident())
            if (self.value, other.value) == failed_pair:
                raise read_error
            if self.value == 7 and other.value == 8 and invalid_norm is not None:
                return invalid_norm
            if self.value == 0 and other.value == 7 and invalid_offset is not None:
                return invalid_offset
            return float(other.value - self.value)

    stream = Stream()
    backend = NS(
        Event=Event, current_stream=lambda _: stream, set_device=lambda _: None
    )
    return backend, state


class ProfilingTests(unittest.TestCase):
    def setUp(self):
        self.mod = load_profiling()
        self.assertIsNotNone(self.mod, "staged layer profiling is not implemented")
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.model = TinyModel()
        self.runner = NS(
            model=self.model,
            requests={},
            vllm_config=NS(scheduler_config=NS(async_scheduling=False)),
        )
        self.prof = self.mod.StageProfiler(
            self.directory.name,
            "session",
            self.model,
            torch.device("cpu"),
            0,
            4,
            identity={"profile_device_id": 0},
            timeout_s=3,
        )
        self.addCleanup(self.prof.close)

    def rows(self):
        return [
            json.loads(line) for line in Path(self.prof.path).read_text().splitlines()
        ]

    def test_host_sync_waits_for_real_work_without_reading_any_event(self):
        # Replacing device barriers with mere CPU submission timing must fail:
        # queued work advances this independent device fixture only at a barrier.
        with tempfile.TemporaryDirectory() as directory:
            prof = self.mod.StageProfiler(
                directory,
                "host-run",
                self.model,
                torch.device("cpu"),
                0,
                4,
                compute_timing="host-sync",
            )
            self.addCleanup(prof.close)
            state = NS(clock=0, pending=100_000_000, readers=[])

            def synchronize(device):
                self.assertEqual(device, torch.device("cpu"))
                state.readers.append(threading.get_ident())
                state.clock += state.pending
                state.pending = 0

            def forbidden_event(**_):
                raise AssertionError("host-sync must not create device Events")

            prof.backend = NS(synchronize=synchronize, Event=forbidden_event)
            hooks = []
            for module, duration in [
                (self.model.model.embed_tokens, 2),
                (self.model.model.layers[0], 3),
                (self.model.model.layers[1], 4),
                (self.model.model.norm, 1),
                (self.model.logits_processor, 6),
            ]:

                def enqueue(*_, duration=duration):
                    state.pending += duration * 1_000_000

                hooks.append(module.register_forward_hook(enqueue))
            try:
                with patch.object(
                    self.mod.time, "perf_counter_ns", lambda: state.clock
                ):
                    step = prof.begin(schedule(), self.runner, 0)
                    x = prof.execute(step, lambda: self.model(torch.ones(1, 2)))
                    self.assertEqual(state.pending, 0)
                    state.clock += 50_000_000  # RPC gap is not compute.
                    prof.sample(lambda: self.model.logits_processor(x))
                    receipt = prof.flush()
                row = json.loads(prof.path.read_text().splitlines()[0])
                self.assertEqual(row["layer_compute_ms"], {"0": 3, "1": 4})
                self.assertEqual(row["compute_wall_ms"], 16)
                self.assertEqual(row["execute_compute_ms"], 10)
                self.assertEqual(row["sample_compute_ms"], 6)
                self.assertIsNone(row["execute_device_ms"])
                self.assertIsNone(row["sample_device_ms"])
                self.assertEqual(row["runner_overhead_ms"], 6)
                self.assertEqual(row["compute_timing"], "host-sync")
                self.assertEqual(receipt["compute_timing"], "host-sync")
                self.assertEqual(row["timing_source"], "synchronized_host_perf_counter")
                self.assertEqual(set(state.readers), {threading.get_ident()})
                self.assertEqual(state.pending, 0)
            finally:
                for hook in hooks:
                    hook.remove()
                prof.close()

    def test_host_sync_failure_keeps_native_error_and_no_successful_row(self):
        with tempfile.TemporaryDirectory() as directory:
            prof = self.mod.StageProfiler(
                directory,
                "failed-sync",
                self.model,
                torch.device("cpu"),
                0,
                4,
                compute_timing="host-sync",
            )
            self.addCleanup(lambda: prof.close(raise_errors=False))

            def fail(_):
                raise RuntimeError("device synchronization failed")

            prof.backend = NS(synchronize=fail)
            step = prof.begin(schedule(), self.runner, 0)
            with self.assertRaisesRegex(RuntimeError, "device synchronization failed"):
                prof.execute(step, lambda: self.model(torch.ones(1, 2)))
            self.assertEqual(prof.path.read_text(), "")
            self.assertTrue(
                all(
                    not m._forward_hooks and not m._forward_pre_hooks
                    for m in self.model.modules()
                )
            )
            prof.close(raise_errors=False)

    def test_invalid_compute_timing_is_rejected_before_creating_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "compute timing"):
                self.mod.StageProfiler(
                    directory,
                    "bad",
                    self.model,
                    torch.device("cpu"),
                    0,
                    4,
                    compute_timing="auto-retry-event",
                )
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_events_are_synchronized_read_and_released_before_each_rpc_returns(self):
        backend, state = event_backend()
        self.prof.backend = backend
        owner = threading.get_ident()
        step = self.prof.begin(schedule(), self.runner, 0)
        self.prof.execute(step, lambda: self.model(torch.ones(1, 2)))
        self.assertEqual(state.syncs, [owner])
        self.assertTrue(state.readers)
        self.assertEqual(set(state.readers), {owner})
        self.assertTrue(all(ref() is None for ref in state.references))
        self.prof.sample(lambda: self.model.logits_processor(torch.ones(1, 2)))
        self.assertEqual(state.syncs, [owner, owner])
        self.assertTrue(all(ref() is None for ref in state.references))
        read_count = len(state.readers)
        self.prof.flush()
        self.assertEqual(len(state.readers), read_count)
        row = self.rows()[0]
        self.assertEqual(
            row["event_resolution"], "recording_thread_stream_synchronized"
        )
        self.assertEqual(row["compute_wall_ms"], 10)
        self.assertEqual(row["sample_device_ms"], 1)
        self.assertEqual(row["final_norm_ms"], 1)

    def test_negative_offset_is_rejected_even_when_inner_duration_is_positive(self):
        self.addCleanup(lambda: self.prof.close(raise_errors=False))
        self.prof.backend, _ = event_backend(invalid_offset=-179.43)
        step = self.prof.begin(schedule(), self.runner, 10)
        with self.assertRaisesRegex(ValueError, r"final_norm_ms.start.*-179.43"):
            self.prof.execute(step, lambda: self.model(torch.ones(1, 2)))
        self.assertFalse(self.rows())

    def test_event_api_failure_identifies_pair_without_retrying_or_publishing(self):
        self.addCleanup(lambda: self.prof.close(raise_errors=False))
        native_error = RuntimeError("rtEventElapsedTime: event timestamp invalid")
        self.prof.backend, state = event_backend(
            read_error=native_error, failed_pair=(3, 4)
        )
        step = self.prof.begin(schedule(), self.runner, 10)
        with self.assertRaisesRegex(RuntimeError, "PP Event read failed") as caught:
            self.prof.execute(step, lambda: self.model(torch.ones(1, 2)))
        self.assertIs(caught.exception.__cause__, native_error)
        detail = json.loads(str(caught.exception).split("\ndiagnostics=", 1)[1])
        self.assertEqual(detail["field"], "layer_compute_ms[0]")
        self.assertEqual(detail["event_pair_indices"], [3, 4])
        self.assertEqual(detail["event_pair_handles"], [1003, 1004])
        self.assertEqual(detail["pp_rank"], 0)
        self.assertEqual(detail["step"], 10)
        self.assertEqual(detail["kind"], "execute")
        self.assertTrue(detail["stream_synchronized"])
        self.assertEqual(detail["completed_values_ms"]["total_ms"], 9)
        self.assertEqual(len(state.readers), 5)
        self.assertFalse(self.rows())
        failure = json.loads(
            (Path(self.directory.name) / "pp_profile_failure_pp0_tp0.json").read_text()
        )
        self.assertIn("event timestamp invalid", failure["error"])
        self.assertIn("field=layer_compute_ms[0]", failure["error"])

    def test_negative_or_nonfinite_endpoint_is_rejected_at_capture(self):
        self.addCleanup(lambda: self.prof.close(raise_errors=False))
        for invalid in (-0.001, -179.43, float("nan"), float("inf")):
            with self.subTest(value=invalid):
                self.prof.backend, _ = event_backend(invalid_norm=invalid)
                step = self.prof.begin(schedule(), self.runner, 0)
                with self.assertRaisesRegex(ValueError, "final_norm_ms"):
                    self.prof.execute(step, lambda: self.model(torch.ones(1, 2)))
                failure = json.loads(
                    (
                        Path(self.directory.name) / "pp_profile_failure_pp0_tp0.json"
                    ).read_text()
                )
                self.assertIn(repr(invalid), failure["error"])
                self.assertFalse(self.rows())
                self.prof._error = None  # Next independent fixture; no bad row reused.

    def test_execute_and_sample_are_measured_once_without_rpc_gap(self):
        step = self.prof.begin(schedule(), self.runner, 0)
        x = self.prof.execute(step, lambda: self.model(torch.ones(1, 2)))
        time.sleep(0.01)  # Deliberate gap is not part of either device interval.
        self.prof.sample(lambda: self.model.logits_processor(x))
        receipt = self.prof.flush()
        row = self.rows()[0]
        self.assertEqual(set(row["layer_compute_ms"]), {"0", "1"})
        self.assertTrue(row["sample_called"])
        self.assertIsNone(row["lm_head_ms"])
        self.assertAlmostEqual(
            row["compute_wall_ms"], row["execute_device_ms"] + row["sample_device_ms"]
        )
        modules = sum(row["layer_compute_ms"].values())
        endpoints = sum(
            row[k] or 0 for k in ("embedding_ms", "final_norm_ms", "lm_head_ms")
        )
        self.assertAlmostEqual(
            modules + row["non_layer_compute_ms"], row["compute_wall_ms"]
        )
        self.assertAlmostEqual(
            endpoints + row["runner_overhead_ms"], row["non_layer_compute_ms"]
        )
        self.assertEqual((receipt["record_count"], receipt["pending"]), (1, 0))

    def test_no_sample_is_explicit_zero_and_missing_head_is_none(self):
        step = self.prof.begin(schedule(), self.runner, 0)
        self.prof.execute(step, lambda: self.model(torch.ones(1, 2)))
        self.prof.flush()
        row = self.rows()[0]
        self.assertFalse(row["sample_called"])
        self.assertEqual(row["sample_device_ms"], 0)
        self.assertIsNone(row["lm_head_ms"])

    def test_export_keeps_final_receipt_during_scheduler_cleanup(self):
        from vllm.distributed.hetero_pp.worker import ProfileWorkerMixin

        worker = ProfileWorkerMixin()
        worker.rank = 0
        worker.parallel_config = NS(world_size=4)
        worker._hetero_profiler = self.prof

        step = self.prof.begin(schedule(), self.runner, 0)
        self.prof.execute(step, lambda: self.model(torch.ones(1, 2)))
        receipt = worker.flush_pp_profile()
        manifest_bytes = self.prof.manifest_path.read_bytes()

        # EngineCore can notify workers of finished requests after generate()
        # returns, even if there are no tokens left to execute.
        cleanup = NS(total_num_scheduled_tokens=0, finished_req_ids={"r"})
        self.assertIsNone(self.prof.begin(cleanup, self.runner, 1))
        execution_result = object()
        self.assertIs(
            self.prof.execute(None, lambda: execution_result), execution_result
        )
        export = worker.export_pp_profile(0)

        self.assertEqual(export["manifest"], receipt)
        self.assertEqual(self.prof.manifest_path.read_bytes(), manifest_bytes)
        self.prof.close()
        self.assertEqual(self.prof.manifest_path.read_bytes(), manifest_bytes)

    def test_head_is_unhooked_but_its_work_remains_in_stage_total(self):
        clock, hooks = [0], []
        head = self.model.logits_processor

        def forward(x):
            hooks.append((len(head._forward_pre_hooks), len(head._forward_hooks)))
            clock[0] += 100_000_000
            return x

        with (
            patch.object(self.mod.time, "perf_counter_ns", lambda: clock[0]),
            patch.object(head, "forward", side_effect=forward),
        ):
            step = self.prof.begin(schedule(), self.runner, 0)
            x = self.prof.execute(step, lambda: self.model(torch.ones(1, 2)))
            self.prof.sample(lambda: head(x))
            self.prof.flush()
        row = self.rows()[0]
        self.assertEqual(hooks, [(0, 0)])
        self.assertIsNone(row["lm_head_ms"])
        self.assertEqual(row["lm_head_timing"], "included_in_stage_residual")
        self.assertEqual(row["sample_device_ms"], 100)
        self.assertEqual(row["compute_wall_ms"], 100)
        self.assertEqual(row["runner_overhead_ms"], 100)

    def test_ttft_terminal_observes_actual_rows_and_only_times_the_two_calls(self):
        from vllm.distributed.hetero_pp.worker import ProfileWorkerMixin

        clock = [0]

        def logits(hidden_states):
            clock[0] += 3_000_000
            return hidden_states + 1

        def sample(logits, spec):
            clock[0] += 2_000_000
            return logits.argmax(-1)

        self.model.compute_logits = logits
        self.runner._sample = sample
        worker = NS(
            rank=0, model_runner=self.runner, _get_hetero_profiler=lambda: self.prof
        )
        ProfileWorkerMixin.set_pp_profile_warmup(worker, False, True)
        self.assertIsNone(self.prof.tail_runner)
        worker.rank = self.prof.pp_size - 1
        ProfileWorkerMixin.set_pp_profile_warmup(worker, False, True)
        with patch.object(self.mod.time, "perf_counter_ns", lambda: clock[0]):
            step = self.prof.begin(schedule(), self.runner, 0)

            def execute():
                x = self.model(torch.ones(4, 2))
                clock[0] += 1_000_000
                return self.model.compute_logits(hidden_states=x)

            x = self.prof.execute(step, execute)
            clock[0] += 50_000_000  # The gap between RPCs does not count.
            result = self.prof.sample(lambda: self.runner._sample(x, None))
            self.prof.flush()
        self.assertEqual(len(result), 4)
        row = self.rows()[0]
        self.assertEqual(row["logits_rows"], 4)
        self.assertEqual(row["sampler_rows"], 4)
        self.assertEqual(row["logits_compute_ms"], 3)
        self.assertEqual(row["sampler_compute_ms"], 2)
        self.assertEqual(row["non_layer_compute_ms"], 6)
        self.assertIs(self.model.compute_logits, logits)
        self.assertIs(self.runner._sample, sample)

    def test_warmup_and_layer_records_are_snapshotted_before_next_step(self):
        self.prof.is_warmup = True
        first = self.prof.begin(schedule(), self.runner, 0)
        self.prof.execute(first, lambda: self.model(torch.ones(1, 2)))
        self.prof.is_warmup = False
        second = self.prof.begin(schedule(), self.runner, 1)
        self.prof.execute(second, lambda: self.model(torch.ones(1, 2)))
        receipt = self.prof.flush()
        self.assertEqual([r["is_warmup"] for r in self.rows()], [True, False])
        self.assertEqual([r["sequence"] for r in self.rows()], [0, 1])
        self.assertEqual(
            (receipt["warmup_records"], receipt["measured_records"]), (1, 1)
        )

    def test_send_window_finishes_only_after_all_work_waits(self):
        step = self.prof.begin(schedule(), self.runner, 0)
        events = []

        class Work:
            def wait(self):
                events.append("complete")
                return True

        link = self.prof.timed_link(
            step,
            NS(
                recv=lambda seq: {"x": torch.ones(2)},
                send=lambda values, seq: [Work(), Work()],
            ),
        )
        values = link.recv(0)
        works = link.send(values, 0)
        self.assertIsNone(step.send_end_ns)
        works[0].wait()
        self.assertIsNone(step.send_end_ns)
        works[1].wait()
        self.assertGreaterEqual(step.send_end_ns, step.send_start_ns)
        self.assertEqual(step.send_bytes, 8)
        self.assertEqual(events, ["complete", "complete"])
        self.prof.execute(step, lambda: self.model(torch.ones(1, 2)))

    def test_gpu_like_send_waits_for_execute_completion_before_native_send(self):
        step = self.prof.begin(schedule(), self.runner, 0)
        entered, ready = threading.Event(), threading.Event()
        calls, errors = [], []
        self.prof.backend, _ = event_backend(entered=entered, release=ready)

        def native_send(*_):
            calls.append("native_send")
            return []

        link = self.prof.timed_link(step, NS(send=native_send))

        def send():
            try:
                self.prof.execute(step, lambda: self.model(torch.ones(1, 2)))
                link.send({"x": torch.ones(2)}, 0)
            except Exception as error:
                errors.append(error)

        thread = threading.Thread(target=send)
        thread.start()
        try:
            self.assertTrue(
                entered.wait(0.5), "send never waited for device completion"
            )
            self.assertEqual(calls, [], "native send started while forward was pending")
            ready.set()
            thread.join(1)
            self.assertFalse(thread.is_alive())
            self.assertFalse(errors)
            self.assertEqual(calls, ["native_send"])
            self.assertLessEqual(
                step.send_submit_start_ns, step.send_ready_wait_start_ns
            )
            self.assertLessEqual(step.send_ready_wait_end_ns, step.send_start_ns)
        finally:
            ready.set()
            thread.join(2)

    def test_skipped_decoder_layer_fails_and_hooks_are_removed(self):
        step = self.prof.begin(schedule(), self.runner, 0)
        with self.assertRaisesRegex(ValueError, "every local decoder layer"):
            self.prof.execute(
                step, lambda: self.model.model.layers[0](torch.ones(1, 2))
            )
        self.assertTrue(
            all(
                not m._forward_hooks and not m._forward_pre_hooks
                for m in self.model.modules()
            )
        )
        # A failed measurement never becomes a successful canonical row.
        self.assertFalse(self.rows())
        self.prof.close(raise_errors=False)

    def test_background_write_errors_are_reported_by_flush(self):
        step = self.prof.begin(schedule(), self.runner, 0)
        self.prof.execute(step, lambda: self.model(torch.ones(1, 2)))
        with (
            patch.object(self.prof, "_write_row", side_effect=OSError("disk fixture")),
            self.assertRaisesRegex(RuntimeError, "profile writer"),
        ):
            self.prof.flush()
        # Preserve failure diagnostics, but avoid re-raising the same expected
        # fixture during unittest cleanup.
        self.prof.close(raise_errors=False)

    def test_inconsistent_event_times_preserve_values_without_publishing_a_row(self):
        self.addCleanup(lambda: self.prof.close(raise_errors=False))
        step = self.prof.begin(schedule(), self.runner, 7)
        self.prof.execute(step, lambda: self.model(torch.ones(1, 2)))
        capture = step.execute

        def inconsistent_elapsed(pair):
            # Outer interval is 1 ms, each of two layers/two endpoints is 2 ms.
            return 1.0 if pair == (capture.start, capture.end) else 2.0

        with (
            patch.object(capture, "elapsed", side_effect=inconsistent_elapsed),
            self.assertRaisesRegex(RuntimeError, "profile writer") as raised,
        ):
            self.prof.flush()
        original = raised.exception.__cause__
        self.assertIsInstance(original, ValueError)
        self.assertIn("diagnostics=", str(original))
        detail = json.loads(str(original).split("diagnostics=", 1)[1])
        self.assertEqual(detail["pp_rank"], 0)
        self.assertEqual(detail["step"], 7)
        self.assertEqual(detail["execute_device_ms"], 1.0)
        self.assertEqual(detail["sample_device_ms"], 0.0)
        self.assertEqual(detail["layer_sum_ms"], 4.0)
        self.assertEqual(detail["endpoint_sum_ms"], 4.0)
        self.assertEqual(detail["non_layer_compute_ms"], -3.0)
        self.assertEqual(detail["runner_overhead_ms"], -7.0)
        captures = detail["captures"]
        self.assertEqual(len(captures), 1)
        self.assertEqual(captures[0]["kind"], "execute")
        self.assertEqual(captures[0]["stream_ids"], ["cpu"])
        self.assertGreaterEqual(captures[0]["host_ms"], 0)
        self.assertEqual(
            captures[0]["endpoint_offsets_ms"]["embedding"],
            {"start": 2.0, "end": 2.0},
        )
        failure = Path(self.directory.name) / "pp_profile_failure_pp0_tp0.json"
        self.assertIn(str(original), json.loads(failure.read_text())["error"])
        self.assertFalse(self.rows(), "invalid timing must not become planner input")
        self.prof.close(raise_errors=False)

    def test_extra_diagnostic_query_failure_preserves_original_validation_error(self):
        self.addCleanup(lambda: self.prof.close(raise_errors=False))
        step = self.prof.begin(schedule(), self.runner, 0)
        self.prof.execute(step, lambda: self.model(torch.ones(1, 2)))
        with (
            patch.object(
                step.execute,
                "elapsed",
                side_effect=[1, 2, 2, 2, 2, RuntimeError("diagnostic query failed")],
            ),
            self.assertRaisesRegex(RuntimeError, "profile writer") as raised,
        ):
            self.prof.flush()
        original = raised.exception.__cause__
        self.assertIsInstance(original, ValueError)
        detail = json.loads(str(original).split("diagnostics=", 1)[1])
        self.assertEqual(detail["runner_overhead_ms"], -7)
        self.assertIn(
            "diagnostic query failed", detail["captures"][0]["diagnostic_error"]
        )
        self.assertFalse(self.rows())

    def test_failed_events_are_reread_on_calling_worker_without_publishing(self):
        import threading

        self.addCleanup(lambda: self.prof.close(raise_errors=False))
        caller = threading.get_ident()
        step = self.prof.begin(schedule(), self.runner, 11)
        self.prof.execute(step, lambda: self.model(torch.ones(1, 2)))
        capture = step.execute
        original_elapsed = capture.elapsed
        readers = []

        def thread_sensitive_elapsed(pair):
            readers.append(threading.get_ident())
            if threading.get_ident() == caller:
                return original_elapsed(pair)
            return 1.0 if pair == (capture.start, capture.end) else 2.0

        with (
            patch.object(capture, "elapsed", side_effect=thread_sensitive_elapsed),
            self.assertRaisesRegex(RuntimeError, "profile writer") as raised,
        ):
            self.prof.flush()
        failure = json.loads(
            (Path(self.directory.name) / "pp_profile_failure_pp0_tp0.json").read_text()
        )
        reread = failure["event_reread"]
        self.assertEqual(reread["read_thread_id"], caller)
        self.assertEqual(reread["step"], 11)
        self.assertTrue(reread["resolved"])
        self.assertEqual(reread["captures"][0]["record_thread_ids"], [caller])
        self.assertIn(str(raised.exception.__cause__), failure["error"])
        self.assertIn(caller, readers)
        self.assertTrue(any(reader != caller for reader in readers))
        self.assertFalse(self.rows(), "a successful reread cannot rescue a failed row")

    def test_failed_event_reread_keeps_original_error_if_second_read_fails(self):
        import threading

        self.addCleanup(lambda: self.prof.close(raise_errors=False))
        caller = threading.get_ident()
        step = self.prof.begin(schedule(), self.runner, 12)
        self.prof.execute(step, lambda: self.model(torch.ones(1, 2)))
        capture = step.execute

        def elapsed(pair):
            if threading.get_ident() == caller:
                raise RuntimeError("second read failed")
            return 1.0 if pair == (capture.start, capture.end) else 2.0

        with (
            patch.object(capture, "elapsed", side_effect=elapsed),
            self.assertRaisesRegex(RuntimeError, "profile writer") as raised,
        ):
            self.prof.flush()
        self.assertIsInstance(raised.exception.__cause__, ValueError)
        failure = json.loads(
            (Path(self.directory.name) / "pp_profile_failure_pp0_tp0.json").read_text()
        )
        self.assertFalse(failure["event_reread"]["resolved"])
        self.assertIn("second read failed", failure["event_reread"]["error"])
        self.assertIn(str(raised.exception.__cause__), failure["error"])
        self.assertFalse(self.rows())

    def test_native_worker_preserves_receive_failure_through_shutdown(self):
        self._assert_native_worker_preserves_transport_failure("receive")

    def test_native_worker_preserves_send_failure_through_shutdown(self):
        self._assert_native_worker_preserves_transport_failure("send")

    def _assert_native_worker_preserves_transport_failure(self, phase):
        from vllm.distributed.hetero_pp.native_worker import (
            NativeWorkerMixin,
            _NativeLink,
        )
        from vllm.distributed.hetero_pp.profiling import AckControl

        with tempfile.TemporaryDirectory() as directory:
            profiler = self.mod.StageProfiler(
                directory,
                "failed-native-handoff",
                self.model,
                torch.device("cpu"),
                2,
                4,
                comm_timing="ack",
                transport="native_hccl",
            )
            original = RuntimeError(f"injected HCCL {phase} failure")
            shutdowns = []

            def fail(*_):
                raise original

            group = NS(
                cpu_group=object(),
                rank_in_group=2,
                irecv_tensor_dict=fail,
                isend_tensor_dict=fail,
            )

            class NativeBase:
                model_runner: NS

                def execute_model(self, scheduler):
                    if phase == "receive":
                        return group.irecv_tensor_dict()
                    result = self.model_runner.execute_model(scheduler)
                    return group.isend_tensor_dict({"hidden_states": result})

                def shutdown(self):
                    shutdowns.append(self)

            class Worker(NativeWorkerMixin, NativeBase):
                pass

            worker = Worker()
            worker.rank = 2
            worker.device = profiler.device
            worker._hetero_profiler = profiler
            worker._profile_sequence = 7
            worker.model_runner = NS(
                **vars(self.runner),
                execute_model=lambda _: self.model(torch.ones(1, 2)),
            )
            try:
                with (
                    patch(
                        "vllm.distributed.parallel_state.get_pp_group",
                        return_value=group,
                    ),
                    patch.object(AckControl, "send"),
                    patch.object(AckControl, "receive"),
                    patch.object(_NativeLink, "validate_payload"),
                    self.assertRaises(RuntimeError) as raised,
                ):
                    worker.execute_model(schedule())
                self.assertIs(raised.exception, original)

                with self.assertRaisesRegex(RuntimeError, "profile writer") as flush:
                    profiler.flush()
                self.assertIs(flush.exception.__cause__, original)
                worker.shutdown()
                self.assertEqual(shutdowns, [worker])
                self.assertIsNone(profiler.pending)
                self.assertFalse(profiler.manifest_path.exists())
                self.assertEqual(profiler.path.read_text(), "")
                report = Path(directory) / "pp_profile_failure_pp2_tp0.json"
                failure = json.loads(report.read_text())
                self.assertEqual(failure["pp_rank"], 2)
                self.assertEqual(failure["step"], 7)
                self.assertEqual(failure["phase"], phase)
                self.assertIn(str(original), failure["error"])
            finally:
                profiler.close(raise_errors=False)

    def test_worker_routes_execute_and_sample_through_real_profiler(self):
        from contextlib import nullcontext

        path = ROOT / "vllm/distributed/hetero_pp/worker.py"
        spec = importlib.util.spec_from_file_location("profile_worker_fixture", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        if TYPE_CHECKING:
            from vllm.distributed.hetero_pp.worker import StagingWorkerMixin
        else:
            StagingWorkerMixin = module.StagingWorkerMixin

        class Worker(StagingWorkerMixin):
            def _hetero_context(self):
                return nullcontext()

            def _run_staged_step(self, *args):
                return args[5](None)

        worker = Worker()
        worker.rank = 3
        worker.parallel_config = NS(world_size=4)
        worker._hetero_sequence = 0
        worker._hetero_channel = None
        worker._hetero_profiler = self.prof
        self.runner.execute_model = lambda *_: self.model(torch.ones(1, 2))
        self.runner.sample_tokens = lambda _: self.model.logits_processor(
            torch.ones(1, 2)
        )
        worker.model_runner = self.runner
        with patch.dict(
            sys.modules, {"vllm.sequence": NS(IntermediateTensors=lambda x: x)}
        ):
            worker.execute_model(schedule())
            worker.sample_tokens(None)
        self.assertEqual(self.prof.flush()["record_count"], 1)
        self.assertTrue(self.rows()[0]["sample_called"])

    def test_deferred_events_are_not_rerecorded_by_a_later_forward(self):
        import threading

        clock = [0]

        class Event:
            def __init__(self, **_):
                self.value = None

            def record(self, _):
                self.value = clock[0]
                clock[0] += 1

            def query(self):
                return True

            def elapsed_time(self, other):
                return other.value - self.value

        class ClockLayer(torch.nn.Module):
            duration = 2

            def forward(self, x):
                clock[0] += self.duration
                return x

        layer = ClockLayer()
        self.model.model.layers[0] = layer
        # Rebuild the profiler's module map after changing the fixture model.
        self.prof.layers[0] = layer
        self.prof.backend = NS(
            Event=Event,
            current_stream=lambda _: NS(npu_stream=1, synchronize=lambda: None),
            set_device=lambda _: None,
        )
        entered, release = threading.Event(), threading.Event()
        resolve = self.prof._resolve

        def delayed(step):
            entered.set()
            if not release.wait(2):
                raise RuntimeError("test did not release deferred trace")
            return resolve(step)

        try:
            with patch.object(self.prof, "_resolve", delayed):
                first = self.prof.begin(schedule(), self.runner, 0)
                self.prof.execute(first, lambda: self.model(torch.ones(1, 2)))
                second = self.prof.begin(schedule(), self.runner, 1)
                self.assertTrue(entered.wait(1))
                layer.duration = 8
                self.prof.execute(second, lambda: self.model(torch.ones(1, 2)))
                release.set()
                self.prof.flush()
        finally:
            release.set()
        rows = self.rows()
        # A reused layer event pair would overwrite the first value with 9.
        self.assertEqual([r["layer_compute_ms"]["0"] for r in rows], [3, 9])


class MemoryObservationTests(unittest.TestCase):
    def test_actual_kv_owner_storage_is_counted_once_and_specs_are_preserved(self):
        module = load_profiling()
        describe = getattr(module, "describe_kv_cache", None)
        if describe is None:
            self.fail("actual KV storage observation is missing")
        owner = torch.arange(32, dtype=torch.float16)
        worker = NS(
            device=torch.device("cpu"),
            cache_config=NS(num_gpu_blocks=4),
            model_runner=NS(
                kv_caches=[owner[:16], owner[16:]], kv_cache_config=NS(num_blocks=4)
            ),
            get_kv_cache_spec=lambda: {
                "model.layers.0.attn": NS(
                    page_size_bytes=16,
                    block_size=2,
                    num_kv_heads=2,
                    head_size=2,
                    dtype=torch.float16,
                )
            },
        )
        result = describe(worker)
        self.assertEqual(result["kv_cache_storage_bytes"], 64)
        self.assertEqual(result["kv_cache_storage_owners"], 1)
        self.assertEqual(len(result["kv_cache_tensors"]), 2)
        self.assertEqual(
            result["kv_cache_specs"]["model.layers.0.attn"]["page_size_bytes"], 16
        )
        self.assertEqual(result["num_gpu_blocks"], 4)


class BatchShapeTests(unittest.TestCase):
    def setUp(self):
        load_profiling()
        self.batch = sys.modules["vllm.distributed.pp_batch_shape"]

    def test_cached_prefill_and_decode_use_scheduler_positions(self):
        runner = NS(
            requests={
                "p": NS(prompt_token_ids=[0] * 128, num_computed_tokens=99),
                "d": NS(prompt_token_ids=[0] * 16),
            }
        )
        scheduler = NS(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=NS(
                req_ids=["p", "d"], num_computed_tokens=[64, 1024]
            ),
            num_scheduled_tokens={"p": 32, "d": 1},
        )
        row = self.batch.scheduled_batch_shape(scheduler, runner)
        self.assertEqual(
            row["batch_shape"],
            [
                {"query_tokens": 32, "context_tokens": 64, "prompt_tokens": 32},
                {"query_tokens": 1, "context_tokens": 1024, "prompt_tokens": 0},
            ],
        )
        self.assertEqual((row["num_ctx_tokens"], row["num_generation_tokens"]), (32, 1))

    def test_unknown_state_and_async_are_explicitly_unknown(self):
        scheduler = NS(scheduled_new_reqs=[], num_scheduled_tokens={"missing": 1})
        row = self.batch.scheduled_batch_shape(scheduler, NS())
        self.assertIsNone(row["batch_shape"])
        self.assertEqual(row["num_generation_tokens"], 0)
        self.assertIsNone(
            self.batch.scheduled_batch_shape(
                NS(), NS(vllm_config=NS(scheduler_config=NS(async_scheduling=True)))
            )["batch_shape"]
        )

    def test_new_prompt_embeds_need_no_cached_requests(self):
        scheduler = NS(
            scheduled_new_reqs=[
                NS(
                    req_id="r",
                    prompt_token_ids=None,
                    prompt_embeds=NS(shape=(10, 4)),
                    num_computed_tokens=5,
                )
            ],
            num_scheduled_tokens={"r": 3},
        )
        self.assertEqual(
            self.batch.scheduled_batch_shape(scheduler, NS())["batch_shape"],
            [{"query_tokens": 3, "context_tokens": 5, "prompt_tokens": 3}],
        )


class PlannerMappingTests(unittest.TestCase):
    def test_four_rank_real_traces_keep_global_and_repeated_local_ids_separate(self):
        profiling = load_profiling()
        for short in ("pp_comm_trace", "pp_memory", "pp_partition"):
            name = "vllm.distributed." + short
            if name not in sys.modules:
                spec = importlib.util.spec_from_file_location(
                    name, ROOT / "vllm/distributed" / (short + ".py")
                )
                assert spec is not None and spec.loader is not None
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
        planner = sys.modules["vllm.distributed.pp_partition"]

        class PartitionedInner(TinyInner):
            def __init__(self, rank):
                super().__init__()
                self.layers = torch.nn.ModuleList(
                    [torch.nn.Linear(2, 2) for _ in range(8)]
                )
                self.start_layer, self.end_layer = rank * 2, rank * 2 + 2

            def forward(self, x):
                if self.start_layer == 0:
                    x = self.embed_tokens(x)
                for layer in self.layers[self.start_layer : self.end_layer]:
                    x = layer(x)
                return self.norm(x) if self.end_layer == 8 else x

        receipts = []
        with tempfile.TemporaryDirectory() as directory:
            for rank, local_id in enumerate([0, 1, 0, 1]):
                model = TinyModel()
                model.model = PartitionedInner(rank)
                runner = NS(
                    model=model,
                    requests={},
                    vllm_config=NS(scheduler_config=NS(async_scheduling=False)),
                )
                profiler = profiling.StageProfiler(
                    directory,
                    "two-node-session",
                    model,
                    torch.device("cpu"),
                    rank,
                    4,
                    identity={
                        "profile_device_id": rank,
                        "device_id": local_id,
                        "node_ip": "host-a" if rank < 2 else "host-b",
                    },
                )
                try:
                    step = profiler.begin(schedule(), runner, 0)
                    profiler.execute(step, lambda model=model: model(torch.ones(1, 2)))
                    receipts.append(profiler.flush())
                finally:
                    profiler.close()
            # This is the actual unchanged core loader, not a test mapping.
            traces = planner.load_trace_records(directory)
            self.assertEqual(
                [traces[r][0]["profile_device_id"] for r in range(4)], [0, 1, 2, 3]
            )
            self.assertEqual(
                [traces[r][0]["device_id"] for r in range(4)], [0, 1, 2, 3]
            )
            self.assertEqual(
                [traces[r][0]["local_device_id"] for r in range(4)], [0, 1, 0, 1]
            )
            self.assertEqual(
                [x["identity"]["device_id"] for x in receipts], [0, 1, 0, 1]
            )


if __name__ == "__main__":
    unittest.main()
