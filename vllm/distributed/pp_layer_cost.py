# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Representative decoder cost per device, from direct serving measurements.

Each microbatch contributes the mean of its measured decoder layers. The
microbatch aggregation weights every observed step equally, including mixed
steps. The optional phase-balanced protocol averages prefill and decode means
equally and excludes mixed steps when workload=all.
No device/layer identity extrapolation coverage table is required: identical
layer cost on a device is an explicit approximation, not a measured fact.
"""

from __future__ import annotations

import math
import statistics
from typing import TYPE_CHECKING, Any

from vllm.distributed.pp_link_profile import measured_transfer_ms

if TYPE_CHECKING:
    from vllm.distributed.pp_partition import RankCost, Workload


def _duration(value: Any, *, field="duration", row=None) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        context = (
            f"pp_rank={row.get('pp_rank')} step={row.get('step')} "
            if row is not None
            else ""
        )
        raise ValueError(
            "layer-measured durations must be finite and nonnegative; "
            f"{context}field={field} value={value!r} type={type(value).__name__}"
        )
    return float(value)


def phase_groups(
    rows: list[dict[str, Any]],
    workload: Workload,
    warmup_steps: int,
    aggregation: str = "microbatch",
) -> dict[Workload, list[dict[str, Any]]]:
    from vllm.distributed.pp_partition import _keep_record

    if aggregation not in ("phase-balanced", "microbatch"):
        raise ValueError(f"unknown layer aggregation: {aggregation}")
    phases: tuple[Workload, ...] = (
        ("prefill", "decode")
        if workload == "all" and aggregation == "phase-balanced"
        else (workload,)
    )
    groups = {p: [r for r in rows if _keep_record(r, p, warmup_steps)] for p in phases}
    for phase, values in groups.items():
        if not values:
            raise ValueError(f"layer-measured requires {phase} samples after warmup")
    return groups


def phase_mean(groups, getter):
    return statistics.mean(
        statistics.mean(getter(r) for r in rows) for rows in groups.values()
    )


def _mean_layer_ms(row):
    """One microbatch's mean across its local decoder layers, waits included."""
    times = row["layer_compute_ms"].values()
    wait = _duration(row.get("hbm_wait_ms", 0), field="hbm_wait_ms", row=row)
    return statistics.mean(times) + wait / len(times)


def _validate_trace_layout(trace_sets, num_layers):
    """Require complete, contiguous layer ranges in each profiling run."""
    if not trace_sets:
        raise ValueError("layer-measured requires traces")
    ranks = sorted(trace_sets[0])
    if not ranks or ranks != list(range(len(ranks))):
        raise ValueError("PP ranks must be contiguous from 0")
    totals = set()
    timing_modes = {
        r.get("compute_timing", "event")
        for traces in trace_sets
        for rows in traces.values()
        for r in rows
    }
    if not timing_modes <= {"event", "host-sync"}:
        raise ValueError("unknown compute timing in layer traces")
    if len(timing_modes) != 1:
        raise ValueError("profiles mix compute timing modes across ranks/runs")
    for traces in trace_sets:
        if sorted(traces) != ranks:
            raise ValueError(
                "layer-measured requires the same PP ranks in every profile"
            )
        end = 0
        for rank in ranks:
            ranges = {(r["start_layer"], r["end_layer"]) for r in traces[rank]}
            if len(ranges) != 1:
                raise ValueError(
                    "use separate trace directories for different partitions"
                )
            start, stop = ranges.pop()
            if (
                type(start) is not int
                or type(stop) is not int
                or start != end
                or stop <= start
            ):
                raise ValueError("profile layer ranges must cover a contiguous model")
            end = stop
        totals.add(end)
    if len(totals) != 1 or (num_layers is not None and num_layers not in totals):
        raise ValueError("profiles must have the same total number of layers")
    return ranks


def _validate_layer_record(row, pp_size):
    """Check timing conservation before any means or DP extrapolation."""
    if row.get("compute_model") != "layer-measured":
        raise ValueError("layer-measured requires direct layer traces")
    if row["pp_size"] != pp_size:
        raise ValueError("trace PP size does not match its ranks")
    if row.get("tp_size") != 1 or row.get("tp_rank") != 0:
        raise ValueError("layer-measured currently requires TP=1")
    if row.get("compute_timing", "event") == "host-sync":
        if (
            row.get("timing_source") != "synchronized_host_perf_counter"
            or row.get("execute_device_ms") is not None
            or row.get("sample_device_ms") is not None
        ):
            raise ValueError("host-sync must not claim device Event timing")
        intervals = sum(
            _duration(row.get(k), field=k, row=row)
            for k in ("execute_compute_ms", "sample_compute_ms")
        )
        if abs(intervals - _duration(row.get("compute_wall_ms"))) > 0.01:
            raise ValueError("host-sync compute intervals do not match stage wall")
    head_timing = row.get("lm_head_timing", "separate")
    if head_timing not in ("separate", "included_in_stage_residual"):
        raise ValueError("unknown head timing mode")
    if (
        head_timing == "included_in_stage_residual"
        and row.get("lm_head_ms") is not None
    ):
        raise ValueError("unseparated head timing cannot also have lm_head_ms")
    scale = row.get("compute_scale", 1.0)
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid compute scale in layer trace")
    if scale != 1 and row.get("compute_delay_placement") not in (
        "layer",
        "stage-attributed",
    ):
        raise ValueError(
            "layer-measured cannot use mock compute slowdown unless "
            "measured layer waits or attributed measured stage waits "
            "are included"
        )
    layers = row.get("layer_compute_ms")
    if not isinstance(layers, dict) or set(layers) != {
        str(i) for i in range(row["start_layer"], row["end_layer"])
    }:
        raise ValueError("layer trace must contain every local global layer ID")
    duration = sum(
        _duration(v, field=f"layer_compute_ms[{k}]", row=row) for k, v in layers.items()
    )
    residual = _duration(
        row.get("non_layer_compute_ms"), field="non_layer_compute_ms", row=row
    )
    wall = _duration(row.get("compute_wall_ms"), field="compute_wall_ms", row=row)
    if abs(duration + residual - wall) > 0.01:
        raise ValueError("layer times plus residual must match stage wall time")
    endpoints = sum(
        _duration(row[k], field=k, row=row)
        for k in ("embedding_ms", "lm_head_ms", "final_norm_ms")
        if row.get(k) is not None
    )
    overhead = _duration(
        row.get("runner_overhead_ms"), field="runner_overhead_ms", row=row
    )
    if abs(endpoints + overhead - residual) > 0.01:
        raise ValueError("endpoint times plus runner overhead must match residual")


def measured_layer_rank_costs(
    trace_sets: list[dict[int, list[dict[str, Any]]]],
    *,
    workload: Workload,
    warmup_steps: int,
    num_layers: int | None = None,
    include_communication: bool = True,
    layer_aggregation: str = "microbatch",
) -> list[RankCost]:
    """Build device costs: layers, endpoints, fixed overhead and outgoing link.

    Stored layer/endpoint times already include any attributed stage wait.
    Do not apply compute_scale again. The default weights each microbatch
    equally; phase-balanced assigns equal weights to pure prefill/decode.
    """
    from vllm.distributed.pp_partition import RankCost

    ranks = _validate_trace_layout(trace_sets, num_layers)
    costs = []
    for rank in ranks:
        groups = phase_groups(
            [
                r
                for traces in trace_sets
                for source, rs in traces.items()
                for r in rs
                if r.get("profile_device_id", source) == rank
            ],
            workload,
            warmup_steps,
            layer_aggregation,
        )
        rows = [r for group in groups.values() for r in group]
        for row in rows:
            _validate_layer_record(row, len(ranks))
        head_modes = {r.get("lm_head_timing", "separate") for r in rows}
        if len(head_modes) != 1:
            raise ValueError(f"profiles mix head timing modes for device {rank}")
        last_roles = {r["pp_rank"] == len(ranks) - 1 for r in rows}
        head_in_fixed = (
            head_modes == {"included_in_stage_residual"} and True in last_roles
        )
        if head_in_fixed and last_roles != {True}:
            raise ValueError("unseparated head cost cannot mix last and middle roles")
        # These rows have already been grouped by stable device identity, not
        # stage rank. Reordered runs may use different roles/links, but must
        # describe the same compute environment on each device.
        compute_settings = {
            (r.get("compute_scale", 1.0), r.get("compute_delay_placement"))
            for r in rows
        }
        if len(compute_settings) != 1:
            raise ValueError(
                f"profiles mix compute slowdown settings for device {rank}"
            )
        scales = {r.get("comm_scale", 1.0) for r in rows}
        if any(not math.isfinite(v) or v <= 0 for v in scales):
            raise ValueError("profiles have invalid communication scales")

        def endpoint(key, groups=groups):
            # Endpoint roles may be collected in additional reordered runs.
            measured = {
                p: [r for r in rs if r.get(key) is not None] for p, rs in groups.items()
            }
            if not any(measured.values()):
                return None
            if not all(measured.values()):
                raise ValueError(f"inconsistent phase coverage for {key}")
            return phase_mean(measured, lambda r: _duration(r[key]))

        summary = tuple(
            dict(
                phase=p,
                samples=len(rs),
                t_layer_ms=statistics.mean(_mean_layer_ms(r) for r in rs),
            )
            for p, rs in groups.items()
        )
        transfer = None
        sources = set()
        if include_communication and rank < len(ranks) - 1:
            primary_groups = phase_groups(
                trace_sets[0][rank], workload, warmup_steps, layer_aggregation
            )
            transfer = phase_mean(primary_groups, measured_transfer_ms)
            sources = {
                r["send_service_source"] for rs in primary_groups.values() for r in rs
            }
            if len(sources) != 1:
                raise ValueError("profiles mix communication measurement methods")
        initial = trace_sets[0][rank][0]
        costs.append(
            RankCost(
                pp_rank=rank,
                n_layers=initial["end_layer"] - initial["start_layer"],
                t_layer_ms=phase_mean(groups, _mean_layer_ms),
                t_fixed_ms=phase_mean(groups, lambda r: r["runner_overhead_ms"]),
                t_embedding_ms=endpoint("embedding_ms"),
                t_head_ms=endpoint("lm_head_ms"),
                t_final_norm_ms=endpoint("final_norm_ms"),
                t_comm_out_ms=transfer,
                n_steps=len(rows),
                comm_source=next(iter(sources), "none"),
                compute_model="layer-measured",
                profiled_pp_size=len(ranks),
                phase_summary=summary,
                layer_aggregation=layer_aggregation,
                head_in_fixed_cost=head_in_fixed,
            )
        )
    return costs
