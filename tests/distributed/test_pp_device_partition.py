# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
import random
from dataclasses import replace

import pytest

from tests.distributed.pp_planner_fixtures import _device, _profile
from vllm.distributed.pp_device_partition import partition_devices
from vllm.distributed.pp_partition import RankCost


def costs(speeds):
    return [
        RankCost(
            r,
            2,
            v,
            None,
            10,
            compute_model="layer-measured",
            t_embedding_ms=2,
            t_head_ms=3,
            t_final_norm_ms=1,
            t_fixed_ms=0.5,
        )
        for r, v in enumerate(speeds)
    ]


@pytest.mark.parametrize("objective", ["latency", "throughput"])
def test_subset_order_memory_and_ties_match_exhaustive_oracle(objective):
    rng = random.Random(652)
    for _ in range(20):
        n, p = 6, 4
        c = costs([rng.randint(1, 6) for _ in range(p)])
        links = {
            (a, b): rng.randint(1, 8) for a in range(p) for b in range(p) if a != b
        }
        memory = _profile(
            [
                _device(
                    r,
                    rng.randint(5, 12),
                    [1] * n,
                    first_stage_bytes=2,
                    last_stage_bytes=4,
                )
                for r in range(p)
            ]
        )
        oracle = []
        for size in range(1, p + 1):
            for tail in itertools.permutations(range(1, p), size - 1):
                order = (0,) + tail
                for cuts in itertools.combinations(range(1, n), size - 1):
                    edges = (0,) + cuts + (n,)
                    parts = tuple(b - a for a, b in zip(edges, edges[1:]))
                    if any(
                        parts[r] + (2 if r == 0 else 0) + (4 if r == size - 1 else 0)
                        > memory.devices[d].budget_bytes
                        for r, d in enumerate(order)
                    ):
                        continue
                    calc = [
                        c[d].t_layer_ms * parts[r]
                        + 0.5
                        + (2 if r == 0 else 0)
                        + (4 if r == size - 1 else 0)
                        for r, d in enumerate(order)
                    ]
                    hops = [0] + [links[a, b] for a, b in zip(order, order[1:])] + [0]
                    serial = sum(calc) + sum(hops)
                    primary = (
                        serial
                        if objective == "latency"
                        else max(calc[r] + hops[r] + hops[r + 1] for r in range(size))
                    )
                    oracle.append((primary, serial, order, parts))
        if not oracle:
            with pytest.raises(ValueError, match="No feasible"):
                partition_devices(
                    c, links, num_layers=n, objective=objective, memory_profile=memory
                )
            continue
        expected = min(oracle)
        plan = partition_devices(
            c, links, num_layers=n, objective=objective, memory_profile=memory
        )
        assert (
            plan.cost_ms,
            plan.to_dict()["predicted_sequential_ms"],
            plan.device_order,
            tuple(plan.partitions),
        ) == expected
        assert plan.memory_profile.pp_size == plan.pp_size
        for r, original in enumerate(plan.device_order):
            assert (
                plan.memory_profile.devices[r].budget_bytes
                == memory.devices[original].budget_bytes
            )
        assert all(u["headroom_bytes"] >= 0 for u in plan.to_dict()["memory_usage"])


def test_reordering_is_real_and_sender_communication_is_charged():
    c = costs([1, 1, 1])
    links = {(0, 1): 100, (0, 2): 1, (2, 1): 1, (1, 2): 100}
    plan = partition_devices(
        c, links, num_layers=6, min_pp_size=3, allow_unchecked_memory=True
    )
    assert plan.device_order == (0, 2, 1)
    payload = plan.to_dict()
    compute = payload["predicted_stage_compute_ms"]
    assert plan.cost_ms == max(compute[0] + 1, compute[1] + 2, compute[2] + 1)
    assert payload["rank_costs"][0]["t_comm_out_ms"] == 1


def test_unmeasured_endpoint_or_link_cannot_be_chosen():
    c = costs([1, 1, 1])
    c[0] = replace(c[0], t_head_ms=None)
    c[1] = replace(c[1], t_head_ms=None)
    with pytest.raises(ValueError, match="No feasible"):
        partition_devices(c, {(0, 1): 1}, num_layers=6, allow_unchecked_memory=True)
    plan = partition_devices(c, {(0, 2): 1}, num_layers=6, allow_unchecked_memory=True)
    assert plan.device_order == (0, 2)


def test_offline_device_selection_uses_serving_traces_and_keeps_pool_memory(tmp_path):
    import json

    from tests.distributed.pp_trace_fixtures import write_trace
    from tests.distributed.test_pp_layer_cost import layer_trace
    from vllm.distributed.pp_partition import plan_from_trace_dir

    for rank, rows in layer_trace().items():
        write_trace(tmp_path / f"pp_stage_pp{rank}_tp0.jsonl", rows)
    memory = _profile(
        [
            _device(r, 100, [1] * 8, first_stage_bytes=2, last_stage_bytes=4)
            for r in range(2)
        ]
    )
    path = tmp_path / "pp_memory_profile.json"
    path.write_text(json.dumps(memory.to_dict()))
    original = path.read_bytes()
    plan = plan_from_trace_dir(
        tmp_path,
        compute_model="layer-measured",
        warmup_steps=0,
        device_selection=True,
    )
    assert plan.device_order == (0, 1)
    assert plan.partitions == [7, 1]
    assert path.read_bytes() == original
    assert plan.rank_costs[0].t_comm_out_ms == pytest.approx(1.2)
    assert plan.rank_costs[0].t_layer_ms == pytest.approx(1.2)
    # Old detached topology files must never override actual serving windows.
    (tmp_path / "pp_topology_pp0_to1.jsonl").write_text("corrupted stale replay")
    again = plan_from_trace_dir(
        tmp_path,
        compute_model="layer-measured",
        warmup_steps=0,
        device_selection=True,
    )
    assert again.cost_ms == plan.cost_ms


def test_selected_terminal_moves_head_and_memory_without_double_charging():
    from vllm.distributed.pp_device_partition import select_profile_devices
    from vllm.distributed.pp_partition import partition_layers

    a, b = [replace(k, profiled_pp_size=2) for k in costs([1, 5])]
    a = replace(a, t_head_ms=None, t_final_norm_ms=None, t_comm_out_ms=1)
    b = replace(b, t_fixed_ms=3.5, t_head_ms=None, head_in_fixed_cost=True)
    stages = [{"layers": 2}, {"layers": 2}]
    for capacity in [9, 10]:
        memory = _profile(
            [
                _device(0, capacity, [1] * 4, first_stage_bytes=2),
                _device(1, 10, [1] * 4, last_stage_bytes=4),
            ]
        )
        fixed = partition_layers(
            [a, b], objective="latency", min_pp_size=2, memory_profile=memory
        )
        chosen, info = select_profile_devices(fixed, stages)
        if capacity == 9:
            assert chosen.partitions == [3, 1]
            assert chosen.cost_ms == fixed.cost_ms
            assert not info["output_role_moved"]
        else:
            assert chosen.partitions == [4]
            assert chosen.device_order == (0,)
            assert chosen.cost_ms == 4 + 0.5 + 2 + 3 + 1
            assert chosen.to_dict()["memory_usage"][0]["headroom_bytes"] == 0
            assert info["unused_profile_ranks"] == [1]
        assert memory.devices[0].last_stage_bytes == 0


def test_bypass_requires_link_and_return_cost_can_change_last_device():
    from vllm.distributed.pp_device_partition import select_profile_devices
    from vllm.distributed.pp_partition import partition_layers

    c = [replace(k, t_comm_out_ms=1, profiled_pp_size=3) for k in costs([1, 10, 1])]
    c[0] = replace(c[0], max_layers=3)
    memory = _profile([_device(i, 7, [1] * 6, last_stage_bytes=3) for i in range(3)])
    fixed = partition_layers(
        c, objective="latency", min_pp_size=3, memory_profile=memory
    )
    stages = [{"layers": 2, "node_ip": str(r)} for r in range(3)]
    assert select_profile_devices(fixed, stages)[0].device_order == (0, 1, 2)
    chosen, details = select_profile_devices(fixed, stages, extra_links_ms={(0, 2): 1})
    assert chosen.device_order == (0, 2)
    assert details["selected_stages"][1]["node_ip"] == "2"
    assert chosen.rank_costs[0].comm_source == "supplied_link"
    alt, _ = select_profile_devices(fixed, stages, token_return_ms=[0, 2, 100])
    assert alt.device_order == (0, 1)
    assert alt.cost_ms == alt.to_dict()["predicted_sequential_ms"]
    assert alt.token_return_ms == 2
    with pytest.raises(ValueError, match="return cost"):
        select_profile_devices(fixed, stages, token_return_ms=[0, -1, 0])
