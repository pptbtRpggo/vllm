# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression coverage for PP3 with the middle host on two data subnets."""

import os
import socket
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.distributed.hetero_pp import data_links
from vllm.distributed.hetero_pp.config import PipelinePlan

LEFT = ["192.0.2.1", "192.0.2.2"]
RIGHT = ["198.51.100.1", "198.51.100.2"]


@pytest.mark.parametrize("fail_second", [False, True])
def test_middle_worker_binds_each_group_and_restores_management(
    monkeypatch, fail_second
):
    dist = data_links.dist
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "management")
    monkeypatch.setattr(
        data_links,
        "data_interface",
        lambda local, peer: {(LEFT[1], LEFT[0]): "left", tuple(RIGHT): "right"}[
            local, peer
        ],
    )
    monkeypatch.setattr(dist, "get_world_size", lambda group: 3)
    monkeypatch.setattr(dist, "all_gather_object", lambda *a, **k: None)
    created = []
    destroyed: list[list[int]] = []

    def new_group(*, ranks, **kwargs):
        created.append((ranks, os.environ["GLOO_SOCKET_IFNAME"]))
        if fail_second and ranks == [1, 2]:
            raise RuntimeError("second link down")
        return ranks

    monkeypatch.setattr(dist, "new_group", new_group)
    monkeypatch.setattr(dist, "barrier", lambda group: None)
    monkeypatch.setattr(dist, "destroy_process_group", destroyed.append)
    monkeypatch.setattr(data_links, "TensorDictChannel", MagicMock())
    if fail_second:
        with pytest.raises(RuntimeError, match="second link down"):
            data_links.AdjacentGlooChannels(LEFT + RIGHT, 1, object(), "cpu", 5)
        assert destroyed == [[0, 1]]
    else:
        channels = data_links.AdjacentGlooChannels(LEFT + RIGHT, 1, object(), "cpu", 5)
        channels.close()
        assert destroyed == [[1, 2], [0, 1]]
    assert created == [([0, 1], "left"), ([1, 2], "right")]
    assert os.environ["GLOO_SOCKET_IFNAME"] == "management"


def test_wrong_route_detected_even_if_source_ip_matches(monkeypatch):
    monkeypatch.setattr(
        data_links.psutil,
        "net_if_addrs",
        lambda: {"data": [SimpleNamespace(family=socket.AF_INET, address=LEFT[0])]},
    )
    sock = MagicMock()
    sock.return_value.__enter__.return_value.getsockname.return_value = (LEFT[0], 0)
    monkeypatch.setattr(socket, "socket", sock)
    monkeypatch.setattr(data_links.shutil, "which", lambda name: "/sbin/ip")
    monkeypatch.setattr(
        data_links.subprocess, "check_output", lambda *a, **k: '[{"dev":"mgmt"}]'
    )
    with pytest.raises(ValueError, match="must use data"):
        data_links.data_interface(*LEFT)


@pytest.mark.parametrize("links", [LEFT, LEFT + LEFT, LEFT + ["0.0.0.0", RIGHT[1]]])
def test_invalid_endpoints_rejected_before_placement(links):
    stages = [dict(node_ip=f"10.0.0.{i + 1}", layers=1, soc="910B") for i in range(3)]
    with pytest.raises(ValueError):
        PipelinePlan.from_dict(
            dict(stages=stages, validation_mode="gloo_pp3", gloo_links=links), 3
        )
