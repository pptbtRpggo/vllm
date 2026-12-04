# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adjacent PP3 tensor channels on per-hop Gloo interfaces."""

import json
import os
import shutil
import socket
import subprocess
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import timedelta

import psutil
import torch.distributed as dist

from vllm.distributed.hetero_pp.channel import TensorDictChannel
from vllm.distributed.hetero_pp.config import adjacent_data_peers


def data_interface(local_ip: str, peer_ip: str) -> str:
    # Gloo chooses the primary address of the interface it opens. Reject an
    # ambiguous alias rather than advertising another address to the peer.
    matches = []
    for name, records in psutil.net_if_addrs().items():
        addresses = [r.address for r in records if r.family == socket.AF_INET]
        if local_ip in addresses:
            if addresses[0] != local_ip:
                raise ValueError(f"{local_ip} is not the primary IPv4 on {name}")
            matches.append(name)
    if len(matches) != 1:
        raise ValueError(f"{local_ip} must belong to one local data interface")
    interface = matches[0]
    if len(interface) < 2 or "," in interface:
        raise ValueError(f"unsupported Gloo interface name {interface!r}")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
        route.connect((peer_ip, 9))
        source = route.getsockname()[0]
    if source != local_ip:
        raise ValueError(f"route to {peer_ip} selects {source}, expected {local_ip}")
    # Source and egress device can differ under Linux policy routing.
    ip_tool = shutil.which("ip")
    if ip_tool:
        try:
            route_info = subprocess.check_output(
                [ip_tool, "-j", "-4", "route", "get", peer_ip, "from", local_ip],
                text=True,
                timeout=5,
                stderr=subprocess.STDOUT,
            )
            routes = json.loads(route_info)
        except subprocess.SubprocessError as exc:
            raise ValueError(
                f"cannot check route {local_ip} -> {peer_ip}: {exc}"
            ) from exc
        if not routes or routes[0].get("dev") != interface:
            raise ValueError(f"route {local_ip} -> {peer_ip} must use {interface}")
    return interface


@contextmanager
def _use_interface(interface):
    # Each Ray actor constructs its groups serially, before serving requests.
    key = "GLOO_SOCKET_IFNAME"
    previous = os.environ.get(key)
    os.environ[key] = interface
    try:
        yield
    finally:
        if previous is None:
            del os.environ[key]
        else:
            os.environ[key] = previous


class AdjacentGlooChannels:
    def __init__(self, links, rank, management, device, timeout_s):
        self.paths = []
        self.channels = {}
        error = None
        try:
            for peer, local_ip, peer_ip in adjacent_data_peers(links, rank):
                self.paths.append(
                    dict(
                        peer_rank=peer,
                        local_ip=local_ip,
                        peer_ip=peer_ip,
                        interface=data_interface(local_ip, peer_ip),
                    )
                )
        except (OSError, ValueError) as exc:
            error = f"rank {rank}: {exc}"
        errors = [None] * dist.get_world_size(management)
        dist.all_gather_object(errors, error, group=management)
        if any(errors):
            raise ValueError(
                f"PP3 Gloo data link preflight: {list(filter(None, errors))}"
            )

        paths = {path["peer_rank"]: path for path in self.paths}
        with ExitStack() as stack:
            for left, right in ((0, 1), (1, 2)):
                # All ranks call new_group in the same order, including the
                # nonmember, which never opens a data connection for this hop.
                member = rank in (left, right)
                peer = right if rank == left else left
                binding = (
                    _use_interface(paths[peer]["interface"])
                    if member
                    else nullcontext()
                )
                with binding:
                    group = dist.new_group(
                        ranks=[left, right],
                        backend="gloo",
                        timeout=timedelta(seconds=timeout_s),
                    )
                    if member:
                        stack.callback(dist.destroy_process_group, group)
                        # Force lazy connections to complete before reporting readiness.
                        dist.barrier(group=group)
                if member:
                    channel = TensorDictChannel(group, device, timeout_s)
                    self.channels[peer] = channel
                    stack.callback(channel.close)
            self._resources = stack.pop_all()

    def group_for(self, peer):
        return self.channels[peer].group

    def send(self, values, dst, sequence):
        return self.channels[dst].send(values, dst, sequence)

    def recv(self, src, sequence):
        return self.channels[src].recv(src, sequence)

    def close(self):
        self._resources.close()
