# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execute the host launcher against network/Docker boundaries, without NPUs."""

import json
import os
import shlex
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "examples/online_serving/hetero_pp/start_hetero_pp_docker.sh"


def test_device_replan_does_not_need_npus_or_scenarios(tmp_path):
    trace = tmp_path / "old trace"
    result = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--replan-devices",
            str(trace),
            "--link-ms",
            "0,2,3.2",
            "--return-ms",
            "0,0.3,0.4",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    command = shlex.split(result.stdout)
    assert "--device" not in command
    assert command[command.index("--network") + 1] == "none"
    assert f"type=bind,src={trace},dst={trace},readonly" in command
    assert command[-7:] == [
        "examples.online_serving.hetero_pp.replan_devices",
        str(trace),
        "/work/devices_results",
        "--link-ms",
        "0,2,3.2",
        "--return-ms",
        "0,0.3,0.4",
    ]


def test_offline_replan_needs_only_trace_and_scenarios(tmp_path):
    logs = tmp_path / "new logs"
    trace = tmp_path / "captured trace"
    result = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--replan-ttft",
            str(trace),
            "12:150",
            "96:300",
            "48:600",
            "--log-dir",
            str(logs),
            "--image",
            "existing:profile",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    command = shlex.split(result.stdout)
    assert command[:3] == ["docker", "run", "--rm"]
    assert command[command.index("--network") + 1] == "none"
    assert command[command.index("--entrypoint") + 2] == "existing:profile"
    assert "--device" not in command
    assert f"type=bind,src={trace},dst={trace},readonly" in command
    assert command[-6:] == [
        "examples.online_serving.hetero_pp.replan_ttft",
        str(trace),
        "/work/ttft_results",
        "12:150",
        "96:300",
        "48:600",
    ]
    assert not logs.exists()


def test_offline_tail_replay_mounts_supplement_and_both_link_receipts(tmp_path):
    primary, supplement = (tmp_path / name / "trace" for name in ("base", "extra"))
    for trace in (primary, supplement):
        trace.mkdir(parents=True)
        (trace.parent / "wire_verified.json").write_text("{}")
    command = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--replan-ttft",
            str(primary),
            "24:150",
            "--ttft-metric",
            "p90",
            "--mixed-trace",
            str(supplement),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    args = shlex.split(command.stdout)
    assert args[args.index("--mixed-trace") + 1] == "/work/ttft_supplement/trace"
    for src, dest in (
        (supplement, "/work/ttft_supplement/trace"),
        (
            supplement.parent / "wire_verified.json",
            "/work/ttft_supplement/wire_verified.json",
        ),
        (primary.parent / "wire_verified.json", primary.parent / "wire_verified.json"),
    ):
        assert f"type=bind,src={src},dst={dest},readonly" in args


def test_closed_loop_exact_solver_reaches_offline_container(tmp_path):
    result = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--replan-ttft",
            str(tmp_path),
            "24:96",
            "--closed-loop",
            "--exact-model",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert shlex.split(result.stdout)[-3:] == [
        "24:96",
        "--closed-loop",
        "--exact-model",
    ]


def test_offline_replay_mounts_workload_and_host_clocks_separately(tmp_path):
    sizes, clocks = tmp_path / "request lengths.json", tmp_path / "clock.json"
    for path in (sizes, clocks):
        path.write_text("[]")
    cmd = [
        "bash",
        str(SCRIPT),
        "--replan-ttft",
        str(tmp_path),
        "2:3",
        "--closed-loop",
        "--request-lengths",
        str(sizes),
        "--host-timing",
        str(clocks),
        "--dry-run",
    ]
    result = subprocess.run(cmd, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    tokens = shlex.split(result.stdout)
    assert f"type=bind,src={sizes},dst=/work/request_lengths.json,readonly" in tokens
    assert f"type=bind,src={clocks},dst=/work/host_timing.json,readonly" in tokens
    assert tokens[tokens.index("--request-lengths") + 1] == "/work/request_lengths.json"


@pytest.mark.parametrize("cases", [[], ["0:300"], ["48:0"], ["48"], ["--profile"]])
def test_offline_replan_rejects_invalid_cases_before_docker(tmp_path, cases):
    result = subprocess.run(
        ["bash", str(SCRIPT), "--replan-ttft", str(tmp_path), *cases],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "并发数:总请求数" in result.stderr


@pytest.fixture
def environment(tmp_path):
    ip = tmp_path / "ip"
    ip.write_text(
        "#!/bin/bash\n"
        'case "$*" in\n'
        '  "-o -4 addr show") '
        'echo "2: enp3s0 inet ${TEST_LOCAL_IP}/24 scope global enp3s0" ;;\n'
        '  "-4 route get "*) echo "141.147.135.54 dev enp3s0 src ${TEST_LOCAL_IP}" ;;\n'
        "  *) exit 9 ;;\n"
        "esac\n"
    )
    ip.chmod(0o700)
    model = tmp_path / "model with spaces"
    model.mkdir()
    return dict(
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        HOME=str(tmp_path),
        TEST_LOCAL_IP="141.147.135.53",
        TEST_MODEL=str(model),
    )


def invoke(environment, *arguments):
    return subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--head",
            "53",
            "--peer",
            "54",
            *(
                ["--model", environment["TEST_MODEL"]]
                if environment["TEST_MODEL"]
                else []
            ),
            *arguments,
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize(
    "local, topology, devices, rank, nnodes",
    [
        ("141.147.135.53", (), ["0", "2"], "0", "1"),
        ("141.147.135.53", ("--head", "53", "--peer", "54"), ["2"], "0", "2"),
        ("141.147.135.54", ("--head", "53", "--peer", "54"), ["6"], "1", "2"),
    ],
)
@pytest.mark.parametrize(
    "profile",
    [(), ("--profile",), ("--profile-ttft", "48"), ("--profile", "--device-selection")],
)
def test_pp2_vnpu_docker_launches_the_correct_local_ranks(
    environment, local, topology, devices, rank, nnodes, profile
):
    environment["TEST_LOCAL_IP"] = local
    model = Path(environment["TEST_MODEL"])
    (model / "config.json").write_text(
        '{"architectures":["LlamaForCausalLM"],"num_hidden_layers":48}'
    )
    result = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--pp-size",
            "2",
            *topology,
            "--model",
            str(model),
            "--devices",
            ",".join(devices),
            "--npu-core-fractions",
            "1,1/2",
            *profile,
            "--dry-run",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    docker = shlex.split(result.stdout)
    assert [
        d
        for d in docker
        if d.startswith("/dev/davinci") and d != "/dev/davinci_manager"
    ] == [f"/dev/davinci{d}" for d in devices]
    inner = docker[docker.index("hetero-pp") + 1 :]
    inner[inner.index("--model") + 1] = str(model)
    result = subprocess.run(
        [
            "bash",
            str(SCRIPT.with_name("start_hetero_pp.sh")),
            *inner,
            "--python",
            sys.executable,
            "--dry-run",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    launch = json.loads(result.stdout)
    assert launch["ray_command"] is None
    assert [s["layers"] for s in launch["plan"]["stages"]] == [24, 24]
    assert launch["plan"]["stages"][1]["npu_core_fraction"] == "1/2"
    command = launch["profile_command" if profile else "serve_command"]
    if rank == "0" and profile:
        assert command[-1].endswith("profile_edgeshard.sh")
        assert launch["profile_environment"]["PROFILE_NNODES"] == nnodes
        assert launch["profile_environment"]["PROFILE_PP_SIZE"] == "2"
        assert launch["profile_environment"]["PROFILE_DEVICE_SELECTION"] == (
            "1" if "--device-selection" in profile else "0"
        )
        assert launch["profile_environment"].get("PROFILE_TTFT_CONCURRENCY") == (
            "48" if "--profile-ttft" in profile else None
        )
    else:
        assert command[command.index("--pipeline-parallel-size") + 1] == "2"
        assert command[command.index("--nnodes") + 1] == nnodes
        assert command[command.index("--node-rank") + 1] == rank
        assert ("--headless" in command) == (rank == "1")


@pytest.mark.parametrize("ip, soc", [("53", "310p"), ("55", "910b"), ("54", "910b")])
@pytest.mark.parametrize("profile", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_pp3_one_device_per_host_through_both_launchers(
    environment, ip, soc, profile, split
):
    environment["TEST_LOCAL_IP"] = "141.147.135." + ip
    model = Path(environment["TEST_MODEL"])
    (model / "config.json").write_text(
        '{"architectures":["Qwen2ForCausalLM"],"num_hidden_layers":28}'
    )
    args = ["--pp-size", "3", "--middle", "55", "--npu-core-fractions", "1,1/2,1"]
    data_ips = ["192.168.1.1", "192.168.1.2", "192.168.2.1", "192.168.2.2"]
    if split:
        args.extend(["--gloo-links", ",".join(data_ips)])
    if profile:
        args.append("--profile")
    result = invoke(environment, *args, "--devices", "6", "--dry-run")
    assert result.returncode == 0, result.stderr
    docker = shlex.split(result.stdout)
    assert [
        p
        for p in docker
        if p.startswith("/dev/davinci") and p != "/dev/davinci_manager"
    ] == ["/dev/davinci6"]
    assert ("seccomp=unconfined" in docker) == (soc == "310p")
    image = next(arg for arg in docker if arg.startswith("quay.io/"))
    assert ("310p" in image) == (soc == "310p")
    assert "GLOO_SOCKET_IFNAME=enp3s0" in docker
    inner = docker[docker.index("hetero-pp") + 1 :]
    inner[inner.index("--model") + 1] = str(model)
    result = subprocess.run(
        [
            "bash",
            str(SCRIPT.with_name("start_hetero_pp.sh")),
            *inner,
            "--python",
            sys.executable,
            "--dry-run",
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    launch = json.loads(result.stdout)
    assert launch["plan"]["validation_mode"] == "gloo_pp3"
    assert launch["plan"].get("gloo_links") == (data_ips if split else None)
    assert "--node-ip-address=141.147.135." + ip in launch["ray_command"]
    stages = launch["plan"]["stages"]
    assert [
        (
            s["node_ip"].split(".")[-1],
            s["soc"],
            s["layers"],
            s.get("npu_core_fraction", "1"),
        )
        for s in stages
    ] == [("53", "310P", 10, "1"), ("55", "910B", 9, "1/2"), ("54", "910B", 9, "1")]
    assert '--resources={"NPU":1}' in launch["ray_command"]
    assert ("--head" in launch["ray_command"]) == (ip == "53")
    if ip == "53" and profile:
        assert launch["profile_environment"]["PROFILE_PP_SIZE"] == "3"
        assert launch["profile_environment"]["PROFILE_COMPUTE_TIMING"] == "host-sync"
        assert launch["profile_command"][-1].endswith("profile_edgeshard.sh")
    elif ip == "53":
        serve = launch["serve_command"]
        assert serve[serve.index("--pipeline-parallel-size") + 1] == "3"
    else:
        assert launch["serve_command"] is None and launch["profile_command"] is None


@pytest.mark.parametrize(
    "args,reason",
    [
        ([], "需要 --middle"),
        (["--middle", "54"], "三个不同的 IP"),
        (["--middle", "55", "--head", "invalid"], "无效 IPv4"),
        (["--middle", "55", "--transport", "hccl"], "使用 Gloo"),
        (["--middle", "55", "--devices", "0,1"], "一个设备号"),
    ],
)
def test_pp3_rejects_inconsistent_topology(environment, args, reason):
    result = invoke(environment, "--pp-size", "3", *args, "--dry-run")
    assert result.returncode != 0 and reason in result.stderr


@pytest.mark.parametrize("local", ["141.147.135.53", "141.147.135.54"])
def test_docker_forwards_overlap_flag_on_both_hosts(environment, local):
    environment["TEST_LOCAL_IP"] = local
    result = invoke(environment, "--verify-overlap", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "--verify-overlap" in shlex.split(result.stdout)


@pytest.mark.parametrize("local", ["141.147.135.53", "141.147.135.54"])
def test_docker_forwards_core_fractions_on_both_hosts(environment, local):
    environment["TEST_LOCAL_IP"] = local
    result = invoke(environment, "--npu-core-fractions", "1,1,1/2,1/4", "--dry-run")
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    index = command.index("--npu-core-fractions")
    assert command[index + 1] == "1,1,1/2,1/4"


@pytest.mark.parametrize("local", ["141.147.135.53", "141.147.135.54"])
def test_docker_forwards_hccl_profile_and_core_fractions(environment, local):
    environment["TEST_LOCAL_IP"] = local
    result = invoke(
        environment,
        "--transport",
        "hccl",
        "--profile",
        "--npu-core-fractions",
        "1,1,1/2,1/4",
        "--dry-run",
    )
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    assert "--profile" in command
    assert command[command.index("--npu-core-fractions") + 1] == "1,1,1/2,1/4"


@pytest.mark.parametrize("local", ["141.147.135.53", "141.147.135.54"])
def test_docker_forwards_hccl_serving_flags(environment, local):
    environment["TEST_LOCAL_IP"] = local
    flags = ("--async-scheduling", "--no-enable-chunked-prefill", "--model-runner-v1")
    inputs = {"--expected-checkpoint-sha256": "a" * 64, "--seed": "7"}
    values = [part for pair in inputs.items() for part in pair]
    result = invoke(environment, "--transport", "hccl", *flags, *values, "--dry-run")
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    assert all(command.count(flag) == 1 for flag in flags)
    assert all(
        command[command.index(key) + 1] == value for key, value in inputs.items()
    )


def test_docker_rejects_core_fractions_in_debug_shell(environment):
    result = invoke(
        environment, "--npu-core-fractions", "1,1,1/2,1/4", "--shell", "--dry-run"
    )
    assert result.returncode != 0
    assert "--shell" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize("option", ["--profile", "--shell", "--transport=hccl"])
def test_docker_overlap_flag_rejects_incompatible_modes(environment, option):
    options = option.split("=")
    result = invoke(environment, "--verify-overlap", *options, "--dry-run")
    assert result.returncode != 0
    assert "--verify-overlap 仅用于" in result.stderr


@pytest.mark.parametrize("local", ["141.147.135.53", "141.147.135.54"])
def test_hccl_docker_selects_910b_and_forwards_native_network_and_port(
    environment,
    local,
):
    environment["TEST_LOCAL_IP"] = local
    result = invoke(
        environment, "--transport", "hccl", "--master-port", "29601", "--dry-run"
    )
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    assert "quay.io/ascend/vllm-ascend:v0.23.0-openeuler" in command
    assert "seccomp=unconfined" not in command
    assert f"HCCL_IF_IP={local}" in command
    assert "TP_SOCKET_IFNAME=enp3s0" in command
    assert command[command.index("--transport") + 1] == "hccl"
    assert command[command.index("--master-port") + 1] == "29601"
    assert "HETERO_PP_TRANSPORT=hccl" in command
    model = Path(environment["TEST_MODEL"])
    (model / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "num_hidden_layers": 48,
            }
        )
    )
    inner = command[command.index("hetero-pp") + 1 :]
    inner[inner.index("--model") + 1] = str(model)
    result = subprocess.run(
        [
            "bash",
            str(SCRIPT.with_name("start_hetero_pp.sh")),
            "--python",
            sys.executable,
            "--dry-run",
            *inner,
        ],
        env=environment,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    launch = json.loads(result.stdout)
    assert launch["ray_command"] is None
    native = launch["serve_command"]
    assert native[native.index("--master-port") + 1] == "29601"
    assert native[native.index("--node-rank") + 1] == (
        "0" if local.endswith("53") else "1"
    )


@pytest.mark.parametrize("extra", [("--peer-soc", "310p"), ("--master-port", "8000")])
def test_hccl_host_rejects_invalid_configuration_before_docker(environment, extra):
    result = invoke(environment, "--transport", "hccl", "--dry-run", *extra)
    assert result.returncode != 0
    assert not result.stdout.startswith("docker run")


@pytest.mark.parametrize("status", [0, 7])
def test_hccl_worker_container_exits_with_owned_native_service(
    environment,
    tmp_path,
    status,
):
    environment["TEST_LOCAL_IP"] = "141.147.135.54"
    preview = invoke(environment, "--transport", "hccl", "--dry-run")
    assert preview.returncode == 0, preview.stderr
    fake_bash = tmp_path / "bash"
    fake_bash.write_text(f"#!/bin/sh\necho 'native worker exited'\nexit {status}\n")
    fake_bash.chmod(0o700)
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/bash\n"
        "while (($#)); do\n"
        '  if [[ "$1" == -e ]]; then export "$2"; shift 2; continue; fi\n'
        '  if [[ "$1" == *v0.23.0-openeuler ]]; then shift; exec "$@"; fi\n'
        "  shift\ndone\nexit 99\n"
    )
    docker.chmod(0o700)
    result = subprocess.run(
        [
            "/bin/bash",
            str(SCRIPT),
            "--head",
            "53",
            "--peer",
            "54",
            "--model",
            environment["TEST_MODEL"],
            "--transport",
            "hccl",
        ],
        env=environment,
        text=True,
        capture_output=True,
        timeout=3,
    )
    assert result.returncode == status
    assert "native worker exited" in result.stdout
    assert "peer Ray" not in result.stdout


def test_host_sync_profile_mode_is_forwarded_into_container(environment):
    result = invoke(
        environment, "--dry-run", "--profile", "--profile-compute-timing", "host-sync"
    )
    assert result.returncode == 0, result.stderr
    words = shlex.split(result.stdout.splitlines()[-1])
    assert words[words.index("--profile-compute-timing") + 1] == "host-sync"


@pytest.mark.parametrize(
    "local,soc", [("141.147.135.53", "910b"), ("141.147.135.54", "310p")]
)
def test_local_ip_selects_image_and_nic_without_npu_smi(environment, local, soc):
    environment["TEST_LOCAL_IP"] = local
    result = invoke(environment, "--dry-run")
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    assert command[:2] == ["docker", "run"]
    assert ("seccomp=unconfined" in command) == (soc == "310p")
    assert ("--security-opt" in command) == (soc == "310p")
    assert "--entrypoint" not in command
    assert "--init" not in command
    image = (
        "quay.io/ascend/vllm-ascend:v0.23.0-openeuler"
        if soc == "910b"
        else "quay.io/ascend/vllm-ascend:v0.23.0-310p-openeuler"
    )
    assert image in command
    assert "GLOO_SOCKET_IFNAME=enp3s0" in command
    assert f"VLLM_HOST_IP={local}" in command
    assert "--head" in command and "141.147.135.53" in command
    assert "--peer" in command and "141.147.135.54" in command
    assert command[command.index("--ray-port") + 1] == "16379"
    assert command[command.index("--api-port") + 1] == "8000"
    assert not any("ASCEND_RT_VISIBLE_DEVICES" in arg for arg in command)
    assert command.count("--devices") == 0
    mounts = [command[i + 1] for i, arg in enumerate(command) if arg == "--mount"]
    assert (
        f"type=bind,src={environment['TEST_MODEL']},dst=/workspace/model,readonly"
        in mounts
    )


@pytest.mark.parametrize(
    "head,peer", [("910b", "910b"), ("310p", "910b"), ("310p", "310p")]
)
@pytest.mark.parametrize("local", ["141.147.135.53", "141.147.135.54"])
@pytest.mark.parametrize("profile", [False, True])
def test_configured_docker_socs_reach_real_inner_launcher(
    environment, head, peer, local, profile
):
    environment["TEST_LOCAL_IP"] = local
    model = Path(environment["TEST_MODEL"])
    (model / "config.json").write_text(
        json.dumps({"architectures": ["LlamaForCausalLM"], "num_hidden_layers": 48})
    )
    extra = ("--profile",) if profile else ()
    result = invoke(
        environment, "--head-soc", head, "--peer-soc", peer, "--dry-run", *extra
    )
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    local_soc = head if local.endswith("53") else peer
    image = (
        "quay.io/ascend/vllm-ascend:v0.23.0-openeuler"
        if local_soc == "910b"
        else "quay.io/ascend/vllm-ascend:v0.23.0-310p-openeuler"
    )
    assert image in command
    assert ("seccomp=unconfined" in command) is (local_soc == "310p")
    inner = command[command.index("hetero-pp") + 1 :]
    inner[inner.index("--model") + 1] = str(model)
    result = subprocess.run(
        [
            "bash",
            str(SCRIPT.with_name("start_hetero_pp.sh")),
            "--python",
            sys.executable,
            "--dry-run",
            *inner,
        ],
        env=environment,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    launch = json.loads(result.stdout)
    names = {"910b": "910B", "310p": "310P"}
    assert [s["soc"] for s in launch["plan"]["stages"]] == [names[head]] * 2 + [
        names[peer]
    ] * 2
    assert [s["layers"] for s in launch["plan"]["stages"]] == [12] * 4
    assert launch["role"] == ("head" if local.endswith("53") else "worker")


def test_homogeneous_worker_respects_custom_image_and_layers(environment):
    environment["TEST_LOCAL_IP"] = "141.147.135.54"
    environment["IMAGE_910B"] = "admin/910b:tested"
    result = invoke(
        environment, "--peer-soc", "910b", "--layers", "18,18,6,6", "--dry-run"
    )
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    assert "admin/910b:tested" in command
    assert command[command.index("--layers") + 1] == "18,18,6,6"


def test_image_ports_and_noncontiguous_host_devices_can_be_overridden(environment):
    result = invoke(
        environment,
        "--image",
        "admin/910b:tested",
        "--devices",
        "0,2",
        "--interface",
        "enp3s0",
        "--ray-port",
        "18001",
        "--api-port",
        "18002",
        "--dry-run",
    )
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    assert "admin/910b:tested" in command
    assert "/dev/davinci0" in command and "/dev/davinci2" in command
    assert "/dev/davinci1" not in command
    assert "GLOO_SOCKET_IFNAME=enp3s0" in command
    assert command[command.index("--ray-port") + 1] == "18001"
    assert command[command.index("--api-port") + 1] == "18002"


@pytest.mark.parametrize(
    "arguments",
    [
        ("--head", "256"),
        ("--peer", "53"),
        ("--devices", "0,0"),
        ("--ray-port", "8000"),
        ("--api-port", "65536"),
        ("--layers", "18,18,6"),
        ("--head-soc", "guess"),
        ("--peer-soc", "guess"),
    ],
)
def test_invalid_configuration_never_generates_launch(environment, arguments):
    result = invoke(environment, *arguments, "--dry-run")
    assert result.returncode != 0
    assert not result.stdout.startswith("docker run")


def test_unrelated_host_is_not_treated_as_310p(environment):
    environment["TEST_LOCAL_IP"] = "141.147.135.55"
    result = invoke(environment, "--dry-run")
    assert result.returncode != 0


def test_empty_port_environment_uses_defaults_and_container_options_are_forwarded(
    environment,
):
    environment.update(RAY_PORT="", SERVICE_PORT="")
    result = invoke(environment, "--startup-timeout", "900", "--dry-run")
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    assert command[command.index("--ray-port") + 1] == "16379"
    assert command[command.index("--api-port") + 1] == "8000"
    assert command[-2:] == ["--startup-timeout", "900"]


@pytest.mark.parametrize(
    "template", ["codellama-instruct", "/work/vllm/custom chat.jinja"]
)
def test_docker_forwards_chat_template_as_one_argument(environment, template):
    result = invoke(environment, "--chat-template", template, "--dry-run")
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    assert command[-2:] == ["--chat-template", template]


def test_interface_must_own_the_selected_local_address(environment):
    result = invoke(environment, "--interface", "missing0", "--dry-run")
    assert result.returncode != 0
    assert not result.stdout.startswith("docker run")


def test_logs_default_to_host_home_and_dry_run_does_not_create_them(environment):
    result = invoke(environment, "--dry-run")
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    mounts = [command[i + 1] for i, arg in enumerate(command) if arg == "--mount"]
    base = Path(environment["HOME"]) / "vllm_hetero_pp_logs"
    assert f"type=bind,src={base}/preview-head,dst=/work/hetero_logs" in mounts
    assert command[command.index("--output") + 1] == "/work/hetero_logs/start"
    assert not base.exists()


def test_custom_log_directory_is_forwarded_as_a_host_mount(environment, tmp_path):
    base = tmp_path / "readable logs"
    result = invoke(environment, "--log-dir", str(base), "--dry-run")
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    assert f"type=bind,src={base}/preview-head,dst=/work/hetero_logs" in command
    assert not base.exists()


def test_container_logs_remain_readable_with_restrictive_initial_umask(
    environment, tmp_path
):
    # The Docker boundary maps the generated host log directory for this fixture.
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/bash\n"
        "while (($#)); do\n"
        '  if [[ "$1" == --mount && "$2" == *dst=/work/hetero_logs ]]; then\n'
        '    value="${2#type=bind,src=}"\n'
        '    export TEST_LOG_ROOT="${value%,dst=/work/hetero_logs}"\n'
        "    shift 2; continue\n"
        "  fi\n"
        '  if [[ "$1" == -e ]]; then export "$2"; shift 2; continue; fi\n'
        '  if [[ "$1" == *v0.23.0-openeuler ]]; then shift; exec "$@"; fi\n'
        "  shift\n"
        "done\nexit 99\n"
    )
    docker.chmod(0o700)
    fake_bash = tmp_path / "bash"
    fake_bash.write_text(
        '#!/bin/sh\n: "${TEST_LOG_ROOT:?missing log mount}"\n'
        'mkdir "$TEST_LOG_ROOT/start"\n'
        'echo readable > "$TEST_LOG_ROOT/start/result.log"\n'
    )
    fake_bash.chmod(0o700)
    result = subprocess.run(
        [
            "/bin/bash",
            str(SCRIPT),
            "--head",
            "53",
            "--peer",
            "54",
            "--model",
            environment["TEST_MODEL"],
        ],
        env=environment,
        text=True,
        capture_output=True,
        timeout=10,
        umask=0o077,
    )
    assert result.returncode == 0, result.stderr
    base = Path(environment["HOME"]) / "vllm_hetero_pp_logs"
    runs = list(base.glob("hetero_pp_head_*"))
    assert len(runs) == 1
    assert stat.S_IMODE(base.stat().st_mode) == 0o700
    assert stat.S_IMODE(runs[0].stat().st_mode) == 0o700
    assert stat.S_IMODE((runs[0] / "start").stat().st_mode) == 0o755
    log = runs[0] / "start/result.log"
    assert stat.S_IMODE(log.stat().st_mode) == 0o644
    assert log.read_text() == "readable\n"


def test_container_failure_is_preserved_without_removing_existing_container(
    environment, tmp_path
):
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/bash\n[[ "$1" == run ]] || exit 99\nexit 7\n')
    docker.chmod(0o700)
    result = invoke(environment)
    assert result.returncode == 7


@pytest.mark.parametrize("local", ["141.147.135.53", "141.147.135.54"])
def test_shell_bypasses_service_entrypoint_and_model_requirement(environment, local):
    environment["TEST_LOCAL_IP"] = local
    environment["TEST_MODEL"] = ""
    result = invoke(environment, "--shell", "--dry-run")
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    assert command[command.index("--entrypoint") + 1] == "/bin/bash"
    assert command[-1].startswith("quay.io/ascend/vllm-ascend:")
    assert "--rm" not in command
    assert "seccomp=unconfined" in command
    assert "/dev/davinci0" in command and "/dev/davinci1" in command
    assert command[command.index("--name") + 1].startswith("hetero-pp-debug-")
    assert not any("start_hetero_pp.sh" in value for value in command)
    assert not any("dst=/work/hetero_logs" in value for value in command)
    assert not any("dst=/workspace/model" in value for value in command)
    assert not (Path(environment["HOME"]) / "vllm_hetero_pp_logs").exists()


def test_shell_executes_docker_without_creating_logs_and_keeps_overrides(
    environment, tmp_path
):
    docker = tmp_path / "docker"
    capture = tmp_path / "docker.args"
    docker.write_text('#!/bin/bash\nprintf "%s\\0" "$@" > "$CAPTURE"\nexit 7\n')
    docker.chmod(0o700)
    environment["CAPTURE"] = str(capture)
    result = invoke(
        environment,
        "--shell",
        "--devices",
        "0,2",
        "--name",
        "my-debug",
        "--image",
        "admin/910b:tested",
    )
    assert result.returncode == 7, result.stderr
    command = capture.read_bytes().decode().rstrip("\0").split("\0")
    assert command[-1] == "admin/910b:tested"
    assert command[command.index("--name") + 1] == "my-debug"
    assert "/dev/davinci2" in command and "/dev/davinci1" not in command
    assert "--rm" not in command
    assert not (Path(environment["HOME"]) / "vllm_hetero_pp_logs").exists()


def test_worker_container_stays_alive_after_ray_join(environment, tmp_path):
    # Exercise the real container shell: joining Ray must not exit the container.
    environment["TEST_LOCAL_IP"] = "141.147.135.54"
    result = invoke(environment, "--dry-run")
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    image = command.index("quay.io/ascend/vllm-ascend:v0.23.0-310p-openeuler")
    assert command[image + 1 : image + 3] == ["/bin/bash", "-c"]
    assert "HETERO_PP_ROLE=worker" in command
    fake_bash = tmp_path / "bash"
    fake_bash.write_text('#!/bin/sh\necho "Ray joined fixture"\nexit 0\n')
    fake_bash.chmod(0o700)
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/bash\n"
        "while (($#)); do\n"
        '  if [[ "$1" == -e ]]; then export "$2"; shift 2; continue; fi\n'
        '  if [[ "$1" == *v0.23.0-310p-openeuler ]]; then\n'
        '    shift; exec "$@"\n'
        "  fi\n"
        "  shift\n"
        "done\nexit 99\n"
    )
    docker.chmod(0o700)
    log = tmp_path / "worker.log"
    with log.open("w") as stream:
        process = subprocess.Popen(
            [
                "/bin/bash",
                str(SCRIPT),
                "--head",
                "53",
                "--peer",
                "54",
                "--model",
                environment["TEST_MODEL"],
            ],
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 3
            while (
                "Ray joined fixture" not in log.read_text()
                and time.monotonic() < deadline
            ):
                time.sleep(0.02)
            assert "Ray joined fixture" in log.read_text()
            assert process.poll() is None
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=3)


@pytest.mark.parametrize("local", ["141.147.135.53", "141.147.135.54"])
def test_profile_mounts_shared_directory_and_forwards_mode(
    environment, tmp_path, local
):
    environment["TEST_LOCAL_IP"] = local
    shared = tmp_path / "shared traces"
    shared.mkdir()
    result = invoke(environment, "--profile", "--trace-root", str(shared), "--dry-run")
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    assert f"type=bind,src={shared},dst=/work/hetero_profiles" in command
    assert "--profile" in command
    assert command[command.index("--trace-root") + 1] == "/work/hetero_profiles"
    assert "HETERO_PP_MODE=profile" in command
    # Model remains mounted on both nodes for the Ray-launched profile workers.
    assert any("dst=/workspace/model,readonly" in arg for arg in command)


def test_profile_defaults_to_local_logs_without_shared_mount(environment):
    result = invoke(environment, "--profile", "--dry-run")
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    assert command[command.index("--trace-root") + 1] == "/work/hetero_logs/profiles"
    assert not any("dst=/work/hetero_profiles" in value for value in command)


def test_shell_and_profile_cannot_be_combined(environment, tmp_path):
    result = invoke(
        environment, "--profile", "--trace-root", str(tmp_path), "--shell", "--dry-run"
    )
    assert result.returncode != 0


def test_pp2_training_mount(environment, tmp_path):
    environment["TEST_LOCAL_IP"] = "141.147.135.53"
    source = tmp_path / "train sample.jsonl"
    source.touch()
    result = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--pp-size",
            "2",
            "--model",
            environment["TEST_MODEL"],
            "--devices",
            "0,2",
            "--profile",
            "--profile-dataset",
            str(source),
            "--dry-run",
        ],
        env=environment,
        text=True,
        capture_output=True,
        timeout=10,
        check=True,
    )
    argv = shlex.split(result.stdout)
    assert f"type=bind,src={source},dst=/work/pp_training.jsonl,readonly" in argv
    assert argv[argv.index("--profile-dataset") + 1] == "/work/pp_training.jsonl"


@pytest.mark.parametrize(
    "node,cards,single",
    [("53", "1,6", False), ("54", "5", False), ("53", "2", True)],
)
def test_selected_stages_launch(environment, node, cards, single):
    environment["TEST_LOCAL_IP"] = "141.147.135." + node
    model = Path(environment["TEST_MODEL"])
    (model / "config.json").write_text(
        json.dumps(
            dict(
                architectures=[
                    "Qwen2VLForConditionalGeneration" if single else "LlamaForCausalLM"
                ],
                num_hidden_layers=28 if single else 48,
            )
        )
    )
    topology = (
        ["--pp-size", "1"]
        if single
        else ["--pp-size", "3", "--two-plus-one", "--head", "53", "--peer", "54"]
    )
    command = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            *topology,
            "--devices",
            cards,
            "--layers",
            "28" if single else "17,17,14",
            "--model",
            str(model),
            "--npu-core-fractions",
            "1/7" if single else "1,1,1/3",
            "--dry-run",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert command.returncode == 0, command.stderr
    docker = shlex.split(command.stdout)
    assert [
        v
        for v in docker
        if v.startswith("/dev/davinci") and v != "/dev/davinci_manager"
    ] == ["/dev/davinci" + card for card in cards.split(",")]
    inner = docker[docker.index("hetero-pp") + 1 :]
    inner[inner.index("--model") + 1] = str(model)
    cmd = subprocess.run(
        [
            "bash",
            str(SCRIPT.with_name("start_hetero_pp.sh")),
            *inner,
            "--python",
            sys.executable,
            "--dry-run",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert cmd.returncode == 0, cmd.stderr
    launch = json.loads(cmd.stdout)
    plan = launch["plan"]
    assert [s["layers"] for s in plan["stages"]] == ([28] if single else [17, 17, 14])
    assert plan["stages"][-1]["npu_core_fraction"] == ("1/7" if single else "1/3")
    if single:
        assert launch["ray_command"] is None
        assert plan["validation_mode"] == "910b_pp1"
    else:
        assert plan["validation_mode"] == "gloo_two_plus_one"
        assert [s["node_ip"].split(".")[-1] for s in plan["stages"]] == [
            "53",
            "53",
            "54",
        ]
        assert f'--resources={{"NPU":{len(cards.split(","))}}}' in launch["ray_command"]


@pytest.mark.parametrize(
    "args",
    [
        ["--pp-size", "1"],
        ["--pp-size", "3", "--two-plus-one", "--profile"],
        ["--pp-size", "3", "--two-plus-one", "--transport", "hccl"],
        ["--pp-size", "3", "--two-plus-one", "--middle", "55"],
        ["--pp-size", "3", "--two-plus-one", "--devices", "1"],
    ],
)
def test_reject_inconsistent_selected_stages(environment, args):
    assert invoke(environment, *args, "--dry-run").returncode != 0
