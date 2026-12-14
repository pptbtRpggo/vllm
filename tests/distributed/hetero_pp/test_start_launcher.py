# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch planning and failure handling without Ray, TorchNPU or model loading."""

import importlib.util
import json
import os
import socket
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
DIRECTORY = ROOT / "examples/online_serving/hetero_pp"
SCRIPT = DIRECTORY / "start_hetero_pp.sh"


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "model with spaces"
    path.mkdir()
    (path / "config.json").write_text(
        json.dumps({"architectures": ["LlamaForCausalLM"], "num_hidden_layers": 48})
    )
    return path


def test_profile_host_sync_reaches_the_real_profile_subprocess(model):
    result = invoke(model, "--profile", "--profile-compute-timing", "host-sync")
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["profile_environment"]["PROFILE_COMPUTE_TIMING"] == "host-sync"
    assert plan["serve_command"] is None


def test_ttft_profile_enables_gloo_collection_without_second_flag(model):
    result = invoke(
        model, "--profile-ttft", "48", "--profile-compute-timing", "host-sync"
    )
    assert result.returncode == 0, result.stderr
    launch = json.loads(result.stdout)
    assert launch["serve_command"] is None
    assert launch["profile_environment"]["PROFILE_TTFT_CONCURRENCY"] == "48"


def test_closed_loop_profile_load_reaches_head(model):
    result = invoke(model, "--profile-closed-loop", "24:96", "--output-tokens", "8")
    assert result.returncode == 0, result.stderr
    launch = json.loads(result.stdout)
    assert launch["serve_command"] is None
    assert launch["profile_environment"]["PROFILE_CLOSED_LOOP"] == "24:96"
    assert launch["profile_environment"]["PROFILE_OUTPUT_TOKENS"] == "8"


def test_ttft_profile_forwards_tail_objective_and_lengths(model):
    result = invoke(
        model,
        "--profile-ttft",
        "48",
        "--output-tokens",
        "8",
        "--ttft-metric",
        "p99",
        "--profile-requests",
        "300",
    )
    assert result.returncode == 0, result.stderr
    env = json.loads(result.stdout)["profile_environment"]
    assert (
        env["PROFILE_TTFT_METRIC"],
        env["PROFILE_OUTPUT_TOKENS"],
        env["PROFILE_TTFT_REQUESTS"],
    ) == ("p99", "8", "300")


@pytest.mark.parametrize("profile", [(), ("--profile",)])
def test_core_fractions_bind_to_the_same_stage_plan_for_serving_and_profile(
    model, profile
):
    result = invoke(model, "--npu-core-fractions", "1,1,0.5,1/4", *profile)
    assert result.returncode == 0, result.stderr
    launch = json.loads(result.stdout)
    stages = launch["plan"]["stages"]
    assert [s.get("npu_core_fraction", "1") for s in stages] == ["1", "1", "1/2", "1/4"]
    assert json.loads(launch["environment"]["VLLM_HETERO_PP_PLAN"]) == launch["plan"]


@pytest.mark.parametrize("fractions", ["1,1/2", "1,1,0,1/4", "1,1,1/0,1/4", "1,1,2,1"])
def test_invalid_core_fractions_rejected_before_launch(model, fractions):
    result = invoke(model, "--npu-core-fractions", fractions)
    assert result.returncode != 0
    assert "--npu-core-fractions 需要四个" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize("ip", ["192.0.2.10", "192.0.2.20"])
def test_native_hccl_profile_uses_one_plan_and_two_mp_roles(model, ip):
    result = invoke(
        model,
        "--node-ip",
        ip,
        "--transport",
        "hccl",
        "--profile",
        "--npu-core-fractions",
        "1,1,1/2,1/4",
    )
    assert result.returncode == 0, result.stderr
    launch = json.loads(result.stdout)
    assert launch["ray_command"] is None
    env = launch["environment"]
    assert json.loads(env["VLLM_HETERO_PP_PLAN"]) == launch["plan"]
    assert [s.get("npu_core_fraction", "1") for s in launch["plan"]["stages"]] == [
        "1",
        "1",
        "1/2",
        "1/4",
    ]
    if ip.endswith(".10"):
        assert launch["profile_command"][-1].endswith("profile_edgeshard.sh")
        assert launch["profile_environment"]["PROFILE_TRANSPORT"] == "hccl"
    else:
        command = launch["profile_command"]
        assert "--headless" in command and "--no-async-scheduling" in command
        assert command.count("--no-enable-prefix-caching") == 1
        assert command[command.index("--worker-cls") + 1].endswith("Native910BWorker")
        assert "--native-profile-peer" in command
        assert "--num-gpu-blocks-override" not in command


def test_overlap_verification_selects_head_profiler_and_small_batches(model):
    result = invoke(model, "--verify-overlap")
    assert result.returncode == 0, result.stderr
    launch = json.loads(result.stdout)
    command = launch["serve_command"]
    assert launch["environment"]["VLLM_HETERO_PP_VERIFY_OVERLAP"] == "1"
    assert command[command.index("--max-num-batched-tokens") + 1] == "128"
    assert command.count("--no-enable-prefix-caching") == 1
    assert command.count("--enable-chunked-prefill") == 1
    profiler = json.loads(command[command.index("--profiler-config") + 1])
    assert profiler["profiler"] == "torch"


@pytest.mark.parametrize("options", [["--profile"], ["--transport", "hccl"]])
def test_overlap_verification_rejects_other_modes(model, options):
    result = invoke(model, "--verify-overlap", *options)
    assert result.returncode != 0
    assert "--verify-overlap 仅用于" in result.stderr


def invoke(model, *extra, environment=None):
    return subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--python",
            sys.executable,
            "--head",
            "192.0.2.10",
            "--peer",
            "192.0.2.20",
            "--model",
            str(model),
            "--node-ip",
            "192.0.2.10",
            "--dry-run",
            *extra,
        ],
        text=True,
        capture_output=True,
        timeout=10,
        env=environment,
    )


@pytest.mark.parametrize("ip,rank", [("192.0.2.10", "0"), ("192.0.2.20", "1")])
def test_hccl_starts_native_mp_on_each_node_without_ray(model, ip, rank):
    result = invoke(
        model,
        "--transport",
        "hccl",
        "--node-ip",
        ip,
        "--interface",
        "eth1",
        "--master-port",
        "29601",
        "--layers",
        "18,18,6,6",
        "--max-num-batched-tokens",
        "1024",
        "--chat-template",
        "codellama-instruct",
    )
    assert result.returncode == 0, result.stderr
    launch = json.loads(result.stdout)
    assert launch["transport"] == "hccl"
    assert launch["ray_command"] is None
    assert launch["profile_command"] is None
    command = launch["serve_command"]
    assert command[1:5] == [
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(model),
    ]
    for flag, value in (
        ("--distributed-executor-backend", "mp"),
        ("--tensor-parallel-size", "1"),
        ("--pipeline-parallel-size", "4"),
        ("--nnodes", "2"),
        ("--node-rank", rank),
        ("--master-addr", "192.0.2.10"),
        ("--master-port", "29601"),
        ("--max-num-batched-tokens", "1024"),
    ):
        assert command[command.index(flag) + 1] == value
    assert ("--headless" in command) is (rank == "1")
    assert ("--chat-template" in command) is (rank == "0")
    assert command.count("--no-enable-prefix-caching") == 1
    assert command.count("--no-async-scheduling") == 1
    assert command.count("--enable-chunked-prefill") == 1
    assert "--max-model-len" not in command
    env = launch["environment"]
    assert env["VLLM_USE_V2_MODEL_RUNNER"] == "0"
    assert env["VLLM_PP_LAYER_PARTITION"] == "18,18,6,6"
    assert env["HCCL_IF_IP"] == ip
    assert env["TP_SOCKET_IFNAME"] == env["GLOO_SOCKET_IFNAME"] == "eth1"
    assert json.loads(env["VLLM_HETERO_PP_PLAN"]) == launch["plan"]
    assert "vllm.distributed.hetero_pp.native_worker.Native910BWorker" in command
    assert [stage["soc"] for stage in launch["plan"]["stages"]] == ["910B"] * 4


@pytest.mark.parametrize(
    "extra,message",
    [
        (("--peer-soc", "310p"), "910B"),
        (("--head-soc", "310p", "--peer-soc", "310p"), "910B"),
        (("--master-port", "8000"), "端口"),
        (("--master-port", "65536"), "端口"),
    ],
)
def test_hccl_rejects_unsupported_topology_and_ports(model, extra, message):
    result = invoke(model, "--transport", "hccl", *extra)
    assert result.returncode != 0
    assert message in result.stderr
    assert not result.stdout.strip().startswith("{")


def test_hccl_uses_balanced_layers_and_native_capacity_defaults(model):
    result = invoke(model, "--transport", "hccl")
    assert result.returncode == 0, result.stderr
    launch = json.loads(result.stdout)
    assert launch["environment"]["VLLM_PP_LAYER_PARTITION"] == "12,12,12,12"
    for flag in (
        "--max-num-batched-tokens",
        "--max-num-seqs",
        "--gpu-memory-utilization",
    ):
        assert flag not in launch["serve_command"]


@pytest.mark.parametrize(
    "scheduling,prefill",
    [
        ("--no-async-scheduling", "--enable-chunked-prefill"),
        ("--async-scheduling", "--no-enable-chunked-prefill"),
    ],
)
def test_hccl_serve_accepts_explicit_scheduling_and_chunked_prefill(
    model, scheduling, prefill
):
    result = invoke(
        model,
        "--transport",
        "hccl",
        scheduling,
        prefill,
        "--model-runner-v1",
        "--seed",
        "7",
    )
    assert result.returncode == 0, result.stderr
    launch = json.loads(result.stdout)
    command = launch["serve_command"]
    assert [arg for arg in command if arg.endswith("async-scheduling")] == [scheduling]
    assert [arg for arg in command if arg.endswith("chunked-prefill")] == [prefill]
    assert command[command.index("--seed") + 1] == "7"
    assert launch["environment"]["VLLM_USE_V2_MODEL_RUNNER"] == "0"


@pytest.mark.parametrize("ip", ["192.0.2.10", "192.0.2.20"])
def test_hccl_service_removes_inherited_gloo_profile_and_ray_state(
    launcher,
    model,
    tmp_path,
    monkeypatch,
    ip,
):
    args = launcher.argument_parser().parse_args(
        [
            "--head",
            "192.0.2.10",
            "--peer",
            "192.0.2.20",
            "--model",
            str(model),
            "--transport",
            "hccl",
            "--interface",
            "eth1",
        ]
    )
    inherited = dict(
        os.environ,
        RAY_ADDRESS="old:1234",
        VLLM_HETERO_PP_PLAN="old",
        VLLM_PP_STAGE_TRACE="old",
        VLLM_PP_TRACE_SESSION="old",
        VLLM_PP_COMPUTE_MODEL="old",
        VLLM_PP_COMPUTE_TIMING="old",
        VLLM_USE_V2_MODEL_RUNNER="1",
    )
    launch = launcher.make_launch(args, ip, sys.executable, inherited)
    calls = []

    def serve(command, env, log, timeout, port, **kwargs):
        calls.append(command)
        for name in (
            "RAY_ADDRESS",
            "VLLM_PP_STAGE_TRACE",
            "VLLM_PP_TRACE_SESSION",
            "VLLM_PP_COMPUTE_MODEL",
            "VLLM_PP_COMPUTE_TIMING",
        ):
            assert name not in env
        assert env["VLLM_USE_V2_MODEL_RUNNER"] == "0"
        assert json.loads(env["VLLM_HETERO_PP_PLAN"]) == launch["plan"]
        assert env["VLLM_PP_LAYER_PARTITION"] == "12,12,12,12"
        assert kwargs["headless"] is (ip == "192.0.2.20")
        assert kwargs["health_host"] == (
            "192.0.2.10" if ip.endswith("20") else "127.0.0.1"
        )
        return 7

    monkeypatch.setattr(launcher, "serve_foreground", serve)
    monkeypatch.setattr(launcher, "capture", lambda *a: pytest.fail("Ray launched"))
    assert (
        launcher.start_services(args, launch, inherited, tmp_path, sys.executable) == 7
    )
    assert len(calls) == 1
    assert not (tmp_path / "ray_started.json").exists()
    receipt = json.loads((tmp_path / "server_exit.json").read_text())
    assert receipt["transport"] == "hccl"
    assert receipt["model_inference_validated"] is False


@pytest.mark.parametrize(
    "head,peer", [("910b", "910b"), ("310p", "910b"), ("310p", "310p")]
)
@pytest.mark.parametrize("ip", ["192.0.2.10", "192.0.2.20"])
@pytest.mark.parametrize("profile", [False, True])
def test_configured_socs_reach_service_and_profile_plans(
    model, head, peer, ip, profile
):
    extra = ("--profile",) if profile else ()
    result = invoke(
        model, "--head-soc", head, "--peer-soc", peer, "--node-ip", ip, *extra
    )
    assert result.returncode == 0, result.stderr
    launch = json.loads(result.stdout)
    names = {"910b": "910B", "310p": "310P"}
    assert [s["soc"] for s in launch["plan"]["stages"]] == [names[head]] * 2 + [
        names[peer]
    ] * 2
    assert [s["layers"] for s in launch["plan"]["stages"]] == [12] * 4
    assert launch["plan"]["validation_mode"] == (
        "910b_only" if head == peer == "910b" else "explicit"
    )
    assert launch["environment"]["VLLM_HETERO_PP_PLAN"] == json.dumps(launch["plan"])
    if ip == "192.0.2.10":
        assert (launch["serve_command"] is not None) is not profile
        assert (launch["profile_command"] is not None) is profile
    else:
        assert launch["serve_command"] is None
        assert launch["profile_command"] is None


@pytest.mark.parametrize("total,counts", [(32, [8] * 4), (50, [13, 13, 12, 12])])
def test_homogeneous_default_partition_uses_model_layer_count(model, total, counts):
    (model / "config.json").write_text(
        json.dumps({"architectures": ["LlamaForCausalLM"], "num_hidden_layers": total})
    )
    result = invoke(model, "--peer-soc", "910b")
    assert result.returncode == 0, result.stderr
    assert [s["layers"] for s in json.loads(result.stdout)["plan"]["stages"]] == counts


def test_reverse_soc_order_preserves_explicit_uneven_layers(model):
    result = invoke(
        model, "--head-soc", "310p", "--peer-soc", "910b", "--layers", "6,6,18,18"
    )
    assert result.returncode == 0, result.stderr
    assert [s["layers"] for s in json.loads(result.stdout)["plan"]["stages"]] == [
        6,
        6,
        18,
        18,
    ]


@pytest.mark.parametrize(
    "declared,actual,accepted",
    [
        ("910b", "910B", True),
        ("910b", "310P", False),
        ("310p", "310P", True),
        ("310p", "910B", False),
    ],
)
@pytest.mark.parametrize("role", ["head", "worker"])
def test_main_checks_configured_local_soc_before_starting_ray(
    launcher, model, tmp_path, monkeypatch, declared, actual, accepted, role
):
    ip = "192.0.2.10" if role == "head" else "192.0.2.20"
    network = {"node_ip": ip, "interface": "eth0"}
    monkeypatch.setattr(launcher, "ipv4_interfaces", lambda: [])
    monkeypatch.setattr(launcher, "select_network", lambda *a, **kw: network)
    route = SimpleNamespace(connect=lambda *a: None, bind=lambda *a: None)
    monkeypatch.setattr(launcher.socket, "socket", lambda *a: nullcontext(route))
    monkeypatch.setattr(
        launcher, "discover_runtime", lambda *a: (sys.executable, {}, {"soc": actual})
    )
    calls = []

    def start_services(args, launch, *rest):
        calls.append(launch)
        return 0

    monkeypatch.setattr(launcher, "start_services", start_services)
    output = tmp_path / "launch"
    rc = launcher.main(
        [
            "--head",
            "192.0.2.10",
            "--peer",
            "192.0.2.20",
            "--node-ip",
            ip,
            "--model",
            str(model),
            "--head-soc" if role == "head" else "--peer-soc",
            declared,
            "--layers",
            "12,12,12,12",
            "--output",
            str(output),
        ]
    )
    assert rc == (0 if accepted else 1)
    assert bool(calls) is accepted
    if accepted:
        assert calls[0]["plan"]["stages"][0 if role == "head" else 2]["soc"] == actual
    else:
        assert (output / "failure.json").exists()
        assert not (output / "ray_started.json").exists()


def test_hccl_replay_rejects_a_different_checkpoint_before_start(
    launcher, model, tmp_path, monkeypatch
):
    ip = "192.0.2.10"
    monkeypatch.setattr(launcher, "ipv4_interfaces", lambda: [])
    monkeypatch.setattr(
        launcher,
        "select_network",
        lambda *a, **kw: {"node_ip": ip, "interface": "eth0"},
    )
    route = SimpleNamespace(connect=lambda *a: None, bind=lambda *a: None)
    monkeypatch.setattr(launcher.socket, "socket", lambda *a: nullcontext(route))
    monkeypatch.setattr(
        launcher, "discover_runtime", lambda *a: (sys.executable, {}, {"soc": "910B"})
    )
    monkeypatch.setattr(launcher, "capture", lambda *a: (0, "b" * 64 + "\n"))
    monkeypatch.setattr(
        launcher,
        "start_services",
        lambda *a: pytest.fail("mismatched checkpoint started"),
    )
    output = tmp_path / "replay"
    assert (
        launcher.main(
            [
                "--head",
                ip,
                "--peer",
                "192.0.2.20",
                "--node-ip",
                ip,
                "--transport",
                "hccl",
                "--model",
                str(model),
                "--output",
                str(output),
                "--expected-checkpoint-sha256",
                "a" * 64,
            ]
        )
        == 1
    )
    failure = json.loads((output / "failure.json").read_text())
    assert "checkpoint 与回测引用的模型内容不同" in failure["error"]


def test_service_uses_vllm_capacity_and_batch_defaults(model):
    result = invoke(model)
    assert result.returncode == 0, result.stderr
    command = json.loads(result.stdout)["serve_command"]
    for flag in (
        "--max-model-len",
        "--max-num-batched-tokens",
        "--max-num-seqs",
        "--gpu-memory-utilization",
    ):
        assert flag not in command
    assert "--enforce-eager" in command
    assert "--no-async-scheduling" in command
    assert command.count("--no-enable-prefix-caching") == 1
    assert command.count("--enable-chunked-prefill") == 1


def test_service_forwards_explicit_capacity_and_batch_overrides(model):
    arguments = (
        "--max-model-len",
        "2048",
        "--max-num-batched-tokens",
        "1024",
        "--max-num-seqs",
        "64",
        "--gpu-memory-utilization",
        "0.95",
    )
    result = invoke(model, *arguments)
    assert result.returncode == 0, result.stderr
    command = json.loads(result.stdout)["serve_command"]
    for flag, value in zip(arguments[::2], arguments[1::2]):
        assert command.count(flag) == 1
        assert command[command.index(flag) + 1] == value


@pytest.mark.parametrize("mode", [("--profile",), ("--profile-ttft", "48")])
@pytest.mark.parametrize("transport", ["gloo", "hccl"])
@pytest.mark.parametrize(
    "overrides",
    [
        (),
        ("--max-num-seqs", "1"),
        ("--max-num-batched-tokens", "512"),
        ("--max-num-seqs", "8", "--max-num-batched-tokens", "1024"),
    ],
)
def test_profile_resolves_the_same_arguments_as_serving(
    model, mode, transport, overrides
):
    common = ("--transport", transport, *overrides)
    live = invoke(model, *common)
    result = invoke(model, *common, *mode)
    assert live.returncode == result.returncode == 0, result.stderr
    command = json.loads(live.stdout)["serve_command"]
    settings = json.loads(result.stdout)["profile_environment"]
    assert (
        json.loads(settings["PROFILE_SERVE_ARGV"])
        == command[4 if transport == "hccl" else 3 :]
    )
    assert settings["PROFILE_MAX_MODEL_LEN"] == "512"
    assert settings["PROFILE_GPU_MEMORY_UTILIZATION"] == "0.8"


def test_profile_forwards_explicit_capacity_overrides(model):
    result = invoke(
        model,
        "--profile",
        "--max-model-len",
        "1024",
        "--max-num-batched-tokens",
        "512",
        "--max-num-seqs",
        "8",
        "--gpu-memory-utilization",
        "0.95",
    )
    assert result.returncode == 0, result.stderr
    settings = json.loads(result.stdout)["profile_environment"]
    assert settings["PROFILE_MAX_MODEL_LEN"] == "1024"
    assert settings["PROFILE_MAX_NUM_BATCHED_TOKENS"] == "512"
    assert settings["PROFILE_MAX_NUM_SEQS"] == "8"
    assert settings["PROFILE_GPU_MEMORY_UTILIZATION"] == "0.95"


@pytest.mark.parametrize(
    "extra,context", [((), None), (("--max-model-len", "2048"), "2048")]
)
def test_direct_serve_script_uses_vllm_defaults_and_forwards_overrides(
    model, tmp_path, extra, context
):
    python = tmp_path / "python"
    python.write_text(
        f"#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    python.chmod(0o700)
    plan = tmp_path / "plan.json"
    plan.write_text("{}")
    result = subprocess.run(
        ["bash", str(DIRECTORY / "serve.sh"), *extra],
        env=dict(
            os.environ,
            PATH=f"{tmp_path}:{os.environ['PATH']}",
            MODEL=str(model),
            PLAN=str(plan),
        ),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    command = json.loads(result.stdout)
    if context is None:
        assert "--max-model-len" not in command
    else:
        assert command.count("--max-model-len") == 1
        assert command[command.index("--max-model-len") + 1] == context
    for flag in (
        "--max-num-batched-tokens",
        "--max-num-seqs",
    ):
        assert flag not in command
    assert command.count("--no-enable-prefix-caching") == 1
    assert command.count("--enable-chunked-prefill") == 1


@pytest.mark.parametrize("ip,role", [("192.0.2.10", "head"), ("192.0.2.20", "worker")])
def test_same_script_plans_both_roles_without_starting_ray_or_loading_npu(
    model, ip, role
):
    result = invoke(model, "--node-ip", ip)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["role"] == role
    assert not (model.parent / "output").exists()
    stages = plan["plan"]["stages"]
    assert [stage["layers"] for stage in stages] == [18, 18, 6, 6]
    assert [stage["soc"] for stage in stages] == ["910B", "910B", "310P", "310P"]
    ray = plan["ray_command"]
    assert ray[1:5] == ["-m", "ray.scripts.scripts", "start", "--num-cpus=4"]
    assert '--resources={"NPU":2}' in ray
    assert "--min-worker-port=0" in ray
    assert "--max-worker-port=0" in ray
    if role == "head":
        assert "--head" in ray
        serve = plan["serve_command"]
        assert serve[1:3] == ["-m", "vllm.distributed.hetero_pp.serve"]
        assert serve[serve.index("--model") + 1] == str(model)
        assert "--no-async-scheduling" in serve
        assert "--distributed-executor-backend" not in serve
        assert "--nnodes" not in serve
    else:
        assert "--address=192.0.2.10:16379" in ray
        assert plan["serve_command"] is None


@pytest.mark.parametrize(
    "extra",
    [
        ("--layers", "18,18,6"),
        ("--layers", "18,18,6,0"),
        ("--layers", "18,18,6,5"),
        ("--head-soc", "guess"),
        ("--peer-soc", "guess"),
        ("--head", "192.0.2.20"),
        ("--node-ip", "192.0.2.99"),
        ("--ray-port", "8000"),
        ("--startup-timeout", "nan"),
        ("--max-num-seqs", "0"),
        ("--max-num-batched-tokens", "0"),
        ("--max-model-len", "0"),
        ("--gpu-memory-utilization", "1"),
        ("--gpu-memory-utilization", "nan"),
    ],
)
def test_invalid_configuration_is_rejected_before_launch(model, extra):
    result = invoke(model, *extra)
    assert result.returncode != 0
    assert not result.stdout.strip().startswith("{")


def test_dry_run_keeps_visibility_and_does_not_expose_other_environment(model):
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="0,1", PRIVATE_TEST_SECRET="hide")
    result = invoke(model, environment=env)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["environment"]["ASCEND_RT_VISIBLE_DEVICES"] == "0,1"
    assert "PRIVATE_TEST_SECRET" not in result.stdout
    assert plan["environment"]["VLLM_USE_V2_MODEL_RUNNER"] == "0"


def test_builtin_chat_template_is_forwarded_only_to_head_api(model):
    result = invoke(model, "--chat-template", "codellama-instruct")
    assert result.returncode == 0, result.stderr
    command = json.loads(result.stdout)["serve_command"]
    template = Path(command[command.index("--chat-template") + 1])
    assert template == DIRECTORY / "codellama_instruct.jinja"
    assert template.is_file()
    worker = invoke(
        model, "--node-ip", "192.0.2.20", "--chat-template", "/only/on/head.jinja"
    )
    assert worker.returncode == 0, worker.stderr
    assert json.loads(worker.stdout)["serve_command"] is None


def test_explicit_chat_template_with_spaces_and_existing_default(model, tmp_path):
    template = tmp_path / "custom chat.jinja"
    template.write_text("{{ messages[0]['content'] }}")
    result = invoke(model, "--chat-template", str(template))
    assert result.returncode == 0, result.stderr
    command = json.loads(result.stdout)["serve_command"]
    assert command[command.index("--chat-template") + 1] == str(template)
    default = invoke(model)
    assert "--chat-template" not in json.loads(default.stdout)["serve_command"]


@pytest.mark.parametrize("contents", [None, "  \n"])
def test_missing_or_empty_template_is_rejected_before_start(model, tmp_path, contents):
    template = tmp_path / "invalid.jinja"
    if contents is not None:
        template.write_text(contents)
    result = invoke(model, "--chat-template", str(template))
    assert result.returncode != 0
    assert "模板" in result.stderr
    assert not result.stdout.strip().startswith("{")


@pytest.fixture
def launcher(monkeypatch):
    monkeypatch.syspath_prepend(str(DIRECTORY))
    source = DIRECTORY / "start_hetero_pp.py"
    spec = importlib.util.spec_from_file_location("start_launcher_test", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("head_port", [16379, 16389])
def test_ray_head_port_does_not_overlap_reserved_worker_ports(
    launcher, model, head_port
):
    # Exercise Ray's real configuration checker without starting any Ray process.
    parameter = pytest.importorskip("ray._private.parameter")
    args = launcher.argument_parser().parse_args(
        [
            "--head",
            "192.0.2.10",
            "--peer",
            "192.0.2.20",
            "--model",
            str(model),
            "--ray-port",
            str(head_port),
        ]
    )
    command = launcher.make_launch(args, args.head, sys.executable, {})["ray_command"]
    ports = dict(
        item[2:].split("=", 1)
        for item in command
        if item.startswith("--") and "=" in item
    )
    params = parameter.RayParams(
        gcs_server_port=int(ports["port"]),
        min_worker_port=int(ports.get("min-worker-port", "10002")),
        max_worker_port=int(ports.get("max-worker-port", "19999")),
    )
    params.update_pre_selected_port()


def test_automatic_role_rejects_unrelated_machine_and_wrong_interface(launcher):
    interfaces = {"eth0": ["192.0.2.20"], "eth1": ["10.0.0.2"]}
    actual = launcher.select_network(
        "192.0.2.10", "192.0.2.20", interfaces, "192.0.2.20"
    )
    assert actual["node_ip"] == "192.0.2.20"
    assert actual["interface"] == "eth0"
    with pytest.raises(ValueError):
        launcher.select_network(
            "192.0.2.10", "192.0.2.20", interfaces, "10.0.0.2", "eth1"
        )


def test_failed_ray_start_never_starts_model_or_reports_joined(
    launcher, model, tmp_path, monkeypatch
):
    args = launcher.argument_parser().parse_args(
        [
            "--head",
            "192.0.2.10",
            "--peer",
            "192.0.2.20",
            "--model",
            str(model),
        ]
    )
    launch = launcher.make_launch(args, "192.0.2.10", sys.executable, {})
    monkeypatch.setattr(
        launcher, "capture", lambda *a, **kw: (7, "existing Ray instance")
    )
    with pytest.raises(RuntimeError, match="Ray"):
        launcher.start_services(args, launch, {}, tmp_path, sys.executable)
    assert not (tmp_path / "ray_started.json").exists()
    assert not (tmp_path / "server_exit.json").exists()
    assert "existing Ray instance" in (tmp_path / "ray_start.log").read_text()


def test_worker_join_is_not_reported_as_model_validation(
    launcher, model, tmp_path, monkeypatch
):
    args = launcher.argument_parser().parse_args(
        [
            "--head",
            "192.0.2.10",
            "--peer",
            "192.0.2.20",
            "--model",
            str(model),
        ]
    )
    launch = launcher.make_launch(args, "192.0.2.20", sys.executable, {})
    monkeypatch.setattr(launcher, "capture", lambda *a, **kw: (0, "Ray started"))
    assert launcher.start_services(args, launch, {}, tmp_path, sys.executable) == 0
    receipt = json.loads((tmp_path / "ray_started.json").read_text())
    assert receipt["role"] == "worker"
    assert receipt["model_inference_validated"] is False
    assert not (tmp_path / "complete.json").exists()


def test_cluster_failure_prevents_head_model_launch(
    launcher, model, tmp_path, monkeypatch
):
    args = launcher.argument_parser().parse_args(
        [
            "--head",
            "192.0.2.10",
            "--peer",
            "192.0.2.20",
            "--model",
            str(model),
        ]
    )
    launch = launcher.make_launch(args, "192.0.2.10", sys.executable, {})
    responses = iter([(0, "Ray started"), (1, "peer missing")])
    monkeypatch.setattr(launcher, "capture", lambda *a, **kw: next(responses))
    with pytest.raises(RuntimeError, match="Ray"):
        launcher.start_services(args, launch, {}, tmp_path, sys.executable)
    assert not (tmp_path / "server_exit.json").exists()
    assert "peer missing" in (tmp_path / "cluster_wait.log").read_text()


@pytest.mark.parametrize("ip", ["192.0.2.10", "192.0.2.20"])
def test_profile_mode_plans_ray_and_head_profile_instead_of_api(model, tmp_path, ip):
    shared = tmp_path / "shared"
    shared.mkdir()
    result = invoke(
        model,
        "--node-ip",
        ip,
        "--profile",
        "--trace-root",
        str(shared),
        "--gpu-memory-utilization",
        "0.7",
        "--max-num-seqs",
        "8",
    )
    assert result.returncode == 0, result.stderr
    launch = json.loads(result.stdout)
    assert launch["serve_command"] is None
    if ip == "192.0.2.10":
        assert launch["profile_command"] == [
            "bash",
            str(DIRECTORY / "profile_edgeshard.sh"),
        ]
        assert launch["profile_environment"]["PROFILE_GPU_MEMORY_UTILIZATION"] == "0.7"
        assert launch["profile_environment"]["PROFILE_MAX_NUM_SEQS"] == "8"
        assert launch["profile_environment"]["TRACE_ROOT"] == str(shared)
    else:
        assert launch["profile_command"] is None


def test_profile_uses_default_local_directory(model):
    result = invoke(model, "--profile")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["profile_environment"]["TRACE_ROOT"].endswith(
        "/vllm_hetero_pp_logs/profiles"
    )


def test_fixed_kv_configuration_is_replayed_in_normal_service(model):
    result = invoke(model, "--block-size", "128", "--num-gpu-blocks-override", "64")
    assert result.returncode == 0, result.stderr
    command = json.loads(result.stdout)["serve_command"]
    assert command[command.index("--block-size") + 1] == "128"
    assert command[command.index("--num-gpu-blocks-override") + 1] == "64"


@pytest.mark.parametrize("profile_exit", [0, 7])
def test_profile_head_runs_after_cluster_ready_without_serving(
    launcher,
    model,
    tmp_path,
    monkeypatch,
    profile_exit,
):
    args = launcher.argument_parser().parse_args(
        [
            "--head",
            "192.0.2.10",
            "--peer",
            "192.0.2.20",
            "--model",
            str(model),
            "--profile",
            "--trace-root",
            str(tmp_path),
        ]
    )
    launch = launcher.make_launch(args, args.head, sys.executable, {})
    calls = []

    def capture(command, env, timeout):
        calls.append("ray" if "start" in command else "cluster/storage")
        return 0, "ready"

    def profile(command, env, log, timeout):
        assert len(calls) == 2
        calls.append("profile")
        assert env["PLAN"] == str(tmp_path / "plan.json")
        assert env["PY"] == sys.executable
        return profile_exit

    monkeypatch.setattr(launcher, "capture", capture)
    monkeypatch.setattr(launcher, "profile_foreground", profile)
    monkeypatch.setattr(
        launcher, "serve_foreground", lambda *a: pytest.fail("API started")
    )
    assert (
        launcher.start_services(args, launch, {}, tmp_path, sys.executable)
        == profile_exit
    )
    assert calls == ["ray", "cluster/storage", "profile"]
    receipt = json.loads((tmp_path / "profile_exit.json").read_text())
    assert receipt["profile_and_planning_completed"] is (profile_exit == 0)
    assert receipt["measured_performance_improvement"] is False


def test_profile_foreground_preserves_failure_and_output(launcher, tmp_path):
    log = tmp_path / "profile.log"
    rc = launcher.profile_foreground(
        [sys.executable, "-c", "print('profile table'); raise SystemExit(7)"],
        os.environ.copy(),
        log,
        5,
    )
    assert rc == 7
    assert "profile table" in log.read_text()


def test_profile_foreground_timeout_stops_owned_child(launcher, tmp_path):
    pidfile = tmp_path / "pid"
    program = (
        "import os, time; from pathlib import Path; "
        f"Path({str(pidfile)!r}).write_text(str(os.getpid())); time.sleep(60)"
    )
    with pytest.raises(TimeoutError, match="profiling"):
        launcher.profile_foreground(
            [sys.executable, "-c", program], os.environ.copy(), tmp_path / "log", 0.5
        )
    with pytest.raises(ProcessLookupError):
        os.kill(int(pidfile.read_text()), 0)


def test_api_failure_keeps_real_exit_status_and_log(launcher, tmp_path):
    log = tmp_path / "api.log"
    command = [sys.executable, "-c", "print('model load failed'); raise SystemExit(7)"]
    assert launcher.serve_foreground(command, dict(os.environ), log, 5, 1) == 7
    assert "model load failed" in log.read_text()
    assert not (tmp_path / "api_ready.json").exists()


def test_api_exiting_zero_before_health_is_not_ready(launcher, tmp_path):
    with pytest.raises(RuntimeError, match="API"):
        launcher.serve_foreground(
            [sys.executable, "-c", "print('no server')"],
            dict(os.environ),
            tmp_path / "api.log",
            5,
            1,
        )
    assert not (tmp_path / "api_ready.json").exists()


def test_api_startup_timeout_stops_only_the_child(launcher, tmp_path):
    with pytest.raises(TimeoutError):
        launcher.serve_foreground(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            dict(os.environ),
            tmp_path / "api.log",
            0,
            1,
        )
    assert not (tmp_path / "api_ready.json").exists()


def test_overlap_mode_runs_verifier_and_shuts_down_api(launcher, tmp_path):
    with socket.socket() as selection:
        selection.bind(("127.0.0.1", 0))
        port = selection.getsockname()[1]
    code = """
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        if self.path == '/v1/completions':
            self.rfile.read(int(self.headers['Content-Length']))
        self.send_response(200)
        self.end_headers()
        if self.path == '/v1/completions':
            self.wfile.write(json.dumps(dict(
                choices=[dict(index=i, token_ids=[i] * 8) for i in range(4)],
                usage={'completion_tokens': 32},
            )).encode())

with HTTPServer(('127.0.0.1', int(sys.argv[1])), Handler) as server:
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('verification API stopped', flush=True)
"""
    log = tmp_path / "api.log"
    rc = launcher.serve_foreground(
        [sys.executable, "-c", code, str(port)],
        dict(os.environ),
        log,
        5,
        port,
        verify_overlap=True,
    )
    receipt = json.loads((tmp_path / "overlap_verification.json").read_text())
    exit_receipt = json.loads((tmp_path / "server_exit.json").read_text())
    assert rc == 2 and exit_receipt["returncode"] == 0
    assert receipt["status"] == "inconclusive" and receipt["token_ids_matched"]
    assert "POST /start_profile" in log.read_text()
    assert "POST /stop_profile" in log.read_text()
    assert "verification API stopped" in log.read_text()


@pytest.mark.parametrize("headless", [False, True])
def test_real_health_response_is_not_reported_as_inference_validation(
    launcher, tmp_path, headless
):
    with socket.socket() as selection:
        selection.bind(("127.0.0.1", 0))
        port = selection.getsockname()[1]
    code = """
import sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == '/health' else 404)
        self.end_headers()
server = HTTPServer(('127.0.0.1', int(sys.argv[1])), Handler)
server.timeout = 5
server.handle_request()
server.server_close()
time.sleep(0.1)
"""
    rc = launcher.serve_foreground(
        [sys.executable, "-c", code, str(port)],
        dict(os.environ),
        tmp_path / "api.log",
        5,
        port,
        health_host="127.0.0.1",
        headless=headless,
    )
    assert rc == 0
    filename = "head_api_ready.json" if headless else "api_ready.json"
    receipt = json.loads((tmp_path / filename).read_text())
    assert receipt["health_http_status"] == 200
    assert receipt["model_inference_validated"] is False
    assert not (tmp_path / "complete.json").exists()


def test_rebatch_launcher_supplies_rank_policy_only_for_native_paged_serving(model):
    options = (
        "--stage-rebatch",
        "--rebatch-max-reqs",
        "2",
        "--rebatch-hold-ms",
        "25",
        "--rebatch-policy",
        "lookahead",
    )
    assert invoke(model, "--rebatch-policy", "lookahead").returncode != 0
    assert invoke(model, *options).returncode != 0
    result = invoke(
        model,
        "--transport",
        "hccl",
        "--kv-ssd-dir",
        "/tmp/stage-kv",
        "--kv-resident-blocks",
        "2,5,3,4",
        "--kv-read-mib-s",
        "128,64,96,48",
        *options,
    )
    assert result.returncode == 0, result.stderr
    env = json.loads(result.stdout)["environment"]
    assert env["HETERO_PP_STAGE_REBATCH"] == "1"
    assert env["HETERO_PP_REBATCH_MAX_REQS"] == "2"
    assert env["HETERO_PP_REBATCH_POLICY"] == "lookahead"
    assert float(env["HETERO_PP_REBATCH_HOLD_MS"]) == 25


def test_ssd_write_rate_and_quota_without_compute_profile(model):
    common = (
        "--transport",
        "hccl",
        "--kv-ssd-dir",
        "/tmp/stage-kv",
        "--kv-resident-blocks",
        "269,1920,467,269",
        "--kv-read-mib-s",
        "512,3072,256,1024",
    )
    result = invoke(
        model,
        *common,
        "--kv-write-mib-s",
        "384,4096,160,768",
        "--kv-spill-quota-gib",
        "8",
    )
    assert result.returncode == 0, result.stderr
    env = json.loads(result.stdout)["environment"]
    assert env["HETERO_PP_SSD_WRITE_MIB_S"] == "384,4096,160,768"
    assert env["HETERO_PP_SSD_QUOTA_BYTES"] == str(8 * 2**30)
    assert invoke(model, *common, "--kv-write-mib-s", "384,4096").returncode != 0
    assert invoke(model, *common, "--kv-spill-quota-gib", "0").returncode != 0
