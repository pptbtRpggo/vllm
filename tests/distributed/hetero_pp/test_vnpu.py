# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise virtual PP stages without allocating any Ascend resources."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from vllm.distributed.hetero_pp import vnpu
from vllm.distributed.hetero_pp.config import PipelinePlan
from vllm.distributed.pp_layer_cost import _mean_layer_ms

ROOT = Path(__file__).resolve().parents[3]
DIR = ROOT / "examples/online_serving/hetero_pp"


def host(tmp_path, *args, local="10.0.0.1"):
    ip = tmp_path / "ip"
    ip.write_text(f'#!/bin/bash\necho "2: eth0 inet {local}/24"\n')
    ip.chmod(0o700)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen2VLForConditionalGeneration"],
                "text_config": {"num_hidden_layers": 28},
            }
        )
    )
    return subprocess.run(
        [
            "bash",
            str(DIR / "start_hetero_pp_docker.sh"),
            "--model",
            str(tmp_path),
            "--interface",
            "eth0",
            "--dry-run",
            *args,
        ],
        env={"PATH": f"{tmp_path}:{os.environ['PATH']}", "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=10,
    )


def launch(result, virtual=True, qwen=True):
    assert result.returncode == 0, result.stderr
    cmd = shlex.split(result.stdout)
    start = cmd.index("hetero-pp") + 1
    mount = next(arg for arg in cmd if ",dst=/workspace/model," in arg)
    model = mount.split(",src=")[1].split(",dst=")[0]
    if not qwen:
        (Path(model) / "config.json").write_text(
            json.dumps({"architectures": ["LlamaForCausalLM"], "num_hidden_layers": 48})
        )
    run = subprocess.run(
        [
            sys.executable,
            "-B",
            "-S",
            str(DIR / "start_hetero_pp.py"),
            *cmd[start:],
            "--model",
            model,
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert run.returncode == 0, run.stderr
    data = json.loads(run.stdout)
    plan = PipelinePlan.from_dict(data["plan"], 28 if qwen else 48)
    assert plan.has_vnpu is virtual and data["transport"] == "gloo"
    return cmd, data, plan


@pytest.mark.parametrize("managed", [False, True])
def test_docker_pp2_to_profile(tmp_path, managed):
    create = ["--create-vnpus"] if managed else ["--vnpu-ids", "148,164"]
    cmd, data, plan = launch(
        host(
            tmp_path,
            "--pp-size",
            "2",
            "--devices",
            "3,4",
            "--vnpu-fractions",
            "1/2,1/4",
            *create,
            "--profile",
            "--simulate-hbm-bandwidth",
            "1200,1000,800",
        )
    )
    assert "/dev/vdavinci148:/dev/davinci0" in cmd
    assert "/dev/vdavinci164:/dev/davinci1" in cmd
    assert "/dev/davinci3" not in cmd and "--npu-core-fractions" not in cmd
    assert plan.partition == "14,14" and plan.validation_mode == "gloo_pp2"
    assert [s.vnpu_fraction for s in plan.stages] == ["1/2", "1/4"]
    assert [s.hbm_gbps for s in plan.stages] == [(1200, 1000), (1200, 800)]
    assert data["profile_environment"]["PROFILE_VNPU"] == "1"
    assert "--language-model-only" in data["profile_environment"]["PROFILE_SERVE_ARGV"]


@pytest.mark.parametrize("pp", [2, 4])
def test_multinode_virtual_slots(tmp_path, pp):
    full = "1" if pp == 2 else "1,1"
    virtual = "1/4" if pp == 2 else "1/2,1/4"
    args = [
        "--head",
        "10.0.0.1",
        "--peer",
        "10.0.0.2",
        "--pp-size",
        str(pp),
        "--vnpu-fractions",
        full + "," + virtual,
        "--devices",
        "3" if pp == 2 else "3,4",
        "--create-vnpus",
    ]
    head, data, plan = launch(host(tmp_path, *args))
    peer, other, remote = launch(host(tmp_path, *args, local="10.0.0.2"))
    assert data["role"] == "head" and other["role"] == "worker"
    assert remote == plan and not any(s.hbm_gbps for s in plan.stages)
    assert "/dev/davinci3" in head and "/dev/vdavinci148:/dev/davinci0" in peer
    assert "--language-model-only" in data["serve_command"]


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--vnpu-ids", "148,148"],
        ["--vnpu-ids", "148"],
        ["--create-vnpus", "--npu-core-fractions", "1/7,1/14"],
        ["--create-vnpus", "--transport", "hccl"],
        ["--create-vnpus", "--simulate-hbm-bandwidth", "1000,900,0"],
        ["--create-vnpus", "--vnpu-ids", "148,164"],
    ],
)
def test_fail_closed(tmp_path, extra):
    assert (
        host(
            tmp_path,
            "--pp-size",
            "2",
            "--vnpu-fractions",
            "1/2,1/4",
            "--devices",
            "3,4",
            *extra,
        ).returncode
        != 0
    )


def test_actor_capacity_and_quota(monkeypatch):
    rt = NS(get_device=lambda: (0, 0), get_device_res_limit=lambda d, k: (5, 0))
    monkeypatch.setitem(sys.modules, "acl", NS(rt=rt))
    vnpu.check_capacity("1/4", 15 * 2**30)
    vnpu.check_capacity("1/2", 15 * 2**30)
    vnpu.check_capacity("1/2", 30 * 2**30)
    with pytest.raises(RuntimeError):
        vnpu.check_capacity("1/2", 60 * 2**30)
    assert vnpu.read_cores("1/4") == 5
    with pytest.raises(RuntimeError):
        vnpu.check_capacity("1/4", 32 * 2**30)
    with pytest.raises(RuntimeError):
        vnpu.read_cores("1/2")


def test_measured_delay_included_exactly_once(monkeypatch):
    param = NS(numel=lambda: 500_000_000, element_size=lambda: 2)
    block = NS(parameters=lambda: [param])
    model = NS(layers=[None, block, block])
    delay = vnpu.HBMDelay.for_decoder(
        model, (1, 3), NS(hbm_gbps=(1000, 800), vnpu_fraction="1/2")
    )
    assert delay.decoder_bytes == 2_000_000_000
    assert delay.target_seconds(1) == pytest.approx(0.0015)
    assert not delay.target_seconds(0) and not delay.target_seconds(187)
    assert not vnpu.HBMDelay(1_000_000, 500, 400).target_seconds(1)
    calls = []
    monkeypatch.setitem(
        sys.modules, "torch", NS(npu=NS(synchronize=lambda: calls.append("sync")))
    )
    ticks = iter([1.0, 1.002])
    monkeypatch.setattr(
        vnpu, "time", NS(perf_counter=lambda: next(ticks), sleep=calls.append)
    )
    stats = delay.apply(32)
    assert calls == ["sync", pytest.approx(0.0015)]
    assert stats["hbm_wait_ms"] == pytest.approx(2)
    assert _mean_layer_ms(
        {"layer_compute_ms": {"1": 2, "2": 4}, **stats}
    ) == pytest.approx(4)
    assert _mean_layer_ms({"layer_compute_ms": {"1": 2, "2": 4}}) == 3


def test_template_verification_and_failed_second_create(tmp_path):
    # Bash doubles replace only device access, never invoke Docker or npu-smi.
    script = r"""
set -euo pipefail
source "$1"
die(){ echo "$*" >&2; exit 2; }
vnpu_idle(){ return 0; }
stat(){ echo original; }
sleep(){ :; }
vnpu_smi(){
  echo "$*" >> "$DIR/actions"
  case "$*" in
    *create-vnpu*148) echo 'Status : OK' ;;
    *create-vnpu*164) return 1 ;;
    *destroy-vnpu*148) touch "$DIR/removed" ;;
    *info-vnpu*)
       if [[ -e "$DIR/removed" ]]; then echo '| Total number of vnpu: 0 |'
       else echo '| 148 | 0 | 000000000000 | 0 | vir10_3c_32g |'; fi ;;
  esac
}
vnpu_owned=0
trap vnpu_cleanup EXIT
vnpu_create_one 3 148 vir10_3c_32g
vnpu_create_one 4 164 vir05_1c_16g
"""
    res = subprocess.run(
        ["bash", "-c", script, "bash", str(DIR / "vnpu.sh")],
        env=dict(os.environ, DIR=str(tmp_path)),
        text=True,
        capture_output=True,
    )
    assert res.returncode == 2, res.stderr
    actions = (tmp_path / "actions").read_text().splitlines()
    assert [a for a in actions if "destroy-vnpu" in a] == [
        "set -t destroy-vnpu -i 3 -c 0 -v 148"
    ]


@pytest.mark.parametrize(
    "state,template,accepted",
    [(0, "vir10_3c_32g", True), (1, "vir10_3c_32g", False), (0, "vir05_1c_16g", False)],
)
@pytest.mark.parametrize("memory", ["", " 32512 |"])
def test_cleanup_requires_exact_idle_instance(state, template, accepted, memory):
    rows = (
        f"| 148 | 0 | 000000000000 | {state} | {template} |{memory}\n"
        "| 149 | 0 | 000000000000 | 0 | vir10_3c_32g |\n"
    )
    proc = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1"; vnpu_matches 148 vir10_3c_32g',
            "bash",
            str(DIR / "vnpu.sh"),
        ],
        text=True,
        input=rows,
        capture_output=True,
    )
    assert (proc.returncode == 0) == accepted


@pytest.mark.parametrize(
    "usage,idle",
    [
        ("3400 / 65536", True),
        ("53211/ 65536", False),
        ("5800 / 65536", False),
        ("0 / 32768", False),
    ],
)
def test_only_idle_physical_cards(usage, idle):
    script = """
source "$1"
vnpu_smi() {
  if [[ $# == 1 ]]; then cat; else echo '| Total number of vnpu: 0 |'; fi
}
vnpu_idle 3
"""
    info = (
        "| 3    910B4-1    | OK   | 95.2      43      0    / 0 |\n"
        f"| 0             | 0000:82:00.0  | 0     0   / 0     {usage} |\n"
        "| No running processes found in NPU 3     |\n"
    )
    proc = subprocess.run(
        ["bash", "-c", script, "bash", str(DIR / "vnpu.sh")],
        text=True,
        input=info,
        capture_output=True,
    )
    assert (proc.returncode == 0) == idle


def test_vnpu_middle_profile(tmp_path):
    args = [
        "--head",
        "10.0.0.1",
        "--middle",
        "10.0.0.2",
        "--peer",
        "10.0.0.3",
        "--head-soc",
        "910b",
        "--middle-soc",
        "910b",
        "--peer-soc",
        "310p",
        "--pp-size",
        "3",
        "--transport",
        "gloo",
        "--vnpu-fractions",
        "1,1/2,1",
        "--layers",
        "10,9,9",
        "--devices",
        "5",
        "--create-vnpus",
        "--simulate-hbm-bandwidth",
        "1233.8,1118.1,801.8",
        "--profile",
    ]
    for last in (1, 2, 3):
        cmd, data, plan = launch(host(tmp_path, *args, local=f"10.0.0.{last}"))
        assert [s.vnpu_fraction for s in plan.stages] == ["1", "1/2", "1"]
        assert [s.soc for s in plan.stages] == ["910B", "910B", "310P"]
        assert ("/dev/vdavinci180:/dev/davinci0" in cmd) == (last == 2)
        assert ("/dev/davinci5" in cmd) == (last != 2)
    for key, value in (("--vnpu-fractions", "1,1,1/2"), ("--middle-soc", "310p")):
        bad = list(args)
        bad[bad.index(key) + 1] = value
        assert host(tmp_path, *bad).returncode != 0


@pytest.mark.parametrize("profile", [False, True])
def test_gloo_physical_quota_and_delay(tmp_path, profile):
    args = [
        "--head", "10.0.0.1", "--peer", "10.0.0.2", "--pp-size", "4",
        "--head-soc", "910b", "--peer-soc", "910b",
        "--transport", "gloo", "--devices", "2,5",
        "--simulate-hbm-bandwidth", "1233.8,1233.8,1233.8",
    ]
    for invalid in ("1,1,1,1", "1,1,1/3,1/4"):
        assert host(tmp_path, *args, "--npu-core-fractions", invalid).returncode
    args += ["--npu-core-fractions", "1,1,1/2,1/4"]
    if profile:
        args += ["--profile", "--profile-mixed"]
    plans = []
    for ip in ("10.0.0.1", "10.0.0.2"):
        cmd, data, plan = launch(host(tmp_path, *args, local=ip), virtual=False, qwen=False)
        assert "/dev/davinci2" in cmd and "/dev/davinci5" in cmd
        assert "vdavinci" not in str(cmd) and not plan.has_vnpu
        assert [s.npu_core_fraction for s in plan.stages] == ["1", "1", "1/2", "1/4"]
        assert all(s.hbm_gbps is None for s in plan.stages[:2])
        if profile and data["role"] == "head":
            assert "PROFILE_VNPU" not in data["profile_environment"]
            assert data["profile_environment"]["PROFILE_MIXED"] == "1"
        plans.append(plan)
    assert plans[0] == plans[1]
    param = NS(numel=lambda: 500_000_000, element_size=lambda: 2)
    model = NS(layers=[NS(parameters=lambda: [param])])
    for i, div in [(2, 2), (3, 4)]:
        delay = vnpu.HBMDelay.for_decoder(model, (0, 1), plan.stages[i])
        assert delay.target_gbps == pytest.approx(1233.8 / div)
        assert delay.target_seconds(186) == pytest.approx((div - 1) / 1233.8)
        assert delay.target_seconds(187) == 0


@pytest.mark.parametrize("topology", ["local", "pair", "triple"])
def test_physical_qwen_gloo(tmp_path, topology):
    triple = topology == "triple"
    quota = "1,1/2,1" if triple else "1/2,1/4"
    args = [
        "--transport", "gloo", "--devices", "2,5" if topology == "local" else "2",
        "--pp-size", "3" if triple else "2",
        "--npu-core-fractions", quota,
        "--simulate-hbm-bandwidth", "1233.8,1233.8,1233.8",
        "--profile", "--profile-mixed", "--profile-mixed-chunk", "0",
    ]
    if topology != "local":
        args += ["--head", "10.0.0.1", "--peer", "10.0.0.2"]
    if triple:
        args += ["--head-soc", "910b", "--middle", "10.0.0.3", "--peer-soc", "310p"]
    for i in range(1, {"local": 2, "pair": 3, "triple": 4}[topology]):
        result = host(tmp_path, *args, local=f"10.0.0.{i}")
        cmd, data, plan = launch(result, virtual=False)
        assert "vdavinci" not in str(cmd) and not plan.has_vnpu
        assert plan.allows_qwen_vl_text
        assert [s.npu_core_fraction for s in plan.stages] == quota.split(",")
        assert [bool(s.hbm_gbps) for s in plan.stages] == (
            [False, True, False] if triple else [True, True]
        )
        if i == 1:
            env = data["profile_environment"]
            assert env.get("PROFILE_VNPU") is None
            assert env["PROFILE_LANGUAGE_ONLY"] == "1"
            assert "--language-model-only" in env["PROFILE_SERVE_ARGV"]
            assert env["PROFILE_MIXED_CHUNK"] == "0"


def test_hybrid_pp4_uses_one_virtual_device_and_one_full_card(tmp_path):
    args = [
        "--head", "10.0.0.1", "--peer", "10.0.0.2", "--pp-size", "4",
        "--head-soc", "910b", "--peer-soc", "910b", "--transport", "gloo",
        "--devices", "2,5", "--layers", "12,12,12,12",
        "--vnpu-fractions", "1,1,1/2,1", "--npu-core-fractions", "1,1,1,1/4",
        "--simulate-hbm-bandwidth", "1233.8,1118.1,1233.8",
        "--profile", "--profile-mixed",
    ]
    for ip in ("10.0.0.1", "10.0.0.2"):
        cmd, data, plan = launch(
            host(tmp_path, *args, "--create-vnpus", local=ip), qwen=False
        )
        assert [s.layers for s in plan.stages] == [12] * 4
        assert [s.vnpu_fraction for s in plan.stages] == ["1", "1", "1/2", "1"]
        assert [s.npu_core_fraction for s in plan.stages] == ["1", "1", "1", "1/4"]
        assert [s.hbm_gbps for s in plan.stages] == [
            None, None, (1233.8, 1118.1), (1233.8, 1233.8),
        ]
        if ip.endswith(".1"):
            assert "/dev/davinci2" in cmd and "/dev/davinci5" in cmd
            assert "vdavinci" not in str(cmd)
            assert data["profile_environment"]["PROFILE_MIXED"] == "1"
            head = plan
        else:
            assert head == plan
            assert "/dev/vdavinci132:/dev/davinci0" in cmd
            assert "/dev/davinci5:/dev/davinci1" in cmd
            assert "/dev/davinci2" not in cmd and str(cmd).count("vdavinci") == 1
    for name, value in (
        ("--devices", "2,2"), ("--transport", "hccl"),
        ("--npu-core-fractions", "1,1,1/2,1/4"),
        ("--vnpu-fractions", "1,1,1/2,1/4"),
    ):
        bad = list(args)
        bad[bad.index(name)+1] = value
        assert host(tmp_path, *bad, "--create-vnpus", local="10.0.0.2").returncode
    data["plan"]["stages"][2]["npu_core_fraction"] = "1/2"
    with pytest.raises(ValueError):
        PipelinePlan.from_dict(data["plan"], 48)


def test_hybrid_order_uses_device_capacity():
    full = (65452113920, 20)
    half = (30 * 2**30, 10)
    assert vnpu.hybrid_order([full, half]) == (1, 0)
    assert vnpu.hybrid_order([half, full]) == (0, 1)
    for bad in (
        [full, full],
        [half, half],
        [full, (15 * 2**30, 10)],
        [full, (30 * 2**30, 5)],
        [half, (60 * 2**30, 10)],
        [half],
    ):
        with pytest.raises(RuntimeError, match="expected one"):
            vnpu.hybrid_order(bad)
