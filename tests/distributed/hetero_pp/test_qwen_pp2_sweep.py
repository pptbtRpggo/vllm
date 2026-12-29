# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import csv
import errno
import importlib.util
import json
import socket
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "examples/online_serving/hetero_pp/sweep_qwen_pp2.py"
)


@pytest.fixture
def sweep():
    assert SCRIPT.is_file(), "missing two-node Qwen PP2 sweep entrypoint"
    spec = importlib.util.spec_from_file_location("qwen_sweep", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_next_cut_reuses_closed_master_port_but_rejects_listener(sweep):
    head = "127.0.0.1"
    with socket.create_server((head, 0)) as master:
        port = master.getsockname()[1]
        with socket.socket() as api:
            api.bind((head, 0))
            api_port = api.getsockname()[1]
        args = SimpleNamespace(
            head=head, master_port=port, api_port=api_port, startup_timeout=0
        )
        with pytest.raises(RuntimeError, match=str(port)):
            sweep.wait_for_ports(args)
        with socket.create_connection((head, port), timeout=2) as client:
            connection, _ = master.accept()
            connection.close()
            assert client.recv(1) == b""
    sweep.wait_for_ports(args)


def report(directory, concurrency, *, legacy=False, failures=0):
    directory.mkdir(parents=True)
    summary = {
        "Number of concurrency" if legacy else "Concurrency": concurrency,
        "Total requests": 150,
        "Succeed requests": 150 - failures,
        "Failed requests": failures,
        "Average time to first token (s)" if legacy else "Avg TTFT (ms)": (
            0.25 if legacy else 250
        ),
    }
    (directory / "benchmark_summary.json").write_text(json.dumps(summary))
    rows = [
        {"Percentiles": q, ("TTFT (s)" if legacy else "TTFT (ms)"): ms / scale}
        for q, ms in [("50%", 200), ("90%", 300), ("99%", 450)]
        for scale in [1000 if legacy else 1]
    ]
    (directory / "benchmark_percentile.json").write_text(json.dumps(rows))
    return directory


def test_all_27_ordered_splits_preserve_each_missing_concurrency(sweep):
    skipped = sweep.points(["14,14", "20,8@12", "1,27@96"])
    completed = {(27, 12)}
    todo = sweep.pending(skipped | completed)
    assert sum(len(c) for _, c in todo) == 49
    assert todo[0] == (1, [12])
    assert todo[-1] == (27, [96])
    assert dict(todo)[20] == [96]
    assert 14 not in dict(todo)
    assert dict(todo)[8] == [12, 96]


@pytest.mark.parametrize("value", ["0,28", "7,22", "15,13@16", "29,-1"])
def test_bad_user_skip_never_hides_real_work(sweep, value):
    with pytest.raises(ValueError):
        sweep.points([value])


@pytest.mark.parametrize("legacy", [True, False])
def test_reads_evalscope_percentiles_and_normalizes_units(sweep, tmp_path, legacy):
    folder = report(tmp_path / "report", 12, legacy=legacy)
    assert sweep.ttft(folder, 12, 150) == {
        "mean_ms": 250,
        "p50_ms": 200,
        "p90_ms": 300,
        "p99_ms": 450,
    }
    with pytest.raises(ValueError):
        sweep.ttft(folder, 96, 150)


def test_partial_summary_is_not_a_completed_point(sweep, tmp_path):
    folder = report(tmp_path / "report", 12, failures=1)
    with pytest.raises(ValueError):
        sweep.ttft(folder, 12, 150)
    folder = report(tmp_path / "no-tail", 96)
    (folder / "benchmark_percentile.json").write_text("[]")
    with pytest.raises(ValueError):
        sweep.ttft(folder, 96, 150)


def test_import_rejects_a_different_generation_or_sampling_config(sweep, tmp_path):
    folder = report(tmp_path / "old", 12)
    args = sweep.parse(
        [
            "plan",
            "--out",
            str(tmp_path / "ledger"),
            "--import-result",
            f"20,8@12={folder}",
        ]
    )
    actual = {
        "max_tokens": 256,
        "min_tokens": 256,
        "extra_args": {"ignore_eos": True},
        "seed": 42,
        "warmup_num": 0,
        "stream": True,
    }
    for override in (
        {"max_tokens": 128},
        {"seed": 7},
        {"warmup_num": 32},
        {"extra_args": {"ignore_eos": False}},
        {"stream": False},
    ):
        (folder / "benchmark_args.json").write_text(json.dumps({**actual, **override}))
        with pytest.raises(ValueError, match="手测|压测参数"):
            sweep.Book(args, preview=True)
    (folder / "benchmark_args.json").write_text(json.dumps(actual))
    assert dict(sweep.Book(args, preview=True).todo())[20] == [96]


def test_one_native_report_cannot_be_used_for_two_splits(sweep, tmp_path):
    folder = report(tmp_path / "old", 12)
    args = sweep.parse(
        [
            "plan",
            "--out",
            str(tmp_path / "ledger"),
            "--import-result",
            f"20,8@12={folder}",
            "--import-result",
            f"21,7@12={folder}",
        ]
    )
    with pytest.raises(ValueError, match="已经用于"):
        sweep.Book(args, preview=True)


def test_import_and_resume_do_not_fill_the_other_concurrency(sweep, tmp_path):
    source = report(tmp_path / "old" / "parallel_12_number_150", 12)
    options = sweep.parse(
        [
            "plan",
            "--out",
            str(tmp_path / "sweep"),
            "--import-result",
            f"20,8@12={source}",
            "--skip",
            "14,14",
        ]
    )
    book = sweep.Book(options)
    assert dict(book.todo())[20] == [96]
    assert 14 not in dict(book.todo())
    book.record(20, 96, "failed", {}, "/failed")
    again = sweep.Book(sweep.parse(["plan", "--out", str(book.out)]))
    assert dict(again.todo())[20] == [96]
    again.record(20, 96, "measured", sweep.ttft(source, 12, 150), "/new")
    assert 20 not in dict(again.todo())
    with (book.out / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 54
    assert [r["status"] for r in rows if r["head_layers"] == "20"] == [
        "imported",
        "measured",
    ]
    assert all(not r["p90_ms"] for r in rows if r["status"] == "skipped")
    with pytest.raises(ValueError):
        sweep.Book(
            sweep.parse(
                ["plan", "--out", str(book.out), "--max-num-batched-tokens", "1024"]
            )
        )


def test_both_hosts_launch_same_ordered_cut_on_one_local_device(sweep, tmp_path):
    head = sweep.parse(
        [
            "head",
            "--head",
            "192.0.2.10",
            "--peer",
            "192.0.2.20",
            "--model",
            "/mnt/qwen",
            "--devices",
            "6",
            "--npu-core-fractions",
            "1/2,1/4",
            "--max-num-batched-tokens",
            "1024",
        ]
    )
    peer = sweep.parse(
        [
            "peer",
            "--head",
            "192.0.2.10",
            "--peer",
            "192.0.2.20",
            "--model",
            "/data/qwen",
            "--devices",
            "3",
        ]
    )
    for host, device in ((head, "6"), (peer, "3")):
        cmd = sweep.launch_argv(host, sweep.serving(head), 20, "own-name", tmp_path)
        for flag, value in (
            ("--layers", "20,8"),
            ("--devices", device),
            ("--pp-size", "2"),
            ("--transport", "hccl"),
            ("--max-num-batched-tokens", "1024"),
            ("--npu-core-fractions", "1/2,1/4"),
        ):
            assert cmd[cmd.index(flag) + 1] == value
    defaults = sweep.launch_argv(peer, sweep.serving(peer), 14, "own-name", tmp_path)
    assert "--max-num-batched-tokens" not in defaults
    peer_args = [
        "peer",
        "--head",
        "192.0.2.10",
        "--peer",
        "192.0.2.20",
        "--model",
        "/data/qwen",
        "--max-num-batched-tokens",
        "512",
    ]
    with pytest.raises(ValueError, match="peer.*max_num_batched_tokens"):
        sweep.launch_argv(
            sweep.parse(peer_args), sweep.serving(head), 20, "sweep", tmp_path
        )


def test_peer_stops_its_own_service_on_control_disconnect(sweep):
    host, worker = socket.socketpair()
    stopped = threading.Event()

    class FakeService:
        def __init__(self, args, config, left):
            assert left == 20

        def status(self):
            return "ready"

        def stop(self):
            stopped.set()

    def serve():
        with worker, worker.makefile("rwb") as f:
            sweep.serve_peer(f, None, FakeService)

    thread = threading.Thread(target=serve)
    thread.start()
    with host, host.makefile("rwb") as f:
        sweep.rpc(f, "start", left=20, config=sweep.serving(sweep.parse(["plan"])))
        assert sweep.rpc(f, "status") == "ready"
    thread.join(5)
    assert stopped.is_set()
    assert not thread.is_alive()


def test_completed_evalscope_report_recovers_after_controller_interrupt(
    sweep, tmp_path
):
    opts = sweep.parse(["plan", "--out", str(tmp_path / "ledger")])
    book = sweep.Book(opts)
    raw = tmp_path / "raw"
    book.record(1, 12, "running", {}, raw)
    report(raw / "results" / "parallel_12_number_150", 12)
    restored = sweep.Book(opts)
    assert dict(restored.todo())[1] == [96]
    assert restored.records[1, 12]["p99_ms"] == 450


def test_lowest_ttfts_are_ranked_separately_for_each_concurrency(sweep, capsys):
    records = {
        (15, 12): dict(status="measured", mean_ms=18, p90_ms=21, p99_ms=30),
        (14, 12): dict(status="imported", mean_ms=17, p90_ms=22, p99_ms=33),
        (27, 12): dict(status="failed"),
        (13, 96): dict(status="measured", mean_ms=26, p90_ms=50, p99_ms=56),
    }
    sweep.print_best(records)
    low, high = capsys.readouterr().out.splitlines()
    assert "2/27" in low and "mean 14,14" in low and "P90 15,13" in low
    assert "1/27" in high and "P99 13,15" in high


def test_one_deployment_runs_only_missing_points_and_preserves_failure(
    sweep, tmp_path, monkeypatch
):
    opts = sweep.parse(["plan", "--out", str(tmp_path / "ledger")])
    book = sweep.Book(opts)
    book.skipped = sweep.points([f"{i},{28 - i}" for i in range(2, 27)] + ["1,27@12"])
    deployed, stopped, tested, port_checks = [], [], [], []
    monkeypatch.setattr(sweep, "wait_for_ports", lambda a: port_checks.append(a))

    class Service:
        def __init__(self, args, config, left):
            deployed.append(left)
            self.folder = tmp_path

        def status(self):
            return "ready"

        def stop(self):
            stopped.append(1)

    class Client:
        def path(self, left, c):
            return tmp_path / f"run-{left}-{c}"

        def run(self, left, c, path, check):
            check()
            tested.append((left, c))
            return report(path, c, failures=int((left, c) == (27, 12)))

    host, worker = socket.socketpair()

    def peer():
        with worker, worker.makefile("rwb") as stream:
            sweep.serve_peer(stream, None, Service)

    thread = threading.Thread(target=peer)
    thread.start()
    with host, host.makefile("rwb") as stream:
        sweep.measure(opts, book, Client(), stream, factory=Service)
        sweep.rpc(stream, "quit")
    thread.join(3)
    assert deployed == [1, 1, 27, 27]
    assert port_checks == [opts, opts]
    assert len(stopped) == 4
    assert tested == [(1, 96), (27, 12), (27, 96)]
    assert book.todo() == [(27, [12])]


def test_port_reuse_waits_for_prior_deployment_to_release_the_api(sweep, monkeypatch):
    opts = sweep.parse(
        [
            "head",
            "--head",
            "192.0.2.10",
            "--peer",
            "192.0.2.11",
            "--model",
            "/mnt/model",
        ]
    )
    attempts = []

    class Probe:
        def setsockopt(self, level, option, value):
            assert (level, option, value) == (socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        def bind(self, address):
            attempts.append(address)
            if len(attempts) == 1:
                raise OSError(errno.EADDRINUSE, "still closing")

        def close(self):
            pass

    monkeypatch.setattr(sweep.socket, "socket", Probe)
    monkeypatch.setattr(sweep.time, "sleep", lambda _: None)
    sweep.wait_for_ports(opts)
    assert attempts == [("0.0.0.0", 8000), ("0.0.0.0", 8000), ("192.0.2.10", 29501)]
