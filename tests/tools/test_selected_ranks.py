# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify independent single-device runs and the selected PP3 contract."""

import hashlib
import json

import pytest

from tools import experiment_api as worker
from tools import vlm_edgeshard as vlm


def test_single_device_reserved_on_its_host_only():
    pair = dict(devices={"53": [1, 2], "55": [4]}, pair_lane=1)
    single = dict(devices={"55": [5]}, pair_lane=2)
    assert worker.compatible(single, [pair])
    assert worker.compatible(pair, [single])
    single["devices"]["55"] = [4]
    assert not worker.compatible(single, [pair])
    single["devices"] = {"53": [4]}
    single["pair_lane"] = 1
    assert not worker.compatible(single, [pair])


def test_gloo_selected_subset(monkeypatch):
    trial = {"chunk": 128}
    frozen = json.dumps([trial, []], sort_keys=True, separators=(",", ":"))
    monkeypatch.setattr(
        vlm, "PP4_INPUT_128", hashlib.sha256(frozen.encode()).hexdigest()
    )
    controls = dict(
        action="vlm_edgeshard",
        stage="matrix",
        topology="pair",
        selected_ranks=[0, 1, 2],
        eval_count=150,
        source_sha256="a" * 64,
        devices={"53": [1, 2], "55": [5]},
        pair_lane=2,
        token_budget=16384,
        extra_input_tokens=0,
        length_trial=trial,
        pp4=dict(transport="gloo", lengths=[], checkpoint=None, max_output_tokens=512),
        core_fractions="1,1,1/3",
        runs=[dict(layers=[17, 17, 14], parallel=[24])],
    )
    vlm.validate_matrix(controls)
    for change in (
        dict(devices={"53": [1, 1], "55": [5]}),
        dict(devices={"53": [1, 2], "55": [5, 6]}),
        dict(core_fractions="1,1,1/6"),
        dict(selected_ranks=[0, 1, 3]),
        dict(length_trial={"chunk": 0}),
        dict(pp4=dict(controls["pp4"], transport="hccl")),
    ):
        with pytest.raises(ValueError):
            vlm.validate_matrix({**controls, **change})
