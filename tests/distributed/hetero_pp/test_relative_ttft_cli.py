# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
import json

import pytest

from examples.online_serving.hetero_pp.compare_ttft_partitions import propose


@pytest.mark.parametrize("bounds", [{"model_factor": 1.55}, {"cut_slope": 0.7}])
def test_next_partition_preserves_raw_evidence_and_unseen_holdout(tmp_path, bounds):
    a, b = [1, 2], [2, 1]
    plans = []
    requests = [{"prompt": 8, "output": 1}, {"prompt": 9, "output": 3}]
    for i, costs in enumerate(((9, 12), (12, 9))):
        path = tmp_path / f"plan{i}.json"
        path.write_text(
            json.dumps(
                dict(
                    metric="mean client TTFT (ms)",
                    manifest_sha256="1" * 64,
                    requests=2,
                    request_lengths=requests,
                    limits={"concurrency": 2},
                    ranking=[
                        {"partition": p, "mean_ttft_ms": t}
                        for p, t in zip((a, b), costs, strict=True)
                    ],
                )
            )
        )
        plans.append(path)
    manifest: dict = {
        "concurrency": 2,
        "request_lengths": requests,
        "train_folds": ["A"],
        "holdout_fold": "B",
        "source_ids_by_fold": {"A": [1, 2], "B": [3, 4]},
        "runs": [],
    }
    book = tmp_path / "waves.json"

    def step(**kw):
        book.write_text(json.dumps(manifest))
        return propose(plans, book, 2, repeat_factor=1.0, **bounds, **kw)

    for _ in range(2):
        ask = step()
        assert ask["status"] == "measurement_needed" and ask["next_fold"] == "A"
        part = ask["next_partition"]
        raw = tmp_path / f"cut{part[0]}_A.json"
        ms = 10 if part == a else 13
        raw.write_text(
            json.dumps(
                [
                    dict(
                        i=i,
                        source=i + 1,
                        a=0,
                        f=ms,
                        d=ms + 1,
                        input_tokens=r["prompt"],
                        tokens=[9] * r["output"],
                    )
                    for i, r in enumerate(requests)
                ]
            )
        )
        manifest["runs"].append(
            {
                "partition": part,
                "waves": {
                    "A": {
                        "path": raw.name,
                        "sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
                    },
                    "B": {"path": "not_opened", "sha256": "2" * 64},
                },
            }
        )
    chosen = step()
    assert chosen["status"] == "selected" and chosen["partition"] == a
    assert chosen["worst_ratio"] == pytest.approx(1.0)
    assert len(chosen["raw_sha256"]) == 2
    manifest["runs"][0]["waves"]["A"]["sha256"] = "9" * 64
    with pytest.raises(ValueError, match="SHA"):
        step()
