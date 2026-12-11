# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify per-request conservation and cross-forward grouping for a drained run."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def inspect_edges(events, stages):
    owners: list[dict[tuple, int]] = [{} for _ in range(stages)]
    forwards: list[dict[int, list]] = [{} for _ in range(stages)]
    for event in events:
        if event["op"] != "stage_batch":
            continue
        rank, seq = event["rank"], event["sequence"]
        if not 0 <= rank < stages or seq in forwards[rank] or not event["members"]:
            raise ValueError("duplicate or invalid pipeline forward")
        forwards[rank][seq] = event["members"]
        for *interval, _ in event["members"]:
            key = tuple(interval)
            if key in owners[rank]:
                raise ValueError("duplicate interval execution on a stage")
            owners[rank][key] = seq
    result = []
    for rank in range(1, stages):
        before, after = owners[rank - 1], owners[rank]
        if not before or before.keys() != after.keys():
            raise ValueError("stage dropped or invented request intervals")
        mixed = 0
        witness = None
        for seq, members in sorted(forwards[rank].items()):
            sources: dict[int, list] = defaultdict(list)
            for *interval, source in members:
                if before[tuple(interval)] != source:
                    raise ValueError(
                        "reported producer differs from upstream execution"
                    )
                sources[source].append(interval[0])
            if len(sources) < 2:
                continue
            mixed += 1
            if witness is None:
                for source in sources:
                    for *other, _ in forwards[rank - 1][source]:
                        later = after[tuple(other)]
                        if later > seq:
                            witness = dict(
                                sequence=seq,
                                inputs=dict(sources),
                                deferred_request=other[0],
                                later_sequence=later,
                            )
                            break
                    if witness:
                        break
        result.append(
            dict(
                upstream=rank - 1,
                downstream=rank,
                intervals=len(after),
                forwards=len(forwards[rank]),
                mixed_forwards=mixed,
                example=witness,
            )
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", type=Path, nargs="+")
    p.add_argument("--stages", type=int, default=4)
    args = p.parse_args()
    events = []
    for path in args.traces:
        with path.open() as f:
            events.extend(json.loads(line) for line in f if line.strip())
    report = inspect_edges(events, args.stages)
    print(json.dumps(report, indent=2))
    if not any(edge["example"] for edge in report):
        raise SystemExit("no mixed forward with a deferred sibling observed")


if __name__ == "__main__":
    main()
