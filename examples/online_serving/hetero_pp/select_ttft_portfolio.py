# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Choose one set of PP deployments for several closed-loop TTFT plans."""

import argparse
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory


def _cover(ratios, threshold, budget):
    """Return a witness that covers every scenario within the cost ratio."""
    by_mask = {}
    for partition, costs in ratios.items():
        mask = sum(1 << j for j, cost in enumerate(costs) if cost <= threshold)
        if mask:
            # Equivalent masks certify exactly the same scenarios at this threshold.
            key = (max(costs), sum(costs), partition)
            if mask not in by_mask or key < by_mask[mask]:
                by_mask[mask] = key
    dimensions = len(next(iter(ratios.values())))
    alternatives = [
        [mask for mask in by_mask if mask & (1 << j)] for j in range(dimensions)
    ]

    @lru_cache(None)
    def search(missing, remaining):
        if not missing:
            return ()
        if not remaining:
            return None
        # Every valid solution must pick some layout that covers this case.
        pivot = min(
            (j for j in range(dimensions) if missing & (1 << j)),
            key=lambda j: len(alternatives[j]),
        )
        branches = sorted(
            alternatives[pivot],
            key=lambda m: (-(missing & m).bit_count(), by_mask[m]),
        )
        explored = []
        for mask in branches:
            covered = missing & mask
            if any(covered & earlier == covered for earlier in explored):
                continue
            explored.append(covered)
            tail = search(missing & ~mask, remaining - 1)
            if tail is not None:
                return (by_mask[mask][-1], *tail)
        return None

    return search((1 << dimensions) - 1, min(budget, dimensions))


def select_portfolio(cases, budget):
    """Minimize the worst case's best available predicted-to-baseline TTFT ratio.

    Unknown entries cannot certify a case. The baseline is its lowest scored
    candidate. The optimum concerns the supplied prediction tables.
    """
    if not cases or type(budget) is not int or budget <= 0:
        raise ValueError("need prediction tables and a positive deployment budget")
    dimensions = set()
    layouts = set()
    normalized = {}
    for name, table in cases.items():
        if not table:
            raise ValueError(f"empty prediction table: {name}")
        for p, t in table.items():
            if len(p) < 2 or any(type(n) is not int or n <= 0 for n in p):
                raise ValueError("invalid PP partition")
            if type(t) not in (int, float) or not math.isfinite(t) or t <= 0:
                raise ValueError("need positive finite predicted TTFT")
            dimensions.add((len(p), sum(p)))
        layouts.update(table)
        best = min(table.values())
        normalized[name] = {p: t / best for p, t in table.items()}
        if not all(math.isfinite(x) for x in normalized[name].values()):
            raise ValueError("nonfinite TTFT ratio")
    if len(dimensions) != 1:
        raise ValueError("incompatible number of ranks or layers")
    ratios = {
        p: tuple(table.get(p, math.inf) for table in normalized.values())
        for p in sorted(layouts)
    }
    levels = sorted({v for table in normalized.values() for v in table.values()})
    lo, hi = 0, len(levels)
    while lo < hi:
        mid = (lo + hi) // 2
        if _cover(ratios, levels[mid], budget) is None:
            lo = mid + 1
        else:
            hi = mid
    if lo == len(levels):
        raise ValueError("budget cannot cover cases with the supplied predictions")
    selected = sorted(_cover(ratios, levels[lo], budget))
    result = {}
    for name, table in cases.items():
        shortlist = sorted(
            (p for p in selected if p in table), key=lambda p: (table[p], p)
        )
        result[name] = {
            "best_evaluated_ms": min(table.values()),
            "best_portfolio_ms": table[shortlist[0]],
            "ratio": normalized[name][shortlist[0]],
            "ranked_partitions": [list(p) for p in shortlist],
        }
    return {
        "partitions": [list(p) for p in selected],
        "max_deployments": budget,
        "evaluated_layouts_union": len(layouts),
        "worst_ratio": levels[lo],
        "exact_on_supplied_predictions": True,
        "measured_optimal": False,
        "cases": result,
    }


def load_plans(paths):
    cases, metadata = {}, {}
    profiles = set()
    for path in paths:
        path = Path(path).resolve()
        label = str(path)
        raw = path.read_bytes()
        plan = json.loads(raw)
        if plan.get("metric") != "mean client TTFT (ms)":
            raise ValueError(f"expected a closed-loop mean TTFT plan: {path}")
        digest = plan.get("manifest_sha256")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("missing profile identity")
        profiles.add(digest)
        rows = plan["ranking"]
        table = {tuple(row["partition"]): row["mean_ttft_ms"] for row in rows}
        if len(rows) != len(table) or label in cases:
            raise ValueError("duplicate partition or plan")
        cases[label] = table
        metadata[label] = {
            "plan_sha256": hashlib.sha256(raw).hexdigest(),
            "profile_sha256": digest,
            "input": {
                k: plan[k]
                for k in (
                    "requests",
                    "limits",
                    "input_tokens",
                    "output_tokens",
                    "request_lengths",
                    "request_lengths_sha256",
                )
                if k in plan
            },
        }
    if len(profiles) != 1:
        raise ValueError("plans must use the same hardware and profile manifest")
    return cases, metadata


def write_reports(folder, portfolio, metadata, cases):
    outputs = {}
    for i, (label, report) in enumerate(portfolio["cases"].items(), 1):
        name = f"case-{i:02d}.json"
        outputs[name] = {
            **metadata[label]["input"],
            "manifest_sha256": metadata[label]["profile_sha256"],
            "source_plan_sha256": metadata[label]["plan_sha256"],
            "measured_optimal": False,
            "ranking": [
                {"partition": p, "mean_ttft_ms": cases[label][tuple(p)]}
                for p in report["ranked_partitions"]
            ],
        }
        report["confirmation_plan"] = name
        report["source_plan_sha256"] = metadata[label]["plan_sha256"]
    outputs["portfolio.json"] = portfolio
    folder.parent.mkdir(parents=True, exist_ok=True)
    if folder.exists():
        if all(
            (folder / name).is_file()
            and json.loads((folder / name).read_bytes()) == data
            for name, data in outputs.items()
        ):
            return
        raise ValueError(
            f"output directory already contains different results: {folder}"
        )
    with TemporaryDirectory(dir=folder.parent) as temp:
        staged = Path(temp) / "portfolio"
        staged.mkdir()
        for name, data in outputs.items():
            (staged / name).write_text(
                json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
            )
        staged.rename(folder)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path, nargs="+")
    parser.add_argument("--max-deployments", required=True, type=int)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    cases, metadata = load_plans(args.plans)
    result = select_portfolio(cases, args.max_deployments)
    write_reports(args.output_dir, result, metadata, cases)
    print(json.dumps({k: result[k] for k in ("partitions", "worst_ratio")}))


if __name__ == "__main__":
    main()
