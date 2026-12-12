"""Validate and summarize three object-store trials and a concurrency control."""

import argparse
import csv
import gzip
import io
import statistics
from collections import defaultdict
from pathlib import Path

from growth import LIMITS, UNLIMITED

HERE = Path(__file__).resolve().parent
STORES = ("garage", "azurite", "fake-gcs")
FIELDS = [
    "backend",
    "inflight",
    "trial",
    "cap",
    "sequence",
    "route",
    "gets",
    "bytes",
    "elapsed_us",
]
ROUTES = {
    "cold": [0],
    "warm": [i for i in range(1, 23) if i % 4 in (2, 3)],
    "full": [i for i in range(1, 23) if i % 4 in (0, 1)],
    "ann": list(range(32)),
    "exact": list(range(0, 32, 8)),
}


def rows_from_trials(folder):
    for path in sorted(folder.glob("*.csv")):
        with path.open() as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != FIELDS:
                raise ValueError(f"unexpected schema for {path}")
            yield from reader


def read_reference():
    with (HERE / "frontier.csv").open() as f:
        return list(csv.DictReader(f))


def validate(samples):
    if {r["backend"] for r in samples} != set(STORES):
        raise ValueError("expected all three storage backends")
    reference = None
    for name in STORES:
        plans = validate_backend([r for r in samples if r["backend"] == name])
        if reference is not None and plans != reference:
            raise ValueError(f"per-query GET count or bytes differ for {name}")
        reference = plans
    return sum(int(r["gets"]) for r in samples)


def validate_backend(samples):
    expected = {
        (width, trial, cap, route, seq)
        for width, trials in [(16, (1, 2, 3)), (32, (2,))]
        for trial in trials
        for cap in LIMITS
        for route, ids in ROUTES.items()
        for seq in ids
    }
    plans = {}
    for r in samples:
        width, trial, cap, seq, gets, size, us = (
            int(r[field]) for field in FIELDS if field not in ("backend", "route")
        )
        route = r["route"]
        key = width, trial, cap, route, seq
        if key not in expected or min(gets, size, us) < 1:
            raise ValueError(f"unexpected, duplicate or empty sample {key}")
        expected.remove(key)
        plan = plans.setdefault((cap, route, seq), (gets, size))
        if plan != (gets, size):
            raise ValueError(f"unstable request count or bytes {key}")
    if expected:
        raise ValueError(f"{len(expected)} missing measurements")
    for (cap, route, seq), (gets, size) in plans.items():
        if route == "ann":
            if not 1 <= gets <= 128 or size % 512:
                raise ValueError(f"invalid ANN range shape for {cap} {seq}")
            if not 0 <= size - 128 * 512 <= cap:
                raise ValueError(f"per-query growth violation for {cap} {seq}")
    for cap in LIMITS:
        # The exact mask has 391 extents separated by 390 four-KiB holes.
        # At most eight extents fit a MiB, so at least 49 GETs remain.
        joins = min(cap // 4096, 391 - 49)
        for route, expected_plan in (
            ("cold", (3, 820593)),
            ("full", (1, 812313)),
            ("warm", None),
            ("exact", (391 - joins, 49_602_560 + joins * 4096)),
        ):
            cases = {plans[cap, route, seq] for seq in ROUTES[route]}
            if len(cases) != 1 or (
                expected_plan is not None and expected_plan not in cases
            ):
                raise ValueError(f"inconsistent {route} plan for {cap}")
    pending = {(route, cap) for route in ("warm", "ann", "exact") for cap in LIMITS}
    for row in read_reference():
        route = {
            "growth-sift-ann": "ann",
            "growth-sift-exact": "exact",
            "title": "warm",
        }.get(row["workload"])
        if route is None:
            continue
        limit = row["growth_bytes"]
        cap = UNLIMITED if limit == "unlimited" else int(limit)
        if cap not in LIMITS:
            continue
        if (route, cap) not in pending:
            raise ValueError("duplicate reference data")
        pending.remove((route, cap))
        ids = ROUTES[route]
        for index, label in enumerate(("total_ranges", "total_bytes")):
            observed = sum(plans[cap, route, seq][index] for seq in ids)
            if observed * int(row["queries"]) != int(row[label]) * len(ids):
                raise ValueError(
                    f"local and replay means differ for {cap} {route} {label}"
                )
    if pending:
        raise ValueError("missing reference data")
    return plans


def summarize(samples):
    groups = defaultdict(list)
    for row in samples:
        route = row["route"]
        if route in ("full", "warm") and int(row["sequence"]) < 3:
            continue
        groups[row["backend"], int(row["inflight"]), int(row["cap"]), route].append(row)
    result = []
    for (backend, width, cap, route), group in sorted(groups.items()):
        values = sorted(int(row["elapsed_us"]) for row in group)
        result.append(
            [
                backend,
                width,
                cap if cap != UNLIMITED else "unlimited",
                route,
                len(values),
                statistics.mean(int(r["gets"]) for r in group),
                statistics.mean(int(r["bytes"]) for r in group),
                statistics.median(values),
                values[(95 * len(values) - 1) // 100] if len(values) >= 20 else "",
            ]
        )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=Path, help="folder containing audited CSVs only")
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True)
    args = ap.parse_args()
    if args.trials:
        samples = list(rows_from_trials(args.trials))
    else:
        with gzip.open(args.raw, "rt") as f:
            samples = list(csv.DictReader(f))
    total = validate(samples)
    if args.trials:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(samples)
        args.raw.write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))
    with args.summary.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "backend",
                "inflight",
                "growth_bytes",
                "route",
                "samples",
                "mean_gets",
                "mean_bytes",
                "median_us",
                "p95_us",
            ]
        )
        writer.writerows(summarize(samples))
    print(f"Validated {len(samples)} samples and {total} data GETs.")


if __name__ == "__main__":
    main()
