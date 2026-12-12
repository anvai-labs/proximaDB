# SPDX-License-Identifier: Apache-2.0
"""Read-only workload economics, USD per million single-index queries.

Run with --help. See WORKLOADS.md for units, source dates and exclusions.
This is a necessary cost screen. It cannot report a competitive win.
"""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

DIM = 128
KEY = 16
GET = 0.40  # S3 Standard per million requests
ROOT = Path(__file__).parent


def s3(n, size):
    """ANN query for a small response. Size in bytes, processing in TiB."""
    weighted = (
        min(n, 100_000) * 0.004
        + max(0, min(n, 10_000_000) - 100_000) * 0.002
        + max(0, n - 10_000_000) * 0.0004
    )
    return 2.50 + weighted * size * 1e6 / 2**40


def tpuf(size):
    """Launch data queried only, decimal GB, excludes returned bytes and minimum."""
    gb = max(1.28, size / 1e9)
    return min(32, gb) + 0.2 * max(0, min(gb, 128) - 32) + 0.04 * max(0, gb - 128)


def cost(gets, micros, resident, millions, cpu_hour, gib_hour):
    return (
        GET * gets
        + micros / 3600 * cpu_hour
        + resident / 2**30 * 730 * gib_hour / millions
    )


def check_pairs(full, sample):
    def pairs(rows):
        return [(r["query"], r["hits_at_10"]) for r in rows]

    if not full or pairs(full) != pairs(sample):
        raise ValueError("unpaired query or recall drift")


def trials(corpus):
    cases = ("full", "scores", "ids", "fine_scores", "fine_ids", "resident")
    rows = {case: [] for case in cases}
    for n in (1, 2, 3):
        with (ROOT / f"{corpus}-{n}.csv").open() as stream:
            trial = list(csv.DictReader(stream))
        if len(trial) != 32 * len(cases):
            raise ValueError("missing trial rows")
        for case, samples in rows.items():
            current = [r for r in trial if r["policy"] == case]
            if [int(r["query"]) for r in current] != list(range(32)):
                raise ValueError("missing or reordered query")
            samples.extend(current)
    for case, samples in rows.items():
        check_pairs(rows["full"], samples)
        yield case, samples


def busy_us(row, tiled):
    scan = int(row["tiled_us"]) * int(row["workers"]) if tiled else int(row["fused_us"])
    return scan + int(row["fetch_decode_us"])


def projected_p95(samples, rtt, extra_waves, tiled=False):
    key = "tiled_us" if tiled else "fused_us"
    times = sorted(
        (int(r[key]) + int(r["fetch_decode_us"])) / 1000
        + (math.ceil(int(r["gets"]) / 4) + extra_waves) * rtt
        for r in samples
    )
    return times[math.ceil(0.95 * len(times)) - 1]


def eligible(case, output, allocation, ceiling, delay, deadline):
    return (
        (output == "ids" or not case.endswith("ids"))
        and allocation <= ceiling
        and delay <= deadline
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--million", action="store_true", help="use 1M-vector trials")
    parser.add_argument(
        "--tiled",
        action="store_true",
        help="use measured parallel shortlist on 1M trials",
    )
    parser.add_argument("--output", choices=["ids", "scores"], default="ids")
    parser.add_argument(
        "--extra-waves", type=int, default=0, help="additional serial RTTs"
    )
    for option, value, unit in (
        ("millions", 1.0, "monthly million queries per resident namespace"),
        ("cpu-hour", 0.04, "USD per allocated vCPU-hour"),
        ("gib-hour", 0.005, "USD per allocated GiB-hour"),
        ("other-gets", 0.0, "mean additional GETs per query, e.g. headers, payloads"),
        (
            "overhead",
            0.0,
            "other USD per million, e.g. transfer, replicas and idle CPU",
        ),
        ("margin", 0.3, "target gross margin as a fraction"),
        ("rtt-ms", 4.0, "assumed milliseconds per four-wide GET wave"),
        ("deadline-ms", 10.0, "maximum projected warm p95 in ms"),
        ("recall", 0.98, "minimum mean recall@10"),
        ("memory-mib", 64.0, "maximum resident data MiB per index"),
    ):
        parser.add_argument("--" + option, type=float, default=value, help=unit)
    a = parser.parse_args()
    if (
        not all(
            math.isfinite(v) and v >= 0 for k, v in vars(a).items() if k != "output"
        )
        or a.millions == 0
        or a.margin >= 1
        or a.recall > 1
    ):
        parser.error("use finite nonnegative rates, positive volume and margin < 1")
    if a.tiled and not a.million:
        parser.error("parallel trials require --million")
    n = 1_000_000 if a.million else 100_000
    row_size = DIM * 4 + KEY
    aws = s3(n, row_size)
    tp = tpuf(n * row_size)
    target = min(aws, tp) * (1 - a.margin)
    print(f"USD/M  S3 Vectors {aws:.3f}  tpuf scan {tp:.3f}  cost ceiling {target:.3f}")
    print(
        "corpus policy        GETs  MiB  alloc_USD/M  left_USD/M  extra_GETs  model_p95_ms"
    )
    # Include row keys so a ready hit need not go back for its ID.
    base = 24 + (n + 7) // 8 + n * (DIM + KEY)
    for corpus in ("sift", "rotate"):
        feasible = []
        dataset = f"million-{corpus}" if a.million else corpus
        for case, samples in trials(dataset):
            extra = DIM + 8 if case.startswith("fine_") else 4
            resident = base + n * (0 if case == "full" else extra)
            if case == "resident":
                resident = base + n * DIM * 4
            gets = mean(int(r["gets"]) for r in samples)
            # Charge each reserved worker for the full parallel scan.
            us = mean(busy_us(r, a.tiled) for r in samples)
            allocation = (
                cost(
                    gets + a.other_gets,
                    us,
                    resident,
                    a.millions,
                    a.cpu_hour,
                    a.gib_hour,
                )
                + a.overhead
            )
            left = target - allocation
            delay = projected_p95(samples, a.rtt_ms, a.extra_waves, a.tiled)
            recall = mean(int(r["hits_at_10"]) for r in samples) / 10
            if (
                eligible(case, a.output, allocation, target, delay, a.deadline_ms)
                and resident <= a.memory_mib * 2**20
                and recall >= a.recall
            ):
                feasible.append((allocation, case))
            room = f"{left / GET:.2f}" if left >= 0 else "over"
            print(
                f"{corpus:6} {case:11} {gets:6.2f} {resident / 2**20:4.1f} "
                f"{allocation:11.3f} {left:11.3f} {room:>11} {delay:13.2f}"
            )
        candidate = min(feasible)[1] if feasible else "none"
        print(f"{corpus} warm {a.output} candidate under assumptions = {candidate}")


if __name__ == "__main__":
    main()
