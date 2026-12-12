"""Find the lower envelope of bytes + request_weight * range_reads."""

import argparse
import csv
import os
import re
import subprocess
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

LOG_GRID = [0] + [1024 << i for i in range(11)]
UNLIMITED = 2**64 - 1
LIMITS = [*LOG_GRID, UNLIMITED]


def envelope(points):
    """Return (growth limit, first optimal byte cost per request) in cost order."""
    best = {}
    for limit, (reads, size) in points.items():
        best[reads] = min(best.get(reads, (size, limit)), (size, limit))
    hull = []
    for reads in sorted(best, reverse=True):
        size, limit = best[reads]
        while hull:
            prev, threshold = hull[-1]
            more, smaller = points[prev]
            crossing = Fraction(size - smaller, more - reads)
            if crossing > threshold:
                break
            hull.pop()
        hull.append((limit, crossing if hull else Fraction(0)))
    return hull


def payload_points(probe):
    """Bisect changed request counts on this single-span fixture."""
    results = {cap: probe(cap) for cap in LIMITS}
    for lo, hi in zip(LOG_GRID, LOG_GRID[1:], strict=False):
        while results[lo][0] != results[hi][0]:
            left, right = lo, hi
            while right - left > 1:
                mid = (left + right) // 2
                if mid not in results:
                    results[mid] = probe(mid)
                if results[mid][0] == results[lo][0]:
                    left = mid
                else:
                    right = mid
            lo = right
    physical = [results[k] for k in sorted(results)]
    for (reads, size), (next_reads, next_size) in zip(
        physical, physical[1:], strict=False
    ):
        if next_reads > reads or next_size < size:
            raise ValueError("fixture requires monotonic read counts and bytes")
    return results


def payload_probe(exe, limit):
    env = os.environ.copy()
    env["PROXIMADB_FS_READ_RANGES_COALESCE_GAP"] = "65536"
    env["PROXIMADB_FS_READ_RANGES_COALESCE_MAX"] = str(1 << 20)
    env["PROXIMADB_FS_READ_RANGES_GROWTH_BYTES"] = str(limit)
    run = subprocess.run(
        [exe, "verified_payload_projection", "--nocapture"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    matches = re.findall(
        r"blocks=(\d+) .*control=(\d+)B/(\d+) warm=(\d+)B/(\d+)", run.stdout
    )
    if len(matches) != 1:
        raise ValueError(run.stdout)
    blocks, control, gets, warm, reads = map(int, matches[0])
    if blocks != 20 or gets != 1 or warm > control or not 0 < reads <= blocks:
        raise ValueError("unexpected projection fixture or coalescing policy")
    return reads, warm


def vector_points(rows):
    """Keep exact integer totals across the same 32 queries for each arm."""
    totals = defaultdict(dict)
    hits, seen = {}, {}
    for row in rows:
        query, route, cap = int(row["query"]), row["route"], int(row["policy"])
        key = (query, route)
        matched = int(row["hits_at_10"])
        if not 0 <= matched <= 10 or (route == "exact" and matched != 10):
            raise ValueError("invalid top-ten control")
        if matched != hits.setdefault(key, matched) or (query, route, cap) in seen:
            raise ValueError("rank drift or duplicate arm")
        requested, transferred = int(row["gets"]), int(row["bytes"])
        if requested <= 0 or transferred <= 0:
            raise ValueError("empty range plan")
        seen[query, route, cap] = transferred
        reads, size = totals[route].get(cap, (0, 0))
        totals[route][cap] = (reads + requested, size + transferred)
    if seen.keys() != {
        (q, route, cap)
        for q in range(32)
        for route in ("ann", "exact")
        for cap in LIMITS
    }:
        raise ValueError("missing or unexpected arm")
    for (q, route, cap), size in seen.items():
        if not 0 <= size - seen[q, route, 0] <= cap:
            raise ValueError("per-query growth violation")
    return totals


def report(name, points, queries, writer):
    frontier = dict(envelope(points))
    for cap in sorted(set(LIMITS) | frontier.keys()):
        reads, size = points[cap]
        if size - points[0][1] > cap * queries:
            raise ValueError("growth exceeds budget")
        writer.writerow(
            [
                name,
                "unlimited" if cap == UNLIMITED else cap,
                queries,
                reads,
                size,
                round(float(frontier[cap]), 3) if cap in frontier else "",
            ]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--projection", type=Path, help="compiled proximadb library test executable"
    )
    parser.add_argument(
        "--vectors",
        nargs="*",
        default=[],
        type=Path,
        help="pax_windows --growth-sweep CSVs",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.projection and not args.vectors:
        parser.error("provide at least one input")
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "workload",
                "growth_bytes",
                "queries",
                "total_ranges",
                "total_bytes",
                "optimal_from_bytes_per_request",
            ]
        )
        if args.projection:
            points = payload_points(
                lambda cap: payload_probe(args.projection.resolve(), cap)
            )
            report("title", points, 1, writer)
        for path in args.vectors:
            with path.open() as data:
                for route, points in sorted(
                    vector_points(csv.DictReader(data)).items()
                ):
                    report(f"{path.stem}-{route}", points, 32, writer)


if __name__ == "__main__":
    main()
