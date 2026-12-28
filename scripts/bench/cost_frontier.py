#!/usr/bin/env python3
"""The efficient frontier of cost against quality and speed, from measured points.

Reads ``result.json`` files that ``sift1m_get_reduction.py`` wrote with a
``--grid-*`` list: one run per operator setting, named by its directory. Prices
every grid point and marks the ones that another point beats: it is no worse in
cost, recall and p95 latency, and better in at least one of them. A gap inside
the tolerance counts as equal, both ways. Only points of the same corpus,
queries, filter, store, ``top_k`` and cache state are compared; runs of different
server binaries, CPU models, CPU counts or CPU limits are refused.

A value that a run does not have is shown as "missing", never as zero. A point
without CPU time (it needs Linux's /proc) or without request counts has no price,
so it is listed and not ranked. ``--plan`` adds how long a sweep would take.

Counts, bytes, CPU seconds and recall are measured. The dollars are those
quantities times the list prices given on the command line: an estimate, not a
bill. Latency ranks points measured on one machine and store against each other;
an emulator's latency is not a cloud's, and a warm point may read its disk cache
from the operating system's memory.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

# The provider bills a request by its class. An unknown kind is priced as a
# write, so that it is seen and not hidden. So is a bulk delete: S3's price page
# calls DELETE free and does not say whether that covers this POST.
READ_KINDS = {"get", "get_range", "head"}
FREE_KINDS = {"delete", "multipart_abort", "credential"}
AXES = ("usd_per_million_queries", "recall", "p95_ms")
# A point is compared with points under the same load: the number of clients is part of the group.
COMPARED_WITHIN = ("corpus", "rows", "workload", "store", "state", "top_k", "clients")


def request_usd(
    by_kind: dict[str, float], read_price: float, write_price: float
) -> float:
    """Dollars for the requests; prices are per million."""
    reads = sum(count for kind, count in by_kind.items() if kind in READ_KINDS)
    writes = sum(
        count for kind, count in by_kind.items() if kind not in READ_KINDS | FREE_KINDS
    )
    return (reads * read_price + writes * write_price) / 1e6


def price_point(point: dict, run: dict, prices: argparse.Namespace) -> dict:
    """One grid point as a row of the table."""
    queries = point["query_count"]
    scale = 1e6 / queries
    missing = []
    cpu = point["server_process"].get("cpu_seconds")
    compute = None
    if cpu is None:
        missing.append("CPU time")
    else:
        compute = scale * cpu * prices.vcpu_hour / 3600 / prices.utilization
    kinds = point["provider"]["requests_by_kind"]
    requests = None
    # A server on an object store lists it at the start, so one that shows nothing
    # there either had no object store or does not count: zero would be made up.
    if kinds or point["startup"]["requests_by_kind"]:
        requests = scale * request_usd(kinds, prices.read_price, prices.write_price)
    else:
        missing.append("request counts")
    size = run["bytes_per_vector"]
    return {
        **{key: run[key] for key in ("run", "corpus", "rows", "workload", "store")},
        "state": point["state"],
        "top_k": point["top_k"],
        "clients": point.get("clients", 1),
        "nprobe": point["settings"].get("nprobe"),
        "shortlist_multiplier": point["settings"].get("shortlist_multiplier"),
        "recall": point["recall_at_k"],
        "p50_ms": point["latency_ms"]["p50"],
        "p95_ms": point["latency_ms"]["p95"],
        "reads_per_query": (
            None
            if requests is None
            else sum(kinds.get(kind, 0) for kind in READ_KINDS) / queries
        ),
        "mb_per_query": point["bytes_per_query"] / 1e6,
        "cpu_ms_per_query": None if cpu is None else 1000 * cpu / queries,
        "bytes_per_vector": size,
        "usd_storage_per_million_vectors_month": (
            None if size is None else size * 1e6 / 1e9 * prices.storage_price
        ),
        "elapsed_seconds": point.get("elapsed_seconds"),
        "usd_requests": requests,
        "usd_compute": compute,
        "usd_per_million_queries": None if missing else requests + compute,
        "missing": missing,
    }


def dominates(a: dict, b: dict, tolerance: dict[str, float]) -> bool:
    """Whether ``a`` makes ``b`` pointless. Cost and latency are compared by
    ratio, recall by difference; a gap inside the tolerance counts as equal."""
    cost, recall, p95 = AXES

    def beats(x: dict, y: dict) -> tuple[bool, ...]:
        return (
            x[cost] < y[cost] * (1 - tolerance[cost]),
            x[recall] > y[recall] + tolerance[recall],
            x[p95] < y[p95] * (1 - tolerance[p95]),
        )

    return any(beats(a, b)) and not any(beats(b, a))


def frontier_of(group: list[dict], tolerance: dict[str, float]) -> list[dict]:
    """The points to keep, cheapest first. No kept point beats another.

    With a tolerance, "beats" is not transitive: small gaps add up along a chain,
    and points can beat each other in a circle. So points are taken out one at a
    time, the dearest first, and a point whose beater went as well comes back
    unless a kept point beats it, or it beats a kept one.
    """
    kept = sorted(group, key=lambda row: row[AXES[0]])
    removed = []
    for row in reversed(list(kept)):
        if any(dominates(other, row, tolerance) for other in kept if other is not row):
            kept = [other for other in kept if other is not row]
            removed.append(row)
    for row in reversed(removed):
        if not any(
            dominates(other, row, tolerance) or dominates(row, other, tolerance)
            for other in kept
        ):
            kept.append(row)
    return sorted(kept, key=lambda row: row[AXES[0]])


def mark_frontier(rows: list[dict], tolerance: dict[str, float]) -> None:
    """Set ``dominated_by`` on every row: None on the frontier, else the cheapest
    frontier point that beats it. A point of a circle may have none; it says so."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        if row.get("missing"):
            row["dominated_by"] = "not ranked: no " + " and no ".join(row["missing"])
            continue
        groups.setdefault(tuple(row[name] for name in COMPARED_WITHIN), []).append(row)
    for group in groups.values():
        kept = frontier_of(group, tolerance)
        for row in group:
            row["dominated_by"] = None
            if not any(other is row for other in kept):
                row["dominated_by"] = next(
                    (settings_label(o) for o in kept if dominates(o, row, tolerance)),
                    "points that beat each other within the noise",
                )


def settings_label(row: dict) -> str:
    label = "{}: nprobe {} / shortlist {}".format(
        row["run"], row["nprobe"] or "default", row["shortlist_multiplier"] or "default"
    )
    if row["clients"] != 1:
        label += f" / {row['clients']} clients"
    return label


def store_name(profile: dict) -> str:
    """Which store answered: a figure of an emulator must not pass for a cloud's."""
    scheme = urlparse(profile["storage_url"]).scheme
    endpoint = profile.get("s3_endpoint")
    if scheme == "s3" and endpoint:
        return f"S3 API at {urlparse(endpoint).netloc}"
    return "Azurite" if profile.get("azurite") else scheme


def add_seconds_from_logs(result: dict, directory: Path) -> str:
    """Fill in the times of a run whose harness did not note them, from when each
    server's log was last written. Returns where the times come from."""
    if "seconds_before_grid" in result:
        return "the harness"
    logs = sorted(directory.glob("server-grid-[0-9]*.log"))
    first, last = directory / "benchmark.toml", directory / "server-object-cold.log"
    if len(logs) != len(result["grid"]) or not (first.exists() and last.exists()):
        return "missing"
    ends = [path.stat().st_mtime for path in (first, last, *logs)]
    if ends != sorted(ends):  # copied files carry the time of the copy
        return "missing"
    result["seconds_before_grid"] = ends[1] - ends[0]
    for point, before, after in zip(result["grid"], ends[1:], ends[2:], strict=False):
        point["elapsed_seconds"] = after - before
    return "the server logs' last writes"


def load_run(path: Path) -> dict:
    result = json.loads(path.read_text())
    if result.get("status") not in ("pass", "measured") or not result.get("grid"):
        raise SystemExit(f"{path}: not a finished run with a grid")
    seconds_from = add_seconds_from_logs(result, path.resolve().parent)
    geometry = result.get("settled_geometry") or {}
    return {
        "path": path,
        "seconds_from": seconds_from,
        "seconds_before_grid": result.get("seconds_before_grid"),
        "dimension": result["dataset"].get("dimension"),
        "bytes_per_vector": (
            geometry["bytes"] / geometry["row_count"]
            if geometry.get("bytes") and geometry.get("row_count")
            else None
        ),
        "run": path.resolve().parent.name,
        "corpus": result["dataset"]["base"],
        "rows": result["dataset"]["measured_rows"],
        # The memory caches fill during a point, so the number of queries counts too.
        "workload": json.dumps(
            [
                result["dataset"]["query_count"],
                result["dataset"]["queries_path"],
                result["dataset"]["groundtruth"],
                result["probe_policy"]["search_filters_override"],
            ]
        ),
        "store": store_name(result["filesystem_profile"]),
        "server_and_machine": (
            result["binary"]["sha256"],
            # A run that does not say it is comparable with no other run.
            json.dumps(result.get("machine", f"missing in {path}"), sort_keys=True),
        ),
        "grid": result["grid"],
    }


def require_comparable(runs: list[dict]) -> None:
    if len({run["server_and_machine"] for run in runs}) > 1:
        raise SystemExit(
            "the runs are of different server binaries, CPU types or CPU limits"
        )
    if len({run["run"] for run in runs}) != len(runs):
        raise SystemExit("two runs have the same directory name")


def shown(value: float | None, digits: int) -> str:
    return "missing" if value is None else f"{value:.{digits}f}"


def plan_item(text: str) -> tuple[str, int, int, int, int]:
    name, *numbers = text.split(":")
    if len(numbers) != 4 or not all(re.fullmatch(r"[1-9]\d*", n) for n in numbers):
        raise argparse.ArgumentTypeError("use NAME:ROWS:DIMENSION:POINTS:LOADS")
    rows, dimension, points, loads = map(int, numbers)
    return name, rows, dimension, points, loads


def eta(runs: list[dict], plan: list[tuple[str, int, int, int, int]]) -> str:
    """Hours for the planned corpora, from the measured times of ``runs``."""
    loads, points = [], []
    for run in runs:
        seconds = [point.get("elapsed_seconds") for point in run["grid"]]
        if run["seconds_before_grid"] is None or run["dimension"] is None:
            continue
        loads.append(run["seconds_before_grid"] / (run["rows"] * run["dimension"]))
        points += [second for second in seconds if second is not None]
    if not loads or not points:
        return "Time for the plan: missing, no run has its times."
    per_value, per_point = sum(loads) / len(loads), sum(points) / len(points)
    lines = [
        f"Measured: {per_point:.0f} s per point (mean of {len(points)}, "
        f"{min(points):.0f} to {max(points):.0f} s); times from "
        + ", ".join(sorted({run["seconds_from"] for run in runs}))
        + ".",
        "Estimate, not measured: a load grows with rows x dimension, a point stays as long "
        "as here. A much larger corpus may need longer per point.",
        "",
        "| corpus | rows | dim | points | loads | load h | points h | total h |",
        "|" + "---|" * 8,
    ]
    total = 0.0
    for name, rows, dimension, count, load_count in plan:
        load = per_value * rows * dimension * load_count / 3600
        measuring = per_point * count / 3600
        total += load + measuring
        lines.append(
            f"| {name} | {rows} | {dimension} | {count} | {load_count} | {load:.1f} "
            f"| {measuring:.1f} | {load + measuring:.1f} |"
        )
    lines.append(f"\nWhole plan: {total:.1f} h.")
    return "\n".join(lines)


def table(rows: list[dict]) -> str:
    lines = [
        "Latency only ranks points of one machine and store. Dollars are list prices "
        "times measured quantities, not a bill.",
        "",
        "| corpus | rows | store | state | k | settings | recall | p50 ms | p95 ms "
        "| reads | MB | CPU ms | B/vector | $/M requests | $/M compute | $/M | s | beaten by |",
        "|" + "---|" * 18,
    ]
    for row in rows:
        cells = [
            Path(row["corpus"]).stem,
            row["rows"],
            row["store"],
            row["state"],
            row["top_k"],
            settings_label(row),
            shown(row["recall"], 4),
            shown(row["p50_ms"], 1),
            shown(row["p95_ms"], 1),
            shown(row["reads_per_query"], 2),
            shown(row["mb_per_query"], 2),
            shown(row["cpu_ms_per_query"], 2),
            shown(row["bytes_per_vector"], 0),
            shown(row["usd_requests"], 2),
            shown(row["usd_compute"], 2),
            shown(row["usd_per_million_queries"], 2),
            shown(row["elapsed_seconds"], 0),
            row["dominated_by"] or "frontier",
        ]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("results", type=Path, nargs="+", help="result.json files")
    parser.add_argument(
        "--read-price", type=float, default=0.40, help="$ per million GET/HEAD"
    )
    parser.add_argument(
        "--write-price",
        type=float,
        default=5.00,
        help="$ per million PUT/COPY/POST/LIST",
    )
    parser.add_argument(
        "--vcpu-hour", type=float, required=True, help="$ per vCPU hour"
    )
    parser.add_argument(
        "--utilization",
        type=float,
        required=True,
        help="average share of the paid CPU that serves queries, 0 to 1",
    )
    parser.add_argument(
        "--storage-price", type=float, default=0.023, help="$ per GB and month"
    )
    parser.add_argument(
        "--plan",
        type=plan_item,
        nargs="+",
        default=[],
        metavar="NAME:ROWS:DIM:POINTS:LOADS",
        help="also estimate how long these corpora would take",
    )
    parser.add_argument("--cost-tolerance", type=float, default=0.03)
    parser.add_argument("--recall-tolerance", type=float, default=0.002)
    parser.add_argument("--latency-tolerance", type=float, default=0.05)
    parser.add_argument("--json", type=Path, help="also write the rows here")
    args = parser.parse_args()
    if not 0 < args.utilization <= 1:
        raise SystemExit("--utilization must be above 0 and at most 1")
    runs = [load_run(path) for path in args.results]
    require_comparable(runs)
    # A point whose server counters were not fed (the SQL route, TD-METCOST-1) has null where the
    # others have their bytes a query, their cells and their waves: it cannot stand in a table with
    # them. It is left out here, and that is said. It is read by its processor time, the calls at
    # the store's client and the trace of its answers.
    fed, unfed = [], []
    for run in runs:
        for point in run["grid"]:
            counters = point.get("counters", {}).get("server_counters", "read")
            (unfed if counters != "read" else fed).append((point, run))
    if unfed:
        routes = sorted({str(point.get("route", "rest")) for point, _ in unfed})
        print(
            f"{len(unfed)} point(s) left out: the server's counters were not fed on their "
            f"route ({routes}), so their bytes a query are not measured",
            file=sys.stderr,
        )
    rows = [price_point(point, run, args) for point, run in fed]
    mark_frontier(
        rows,
        dict(
            zip(
                AXES,
                (args.cost_tolerance, args.recall_tolerance, args.latency_tolerance),
                strict=True,
            )
        ),
    )
    rows.sort(
        key=lambda row: (
            *(row[name] for name in COMPARED_WITHIN),
            row[AXES[0]] is None,
            row[AXES[0]] or 0,
        )
    )
    print(table(rows))
    if args.plan:
        print("\n" + eta(runs, args.plan))
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
