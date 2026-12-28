#!/usr/bin/env python3
"""What many small collections cost: requests, storage, memory and first queries.

The other shapes of the cost study hold one large collection, where a flush
writes one large segment. Here ``--collections`` collections of one server each
get ``--rows-per-collection`` rows, in flushes of each size of ``--flush-rows``:
one bed after another, each with a server, a directory and a storage prefix of
its own, and the same rows and queries. A result holds, per stage, what the
server sent to the object store, its CPU time and its memory; what is stored once
the merges have ended; then one query to every collection from a fresh server
without a disk cache, checked against the exact neighbours.

Merges run beside later flushes, so requests per flush are given only for a bed
without them. Requests per million rows always hold everything, merges included.
A value that could not be measured is null.

Vectors come from one corpus file; each collection gets its own rows of it. The
catalog, the log and its manifest are on local disk here, so what a deployment
that keeps them in the object store sends for them is not in these figures.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path


def sibling(name: str):
    """A script beside this one, as a module."""
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HARNESS = sibling("sift1m_get_reduction")
FRONTIER = sibling("cost_frontier")

# A request's scope reports what it sent when it ends, shortly after the answer.
SCOPES_END_SECONDS = 3


def row_range(collection: int, round_number: int, rounds: int, per_flush: int) -> range:
    """The corpus rows that ``collection`` gets in ``round_number``."""
    start = (collection * rounds + round_number) * per_flush
    return range(start, start + per_flush)


def exact_neighbours(rows: list[list[float]], query: list[float], k: int) -> set[int]:
    """Positions in ``rows`` of the k nearest by Euclidean distance."""
    distances = [
        sum((a - b) ** 2 for a, b in zip(row, query, strict=True)) for row in rows
    ]
    return set(sorted(range(len(rows)), key=distances.__getitem__)[:k])


def for_all(workers: int, work: Callable, items: Iterable) -> list:
    """``work`` on every item; the first failure is raised."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(work, items))


class Bed:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.url = f"http://127.0.0.1:{args.port}"
        self.ids: list[str] = []

    def server(self, log: str, disk) -> object:
        return HARNESS.OwnedServer(
            binary=self.args.binary.resolve(),
            config=self.args.root / "benchmark.toml",
            server=self.url,
            log_path=self.args.root / log,
            local_disk_path=disk,
            cache_on_write="server-default",
            s3_endpoint=self.args.s3_endpoint,
            coalesce_gap_bytes=None,
            coalesce_range_bytes=None,
        )

    def create(self, number: int) -> str:
        answer = HARNESS.request_json(
            f"{self.url}/api/v2/collections",
            method="POST",
            body={
                "name": f"small_collection_{number:05d}",
                "dimension": self.args.dimension,
                "engine": "sst",
                "enable_proxima_record": True,
                "distance_metric": "euclidean",
            },
        )
        return str(answer["collection_id"])

    def rows(
        self, collection: int, round_number: int
    ) -> tuple[range, list[list[float]]]:
        numbers = row_range(
            collection, round_number, self.args.rounds, self.args.rows_per_flush
        )
        return numbers, HARNESS.read_fvecs(
            self.args.base_path, numbers.start, len(numbers)
        )

    def insert(self, collection: int, round_number: int) -> None:
        numbers, vectors = self.rows(collection, round_number)
        answer = HARNESS.request_json(
            f"{self.url}/api/v2/collections/{self.ids[collection]}/records/batch",
            method="POST",
            body={
                "records": [
                    {"id": f"v{number}", "vector": vector}
                    for number, vector in zip(numbers, vectors, strict=True)
                ]
            },
            timeout=300,
        )
        HARNESS.require_complete_insert(answer, len(numbers))

    def flush(self, collection: int) -> None:
        HARNESS.force_flush_via_flight(
            "127.0.0.1", self.args.port, self.ids[collection]
        )

    def query(self, collection: int) -> tuple[float, float]:
        """Recall and milliseconds of one query near a row of the collection."""
        numbers: list[int] = []
        vectors: list[list[float]] = []
        for round_number in range(self.args.rounds):
            more, loaded = self.rows(collection, round_number)
            numbers.extend(more)
            vectors.extend(loaded)
        # The middle of two rows: near the data, and equal to no stored vector.
        query = [
            (a + b) / 2
            for a, b in zip(vectors[0], vectors[len(vectors) // 2], strict=True)
        ]
        started = time.perf_counter()
        answer = HARNESS.request_json(
            f"{self.url}/api/v2/collections/{self.ids[collection]}/search",
            method="POST",
            body={"vector": query, "top_k": self.args.top_k},
            timeout=300,
        )
        elapsed = (time.perf_counter() - started) * 1000
        truth = {
            f"v{numbers[position]}"
            for position in exact_neighbours(vectors, query, self.args.top_k)
        }
        found = {hit["id"] for hit in answer["results"]}
        return len(found & truth) / len(truth), elapsed

    def ask_every_collection(self, ledger, stage: str) -> dict:
        # One at a time: the latency is a query's own, not a queue's.
        answers = [
            self.query(collection) for collection in range(self.args.collections)
        ]
        time.sleep(SCOPES_END_SECONDS)
        ledger.mark(stage)
        latencies = sorted(elapsed for _, elapsed in answers)
        return {
            "recall": sum(recall for recall, _ in answers) / len(answers),
            "p50_ms": HARNESS.percentile(latencies, 0.5),
            "p95_ms": HARNESS.percentile(latencies, 0.95),
        }


def resident_memory(pid: int) -> int | None:
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except OSError:  # no /proc: not Linux
        return None
    return HARNESS._parse_proc_status_rss(status)


def run(args: argparse.Namespace) -> dict:
    args.root = args.root.resolve()
    HARNESS.require_empty_directory(args.root)
    available, args.dimension, _ = HARNESS.vector_source_geometry(
        args.base_path, "fvecs"
    )
    needed = args.collections * args.rounds * args.rows_per_flush
    if needed > available:
        raise SystemExit(f"the corpus has {available} rows, this bed needs {needed}")
    HARNESS.write_config(
        args.root / "benchmark.toml",
        args.root,
        args.port,
        args.write_buffer_mb,
        needed,
        args.storage_url,
        # Only the explicit flushes below may run, so that each stage is known.
        flush_interval_secs=86_400,
    )
    bed = Bed(args)
    result = {
        "collections": args.collections,
        "rows_per_collection": args.rounds * args.rows_per_flush,
        "rows_per_flush": args.rows_per_flush,
        "rounds": args.rounds,
        "dimension": args.dimension,
        "corpus": str(args.base_path),
        "binary_sha256": HARNESS.sha256(args.binary),
        "storage_url": args.storage_url,
        "s3_endpoint": args.s3_endpoint,
        "machine": HARNESS.machine(),
        "memory_bytes": {},
    }
    everyone = range(args.collections)
    began = time.monotonic()
    objects = HARNESS.S3PaxGeometry(
        args.storage_url, args.root / "s3-pax-snapshot", args.s3_endpoint
    )
    objects.require_empty_prefix()
    server = bed.server("server-write.log", HARNESS.SERVER_DEFAULT_LOCAL_DISK)
    try:
        server.start()
        ledger = HARNESS.StageLedger(bed.url, server.process.pid)
        ledger.mark("start")
        bed.ids = for_all(args.workers, bed.create, everyone)
        ledger.mark("create")
        for number in range(args.rounds):
            for_all(args.workers, partial(bed.insert, round_number=number), everyone)
            ledger.mark(f"insert_{number}")
            result["memory_bytes"][f"insert_{number}"] = resident_memory(
                server.process.pid
            )
            for_all(args.workers, bed.flush, everyone)
            time.sleep(SCOPES_END_SECONDS)
            ledger.mark(f"flush_{number}")
            result["memory_bytes"][f"flush_{number}"] = resident_memory(
                server.process.pid
            )
        wait_for_merges(bed.url, args.settle_timeout_secs)
        ledger.mark("settle")
        result["write_stages"] = ledger.stages
        inventory = HARNESS.settled_inventory(objects)
        result["storage"] = {
            "segments": inventory["segment_count"],
            "segment_bytes": inventory["bytes"],
            # Merged inputs are removed some time after the merge.
            "all_object_bytes": sum(item["size"] for item in objects._list_objects()),
        }
        server.stop()
        server = bed.server("server-read.log", None)
        server.start()
        server.startup()  # its background work belongs to the start
        ledger = HARNESS.StageLedger(bed.url, server.process.pid)
        ledger.mark("start")
        result["first_query"] = bed.ask_every_collection(ledger, "first_query")
        result["memory_bytes"]["first_query"] = resident_memory(server.process.pid)
        result["read_stages"] = ledger.stages
    finally:
        server.stop()
    result["elapsed_seconds"] = round(time.monotonic() - began, 1)
    return result


def wait_for_merges(server: str, timeout_seconds: float, quiet: float = 10) -> None:
    """Until no merge has ended and no request was sent for ``quiet`` seconds."""
    deadline = time.monotonic() + timeout_seconds
    seen, since = None, time.monotonic()
    while time.monotonic() - since < quiet:
        text = HARNESS.scrape_text(server)
        now = (
            HARNESS.parse_prometheus(text).get("proximadb_compactions_total"),
            HARNESS.provider_usage("", text)["requests_by_kind"],
        )
        if now != seen:
            seen, since = now, time.monotonic()
        if time.monotonic() > deadline:
            raise RuntimeError(f"the store was not quiet within {timeout_seconds} s")
        time.sleep(1)


def write_costs(result: dict, read_price: float, write_price: float) -> dict:
    """Everything that writing the rows sent to the store, per million rows, and what
    is stored per row. The prices are per million requests: an estimate, not a bill."""
    stages = [
        stage
        for name, stage in result["write_stages"].items()
        if name.startswith(("insert_", "flush_")) or name == "settle"
    ]
    rows = result["collections"] * result["rounds"] * result["rows_per_flush"]
    kinds = {
        kind: sum(stage["requests_by_kind"].get(kind, 0) for stage in stages)
        for kind in sorted(
            {kind for stage in stages for kind in stage["requests_by_kind"]}
        )
    }
    cpu = [stage["cpu_seconds"] for stage in stages]
    return {
        "requests_by_kind": {kind: count * 1e6 / rows for kind, count in kinds.items()},
        "usd_requests": (
            FRONTIER.request_usd(kinds, read_price, write_price) * 1e6 / rows
            if kinds
            else None
        ),
        "cpu_seconds": None if None in cpu else sum(cpu) * 1e6 / rows,
        "compactions": sum(stage["compactions"] for stage in stages),
        "stored_bytes_per_row": result["storage"]["segment_bytes"] / rows,
    }


def requests_per_flush(result: dict) -> dict[str, float] | None:
    """Requests by kind for one flush, from the flush stages; None if merges ran
    during them, because their requests cannot be told apart."""
    stages = [
        result["write_stages"][f"flush_{number}"] for number in range(result["rounds"])
    ]
    flushes = result["collections"] * result["rounds"]
    succeeded = sum(stage["flushes_by_result"].get("success", 0) for stage in stages)
    if succeeded != flushes:
        raise RuntimeError(f"{succeeded} of {flushes} flushes succeeded")
    if any(
        stage["compactions"] or stage["compaction_bytes_read"]
        for name, stage in result["write_stages"].items()
        if name not in ("start", "create")
    ):
        return None
    kinds = sorted({kind for stage in stages for kind in stage["requests_by_kind"]})
    return {
        kind: sum(stage["requests_by_kind"].get(kind, 0) for stage in stages) / flushes
        for kind in kinds
    }


def flush_sizes(text: str) -> list[int]:
    try:
        sizes = [int(part) for part in text.split(",")]
    except ValueError:
        sizes = []
    if not sizes or min(sizes) < 1 or len(set(sizes)) != len(sizes):
        raise argparse.ArgumentTypeError("use different whole numbers, as 100,250,1000")
    return sizes


def shown(value: float | None, digits: int = 1) -> str:
    return "missing" if value is None else f"{value:.{digits}f}"


def table(results: list[dict]) -> str:
    lines = [
        f"Store: S3 API at {results[0]['s3_endpoint']}. Latency only ranks these beds "
        "against each other. Dollars are list prices times counted requests, not a bill.",
        "",
        "| collections | rows each | rows per flush | requests per flush | requests/M rows "
        "| $/M rows | merges | B/row | first query recall | p50 ms | p95 ms | reads per query | s |",
        "|" + "---|" * 13,
    ]
    for result in results:
        flush, costs = result["requests_per_flush"], result["per_million_rows"]
        first = result["first_query"]
        asked = result["read_stages"]["first_query"]["requests_by_kind"]
        reads = sum(asked.get(kind, 0) for kind in FRONTIER.READ_KINDS)
        cells = [
            result["collections"],
            result["rows_per_collection"],
            result["rows_per_flush"],
            "missing (merges ran)" if flush is None else shown(sum(flush.values())),
            shown(sum(costs["requests_by_kind"].values()) or None, 0),
            shown(costs["usd_requests"], 2),
            f"{costs['compactions']:.0f}",
            shown(costs["stored_bytes_per_row"], 0),
            shown(first["recall"], 4),
            shown(first["p50_ms"]),
            shown(first["p95_ms"]),
            shown(reads / result["collections"] if asked else None),
            shown(result["elapsed_seconds"], 0),
        ]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument(
        "--root", type=Path, required=True, help="a new or empty directory"
    )
    parser.add_argument("--base-path", type=Path, required=True, help="fvecs corpus")
    parser.add_argument("--storage-url", required=True, help="s3:// prefix, empty")
    parser.add_argument("--s3-endpoint", required=True)
    parser.add_argument("--collections", type=int, default=1_000)
    parser.add_argument("--rows-per-collection", type=int, default=1_000)
    parser.add_argument(
        "--flush-rows",
        type=flush_sizes,
        default=[100, 250, 1_000],
        help="the flush sizes, one bed each",
    )
    parser.add_argument("--settle-timeout-secs", type=float, default=1_800)
    parser.add_argument("--read-price", type=float, default=0.40)
    parser.add_argument("--write-price", type=float, default=5.00)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--write-buffer-mb", type=int, default=4096)
    parser.add_argument("--port", type=int, default=5690)
    args = parser.parse_args()
    uneven = [size for size in args.flush_rows if args.rows_per_collection % size]
    if uneven:
        raise SystemExit(f"--rows-per-collection is no multiple of {uneven}")
    root, url = args.root.resolve(), args.storage_url.rstrip("/")
    HARNESS.require_empty_directory(root)
    results = []
    for size in args.flush_rows:
        name = f"flush-{size:05d}"
        args.root, args.storage_url = root / name, f"{url}/{name}"
        args.rows_per_flush, args.rounds = size, args.rows_per_collection // size
        result = run(args)
        output = args.root / "result.json"
        # The stages are worth keeping when a flush failed and the figures are refused.
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        result["requests_per_flush"] = requests_per_flush(result)
        result["per_million_rows"] = write_costs(
            result, args.read_price, args.write_price
        )
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(f"result: {output}", flush=True)
        results.append(result)
    print(table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
