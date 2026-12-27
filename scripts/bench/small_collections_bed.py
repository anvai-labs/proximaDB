#!/usr/bin/env python3
"""What many small collections cost: requests per flush, memory and first queries.

The other shapes of the cost study hold one large collection, where a flush
writes one large segment. Here ``--collections`` collections of one server each
get ``--rows-per-flush`` rows and are then flushed, ``--rounds`` times over. The
result holds, per stage, what the server sent to the object store, its CPU time
and its memory; then one query to every collection from a fresh server without a
disk cache, checked against the exact neighbours.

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

SPEC = importlib.util.spec_from_file_location(
    "sift_get_reduction_acceptance",
    Path(__file__).resolve().parent / "sift1m_get_reduction.py",
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("cannot load sift1m_get_reduction.py")
HARNESS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HARNESS)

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
        "rows_per_flush": args.rows_per_flush,
        "rounds": args.rounds,
        "dimension": args.dimension,
        "corpus": str(args.base_path),
        "binary_sha256": HARNESS.sha256(args.binary),
        "storage_url": args.storage_url,
        "machine": HARNESS.machine(),
        "memory_bytes": {},
    }
    everyone = range(args.collections)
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
        result["write_stages"] = ledger.stages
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
    return result


def requests_per_flush(result: dict) -> dict[str, float]:
    """Requests by kind for one flush, from the flush stages."""
    stages = [
        result["write_stages"][f"flush_{number}"] for number in range(result["rounds"])
    ]
    flushes = result["collections"] * result["rounds"]
    succeeded = sum(stage["flushes_by_result"].get("success", 0) for stage in stages)
    if succeeded != flushes or any(stage["compactions"] for stage in stages):
        raise RuntimeError(
            f"{succeeded} of {flushes} flushes succeeded and compactions ran in "
            f"{sum(stage['compactions'] > 0 for stage in stages)} flush stages: "
            "requests per flush would be wrong (use fewer --rounds)"
        )
    kinds = sorted({kind for stage in stages for kind in stage["requests_by_kind"]})
    return {
        kind: sum(stage["requests_by_kind"].get(kind, 0) for stage in stages) / flushes
        for kind in kinds
    }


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
    parser.add_argument("--rows-per-flush", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--write-buffer-mb", type=int, default=4096)
    parser.add_argument("--port", type=int, default=5690)
    args = parser.parse_args()
    result = run(args)
    output = args.root / "result.json"
    # The stages are worth keeping when the figure per flush is refused.
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    result["requests_per_flush"] = requests_per_flush(result)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps({key: result[key] for key in ("requests_per_flush", "first_query")})
    )
    print(f"result: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
