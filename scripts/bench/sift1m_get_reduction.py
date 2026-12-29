#!/usr/bin/env python3
"""Auditable SIFT1M GET-reduction acceptance harness.

This harness owns the server processes it measures and refuses to publish a
result unless:

* the binary comes from an optimized Cargo profile;
* the SIFT files have the requested cardinality and dimension;
* live PAX footer row counts sum to the full corpus;
* segment paths/sizes/row counts are stable after async compaction;
* the collection's unflushed-WAL byte gauge is zero;
* the physical object-store GET/byte counters are present; and
* recall is computed against full-corpus SIFT ground truth.

It measures three distinct states with fresh result/DRAM caches:

1. post-write: cache_on_write=all unless --cache-on-write, before restart;
2. local_disk_warm: restart with the persistent local-disk tier; and
3. object_cold: restart without the local-disk tier (diagnostic baseline).

The default local backend meters the same physical read seam used by
object-store backends. Pass ``--storage-url az://... --azurite`` to exercise
the production Azure backend over HTTP. Azurite latency is local-emulator
evidence, not a production Azure WAN-latency claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

PAX_MAGIC = b"PAXSEG01"
PAX_HEADER_MAGIC = b"PXH1"
A0_MAGIC = b"PXA0"
AZURE_COALESCE_GAP_BYTES = 1024 * 1024
AZURE_COALESCE_RANGE_BYTES = 4 * 1024 * 1024
METRICS = (
    "proximadb_object_store_gets_total",
    "proximadb_object_store_bytes_read_total",
    # TD-PAXDIR-1 D7: GET + LIST + HEAD, the P5b gate's request count.
    "proximadb_object_store_requests_total",
    "proximadb_object_store_provider_requests_total",
    "proximadb_survivor_cache_hits",
    "proximadb_survivor_cache_misses",
    "proximadb_survivor_cache_bytes",
    "proximadb_segment_invariants_cache_hits_total",
    "proximadb_segment_invariants_cache_misses_total",
    "proximadb_segment_invariants_cache_bytes",
    "proximadb_cache_local_disk_hits_total",
    "proximadb_cache_local_disk_misses_total",
    "proximadb_cache_local_disk_bytes",
    "proximadb_compactions_total",
    "proximadb_compaction_bytes_read_total",
    "proximadb_compaction_bytes_written_total",
    "proximadb_compaction_memory_reserved_bytes",
    "proximadb_compaction_scratch_reserved_bytes",
    "proximadb_compaction_spill_total",
    "proximadb_wal_size_bytes",
    "proximadb_ivf_cells_total",
    "proximadb_ivf_cells_probed_total",
    "proximadb_ivf_probed_rows_total",
    "proximadb_ivf_region_a_bytes_read_total",
    "proximadb_ivf_region_b_bytes_read_total",
    "proximadb_ivf_fetch_rounds_total",
    "proximadb_ivf_whole_region_fallback_total",
    "proximadb_read_ranges_fetch_rounds_total",
    "proximadb_read_ranges_max_inflight",
    "proximadb_pax_metadata_ops_agg_total",
    # Rows the first stage of a search hands to the second, and the searches that
    # did: the server's own count of a search's candidates.
    "proximadb_pax_deferred_candidates_agg_total",
    "proximadb_pax_deferred_searches_agg_total",
    "proximadb_ivf_probe_rank_us_agg_total",
    "proximadb_ivf_probe_rank_calls_agg_total",
    "proximadb_region_b_rerank_us_agg_total",
    "proximadb_region_d_fetch_decode_us_agg_total",
    "proximadb_rehydrate_us_agg_total",
    "proximadb_cascade_total_us_agg_total",
    # TD-FPRUNE-1 PR-A: filtered Stage F, per-tier GETs, LIST split.
    "proximadb_stage_f_calls_agg_total",
    "proximadb_stage_f_blocks_agg_total",
    "proximadb_stage_f_blocks_pruned_footer_agg_total",
    "proximadb_stage_f_blocks_pruned_decode_agg_total",
    "proximadb_stage_f_rows_decoded_agg_total",
    "proximadb_stage_f_rows_matched_agg_total",
    "proximadb_stage_f_fetch_us_agg_total",
    "proximadb_stage_f_decode_us_agg_total",
    "proximadb_pax_tier_get_ops_agg_total",
    "proximadb_pax_tier_get_bytes_agg_total",
    "proximadb_object_store_lists_total",
)

# TD-FPRUNE-1 PR-A: one dated request-price set for the $/M-queries estimate.
# AWS S3 Standard us-east-1 list prices, as cited across the in-repo cost docs;
# no dated rate card lives in this repo (it is AnvaiOps'), so this is a
# public-list-price estimate, not a billing figure. HEAD is priced as a GET;
# same-region transfer is free, so bytes carry no request cost here.
REQUEST_PRICES = {
    "source": "AWS S3 Standard us-east-1 public list prices",
    "as_of": "2026-10-29",
    "usd_per_million_get": 0.40,
    "usd_per_million_head": 0.40,
    "usd_per_million_list": 5.00,
}

# The SST `CacheTier` labels (src/storage/engines/sst/metrics.rs TIER_LABELS).
PAX_TIER_LABELS = (
    "IdxA",
    "Ctl",
    "Meta",
    "ProbeA",
    "Surv",
    "OID",
    "FiltD",
    "Rehyd",
    "Polsh",
)
# Tiers that read Region D (scalar/metadata blocks): the top-k OID resolve,
# the filtered Stage F pass and the top-k rehydration.
REGION_D_TIERS = ("OID", "FiltD", "Rehyd")


def directory_size_bytes(root: Path) -> int:
    """Return allocated logical bytes below ``root`` without following links."""
    if not root.exists():
        return 0
    total = 0
    stack = [root]
    while stack:
        directory = stack.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except FileNotFoundError:
                        # Spill phases atomically retire runs while sampling.
                        # A disappearing entry contributes zero to this sample.
                        continue
        except FileNotFoundError:
            # A completed task may reclaim its whole directory after it was
            # queued by the parent scan.
            continue
    return total


class ProcessScratchSampler:
    """Low-rate external sampler for one server and its admitted scratch root."""

    def __init__(
        self,
        process_id: int,
        scratch_root: Path,
        interval_seconds: float = 0.25,
    ):
        if process_id <= 0:
            raise RuntimeError("resource sampler requires a positive process id")
        if interval_seconds <= 0:
            raise RuntimeError("resource sampler interval must be positive")
        self.process_id = process_id
        self.scratch_root = scratch_root
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: Exception | None = None
        self._sample_count = 0
        self._baseline_rss: int | None = None
        self._peak_rss = 0
        self._baseline_scratch: int | None = None
        self._peak_scratch = 0

    def _process_rss_bytes(self) -> int:
        proc_statm = Path(f"/proc/{self.process_id}/statm")
        if proc_statm.exists():
            fields = proc_statm.read_text().split()
            if len(fields) < 2:
                raise RuntimeError(
                    f"cannot parse RSS for server process {self.process_id}"
                )
            return int(fields[1]) * os.sysconf("SC_PAGE_SIZE")
        completed = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(self.process_id)],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        raw = completed.stdout.strip()
        if completed.returncode != 0 or not raw:
            raise RuntimeError(
                f"cannot sample RSS for server process {self.process_id}"
            )
        return int(raw.splitlines()[-1].strip()) * 1024

    def _scratch_bytes(self) -> int:
        return directory_size_bytes(self.scratch_root)

    def sample_once(self) -> None:
        rss = self._process_rss_bytes()
        scratch = self._scratch_bytes()
        if self._baseline_rss is None:
            self._baseline_rss = rss
            self._baseline_scratch = scratch
        self._peak_rss = max(self._peak_rss, rss)
        self._peak_scratch = max(self._peak_scratch, scratch)
        self._sample_count += 1

    def _run(self) -> None:
        try:
            while not self._stop.wait(self.interval_seconds):
                self.sample_once()
        except Exception as error:  # surfaced synchronously by stop()
            self._error = error
            self._stop.set()

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("resource sampler was already started")
        self.sample_once()
        self._thread = threading.Thread(
            target=self._run,
            name="proximadb-benchmark-resource-sampler",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=max(5.0, self.interval_seconds * 4))
        self._thread = None
        if self._error is not None:
            raise RuntimeError(f"resource sampler failed: {self._error}")

    def snapshot(self) -> dict:
        if self._sample_count == 0:
            raise RuntimeError("resource sampler recorded no samples")
        baseline_rss = self._baseline_rss or 0
        baseline_scratch = self._baseline_scratch or 0
        return {
            "sample_interval_seconds": self.interval_seconds,
            "sample_count": self._sample_count,
            "baseline_process_rss_bytes": baseline_rss,
            "peak_process_rss_bytes": self._peak_rss,
            "peak_process_rss_delta_bytes": max(0, self._peak_rss - baseline_rss),
            "baseline_scratch_bytes": baseline_scratch,
            "peak_scratch_bytes": self._peak_scratch,
            "peak_scratch_delta_bytes": max(0, self._peak_scratch - baseline_scratch),
        }


def compute_profile(machine: str | None = None) -> dict:
    """Describe the kernels this fixed Euclidean PAX benchmark exercises."""
    architecture = (machine or platform.machine()).lower()
    if architecture in {"arm64", "aarch64"}:
        sq8_kernel = "neon_fused_decode_distance"
        dispatch = "compile_time_aarch64"
    elif architecture in {"x86_64", "amd64"}:
        sq8_kernel = "avx2_or_scalar_fused_decode_distance"
        dispatch = "runtime_feature_detection"
    else:
        sq8_kernel = "scalar_fused_decode_distance"
        dispatch = "portable_fallback"
    return {
        "architecture": architecture,
        # The label follows what the server said of the collection when it was asked after it was
        # made, and the option until then: it was fixed to euclidean_l2 while a collection was cosine.
        "distance_metric": "cosine"
        if (COLLECTION_METRIC or DISTANCE_METRIC) == "cosine"
        else "euclidean_l2",
        "region_a_filter_kernel": "rabitq_query_bound_lookup_table",
        "region_b_sq8_l2_kernel": sq8_kernel,
        "dispatch": dispatch,
        "gpu_role": "not_used_by_pax_rabitq_sq8_search",
        "source": {
            "rerank_call": "src/storage/engines/sst/segment_format.rs",
            "sq8_dispatch": (
                "crates/horizontal/proximadb-codec/src/baseline/functions/sq8.rs"
            ),
        },
    }


def machine() -> dict:
    """What latency and CPU time depend on: the CPU model, the host's CPU count and
    the container's limit on it (cgroup v2, None without one). No host name."""
    try:
        models = re.findall(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(), re.M)
    except OSError:  # not Linux
        models = []
    try:
        cpu_limit = Path("/sys/fs/cgroup/cpu.max").read_text().strip()
    except OSError:
        cpu_limit = None
    return {
        "cpu_model": models[0] if models else platform.processor(),
        "cpus": os.cpu_count(),
        "cpu_limit": cpu_limit,
        "platform": platform.platform(terse=True),
    }


def request_json(
    url: str, method: str = "GET", body: object | None = None, timeout: int = 180
) -> dict:
    data = None if body is None else json.dumps(body).encode()
    headers = {} if data is None else {"Content-Type": "application/json"}
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read()
    return json.loads(payload) if payload else {}


def count_fixed_records(path: Path, scalar_bytes: int) -> tuple[int, int]:
    with path.open("rb") as source:
        header = source.read(4)
    if len(header) != 4:
        raise RuntimeError(f"{path}: missing vector header")
    dimension = struct.unpack("<i", header)[0]
    if dimension <= 0:
        raise RuntimeError(f"{path}: invalid dimension {dimension}")
    record_bytes = 4 + dimension * scalar_bytes
    size = path.stat().st_size
    if size % record_bytes:
        raise RuntimeError(f"{path}: {size} bytes is not a multiple of {record_bytes}")
    return size // record_bytes, dimension


def read_fvecs(path: Path, start: int, count: int) -> list[list[float]]:
    total, dimension = count_fixed_records(path, 4)
    if start < 0 or count <= 0 or start + count > total:
        raise RuntimeError(f"{path}: requested [{start}, {start + count}) of {total}")
    record_bytes = 4 + 4 * dimension
    vectors: list[list[float]] = []
    with path.open("rb") as source:
        source.seek(start * record_bytes)
        for _ in range(count):
            record = source.read(record_bytes)
            encoded_dimension = struct.unpack_from("<i", record, 0)[0]
            if encoded_dimension != dimension:
                raise RuntimeError(f"{path}: variable dimension encountered")
            vectors.append(list(struct.unpack_from(f"<{dimension}f", record, 4)))
    return vectors


def inspect_u8bin(path: Path) -> tuple[int, int, int]:
    """Return physical rows, dimension, and source-declared rows.

    BIGANN publishes one 1B-row object and defines smaller corpora as byte
    prefixes. A prefix therefore retains the 1B source header while its
    physical payload contains fewer rows. Both counts are evidence: callers
    must bound reads by the physical payload and record the declared count.
    """
    with path.open("rb") as source:
        header = source.read(8)
    if len(header) != 8:
        raise RuntimeError(f"{path}: missing u8bin header")
    declared_rows, dimension = struct.unpack("<II", header)
    if declared_rows <= 0 or dimension <= 0:
        raise RuntimeError(
            f"{path}: invalid u8bin shape ({declared_rows}, {dimension})"
        )
    payload_bytes = path.stat().st_size - len(header)
    if payload_bytes < 0 or payload_bytes % dimension:
        raise RuntimeError(f"{path}: partial dense row in u8bin payload")
    physical_rows = payload_bytes // dimension
    if physical_rows <= 0 or physical_rows > declared_rows:
        raise RuntimeError(
            f"{path}: physical rows {physical_rows} are outside declared "
            f"range 1..{declared_rows}"
        )
    return physical_rows, dimension, declared_rows


def vector_source_geometry(path: Path, vector_format: str) -> tuple[int, int, int]:
    if vector_format == "fvecs":
        rows, dimension = count_fixed_records(path, 4)
        return rows, dimension, rows
    if vector_format == "u8bin":
        return inspect_u8bin(path)
    raise RuntimeError(f"unsupported vector format: {vector_format}")


def read_u8bin(path: Path, start: int, count: int) -> list[list[float]]:
    total, dimension, _ = inspect_u8bin(path)
    if start < 0 or count <= 0 or start + count > total:
        raise RuntimeError(f"{path}: requested [{start}, {start + count}) of {total}")
    vectors: list[list[float]] = []
    with path.open("rb") as source:
        source.seek(8 + start * dimension)
        for _ in range(count):
            record = source.read(dimension)
            if len(record) != dimension:
                raise RuntimeError(f"{path}: truncated u8bin vector")
            vectors.append([float(value) for value in record])
    return vectors


def read_vectors(
    path: Path, vector_format: str, start: int, count: int
) -> list[list[float]]:
    if vector_format == "fvecs":
        return read_fvecs(path, start, count)
    if vector_format == "u8bin":
        return read_u8bin(path, start, count)
    raise RuntimeError(f"unsupported vector format: {vector_format}")


def read_ivecs(path: Path, start: int, count: int) -> list[list[int]]:
    total, dimension = count_fixed_records(path, 4)
    if start < 0 or count <= 0 or start + count > total:
        raise RuntimeError(f"{path}: requested [{start}, {start + count}) of {total}")
    record_bytes = 4 + 4 * dimension
    vectors: list[list[int]] = []
    with path.open("rb") as source:
        source.seek(start * record_bytes)
        for _ in range(count):
            record = source.read(record_bytes)
            encoded_dimension = struct.unpack_from("<i", record, 0)[0]
            if encoded_dimension != dimension:
                raise RuntimeError(f"{path}: variable dimension encountered")
            vectors.append(list(struct.unpack_from(f"<{dimension}i", record, 4)))
    return vectors


def count_bigann_truth_records(path: Path) -> tuple[int, int]:
    with path.open("rb") as source:
        header = source.read(8)
    if len(header) != 8:
        raise RuntimeError(f"{path}: missing BIGANN ground-truth header")
    rows, width = struct.unpack("<II", header)
    if rows <= 0 or width <= 0:
        raise RuntimeError(
            f"{path}: invalid BIGANN ground-truth shape ({rows}, {width})"
        )
    expected_bytes = 8 + rows * width * 8
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise RuntimeError(
            f"{path}: BIGANN ground truth has {actual_bytes} bytes, "
            f"expected {expected_bytes}"
        )
    return rows, width


def count_truth_records(path: Path, truth_format: str) -> tuple[int, int]:
    if truth_format == "ivecs":
        return count_fixed_records(path, 4)
    if truth_format == "bigann-bin":
        return count_bigann_truth_records(path)
    raise RuntimeError(f"unsupported ground-truth format: {truth_format}")


def read_bigann_truth_ids(path: Path, start: int, count: int) -> list[list[int]]:
    total, width = count_bigann_truth_records(path)
    if start < 0 or count <= 0 or start + count > total:
        raise RuntimeError(f"{path}: requested [{start}, {start + count}) of {total}")
    row_bytes = width * 4
    vectors: list[list[int]] = []
    with path.open("rb") as source:
        source.seek(8 + start * row_bytes)
        for _ in range(count):
            record = source.read(row_bytes)
            if len(record) != row_bytes:
                raise RuntimeError(f"{path}: truncated BIGANN truth ID row")
            vectors.append(list(struct.unpack(f"<{width}i", record)))
    return vectors


def read_truth_ids(
    path: Path, truth_format: str, start: int, count: int
) -> list[list[int]]:
    if truth_format == "ivecs":
        return read_ivecs(path, start, count)
    if truth_format == "bigann-bin":
        return read_bigann_truth_ids(path, start, count)
    raise RuntimeError(f"unsupported ground-truth format: {truth_format}")


def iter_fvec_batches(path: Path, count: int, batch_size: int):
    total, dimension = count_fixed_records(path, 4)
    if count > total:
        raise RuntimeError(f"{path}: requested {count} of {total} vectors")
    record_bytes = 4 + 4 * dimension
    with path.open("rb") as source:
        next_id = 0
        while next_id < count:
            batch = []
            for _ in range(min(batch_size, count - next_id)):
                record = source.read(record_bytes)
                encoded_dimension = struct.unpack_from("<i", record, 0)[0]
                if encoded_dimension != dimension:
                    raise RuntimeError(f"{path}: variable dimension encountered")
                batch.append(
                    {
                        "id": f"v{next_id}",
                        "vector": list(struct.unpack_from(f"<{dimension}f", record, 4)),
                    }
                )
                next_id += 1
            yield batch


def iter_u8bin_batches(path: Path, count: int, batch_size: int):
    total, dimension, _ = inspect_u8bin(path)
    if count > total:
        raise RuntimeError(f"{path}: requested {count} of {total} vectors")
    with path.open("rb") as source:
        source.seek(8)
        next_id = 0
        while next_id < count:
            batch = []
            for _ in range(min(batch_size, count - next_id)):
                record = source.read(dimension)
                if len(record) != dimension:
                    raise RuntimeError(f"{path}: truncated u8bin vector")
                batch.append(
                    {
                        "id": f"v{next_id}",
                        "vector": [float(value) for value in record],
                    }
                )
                next_id += 1
            yield batch


def iter_vector_batches(
    path: Path,
    vector_format: str,
    count: int,
    batch_size: int,
    metadata_cols: dict[str, str] | None = None,
):
    # TD-TIER-1 E1 filter arm: attach deterministic metadata props per record
    # index so a filtered phase has something server-side to filter on. The
    # expressions are evaluated against the record index `i` only (no
    # builtins) — they are bench-authored, not user input.
    offset = 0
    if vector_format == "fvecs":
        source = iter_fvec_batches(path, count, batch_size)
    elif vector_format == "u8bin":
        source = iter_u8bin_batches(path, count, batch_size)
    else:
        raise RuntimeError(f"unsupported vector format: {vector_format}")
    for batch in source:
        if metadata_cols:
            for k, record in enumerate(batch):
                i = offset + k
                record["props"] = {
                    name: eval(expr, {"__builtins__": {}}, {"i": i})  # noqa: S307
                    for name, expr in metadata_cols.items()
                }
        offset += len(batch)
        yield batch


def iter_vector_arrow_batches(
    path: Path,
    vector_format: str,
    count: int,
    batch_size: int,
    arrow_module=None,
):
    if arrow_module is None:
        try:
            import pyarrow as arrow_module
        except ImportError as error:
            raise RuntimeError(
                "Arrow Flight ingest requires PyArrow; run the harness with "
                "the repository Python environment"
            ) from error
    try:
        import numpy as np
    except ImportError as error:
        raise RuntimeError(
            "Arrow Flight ingest requires NumPy; run the harness with the "
            "repository Python environment"
        ) from error

    total, dimension, _ = vector_source_geometry(path, vector_format)
    if count > total:
        raise RuntimeError(f"{path}: requested {count} of {total} vectors")
    if vector_format == "fvecs":
        header_bytes = 0
        source_row_bytes = 4 + dimension * 4
    elif vector_format == "u8bin":
        header_bytes = 8
        source_row_bytes = dimension
    else:
        raise RuntimeError(f"unsupported vector format: {vector_format}")

    with path.open("rb") as source:
        source.seek(header_bytes)
        next_id = 0
        while next_id < count:
            rows = min(batch_size, count - next_id)
            encoded = source.read(rows * source_row_bytes)
            if len(encoded) != rows * source_row_bytes:
                raise RuntimeError(f"{path}: truncated {vector_format} batch")
            if vector_format == "fvecs":
                raw_ints = np.frombuffer(encoded, dtype="<i4").reshape(
                    rows, dimension + 1
                )
                if not np.all(raw_ints[:, 0] == dimension):
                    raise RuntimeError(f"{path}: variable fvec dimensions")
                vectors = (
                    np.frombuffer(encoded, dtype="<f4")
                    .reshape(rows, dimension + 1)[:, 1:]
                    .copy()
                )
            else:
                vectors = (
                    np.frombuffer(encoded, dtype=np.uint8)
                    .reshape(rows, dimension)
                    .astype(np.float32)
                )
            ids = arrow_module.array(
                [f"v{row}" for row in range(next_id, next_id + rows)],
                type=arrow_module.utf8(),
            )
            values = arrow_module.array(
                vectors.reshape(-1), type=arrow_module.float32()
            )
            vector_array = arrow_module.FixedSizeListArray.from_arrays(
                values, dimension
            )
            yield arrow_module.record_batch(
                [ids, vector_array],
                names=["id", "vector"],
            )
            next_id += rows


def summarize_values(values: list[int] | list[float]) -> dict:
    ordered = sorted(values)
    if not ordered:
        return {
            "min": None,
            "p50": None,
            "p95": None,
            "max": None,
            "mean": None,
        }
    return {
        "min": ordered[0],
        "p50": percentile(ordered, 0.50),
        "p95": percentile(ordered, 0.95),
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
    }


def fnv1a64(data: bytes) -> int:
    value = 0xCBF29CE484222325
    for byte in data:
        value ^= byte
        value = (value * 0x00000100000001B3) & 0xFFFFFFFFFFFFFFFF
    return value


def parse_a0_geometry(a0: bytes) -> dict:
    """Parse the persisted coarse-model shape without interpreting vectors."""
    if len(a0) < 48 or a0[:4] != A0_MAGIC:
        raise RuntimeError("invalid A0 coarse directory")
    if a0[4] != 1:
        raise RuntimeError(f"unsupported A0 version {a0[4]}")
    n_comp = struct.unpack_from("<H", a0, 6)[0]
    cells = struct.unpack_from("<I", a0, 8)[0]
    dimension = struct.unpack_from("<I", a0, 12)[0]
    seed = struct.unpack_from("<Q", a0, 16)[0]
    trained_rows = struct.unpack_from("<Q", a0, 24)[0]
    covered_rows = struct.unpack_from("<Q", a0, 32)[0]
    expected_length = (
        40
        + dimension * 4
        + n_comp * dimension * 4
        + cells * n_comp * 4
        + cells * 4
        + cells * 72
        + 8
    )
    if len(a0) != expected_length:
        raise RuntimeError(f"A0 length {len(a0)} != expected {expected_length}")
    stored_checksum = struct.unpack_from("<Q", a0, len(a0) - 8)[0]
    if fnv1a64(a0[:-8]) != stored_checksum:
        raise RuntimeError("A0 checksum mismatch")

    offset = 40 + dimension * 4 + n_comp * dimension * 4 + cells * n_comp * 4
    radii = list(struct.unpack_from(f"<{cells}f", a0, offset))
    offset += cells * 4
    cell_rows = []
    for _ in range(cells):
        row_begin, row_end = struct.unpack_from("<QQ", a0, offset)
        if row_end < row_begin:
            raise RuntimeError("A0 cell has a descending row range")
        cell_rows.append(row_end - row_begin)
        offset += 72
    if sum(cell_rows) != covered_rows:
        raise RuntimeError(
            f"A0 cell rows {sum(cell_rows)} != covered rows {covered_rows}"
        )
    nonempty = [rows for rows in cell_rows if rows]
    row_summary = summarize_values(cell_rows)
    mean_rows = row_summary["mean"] or 0.0
    return {
        "coarse_cells": cells,
        "coarse_components": n_comp,
        "coarse_dimension": dimension,
        "coarse_seed": seed,
        "coarse_trained_rows": trained_rows,
        "coarse_rows_covered": covered_rows,
        "training_rows_per_cell": (trained_rows / cells if cells else None),
        "empty_cells": cells - len(nonempty),
        "empty_cell_fraction": ((cells - len(nonempty)) / cells if cells else None),
        "cell_rows": cell_rows,
        "cell_row_summary": row_summary,
        "cell_row_max_to_mean": (max(cell_rows) / mean_rows if mean_rows else None),
        "radii": radii,
        "radius_summary": summarize_values(radii),
    }


def parse_pax(path: Path, root: Path) -> dict:
    size = path.stat().st_size
    if size < 25:
        raise RuntimeError(f"{path}: too short for a coalesced PAX segment")
    with path.open("rb") as segment:
        header = segment.read(72)
        segment.seek(-16, os.SEEK_END)
        tail = segment.read(16)
        if tail[8:] != PAX_MAGIC:
            raise RuntimeError(f"{path}: missing coalesced PAX tail")
        footer_len = struct.unpack_from("<Q", tail, 0)[0]
        if footer_len < 9 or footer_len + 16 > size:
            raise RuntimeError(f"{path}: invalid footer length {footer_len}")
        segment.seek(-(16 + footer_len), os.SEEK_END)
        footer_prefix = segment.read(9)
    if footer_prefix[0] != 1:
        raise RuntimeError(f"{path}: unsupported footer version {footer_prefix[0]}")
    if header[:4] != PAX_HEADER_MAGIC:
        raise RuntimeError(f"{path}: legacy PAX layout cannot prove row count")
    coarse = {}
    a0_offset, a0_length = struct.unpack_from("<QQ", header, 56)
    if a0_length > 0:
        if a0_length < 48:
            raise RuntimeError(f"{path}: invalid A0 length {a0_length}")
        if a0_offset + a0_length > size:
            raise RuntimeError(
                f"{path}: A0 extents [{a0_offset}+{a0_length}] exceed the "
                f"segment ({size} B) — offsets 56..72 are body bytes on the "
                "pre-collapse 56-byte-header v1 layout (legacy layouts "
                "unsupported; harness beds are always freshly written)"
            )
        with path.open("rb") as segment:
            segment.seek(a0_offset)
            a0 = segment.read(a0_length)
        if len(a0) != a0_length:
            raise RuntimeError(f"{path}: truncated A0 directory")
        coarse = parse_a0_geometry(a0)
    return {
        "path": str(path.relative_to(root)),
        "bytes": size,
        "rows": struct.unpack_from("<Q", footer_prefix, 1)[0],
        "layout_version": header[4],
        "mtime_ns": path.stat().st_mtime_ns,
        **coarse,
    }


class UnsettledLayout(RuntimeError):
    """The store holds a segment that is not published yet."""


def published_segments(names: Iterable[str]) -> list[str]:
    """The PAX segments among `names`. A segment below `__compact/` or
    `__flush/` is an unpublished copy that no search reads, so the layout is not
    settled while one exists: the caller waits."""
    segments = [name for name in names if name.endswith(".pax")]
    for name in segments:
        if re.search(r"(^|/)__(compact|flush)/", name):
            raise UnsettledLayout(f"unpublished segment present: {name}")
    return segments


def pax_geometry(root: Path) -> dict:
    files = sorted(path for path in root.rglob("*.pax") if path.is_file())
    published_segments(str(path.relative_to(root)) for path in files)
    segments = [parse_pax(path, root) for path in files]
    return {
        "segment_count": len(segments),
        "row_count": sum(item["rows"] for item in segments),
        "bytes": sum(item["bytes"] for item in segments),
        "segments": segments,
    }


def materialize_footer_geometry(fetch_range, inventory: dict) -> dict:
    """TD-BENCH-2 fix: footer-only remote geometry, shared by the Azure and
    S3 readers. Proving a segment's row count needs the 72-byte header, the
    16-byte tail (footer length + PAX magic), the 9-byte footer prefix (row
    count), and optionally the small A0 directory — KBs of ranged reads per
    segment instead of whole-segment downloads (~267 MB), so settle cannot
    lose a materialize-vs-deadline race at high RTT. ``fetch_range(name,
    start, end)`` is the backend's inclusive byte-range primitive.
    """
    segments = []
    for blob in inventory["segments"]:
        name = blob["path"]
        size = int(blob["bytes"])
        if size < 25:
            raise RuntimeError(f"{name}: too short for a coalesced PAX segment")
        header = fetch_range(name, 0, 71)
        if header[:4] != PAX_HEADER_MAGIC:
            raise RuntimeError(f"{name}: legacy PAX layout cannot prove row count")
        tail = fetch_range(name, size - 16, size - 1)
        if tail[8:] != PAX_MAGIC:
            raise RuntimeError(f"{name}: missing coalesced PAX tail")
        footer_len = struct.unpack_from("<Q", tail, 0)[0]
        if footer_len < 9 or footer_len + 16 > size:
            raise RuntimeError(f"{name}: invalid footer length {footer_len}")
        footer_start = size - (16 + footer_len)
        footer_prefix = fetch_range(name, footer_start, footer_start + 8)
        if footer_prefix[0] != 1:
            raise RuntimeError(f"{name}: unsupported footer version {footer_prefix[0]}")
        coarse = {}
        # A0 presence is authoritative from the header's a0 extents (same
        # offsets in every layout version; the post-collapse v1 writer emits
        # the coarse directory in v1 segments — header[4]==3 is the retired
        # two-level marker).
        a0_offset, a0_length = struct.unpack_from("<QQ", header, 56)
        if a0_length >= 48:
            if a0_offset + a0_length > size:
                # Offsets 56..72 hold segment BODY bytes on the pre-collapse
                # 56-byte-header v1 layout (SEG_HEADER_PREFIX_LEN was 56 at
                # 47bef62e); a junk u64 there means a legacy/misread header.
                # Fresh-prefix beds are always written by the current binary,
                # so reaching this is a provenance bug — fail loudly.
                raise RuntimeError(
                    f"{name}: A0 extents [{a0_offset}+{a0_length}] exceed the "
                    f"object ({size} B) — offsets 56..72 are body bytes, i.e. a "
                    "pre-collapse 56-byte-header v1 segment (legacy layouts "
                    "unsupported; harness beds are always freshly written)"
                )
            a0 = fetch_range(name, a0_offset, a0_offset + a0_length - 1)
            if len(a0) == a0_length:
                coarse = parse_a0_geometry(a0)
        segments.append(
            {
                "path": name,
                "bytes": size,
                "rows": struct.unpack_from("<Q", footer_prefix, 1)[0],
                "layout_version": header[4],
                "mtime_ns": 0,
                "blob_etag": str(blob.get("etag", "")),
                **coarse,
            }
        )
    return {
        "segment_count": len(segments),
        "row_count": sum(item["rows"] for item in segments),
        "bytes": sum(item["bytes"] for item in segments),
        "segments": segments,
    }


def live_pax_objects(objects: list[dict]) -> list[dict]:
    """The published PAX segments in a listing."""
    live = set(published_segments(str(item.get("name", "")) for item in objects))
    return [item for item in objects if item.get("name") in live]


def settled_inventory(geometry, timeout_seconds: int = 300) -> dict:
    """The inventory, once the store holds no unpublished segment."""
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            return geometry.inventory()
        except UnsettledLayout:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)


class AzureCliPaxGeometry:
    """Read final PAX geometry from Azure/Azurite without touching server metrics.

    Query GET counters live inside the measured server process. The Azure CLI
    inventory/download calls here are out-of-process evidence reads performed
    before query sweeps. They cannot inflate or warm ProximaDB's cache counters,
    although they may warm Azurite's host page cache.
    """

    def __init__(self, storage_url: str, snapshot_root: Path):
        parsed = urlparse(storage_url)
        if parsed.scheme not in {"adls", "az", "azure"}:
            raise RuntimeError(
                f"Azure geometry requires canonical az:// storage "
                f"(azure:// and adls:// aliases are accepted), got {storage_url}"
            )
        if not parsed.netloc:
            raise RuntimeError(f"Azure storage URL has no container: {storage_url}")
        self.container = parsed.netloc
        self.prefix = parsed.path.strip("/")
        self.snapshot_root = snapshot_root

    _AZ_TIMEOUT_SECS = 300

    @staticmethod
    def _run_bounded(command: list[str], timeout: int) -> str:
        """TD-RDSTRAT-12 §3 defensive: az CLI calls are bounded — a hung
        subprocess (telemetry/DNS/proxy stall) previously froze the settle
        loop forever with no error and no progress. Timeouts surface as
        RuntimeError, which the settle loop already treats as transient."""
        try:
            completed = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"az CLI timed out after {timeout}s: {command[2:4]}"
            ) from error
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f"az CLI failed ({error.returncode}): "
                f"{(error.stderr or '')[:400]}"
            ) from error
        return completed.stdout

    @staticmethod
    def _authentication_args() -> list[str]:
        """Forward an explicit connection string when the caller supplied one.

        Azure CLI does not consistently consume AZURE_STORAGE_CONNECTION_STRING
        as implicit auth across CLI versions. The benchmark already requires it
        for Azurite, so forwarding it makes inventory and snapshot reads use the
        same emulator endpoint as the measured server. Real Azure runs without
        this variable retain the CLI's normal identity/account resolution.
        """
        connection_string = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
        return (
            ["--connection-string", connection_string]
            if connection_string is not None
            else []
        )

    def _list_blobs(self) -> list[dict]:
        command = [
            "az",
            "storage",
            "blob",
            "list",
            "--container-name",
            self.container,
            "--output",
            "json",
        ]
        if self.prefix:
            command.extend(["--prefix", self.prefix])
        command.extend(self._authentication_args())
        payload = json.loads(self._run_bounded(command, self._AZ_TIMEOUT_SECS))
        if not isinstance(payload, list):
            raise RuntimeError("Azure CLI blob inventory was not a JSON list")
        # Azure's server-side prefix match is lexical, not path-segment aware:
        # requesting ``run-3m3`` also returns ``run-3m3-ncomp128``. Enforce the
        # canonical object-prefix boundary locally so geometry, empty-prefix
        # checks, and evidence snapshots cannot mix sibling benchmark beds.
        if self.prefix:
            descendant_prefix = f"{self.prefix}/"
            payload = [
                item
                for item in payload
                if str(item.get("name", "")) == self.prefix
                or str(item.get("name", "")).startswith(descendant_prefix)
            ]
        return payload

    def directory_objects(self) -> list[str]:
        return sorted(
            str(item.get("name", ""))
            for item in self._list_blobs()
            if str(item.get("name", "")).endswith(".pxcd")
        )

    def require_empty_prefix(self) -> None:
        blobs = self._list_blobs()
        if blobs:
            names = [item.get("name", "<unnamed>") for item in blobs[:5]]
            raise RuntimeError(
                "Azure benchmark prefix is not empty: "
                f"adls://{self.container}/{self.prefix}, first_blobs={names}"
            )

    def _snapshot_target(self, blob_name: str) -> Path:
        relative = PurePosixPath(blob_name)
        if relative.is_absolute() or any(
            component in {"", ".", ".."} for component in relative.parts
        ):
            raise RuntimeError(
                f"unsafe Azure blob name in geometry snapshot: {blob_name!r}"
            )
        return self.snapshot_root.joinpath(*relative.parts)

    def inventory(self) -> dict:
        segments = []
        for blob in live_pax_objects(self._list_blobs()):
            name = str(blob["name"])
            properties = blob.get("properties") or {}
            size = properties.get("contentLength", blob.get("contentLength"))
            if size is None:
                raise RuntimeError(f"Azure blob has no content length: {name}")
            segments.append(
                {
                    "path": name,
                    "bytes": int(size),
                    "etag": str(properties.get("etag", blob.get("etag", ""))),
                    "last_modified": str(
                        properties.get("lastModified", blob.get("lastModified", ""))
                    ),
                }
            )
        segments.sort(key=lambda item: item["path"])
        return {
            "segment_count": len(segments),
            "bytes": sum(item["bytes"] for item in segments),
            "segments": segments,
        }

    @staticmethod
    def stable_signature(inventory: dict) -> tuple:
        return tuple(
            (item["path"], item["bytes"], item["etag"])
            for item in inventory["segments"]
        )

    def _download_range(self, blob_name: str, start: int, end: int) -> bytes:
        """TD-BENCH-2 fix: inclusive byte-range fetch (KBs) instead of
        whole-segment downloads (~267 MB) — removes the
        materialize-vs-deadline race that silently discarded high-RTT arms."""
        target = self.snapshot_root / "range-scratch.bin"
        self.snapshot_root.mkdir(parents=True, exist_ok=True)
        command = [
            "az", "storage", "blob", "download",
            "--container-name", self.container,
            "--name", blob_name,
            "--file", str(target),
            "--overwrite", "true",
            "--start-range", str(start),
            "--end-range", str(end),
            "--no-progress", "--output", "none",
        ]
        command.extend(self._authentication_args())
        try:
            subprocess.run(
                command, check=True, capture_output=True,
                text=True, timeout=300,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"az ranged download timed out after 300s: {blob_name}[{start},{end}]"
            ) from error
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f"az ranged download failed ({error.returncode}) for "
                f"{blob_name}[{start},{end}]: {(error.stderr or '')[:400]}"
            ) from error
        return target.read_bytes()

    def materialize(self, inventory: dict) -> dict:
        return materialize_footer_geometry(self._download_range, inventory)


class S3PaxGeometry:
    """Read final PAX geometry from an S3-shaped endpoint (e.g. MinIO) via
    boto3, without touching server metrics.

    Same out-of-process contract as ``AzureCliPaxGeometry``: inventory and
    footer reads here cannot inflate or warm the measured ProximaDB process's
    cache counters. boto3 calls carry explicit connect/read timeouts so a hung
    endpoint fails the settle loop loudly instead of freezing it (the
    TD-BENCH-2 defensive posture, ported from the az CLI runner).
    """

    _CONNECT_TIMEOUT_SECS = 10
    _READ_TIMEOUT_SECS = 120

    def __init__(
        self,
        storage_url: str,
        snapshot_root: Path,
        endpoint_url: str,
        region: str = "us-east-1",
    ):
        parsed = urlparse(storage_url)
        if parsed.scheme != "s3":
            raise RuntimeError(
                f"S3 geometry requires canonical s3:// storage, got {storage_url}"
            )
        if not parsed.netloc:
            raise RuntimeError(f"S3 storage URL has no bucket: {storage_url}")
        if not endpoint_url:
            raise RuntimeError("S3 geometry requires an explicit endpoint URL")
        self.bucket = parsed.netloc
        self.prefix = parsed.path.strip("/")
        self.endpoint_url = endpoint_url
        self.region = region
        self.snapshot_root = snapshot_root
        try:
            import boto3
            import botocore.config
        except ImportError as error:
            raise RuntimeError(
                "S3 geometry requires boto3; run the harness with the "
                "repository Python environment"
            ) from error
        access_key = os.environ.get("AWS_ACCESS_KEY_ID")
        secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY")
        if not access_key or not secret_key:
            raise RuntimeError(
                "S3 geometry requires AWS_ACCESS_KEY_ID and "
                "AWS_SECRET_ACCESS_KEY in the environment"
            )
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            region_name=region,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=botocore.config.Config(
                s3={"addressing_style": "path"},
                connect_timeout=self._CONNECT_TIMEOUT_SECS,
                read_timeout=self._READ_TIMEOUT_SECS,
                retries={"max_attempts": 2},
            ),
        )

    def _list_objects(self) -> list[dict]:
        """Paginated key inventory under the configured prefix."""
        objects: list[dict] = []
        paginator = self._client.get_paginator("list_objects_v2")
        try:
            pages = (
                paginator.paginate(Bucket=self.bucket, Prefix=self.prefix)
                if self.prefix
                else paginator.paginate(Bucket=self.bucket)
            )
            for page in pages:
                for item in page.get("Contents", []):
                    objects.append(
                        {
                            "name": str(item["Key"]),
                            "size": int(item["Size"]),
                            "etag": str(item.get("ETag", "")).strip('"'),
                        }
                    )
        except Exception as error:
            raise RuntimeError(f"S3 list_objects_v2 failed: {error}") from error
        # S3's server-side prefix match is lexical, not path-segment aware:
        # prefix "run-1" also returns "run-10/...". Enforce the canonical
        # object-prefix boundary locally so geometry, empty-prefix checks,
        # and evidence snapshots cannot mix sibling benchmark beds (same
        # defense as the Azure reader).
        if self.prefix:
            descendant_prefix = f"{self.prefix}/"
            objects = [
                item
                for item in objects
                if item["name"] == self.prefix
                or item["name"].startswith(descendant_prefix)
            ]
        return objects

    def directory_objects(self) -> list[str]:
        return sorted(
            item["name"] for item in self._list_objects() if item["name"].endswith(".pxcd")
        )

    def require_empty_prefix(self) -> None:
        objects = self._list_objects()
        if objects:
            names = [item["name"] for item in objects[:5]]
            raise RuntimeError(
                f"S3 benchmark prefix is not empty: s3://{self.bucket}/{self.prefix}, "
                f"first_objects={names}"
            )

    def inventory(self) -> dict:
        segments = [
            {
                "path": item["name"],
                "bytes": item["size"],
                "etag": item["etag"],
            }
            for item in live_pax_objects(self._list_objects())
        ]
        segments.sort(key=lambda item: item["path"])
        return {
            "segment_count": len(segments),
            "bytes": sum(item["bytes"] for item in segments),
            "segments": segments,
        }

    @staticmethod
    def stable_signature(inventory: dict) -> tuple:
        return tuple(
            (item["path"], item["bytes"], item["etag"])
            for item in inventory["segments"]
        )

    def _download_range(self, key: str, start: int, end: int) -> bytes:
        """TD-BENCH-2 ranged fetch: inclusive byte range, KBs per read."""
        try:
            self.snapshot_root.mkdir(parents=True, exist_ok=True)
            response = self._client.get_object(
                Bucket=self.bucket, Key=key, Range=f"bytes={start}-{end}"
            )
            with response["Body"] as stream:
                return stream.read()
        except Exception as error:
            raise RuntimeError(
                f"S3 ranged read failed for {key}[{start},{end}]: {error}"
            ) from error

    def materialize(self, inventory: dict) -> dict:
        return materialize_footer_geometry(self._download_range, inventory)


class LocalPaxGeometry:
    """file:// adapter for the explicit-flush epoch proof: the same
    inventory / stable_signature contract as the remote readers, backed by
    the local PAX footer parser. Out-of-process by construction (reads the
    settle root, not server metrics)."""

    def __init__(self, sst_root: Path):
        self.sst_root = sst_root

    def require_empty_prefix(self) -> None:
        pass  # the fresh-root check is require_empty_directory(root)

    def inventory(self) -> dict:
        return pax_geometry(self.sst_root)

    def directory_objects(self) -> list[str]:
        return sorted(
            str(path.relative_to(self.sst_root))
            for path in self.sst_root.rglob("*.pxcd")
            if path.is_file()
        )

    @staticmethod
    def stable_signature(inventory: dict) -> tuple:
        return stable_signature(inventory)


def stable_signature(geometry: dict) -> tuple:
    return tuple(
        (item["path"], item["bytes"], item["rows"], item["mtime_ns"])
        for item in geometry["segments"]
    )


def wal_is_quiescent(wal_bytes: float | None) -> bool:
    """Treat an absent per-collection gauge as zero after WAL retirement.

    The metrics registry removes the labelled sample when the collection has no
    remaining unflushed WAL. Materialization still requires a stable PAX epoch
    and an exact footer row count, so absence cannot by itself admit an
    incomplete segment.
    """
    return wal_bytes is None or wal_bytes == 0


def unready_segments(geometry: dict, required_layout_version: int | None) -> list[str]:
    """The settled segments ``layout_candidate_is_ready`` rejects, with why
    (parsed geometry only): the wrong layout version, or no coarse A0 — an
    untrained flush tail too small for training compaction ever to replace."""
    out = []
    for segment in geometry.get("segments", []):
        if "layout_version" not in segment:
            continue
        if (
            required_layout_version is not None
            and segment["layout_version"] != required_layout_version
        ):
            out.append(f"{segment['path']}: layout v{segment['layout_version']}")
        elif not segment.get("coarse_cells"):
            out.append(
                f"{segment['path']}: untrained (no coarse A0; "
                f"{segment.get('bytes', 0):,} bytes)"
            )
    return out


def layout_candidate_is_ready(
    geometry: dict,
    required_layout_version: int | None,
    azure_inventory: bool,
) -> bool:
    """Reject known-transient layouts before starting the stable window.

    Local geometry includes parsed headers and can prove the layout directly.
    Azure inventory is deliberately metadata-only to avoid repeatedly
    downloading a large segment. For the v3 two-level layout, an L0 object is
    the untrained flush artifact and therefore cannot be terminal; training
    compaction publishes it at L1 or above. The eventual downloaded header is
    still the authority before the function returns.
    """
    if required_layout_version is None:
        return True
    segments = geometry.get("segments", [])
    if segments and all("layout_version" in segment for segment in segments):
        # A settled segment must ALSO carry a coarse A0 directory: the
        # required-layout-version=1 default retired the L0-filename gate, and
        # an untrained flush artifact is a v1 segment with a valid row count —
        # only the missing coarse directory distinguishes it from a trained
        # one. Untrained segments are transient (training compaction replaces
        # them), so not-ready keeps the settle loop polling.
        return all(
            segment["layout_version"] == required_layout_version
            and segment.get("coarse_cells")
            for segment in segments
        )
    if not azure_inventory or required_layout_version <= 1:
        return True
    for segment in segments:
        name = Path(segment["path"]).name
        match = re.match(r"L(\d+)_", name)
        if match is None or int(match.group(1)) == 0:
            return False
    return bool(segments)


def wait_for_materialization(
    root: Path,
    server: str,
    collection_id: str,
    expected_rows: int,
    max_segments: int,
    timeout_seconds: int,
    stable_seconds: int,
    azure_geometry: AzureCliPaxGeometry | S3PaxGeometry | None = None,
    required_layout_version: int | None = None,
) -> dict:
    deadline = time.monotonic() + timeout_seconds
    stable_since = None
    prior = None
    last_report = 0.0
    last_parse_error = None
    # TD-RDSTRAT-13 campaign finding: geometry can settle on the training-
    # compaction chain's INTERMEDIATE level (2×L2) and the chain then publishes
    # a higher level (L3) AFTER the stable window, leaving overlapping segments
    # that double-serve rows at query time. A stable window is only trustworthy
    # when the compaction counter is quiet for its whole duration.
    compactions_at_window_start = None
    last_layout_rejection: list[str] = []
    while time.monotonic() < deadline:
        now = time.monotonic()
        try:
            geometry = (
                azure_geometry.inventory()
                if azure_geometry is not None
                else pax_geometry(root)
            )
            last_parse_error = None
        except RuntimeError as error:
            # Compaction output is visible while it is still being streamed.
            # A missing tail is therefore transient, but it can never satisfy
            # the stable/quiescent gate below.
            last_parse_error = str(error)
            stable_since = None
            prior = None
            if now - last_report >= 15:
                print(f"settle: waiting for a settled layout: {error}", flush=True)
                last_report = now
            time.sleep(3)
            continue
        signature = (
            azure_geometry.stable_signature(geometry)
            if azure_geometry is not None
            else stable_signature(geometry)
        )
        metrics_text = scrape_text(server)
        wal_bytes = labelled_metric(
            metrics_text,
            "proximadb_wal_size_bytes",
            "collection",
            collection_id,
        )
        # Unlabeled aggregate counter (sst::metrics) — plain token parse, the
        # labelled helper only matches `name{...}` lines.
        compactions_total = None
        for raw_line in metrics_text.splitlines():
            line = raw_line.strip()
            if line.startswith("proximadb_compactions_total"):
                try:
                    compactions_total = float(line.split()[1])
                except (ValueError, IndexError):
                    compactions_total = None
                break
        observed_rows = geometry.get("row_count")
        row_status = (
            f"{observed_rows:,}/{expected_rows:,}"
            if observed_rows is not None
            else f"pending-footer-snapshot/{expected_rows:,}"
        )
        if now - last_report >= 15:
            print(
                "settle:"
                f" rows={row_status}"
                f" segments={geometry['segment_count']}"
                f" bytes={geometry['bytes']:,}"
                f" wal_unflushed={wal_bytes!r}",
                flush=True,
            )
            last_report = now
        # Compaction publishes its output before deleting inputs, so a transient
        # row sum above `expected_rows` is legal. It must disappear before the
        # stable window; a persistent duplicate/stale segment fails by timeout.
        complete = (
            (observed_rows == expected_rows if azure_geometry is None else True)
            and 0 < geometry["segment_count"] <= max_segments
            and wal_is_quiescent(wal_bytes)
            and layout_candidate_is_ready(
                geometry,
                required_layout_version,
                azure_geometry is not None,
            )
        )
        if complete and signature == prior:
            stable_since = stable_since or now
            if compactions_at_window_start is None:
                compactions_at_window_start = compactions_total
            if compactions_total != compactions_at_window_start:
                # A compaction ran during the window: the settled geometry is
                # an intermediate artifact of an in-flight chain. Restart the
                # window on the post-compaction geometry.
                print(
                    f"settle: compaction advanced ({compactions_at_window_start} -> "
                    f"{compactions_total}); restarting stable window",
                    flush=True,
                )
                stable_since = now
                compactions_at_window_start = compactions_total
            if now - stable_since >= stable_seconds:
                if azure_geometry is not None:
                    geometry = azure_geometry.materialize(geometry)
                    if geometry["row_count"] != expected_rows:
                        raise RuntimeError(
                            "quiescent Azure PAX footer row mismatch: "
                            f"{geometry['row_count']} != {expected_rows}"
                        )
                    if not layout_candidate_is_ready(
                        geometry,
                        required_layout_version,
                        azure_inventory=False,
                    ):
                        # The listing settled but a downloaded header is not a
                        # terminal layout: say which segment, here and in the
                        # timeout error, instead of polling silently.
                        last_layout_rejection = unready_segments(
                            geometry, required_layout_version
                        )
                        if now - last_report >= 15:
                            print(
                                "settle: settled objects are not a terminal layout: "
                                f"{last_layout_rejection}",
                                flush=True,
                            )
                            last_report = now
                        stable_since = None
                        prior = signature
                        time.sleep(3)
                        continue
                geometry["wal_unflushed_bytes"] = wal_bytes
                return geometry
        else:
            stable_since = now if complete else None
            compactions_at_window_start = None
        prior = signature
        time.sleep(3)
    try:
        geometry = (
            azure_geometry.inventory()
            if azure_geometry is not None
            else pax_geometry(root)
        )
    except RuntimeError as error:
        last_parse_error = str(error)
        geometry = {"row_count": 0, "segment_count": 0}
    raise RuntimeError(
        "materialization/compaction did not quiesce: "
        f"rows={geometry.get('row_count', 'not-snapshotted')}/{expected_rows}, "
        f"segments={geometry['segment_count']} (max {max_segments}), "
        f"last_parse_error={last_parse_error!r}, "
        f"unready_segments={last_layout_rejection!r}"
    )


def parse_prometheus(text: str) -> dict[str, float]:
    totals = dict.fromkeys(METRICS, 0.0)
    present: set[str] = set()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        token, _, raw_value = line.partition(" ")
        name = token.split("{", 1)[0]
        if name not in totals:
            continue
        try:
            value = float(raw_value.strip().split()[0])
        except (ValueError, IndexError):
            continue
        totals[name] += value
        present.add(name)
    totals["_present"] = sorted(present)  # type: ignore[assignment]
    return totals


# A settle poll is a LIVENESS probe against a server that is deliberately busy:
# training compaction is CPU-bound k-means and can stall the metrics handler for
# far longer than a single request timeout. A 30s ceiling with no retry made one
# slow response fatal to a multi-hour bed build — observed killing a 3.3M build
# twice, and again once PROXIMADB_IVF_TRAIN_SAMPLE was doubled (more training =
# longer stalls). Retry with backoff so a transient stall is survivable, but
# still raise once the budget is spent so a genuinely dead server fails loudly.
SCRAPE_TIMEOUT_SECONDS = 120
SCRAPE_ATTEMPTS = 4

# Graceful-shutdown budget. Scales with collection size because SIGTERM triggers
# a flush of everything still unflushed; see ServerProcess.stop().
SHUTDOWN_GRACE_SECONDS = 120


def scrape_text(server: str) -> str:
    last: Exception | None = None
    for attempt in range(SCRAPE_ATTEMPTS):
        try:
            with urllib.request.urlopen(
                server + "/metrics/prometheus", timeout=SCRAPE_TIMEOUT_SECONDS
            ) as response:
                return response.read().decode()
        except (TimeoutError, OSError, urllib.error.URLError) as error:
            last = error
            if attempt + 1 < SCRAPE_ATTEMPTS:
                print(
                    f"scrape: transient failure ({error!r}); "
                    f"retry {attempt + 1}/{SCRAPE_ATTEMPTS - 1}",
                    flush=True,
                )
                time.sleep(5 * (attempt + 1))
    raise RuntimeError(
        f"metrics scrape failed after {SCRAPE_ATTEMPTS} attempts: {last!r}"
    )


def scrape(server: str) -> dict[str, float]:
    text = scrape_text(server)
    totals = parse_prometheus(text)
    # The raw exposition, for labelled series the totals cannot carry (the
    # TD-PAXDIR-1 D7 wave histogram's buckets).
    totals["_text"] = text  # type: ignore[assignment]
    return totals


def labelled_metric(
    text: str, name: str, label: str, expected_value: str
) -> float | None:
    """Return one exact labelled Prometheus sample without summing tenants."""
    label_pattern = re.compile(rf'(?:^|,){re.escape(label)}="([^"\\]*(?:\\.[^"\\]*)*)"')
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith(name + "{"):
            continue
        token, _, raw_value = line.partition(" ")
        labels = token[len(name) + 1 : -1]
        match = label_pattern.search(labels)
        if match is None or match.group(1) != expected_value:
            continue
        try:
            return float(raw_value.strip().split()[0])
        except (ValueError, IndexError):
            return None
    return None


def labelled_totals(text: str, name: str, label: str) -> dict[str, float]:
    """One counter's samples summed per value of ``label``."""
    totals: dict[str, float] = {}
    label_pattern = re.compile(rf'[{{,]{re.escape(label)}="([^"]*)"')
    for line in text.splitlines():
        if not line.startswith(name + "{"):
            continue
        token, _, raw_value = line.rpartition(" ")
        if match := label_pattern.search(token):
            key = match.group(1)
            totals[key] = totals.get(key, 0.0) + float(raw_value)
    return totals


def labelled_delta(before_text: str, after_text: str, name: str, label: str) -> dict:
    """How far one counter moved per value of ``label``; values that stood still are out."""
    before = labelled_totals(before_text, name, label)
    after = labelled_totals(after_text, name, label)
    return {
        value: total - before.get(value, 0.0)
        for value, total in sorted(after.items())
        if total != before.get(value, 0.0)
    }


def provider_usage(before_text: str, after_text: str) -> dict[str, dict[str, float]]:
    """What the server sent to the object store between two scrapes, as counted at
    its HTTP client (ADR-100): requests by kind, uploads and retries included, and
    bytes by direction. Empty on a local file:// bed, which has no such client."""
    usage = {}
    for key, name, label in (
        ("requests_by_kind", "proximadb_object_store_provider_requests_total", "kind"),
        ("requests_by_status", "proximadb_object_store_provider_requests_total", "status"),
        ("requests_by_reason", "proximadb_object_store_provider_requests_total", "reason"),
        ("bytes_by_direction", "proximadb_object_store_provider_bytes_total", "direction"),
    ):
        usage[key] = labelled_delta(before_text, after_text, name, label)
    return usage


class StageLedger:
    """What each stage of the ingest server cost: provider requests and bytes,
    flushes by outcome, compactions and CPU, from one mark to the next."""

    COUNTERS = {
        "compactions": "proximadb_compactions_total",
        "compaction_bytes_read": "proximadb_compaction_bytes_read_total",
        "compaction_bytes_written": "proximadb_compaction_bytes_written_total",
    }

    def __init__(self, server: str, pid: int):
        self._server = server
        self._pid = pid
        self._before: dict = {"_text": "", "_present": []}
        self._cpu = 0.0
        self.stages: dict[str, dict] = {}

    def _cpu_seconds(self) -> float | None:
        try:
            ticks = _parse_proc_stat_cpu_ticks(Path(f"/proc/{self._pid}/stat").read_text())
        except OSError:  # no /proc: not Linux
            return None
        return None if ticks is None else ticks / os.sysconf("SC_CLK_TCK")

    def mark(self, stage: str) -> None:
        after = scrape(self._server)
        cpu = self._cpu_seconds()
        self.stages[stage] = {
            **provider_usage(self._before["_text"], after["_text"]),
            "flushes_by_result": labelled_delta(
                self._before["_text"], after["_text"], "proximadb_wal_flush_total", "result"
            ),
            **{
                key: metric_delta(self._before, after, name)
                for key, name in self.COUNTERS.items()
            },
            "cpu_seconds": None if cpu is None else round(cpu - self._cpu, 3),
        }
        self._before, self._cpu = after, cpu or 0.0


# TD-PAXDIR-1 D7: the server's per-query wave histogram (design §4.1).
WAVES_HISTOGRAM = "proximadb_pax_query_waves"


def histogram_buckets(text: str, name: str) -> list[tuple[float, float]]:
    """Cumulative ``(le, count)`` buckets of one unlabelled Prometheus
    histogram, ascending by ``le`` (``+Inf`` last)."""
    pattern = re.compile(rf'^{re.escape(name)}_bucket\{{le="([^"]+)"\}}\s+(\S+)')
    buckets = []
    for raw_line in text.splitlines():
        match = pattern.match(raw_line.strip())
        if match is None:
            continue
        bound = math.inf if match.group(1) == "+Inf" else float(match.group(1))
        buckets.append((bound, float(match.group(2))))
    buckets.sort(key=lambda item: item[0])
    return buckets


def histogram_delta_quantiles(
    before_text: str, after_text: str, name: str, quantiles: tuple[float, ...]
) -> dict:
    """Quantiles of the observations a histogram gained between two scrapes.

    Each quantile is the smallest bucket bound whose cumulative count reaches
    it — exact for integer-valued observations on integer buckets (the wave
    histogram). ``None`` quantiles when nothing was observed.
    """
    before = dict(histogram_buckets(before_text, name))
    delta = [
        (bound, count - before.get(bound, 0.0))
        for bound, count in histogram_buckets(after_text, name)
    ]
    if any(count < 0 for _, count in delta):
        raise RuntimeError(f"histogram {name} moved backwards across one process")
    observed = delta[-1][1] if delta else 0.0
    out: dict = {"observed": observed}
    for quantile in quantiles:
        key = f"p{round(quantile * 100)}"
        if observed <= 0:
            out[key] = None
            continue
        target = quantile * observed
        out[key] = next(bound for bound, count in delta if count >= target)
    return out


def tier_split(before: dict, after: dict, query_count: int) -> dict[str, Any]:
    """Per-query GETs and bytes for each PAX cascade tier, plus the Region-D
    total. A tier absent from both scrapes is an observed zero (the counters
    register lazily per label)."""
    before_text = before.get("_text", "")
    after_text = after.get("_text", "")
    tiers: dict[str, dict[str, float]] = {}
    for label in PAX_TIER_LABELS:
        values = {}
        for key, name in (
            ("gets", "proximadb_pax_tier_get_ops_agg_total"),
            ("bytes", "proximadb_pax_tier_get_bytes_agg_total"),
        ):
            start = labelled_metric(before_text, name, "tier", label) or 0.0
            end = labelled_metric(after_text, name, "tier", label) or 0.0
            values[key] = end - start
        tiers[label] = {
            "gets_per_query": values["gets"] / query_count,
            "bytes_per_query": values["bytes"] / query_count,
        }
    region_d = sum(tiers[label]["bytes_per_query"] for label in REGION_D_TIERS)
    return {
        "tiers": tiers,
        "region_d_bytes_per_query": region_d,
        "attributed_gets_per_query": sum(t["gets_per_query"] for t in tiers.values()),
        "attributed_bytes_per_query": sum(t["bytes_per_query"] for t in tiers.values()),
    }


def stage_f_summary(before: dict, after: dict, query_count: int) -> dict[str, float]:
    """Filtered Stage-F build counters as per-query deltas (all zero on an
    unfiltered phase)."""

    def per_query(name: str) -> float:
        return metric_delta(before, after, f"proximadb_stage_f_{name}_agg_total") / query_count

    return {
        "builds_per_query": per_query("calls"),
        "blocks_per_query": per_query("blocks"),
        "blocks_pruned_footer_per_query": per_query("blocks_pruned_footer"),
        "blocks_pruned_decode_per_query": per_query("blocks_pruned_decode"),
        "rows_decoded_per_query": per_query("rows_decoded"),
        "rows_matched_per_query": per_query("rows_matched"),
        "fetch_ms_per_query": per_query("fetch_us") / 1000.0,
        "decode_ms_per_query": per_query("decode_us") / 1000.0,
    }


def request_cost_per_million_queries(
    gets: float, requests: float, lists: float, query_count: int
) -> dict[str, Any]:
    """Object-store request cost per million queries at ``REQUEST_PRICES``.
    ``gets`` are the ranged GETs; every other non-LIST request (HEADs and
    whole-object GETs, which the server does not split) is priced at the
    HEAD rate, equal to the GET rate."""
    other = max(requests - gets - lists, 0.0)
    per_query = {
        "ranged_gets": gets / query_count,
        "heads_and_whole_gets": other / query_count,
        "lists": lists / query_count,
    }
    usd = (
        per_query["ranged_gets"] * REQUEST_PRICES["usd_per_million_get"]
        + per_query["heads_and_whole_gets"] * REQUEST_PRICES["usd_per_million_head"]
        + per_query["lists"] * REQUEST_PRICES["usd_per_million_list"]
    )
    return {
        "per_query": per_query,
        "usd_per_million_queries": usd,
        "prices": dict(REQUEST_PRICES),
    }


def metric_delta(before: dict, after: dict, name: str) -> float:
    present_before = set(before.get("_present", []))
    present_after = set(after.get("_present", []))
    if name not in present_after and name not in present_before:
        # Prometheus collectors may register counters lazily on the first
        # increment. Absence on both sides is therefore an observed zero
        # delta, which is the expected state for a fully eliminated GET path.
        return 0.0
    if name not in present_after:
        raise RuntimeError(f"required metric {name} is absent after the sweep")
    delta = after[name] - before.get(name, 0.0)
    if delta < 0:
        raise RuntimeError(f"metric {name} moved backwards across one process")
    return delta


def _parse_proc_status_rss(text: str) -> int | None:
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024  # kB -> bytes
    return None


def _parse_proc_stat_cpu_ticks(text: str) -> int | None:
    # Fields after the paren-wrapped comm; utime is field 14, stime 15 (1-indexed
    # over the whole line), i.e. items 11 and 12 after "(comm) rest".
    try:
        rest = text.rsplit(")", 1)[1].split()
        return int(rest[11]) + int(rest[12])
    except (IndexError, ValueError):
        return None


class ServerProcSampler:
    """Samples a server process's RSS (peak) and CPU (ticks delta) while a
    query phase runs (TD-TIER-1 E1 telemetry; the #2249 pilot lacked both).
    `read` is injectable for tests.

    Failure semantics (tracker correction): an UNREADABLE process counter is
    reported as unavailable (`None` fields, `complete: false`), never as a
    plausible zero/stale value. `stop()` takes one terminal sample before
    computing the result. Callers must invoke `stop()` on every exit path —
    wrap the measured section in try/finally."""

    def __init__(
        self,
        pid: int,
        interval_s: float = 0.25,
        read=lambda path: open(path, encoding="utf-8").read(),
    ):
        self._pid = pid
        self._interval_s = interval_s
        self._read = read
        self._peak_rss_bytes: int | None = None
        self._cpu_ticks_start: int | None = None
        self._cpu_ticks_end: int | None = None
        self._read_failures = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample_once(self) -> None:
        try:
            rss = _parse_proc_status_rss(self._read(f"/proc/{self._pid}/status"))
            if rss is not None and (
                self._peak_rss_bytes is None or rss > self._peak_rss_bytes
            ):
                self._peak_rss_bytes = rss
            ticks = _parse_proc_stat_cpu_ticks(self._read(f"/proc/{self._pid}/stat"))
            if ticks is not None:
                if self._cpu_ticks_start is None:
                    self._cpu_ticks_start = ticks
                self._cpu_ticks_end = ticks
        except OSError:
            # The process may have exited; the result must say so instead of
            # presenting stale or zero counters as measurements.
            self._read_failures += 1

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            self._sample_once()

    def start(self) -> None:
        self._sample_once()
        # Daemon per mandate #11 and the ProcessScratchSampler convention:
        # a phase that raises must not leave a live non-daemon thread hanging
        # the interpreter at exit.
        self._thread = threading.Thread(
            target=self._run, name="server-proc-sampler", daemon=True
        )
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample_once()  # terminal sample: the tail is measured too
        ticks_per_second = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100.0
        have_cpu = self._cpu_ticks_start is not None and self._cpu_ticks_end is not None
        cpu_seconds = None
        if have_cpu:
            cpu_seconds = round(
                max(0, self._cpu_ticks_end - self._cpu_ticks_start) / ticks_per_second,
                3,
            )
        return {
            # None = never readable (unavailable), never a plausible zero.
            "peak_rss_bytes": self._peak_rss_bytes,
            "cpu_seconds": cpu_seconds,
            "complete": self._read_failures == 0
            and self._peak_rss_bytes is not None
            and have_cpu,
        }


def percentile(sorted_values: list[float], quantile: float) -> float:
    rank = max(0, math.ceil(quantile * len(sorted_values)) - 1)
    return sorted_values[rank]


# The query optimizer's trace line of the action the learning planner chose, one a search when the
# trace is asked for (--planner-trace): "... TRACE http_request: RL cost hint applied for collection
# <id>: <action> request_id=<id> method=POST uri=<uri>". The action names the search mode with the
# factor the planner multiplies the plan's candidates by ("Mode: Approximate(exp=2)").
PLANNER_LINE = re.compile(
    r"RL cost hint applied for collection (?P<collection>\S+): (?P<action>.*?) "
    r"request_id=(?P<request>\S+) method=(?P<method>\S+) uri=(?P<uri>\S*)"
)
PLANNER_FACTOR = re.compile(r"Approximate\(exp=(?P<factor>\d+(?:\.\d+)?)\)")
ANSI_COLOUR = re.compile(r"\x1b\[[0-9;]*m")


def query_fingerprint(vectors: list[list[float]]) -> dict:
    """The fingerprint of a window of query vectors, over the 32-bit floats the corpus file holds,
    and how many of its vectors are distinct."""
    digest = hashlib.sha256()
    seen: set[bytes] = set()
    for vector in vectors:
        packed = struct.pack(f"<{len(vector)}f", *vector)
        digest.update(packed)
        seen.add(packed)
    return {"sha256": digest.hexdigest(), "vectors": len(vectors), "distinct": len(seen)}


def distinct_first(vectors: list[list[float]]) -> tuple[list[list[float]], list[int]]:
    """The vectors with every later copy of one already seen left out, and the positions kept."""
    seen: set[bytes] = set()
    kept: list[int] = []
    for position, vector in enumerate(vectors):
        packed = struct.pack(f"<{len(vector)}f", *vector)
        if packed in seen:
            continue
        seen.add(packed)
        kept.append(position)
    return [vectors[position] for position in kept], kept


def planner_note(log: str, setting: str, traced: bool, top_k: int, queries: int) -> dict:
    """What the planner did in one grid point, read from the server's log of that point.

    The server prints the plan's candidate count nowhere. Its optimizer logs the action the learning
    planner chose, once a search, with the factor it multiplies the candidates by. A search's
    candidates are ten times k under that factor, as the engines session read the code: the product
    is given as ``candidates_derived``, named so because it is not measured. With the planner off
    no line is written and the factor is 1. A search answered from a cache writes no line either.
    """
    actions: dict[str, int] = {}
    routes: dict[str, int] = {}
    factors: set[str] = set()
    for raw in log.splitlines():
        found = PLANNER_LINE.search(ANSI_COLOUR.sub("", raw))
        if found is None:
            continue
        action = found["action"]
        actions[action] = actions.get(action, 0) + 1
        routes[found["uri"]] = routes.get(found["uri"], 0) + 1
        factor = PLANNER_FACTOR.search(action)
        if factor is not None:
            factors.add(factor["factor"])
    logged = sum(actions.values())
    if logged and len(factors) == 1:
        factor = float(next(iter(factors)))
    elif not logged and setting == "off":
        factor = 1.0
    else:
        # Not traced, no search reached the optimizer, or the actions of the window differ.
        factor = None
    return {
        "setting": setting,
        "traced": traced,
        "queries": queries,
        "searches_logged": logged,
        "actions": actions,
        "routes": routes,
        "expansion_factor": factor,
        "candidates_derived": top_k * 10 * factor if factor is not None else None,
    }


def prefix_quality_checkpoints(
    recalls: list[float], latencies: list[float]
) -> list[dict]:
    """Summarize nested 100/1K/10K samples without rerunning any query.

    Recall and latency are query-local, so their prefix estimates can share a
    single execution. Physical-I/O counters remain attached to the complete
    sweep because scraping at each prefix would add control-plane noise.
    """
    if not recalls or len(recalls) != len(latencies):
        raise RuntimeError("quality checkpoints require paired query samples")
    checkpoints = sorted(
        {len(recalls), *[n for n in (100, 1_000, 10_000) if n <= len(recalls)]}
    )
    result = []
    for query_count in checkpoints:
        prefix_latencies = sorted(latencies[:query_count])
        result.append(
            {
                "query_count": query_count,
                "recall_at_k": sum(recalls[:query_count]) / query_count,
                "latency_ms": {
                    "p50": percentile(prefix_latencies, 0.50),
                    "p95": percentile(prefix_latencies, 0.95),
                    "p99": percentile(prefix_latencies, 0.99),
                    "mean": sum(prefix_latencies) / query_count,
                },
            }
        )
    return result


def query_result_identity(returned_ids: list[str]) -> dict[str, object]:
    """Hash one query's result IDs without persisting corpus identifiers.

    Both forms are needed when a behavior-neutral storage experiment changes
    an aggregate recall value: the ordered digest detects rank changes, while
    the set digest distinguishes membership changes from tie-only reordering.
    Each query is hashed separately so the evidence can localize divergence
    without retaining corpus identifiers.
    """
    ordered_json = json.dumps(
        returned_ids, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    set_json = json.dumps(
        sorted(set(returned_ids)), ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return {
        "ordered_ids_sha256": hashlib.sha256(ordered_json).hexdigest(),
        "set_ids_sha256": hashlib.sha256(set_json).hexdigest(),
        "result_count": len(returned_ids),
        "unique_result_count": len(set(returned_ids)),
    }


# The search of the REST route as one statement of the federated SQL route. The statement
# carries its own k and its own limit; the route takes no request setting.
SQL_ROUTE_STATEMENT = (
    "SELECT id, score FROM VECTOR_SEARCH('{collection}', '{literal}', {k}) LIMIT {k}"
)
# The keys of a grid point that come from the server's counters alone. Where those counters are
# not fed (the SQL route, TD-METCOST-1) each of them is null: a 0 there would read as measured.
UNFED_KEYS = (
    "physical_gets",
    "gets_per_query",
    "requests_per_query",
    "bytes_read",
    "bytes_per_query",
    "request_cost",
    "ivf",
    "stage_f",
    "waves",
    "read_ranges_wave",
    "candidates",
    "rank_and_head",
)


def run_query_sweep(
    server: str,
    collection_id: str,
    query_path: Path,
    groundtruth_path: Path,
    query_start: int,
    query_count: int,
    top_k: int,
    phase: str,
    query_format: str = "fvecs",
    groundtruth_format: str = "ivecs",
    progress_guard=None,
    concurrency: int = 1,
    server_pid: int | None = None,
    search_filters: list[dict] | None = None,
    request_settings: dict[str, int] | None = None,
    route: str = "rest",
    distinct_queries: bool = False,
    mark_cache: bool = False,
) -> dict:
    if concurrency <= 0:
        raise RuntimeError("query concurrency must be positive")
    if route not in ("rest", "sql"):
        raise SystemExit("a sweep runs on the route rest or sql")
    if route == "sql" and (request_settings or search_filters):
        raise SystemExit("the SQL route takes no request setting and no filter")
    sampler = ServerProcSampler(server_pid) if server_pid is not None else None
    if sampler is not None:
        sampler.start()
    latencies = []
    recalls = []
    ordered_result_digests = []
    set_result_digests = []
    result_counts = []
    unique_result_counts = []
    recall_hits_by_query = []
    in_flight = 0
    peak_in_flight = 0
    in_flight_lock = threading.Lock()

    def execute_query(indexed_query):
        nonlocal in_flight, peak_in_flight
        offset, query = indexed_query
        if progress_guard is not None:
            progress_guard()
        with in_flight_lock:
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
        try:
            started = time.perf_counter()
            if route == "sql":
                literal = "[" + ",".join(repr(float(value)) for value in query) + "]"
                statement = SQL_ROUTE_STATEMENT.format(
                    collection=collection_id, literal=literal, k=top_k
                )
                answer = request_json(
                    f"{server}/api/v2/sql",
                    method="POST",
                    # The SQL endpoint ends a statement after 30 s unless it is given a time;
                    # the search endpoint has no such limit. One time for both routes.
                    body={"query": statement, "timeout_ms": 300_000},
                    timeout=300,
                )
                # The statement's rows stand where the search route lists its results.
                response = {"results": answer["rows"]}
            else:
                body = {"vector": query, "top_k": top_k, **(request_settings or {})}
                if search_filters:
                    # TD-TIER-1 E1 filter arm: the typed-filter clause is the
                    # ONLY difference from the unfiltered phases — the probe
                    # showed filter presence (not selectivity) switches the
                    # read path, so the clause must be identical across phases.
                    body["filters"] = search_filters
                if mark_cache:
                    # The search's trace says whether its answer came from the result cache
                    # (`search_plan_trace.cache_result`). The server has no counter for that
                    # cache; the answer is the only place it is named.
                    body["debug"] = True
                response = request_json(
                    f"{server}/api/v2/collections/{collection_id}/search",
                    method="POST",
                    body=body,
                    timeout=300,
                )
            latency_ms = (time.perf_counter() - started) * 1000
            return offset, latency_ms, response
        finally:
            with in_flight_lock:
                in_flight -= 1

    # try/finally (tracker correction): the sampler must stop with its
    # terminal sample on read/HTTP/guard failures too, not only on success.
    # The try covers EVERYTHING after sampler.start() — the query/groundtruth
    # reads and the before-scrape (both raise) included — so no start-then-
    # raise path can leak the sampler thread.
    try:
        queries = read_vectors(query_path, query_format, query_start, query_count)
        groundtruth = read_truth_ids(
            groundtruth_path, groundtruth_format, query_start, query_count
        )
        # Which vectors the window holds: its fingerprint, and how many are distinct. A corpus
        # whose queries repeat sends a vector twice; the second time the engine does not rank.
        fingerprint = query_fingerprint(queries)
        if distinct_queries:
            queries, kept = distinct_first(queries)
            groundtruth = [groundtruth[position] for position in kept]
            query_count = len(queries)
        fingerprint["used"] = query_count
        before = scrape(server)
        wall_started = time.perf_counter()
        indexed_queries = list(enumerate(queries))
        if concurrency == 1:
            outcomes = [execute_query(item) for item in indexed_queries]
        else:
            with ThreadPoolExecutor(
                max_workers=concurrency,
                thread_name_prefix="pax-query",
            ) as executor:
                # Map returns in input order. Recall and result hashes
                # therefore remain tied to query index, not nondeterministic
                # completion order.
                outcomes = list(executor.map(execute_query, indexed_queries))
        wall_seconds = time.perf_counter() - wall_started

        for expected_offset, (offset, latency_ms, response) in enumerate(outcomes):
            if offset != expected_offset:
                raise RuntimeError(
                    f"{phase}: concurrent query order was not preserved"
                )
            latencies.append(latency_ms)
            response_results = response.get("results")
            if not isinstance(response_results, list):
                raise RuntimeError(
                    f"{phase}: query {offset} returned no result list"
                )
            returned_ids = []
            for item in response_results:
                oid = item.get("id") if isinstance(item, dict) else None
                if not isinstance(oid, str):
                    raise RuntimeError(
                        f"{phase}: query {offset} returned a result without a string id"
                    )
                returned_ids.append(oid)
            identity = query_result_identity(returned_ids)
            ordered_result_digests.append(identity["ordered_ids_sha256"])
            set_result_digests.append(identity["set_ids_sha256"])
            result_counts.append(identity["result_count"])
            unique_result_counts.append(identity["unique_result_count"])
            returned = set(returned_ids)
            expected = {f"v{row}" for row in groundtruth[offset][:top_k]}
            recall_hits = len(returned & expected)
            recall_hits_by_query.append(recall_hits)
            recalls.append(recall_hits / top_k)
        if progress_guard is not None:
            progress_guard()
        after = scrape(server)
    finally:
        server_proc: dict = {}
        if sampler is not None:
            server_proc = sampler.stop()
    quality_checkpoints = prefix_quality_checkpoints(recalls, latencies)
    # The cold cohort is the FIRST queries, in the order they were sent. The list is sorted in place
    # below for the percentiles, so the cohort's latencies are taken before that.
    first_latencies = latencies[:10]
    latencies.sort()
    gets = metric_delta(before, after, "proximadb_object_store_gets_total")
    requests = metric_delta(before, after, "proximadb_object_store_requests_total")
    waves = histogram_delta_quantiles(
        before.get("_text", ""), after.get("_text", ""), WAVES_HISTOGRAM, (0.5, 0.95)
    )
    bytes_read = metric_delta(before, after, "proximadb_object_store_bytes_read_total")
    survivor_hits = metric_delta(before, after, "proximadb_survivor_cache_hits")
    survivor_misses = metric_delta(before, after, "proximadb_survivor_cache_misses")
    # The server's own count of the rows it hands to the second stage of a search: the
    # pool, as the route made it. Their quotient is the candidates of one search.
    deferred_candidates = metric_delta(
        before, after, "proximadb_pax_deferred_candidates_agg_total"
    )
    deferred_searches = metric_delta(
        before, after, "proximadb_pax_deferred_searches_agg_total"
    )
    invariant_hits = metric_delta(
        before, after, "proximadb_segment_invariants_cache_hits_total"
    )
    invariant_misses = metric_delta(
        before, after, "proximadb_segment_invariants_cache_misses_total"
    )
    local_hits = metric_delta(before, after, "proximadb_cache_local_disk_hits_total")
    local_misses = metric_delta(
        before, after, "proximadb_cache_local_disk_misses_total"
    )
    ivf_cells_total = metric_delta(before, after, "proximadb_ivf_cells_total")
    ivf_cells_probed = metric_delta(before, after, "proximadb_ivf_cells_probed_total")
    ivf_probed_rows = metric_delta(before, after, "proximadb_ivf_probed_rows_total")
    ivf_region_a_bytes = metric_delta(
        before, after, "proximadb_ivf_region_a_bytes_read_total"
    )
    ivf_region_b_bytes = metric_delta(
        before, after, "proximadb_ivf_region_b_bytes_read_total"
    )
    ivf_fetch_rounds = metric_delta(before, after, "proximadb_ivf_fetch_rounds_total")
    ivf_whole_region_fallbacks = metric_delta(
        before, after, "proximadb_ivf_whole_region_fallback_total"
    )
    # TD-RDSTRAT-12 §2: bounded-concurrent wave meters. fetch_rounds is a
    # counter delta across the phase; max_inflight is a GAUGE, so its "delta"
    # is the value after the phase = the LAST wave's peak width (not a sum).
    rr_fetch_rounds = metric_delta(
        before, after, "proximadb_read_ranges_fetch_rounds_total"
    )
    rr_max_inflight = after.get("proximadb_read_ranges_max_inflight", 0.0)
    # TD-RDSTRAT-13: per-query metadata ops (HEAD — C3 removes it) and the
    # coarse-probe rank compute term (mean us = total/calls — C2 parallelizes it).
    metadata_ops = metric_delta(before, after, "proximadb_pax_metadata_ops_agg_total")
    rank_us_total = metric_delta(before, after, "proximadb_ivf_probe_rank_us_agg_total")
    rank_calls = metric_delta(before, after, "proximadb_ivf_probe_rank_calls_agg_total")
    rank_us_mean = rank_us_total / rank_calls if rank_calls else 0.0
    # TD-RDSTRAT-13 PR-B tail attribution (per-phase wall deltas).
    tail_attribution = {
        name: metric_delta(before, after, name)
        for name in (
            "proximadb_region_b_rerank_us_agg_total",
            "proximadb_region_d_fetch_decode_us_agg_total",
            "proximadb_rehydrate_us_agg_total",
            "proximadb_cascade_total_us_agg_total",
        )
    }
    survivor_total = survivor_hits + survivor_misses
    invariant_total = invariant_hits + invariant_misses
    lists = metric_delta(before, after, "proximadb_object_store_lists_total")
    request_cost = request_cost_per_million_queries(gets, requests, lists, query_count)
    result = {
        "phase": phase,
        "route": route,
        # The statement as it is sent, with the vector's numbers left out: its length is named.
        "statement": (
            SQL_ROUTE_STATEMENT.format(
                collection=collection_id, literal=f"<{len(queries[0])} numbers>", k=top_k
            )
            if route == "sql"
            else None
        ),
        "query_start": query_start,
        "query_count": query_count,
        # The vectors of the window this point sent: their fingerprint, how many are distinct, how many were used.
        "query_fingerprint": fingerprint,
        "distinct_only": distinct_queries,
        "load": {
            "model": "closed_loop_bounded",
            "configured_concurrency": concurrency,
            "peak_in_flight": peak_in_flight,
            "wall_seconds": wall_seconds,
            "qps": query_count / wall_seconds,
            # With several clients the latencies are measured in threads of this one Python
            # process, which runs one thread at a time: a latency includes the time another
            # thread was handling its answer.
            "latency_measured_in": "threads of one process" if concurrency > 1 else "one thread",
        },
        "top_k": top_k,
        "recall_at_k": sum(recalls) / len(recalls),
        "recall_hits_total": sum(recall_hits_by_query),
        "recall_denominator": query_count * top_k,
        "result_identity": {
            "schema": "sha256-query-result-ids-v1",
            "ordered_ids_sha256_by_query": ordered_result_digests,
            "set_ids_sha256_by_query": set_result_digests,
            "recall_hits_by_query": recall_hits_by_query,
            "result_count_by_query": result_counts,
            "unique_result_count_by_query": unique_result_counts,
        },
        "prefix_quality_checkpoints": quality_checkpoints,
        "latency_ms": {
            "p50": percentile(latencies, 0.50),
            "p95": percentile(latencies, 0.95),
            # TD-TIER-1 E1 telemetry: p99 was missing from the #2249 pilot.
            "p99": percentile(latencies, 0.99),
            "mean": sum(latencies) / len(latencies),
        },
        "server_process": server_proc,
        "physical_gets": gets,
        "gets_per_query": gets / query_count,
        # TD-PAXDIR-1 D7: GET + LIST + HEAD per query (design §4.2 G3) and
        # the per-query sequential wave distribution (G2).
        "requests_per_query": requests / query_count,
        "waves": waves,
        "bytes_read": bytes_read,
        "bytes_per_query": bytes_read / query_count,
        # TD-FPRUNE-1 PR-A: per-tier GET/byte split (Region D = OID + FiltD +
        # Rehyd), the filtered Stage-F build counters and the request bill.
        "tier_split": tier_split(before, after, query_count),
        "stage_f": stage_f_summary(before, after, query_count),
        "request_cost": request_cost,
        "provider": provider_usage(before.get("_text", ""), after.get("_text", "")),
        "survivor": {
            "hits": survivor_hits,
            "misses": survivor_misses,
            "hit_ratio": (survivor_hits / survivor_total if survivor_total else None),
            "resident_bytes": after["proximadb_survivor_cache_bytes"],
        },
        "invariants": {
            "hits": invariant_hits,
            "misses": invariant_misses,
            "hit_ratio": (
                invariant_hits / invariant_total if invariant_total else None
            ),
            "resident_bytes": after["proximadb_segment_invariants_cache_bytes"],
        },
        "local_disk": {
            "hits": local_hits,
            "misses": local_misses,
            "resident_bytes": after["proximadb_cache_local_disk_bytes"],
        },
        "ivf": {
            "cells_total": ivf_cells_total,
            "cells_total_per_query": ivf_cells_total / query_count,
            "cells_probed": ivf_cells_probed,
            "cells_probed_per_query": ivf_cells_probed / query_count,
            "probed_rows": ivf_probed_rows,
            "probed_rows_per_query": ivf_probed_rows / query_count,
            "region_a_bytes": ivf_region_a_bytes,
            "region_a_bytes_per_query": (ivf_region_a_bytes / query_count),
            "region_b_bytes": ivf_region_b_bytes,
            "region_b_bytes_per_query": (ivf_region_b_bytes / query_count),
            "fetch_rounds": ivf_fetch_rounds,
            "fetch_rounds_per_query": ivf_fetch_rounds / query_count,
            "whole_region_fallbacks": ivf_whole_region_fallbacks,
        },
        "candidates": {
            # Rows handed to the second stage of a search, by the server's counters.
            "deferred_searches": deferred_searches,
            "deferred_candidates": deferred_candidates,
            "per_search": (
                deferred_candidates / deferred_searches if deferred_searches else None
            ),
        },
        "rank_and_head": {
            "metadata_ops_per_query": metadata_ops / query_count,
            "probe_rank_us_mean": rank_us_mean,
            "probe_rank_calls": rank_calls,
            "tail_attribution_us": tail_attribution,
        },
        "read_ranges_wave": {
            # TD-RDSTRAT-12 §2: observable proof the bounded-concurrent wave
            # fired (fetch_rounds > 0) and its width (max_inflight). Without
            # this, "the wave fired" is an inference, not a measurement.
            "fetch_rounds": rr_fetch_rounds,
            "fetch_rounds_per_query": rr_fetch_rounds / query_count,
            "max_inflight_last": rr_max_inflight,
        },
        # TD-RDSTRAT-12 §3 round 4: the settled bed's 100 overlapping queries
        # mix a genuinely cold first cohort with warm repeats — the aggregate
        # p50 hides the wave's effect. The cold cohort is the fair verdict
        # population for the >=2x acceptance.
        "cold_cohort": {
            "query_count": min(10, query_count),
            "latency_ms": {
                "p50": percentile(sorted(first_latencies), 0.50),
                "p95": percentile(sorted(first_latencies), 0.95),
                "mean": (
                    sum(first_latencies) / len(first_latencies)
                    if first_latencies
                    else 0.0
                ),
            },
            "recall_at_k": (
                sum(recalls[: min(10, len(recalls))]) / min(10, len(recalls))
                if recalls
                else 0.0
            ),
        },
    }
    # Where a point's numbers come from. The server's counters are fed when a query's trace
    # scope closes, and the SQL route's vector step runs outside any such scope (TD-METCOST-1):
    # there they stand at 0, which is no measurement. The route says so, and the window is asked
    # as well: counters that moved during it are read, whatever the route. A point whose counters
    # were not fed has null, not 0, in every key that comes from them (UNFED_KEYS). It is read by
    # the processor time of the process, the calls at the store's client (`provider`, with an
    # S3-shaped store), the trace of its answers (`tier_split`) and the latency at the client.
    # How many of the submitted queries the engine ranked: the server counts each ranking, and a
    # query that came again in the window is answered without one.
    result["executions"] = {
        "queries": query_count,
        "engine_ranked": rank_calls,
        "not_ranked": query_count - rank_calls,
        "cells_per_ranking": ivf_cells_probed / rank_calls if rank_calls else None,
        "rows_per_ranking": ivf_probed_rows / rank_calls if rank_calls else None,
    }
    # The result cache's part, where each search's answer was asked for it (--mark-cache, the search route).
    marks = [
        (response.get("search_plan_trace") or {}).get("cache_result")
        for _, _, response in outcomes
    ]
    marking = mark_cache and route == "rest"
    result["result_cache"] = {
        "marked": marking,
        "hits": marks.count("hit") if marking else None,
        "misses": marks.count("miss") if marking else None,
        "unmarked": sum(mark not in ("hit", "miss") for mark in marks) if marking else None,
        "note": None
        if marking
        else "not asked: the server has no counter of the result cache; --mark-cache reads each search's trace",
    }
    moved = gets > 0 or requests > 0 or bytes_read > 0
    counters_read = route == "rest" or moved
    result["counters"] = {
        "server_counters": (
            "read"
            if counters_read
            else "not fed: the keys that come from the server's counters are null, not 0"
        ),
        "reason": None
        if counters_read
        else "TD-METCOST-1: the federated vector step runs outside a query trace scope",
        "sources": {
            "processor_time": "server_process.cpu_seconds, the whole process",
            "latency": "latency_ms, at the client",
            "requests": "the server's counters"
            if counters_read
            else "provider.requests_by_kind, the calls at the store's client (an S3-shaped store)",
            "bytes": "the server's counters and tier_split"
            if counters_read
            else "tier_split.attributed_bytes_per_query, the trace of the answers",
            "cells_and_rows": "the server's counters"
            if counters_read
            else "not measured on this route",
        },
    }
    if not counters_read:
        for key in UNFED_KEYS:
            result[key] = None
        result["executions"] = None
        for cache in ("survivor", "invariants", "local_disk"):
            # The size of a cache is read from the server after the window; its hits and misses are counted in the window.
            result[cache].update(hits=None, misses=None, hit_ratio=None)
    elif not any(
        "proximadb_pax_deferred_candidates_agg_total" in (side.get("_present") or [])
        for side in (before, after)
    ):
        # The searches were counted and the candidates were not: this server registered no counter
        # for them, which is not a count of 0.
        result["candidates"] = {
            "deferred_searches": deferred_searches,
            "deferred_candidates": None,
            "per_search": None,
            "note": "this server registered no counter of the candidates",
        }
    if counters_read:
        print(
            f"{phase}: recall@{top_k}={result['recall_at_k']:.4f} "
            f"GET/q={result['gets_per_query']:.2f} "
            f"req/q={result['requests_per_query']:.2f} "
            f"waves p50={result['waves']['p50']} "
            f"bytes/q={result['bytes_per_query'] / 1_000_000:.2f}MB "
            f"p50={result['latency_ms']['p50']:.2f}ms "
            f"p95={result['latency_ms']['p95']:.2f}ms "
            f"c={concurrency} qps={result['load']['qps']:.2f} "
            f"cells/q={result['ivf']['cells_probed_per_query']:.2f} "
            f"rows/q={result['ivf']['probed_rows_per_query']:.0f} "
            f"rounds/q={result['ivf']['fetch_rounds_per_query']:.2f} "
            f"local_hits={local_hits:.0f} "
            f"regionD/q={result['tier_split']['region_d_bytes_per_query'] / 1_000_000:.2f}MB "
            f"stageF fetch/decode ms/q={result['stage_f']['fetch_ms_per_query']:.1f}/"
            f"{result['stage_f']['decode_ms_per_query']:.1f} "
            f"$/Mq={request_cost['usd_per_million_queries']:.2f}",
            flush=True,
        )
    else:
        print(
            f"{phase}: recall@{top_k}={result['recall_at_k']:.4f} "
            f"regionD/q={result['tier_split']['region_d_bytes_per_query'] / 1_000_000:.2f}MB "
            f"p50={result['latency_ms']['p50']:.2f}ms "
            f"p95={result['latency_ms']['p95']:.2f}ms "
            f"c={concurrency} qps={result['load']['qps']:.2f} "
            f"route=sql; the server's counters are not fed on this route (TD-METCOST-1)",
            flush=True,
        )
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_complete_insert(response: dict, expected_count: int) -> None:
    inserted = response.get("inserted_count")
    failed = response.get("failed_count")
    if inserted != expected_count or failed != 0:
        raise RuntimeError(
            "batch insert was not fully admitted: "
            f"expected={expected_count}, inserted_count={inserted!r}, "
            f"failed_count={failed!r}, errors={response.get('errors')!r}"
        )


def write_config(
    path: Path,
    root: Path,
    port: int,
    write_buffer_mb: int,
    flush_vector_threshold: int,
    storage_url: str,
    flush_interval_secs: int = 12,
    flush_floor_predicted_mb: int = 128,
    compaction_max_memory_mb: int = 0,
    compaction_spill_enabled: bool = False,
    compaction_spill_directory: Path | None = None,
    compaction_spill_working_memory_mb: int = 512,
    compaction_spill_scratch_amplification_factor: float = 10.0,
    compaction_spill_available_disk_fraction: float = 0.5,
    compaction_spill_max_disk_mb: int = 0,
    reservation_pool: tuple[str, int, int] | None = None,
    rl_planner_enabled: bool = True,
    survivor_cache_mb: int = 1024,
) -> None:
    data = root / "data"
    # The server's learning query planner is on by default. Off, it is said in its configuration:
    # the section is left out altogether when it is on, so the server keeps its own default.
    planner_section = (
        ""
        if rl_planner_enabled
        else "# The learning query planner is switched off by --rl-planner off.\n"
        "[query.rl_planner]\nenabled = false\n\n"
    )
    if compaction_spill_enabled and compaction_spill_directory is None:
        raise RuntimeError("enabled compaction spill requires a local directory")
    spill_directory_line = (
        f'spill_directory = "{compaction_spill_directory}"\n'
        if compaction_spill_directory is not None
        else ""
    )
    pool_section = ""
    if reservation_pool is not None:
        pool_id, allocatable_gb, default_grant_gb = reservation_pool
        pool_section = (
            "# TD-TIER-1 SC6: admitted-residency pool (opt-in; SC2/SC3/SC4).\n"
            "[[storage.reservation_pools]]\n"
            f'id = "{pool_id}"\n'
            f'path = "{root / "pool"}"\n'
            f"allocatable_bytes = {allocatable_gb << 30}\n"
            f"default_grant_bytes = {default_grant_gb << 30}\n\n"
        )
    config = f"""[server]
node_id = "sift1m-get-reduction"
bind_address = "127.0.0.1"
port = {port}
data_dir = "{data}"

[server.tenant]
mode = "single_tenant"
default_tenant = "default"

[storage]
metadata_url = "file://{data / "metadata"}"
mmap_enabled = false

[storage.optimization]
enable_mmap = false

[storage.compaction_config]
memory_amplification_factor = 12.0
memory_budget_fraction = 0.25
available_memory_fraction = 0.5
max_memory_mb = {compaction_max_memory_mb}
spill_enabled = {str(compaction_spill_enabled).lower()}
{spill_directory_line}spill_working_memory_mb = {compaction_spill_working_memory_mb}
spill_scratch_amplification_factor = {compaction_spill_scratch_amplification_factor}
spill_available_disk_fraction = {compaction_spill_available_disk_fraction}
spill_max_disk_mb = {compaction_spill_max_disk_mb}

[[storage.storage_locations]]
url = "{storage_url}"
weight = 1
tags = ["durable", "benchmark"]

[storage.wal_config]
write_buffer_directory = "file://{data / "wal"}"
# TD-IOBUDGET-2: the global WAL manifest must not live on the object store —
# GlobalManifestService builds its own bare FilesystemFactory (create_default),
# which cannot open s3:// without endpoint config. Pin the manifest next to the
# local write buffer.
global_manifest_url = "file://{data / "manifest"}"
enable_wal = true
sync_mode = "PerBatch"
write_buffer_size_mb = {write_buffer_mb}
flush_interval_secs = {flush_interval_secs}
flush_floor_predicted_mb = {flush_floor_predicted_mb}

[storage.sst_config]
data_directory = "{data / "sst"}"
mmap_enabled = false
segment_invariants_cache_mb = 256
survivor_cache_mb = {survivor_cache_mb}

{pool_section}[api]
# TD-TIER-1 SC6: a query that stacks many object-store round
# trips behind an added-RTT proxy can exceed the 60 s default API timeout —
# the server then closes the connection mid-sweep (RemoteDisconnected). 300 s
# keeps the sweep alive; the API timeout is not a measured dimension.
# UNCONDITIONAL from the latency-arm commit onward: every arm of every run
# carries it (a disclosed protocol delta vs the 60 s banked baseline).
timeout_seconds = 300
unified_mode = true
unified_port = {port}
rest_port = {port}
grpc_port = {port + 1}
arrow_flight_port = {port + 2}
pg_port = {port + 3}
internal_mux_port = {port + 10001}

{planner_section}[monitoring]
metrics_enabled = true
log_level = "info"
"""
    path.write_text(config)


def effective_flush_interval(
    explicit_flush_every_rows: int | None,
    configured_interval_secs: int | None,
) -> int:
    if configured_interval_secs is not None:
        if configured_interval_secs <= 0:
            raise RuntimeError("--flush-interval-secs must be positive")
        return configured_interval_secs
    return 3600 if explicit_flush_every_rows is not None else 12


# TD-RDSTRAT-14 probe-policy env gates; scrubbed per spawn with the other
# inherited gates (see OwnedServer).
PROBE_POLICY_GATES = (
    "PROXIMADB_PAX_READ_PROBE_ALGORITHM",
    "PROXIMADB_PAX_READ_PROBE_BASE_MB",
    "PROXIMADB_PAX_READ_PROBE_CAP_MB",
    "PROXIMADB_PAX_READ_PROBE_EXPERIMENTAL",
)

def probe_experimental_gate(probe_algorithm, probe_base_mb, probe_cap_mb) -> bool:
    """Whether a run sets PROXIMADB_PAX_READ_PROBE_EXPERIMENTAL=1.

    ONE decision used both to spawn the server and to record the arm in
    result.json, so the label cannot drift from what the server got (#2419
    review round 13). Non-sqrt algorithms need the gate; so do base/cap with
    no --probe-algorithm, which only matter against a TOML byte_budget
    server (round 11).
    """
    if probe_algorithm is not None:
        return probe_algorithm != "sqrt"
    return probe_base_mb is not None or probe_cap_mb is not None


# TD-PAXDIR-1 D7: the gates the --centroid-directory arm turns on — publish the
# collection directory with decode keys (D1, D6), plan queries on it (D2), ride
# the rerank on the probe wave (D5), and use the keys on the query path (D6).
CENTROID_DIRECTORY_GATES = (
    "PROXIMADB_PAX_WRITE_CENTROID_DIRECTORY",
    "PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS",
    "PROXIMADB_PAX_READ_CENTROID_DIRECTORY",
    "PROXIMADB_PAX_READ_SAME_WAVE_RERANK",
    "PROXIMADB_PAX_READ_DIRECTORY_DECODE_KEYS",
)


# The disk cache the server chooses when neither its path nor its budget is set.
SERVER_DEFAULT_LOCAL_DISK = "server-default"


class OwnedServer:
    def __init__(
        self,
        binary: Path,
        config: Path,
        server: str,
        log_path: Path,
        local_disk_path: Path | str | None,
        cache_on_write: str = "all",
        ivf_k: int | None = None,
        n_comp: int | None = None,
        nprobe: int | None = None,
        probe_algorithm: str | None = None,
        probe_base_mb: int | None = None,
        probe_cap_mb: int | None = None,
        training_compaction_min_mb: int | None = None,
        azure_emulator: bool = False,
        s3_endpoint: str | None = None,
        s3_region: str = "us-east-1",
        coalesce_gap_bytes: int | None = AZURE_COALESCE_GAP_BYTES,
        coalesce_range_bytes: int | None = AZURE_COALESCE_RANGE_BYTES,
        adaptive_read_strategy: bool = False,
        read_ranges_inflight: int = 0,
        read_ranges_wave_split_mb: int = 0,
        rank_degree: int = 0,
        centroid_directory: str = "default",
        replay_hot_ranges: bool = True,
        planner_trace: bool = False,
    ):
        self.binary = binary
        self.config = config
        self.server = server
        self.log_path = log_path
        self.local_disk_path = local_disk_path
        self.cache_on_write = cache_on_write
        self.ivf_k = ivf_k
        self.n_comp = n_comp
        self.nprobe = nprobe
        self.probe_algorithm = probe_algorithm
        self.probe_base_mb = probe_base_mb
        self.probe_cap_mb = probe_cap_mb
        self.training_compaction_min_mb = training_compaction_min_mb
        self.azure_emulator = azure_emulator
        self.s3_endpoint = s3_endpoint
        self.s3_region = s3_region
        # None for both leaves the server its own values for its storage backend.
        if (coalesce_gap_bytes is None) != (coalesce_range_bytes is None):
            raise RuntimeError("set the coalescing gap and range together, or neither")
        if coalesce_gap_bytes is not None and (
            coalesce_gap_bytes < 0 or coalesce_range_bytes <= 0
        ):
            raise RuntimeError("coalescing gap must be non-negative and range positive")
        self.coalesce_gap_bytes = coalesce_gap_bytes
        self.coalesce_range_bytes = coalesce_range_bytes
        self.adaptive_read_strategy = adaptive_read_strategy
        self.read_ranges_inflight = read_ranges_inflight
        self.read_ranges_wave_split_mb = read_ranges_wave_split_mb
        self.rank_degree = rank_degree
        self.centroid_directory = centroid_directory
        self.replay_hot_ranges = replay_hot_ranges
        self.planner_trace = planner_trace
        self.process: subprocess.Popen | None = None
        self.log_file = None

    def start(self) -> None:
        environment = os.environ.copy()
        environment.update(
            {
                "PROXIMADB_COUNT_FS_IO": "1",
                # `startup` waits for INFO lines of the server. With --planner-trace the query
                # optimizer's trace is asked for as well: it names the planner's action once a search.
                "RUST_LOG": (
                    "info,proximadb::query::query_optimizer=trace"
                    if self.planner_trace
                    else "info"
                ),
                "PROXIMADB_L0_COMPACTION_ENABLED": "1",
            }
        )
        # The diagnostic object-cold phase must remain cold even when the
        # invoking shell exports a persistent-cache config mirror.
        for inherited_gate in (
            "PROXIMADB_CACHE_LOCAL_DISK_PATH",
            "PROXIMADB_CACHE_LOCAL_DISK_MAX_GB",
            "PROXIMADB_CACHE_ON_WRITE",
            "PROXIMADB_CACHE_PREFILL",
            "PROXIMADB_CACHE_NVME_PATH",
            "PROXIMADB_CACHE_NVME_MAX_GB",
            "PROXIMADB_IVF_K",
            "PROXIMADB_IVF_NCOMP",
            "PROXIMADB_PAX_READ_COARSE_NPROBE",
            "PROXIMADB_TRAINING_COMPACTION_MIN_MB",
            "PROXIMADB_STORAGE_READ_STRATEGY_CHOOSER",
            "PROXIMADB_PAX_VECTOR_COALESCE_GAP",
            "PROXIMADB_PAX_VECTOR_COALESCE_RANGE",
            "PROXIMADB_PAX_COALESCE_GAP",
            "PROXIMADB_PAX_COALESCE_RANGE",
            # TD-RDSTRAT-12 §3: arm gates must come from the CLI flags only —
            # an invoking shell's exports would silently merge arms.
            "PROXIMADB_READ_RANGES_INFLIGHT",
            "PROXIMADB_READ_RANGES_WAVE_SPLIT_MB",
            "PROXIMADB_SEARCH_MORSEL_DEGREE",
            # TD-PAXDIR-1: the directory arm comes from --centroid-directory;
            # the shared-model gate defaults ON since D8 and is armed by the
            # "default"/"on" arms, so an operator export must not leak (the
            # TD-IOBUDGET-2 hole class).
            *CENTROID_DIRECTORY_GATES,
            *PROBE_POLICY_GATES,
            "PROXIMADB_PAX_WRITE_SHARED_MODEL",
            "PROXIMADB_PAX_READ_CENTROID_DIRECTORY_NPROBE",
            # S3 endpoint identity comes from --s3-endpoint/--s3-region only;
            # ambient AWS_* (SDK convention files, endpoint-url variants,
            # session tokens) and PROXIMADB_S3_* overrides would silently
            # re-point or re-auth the backend.
            "PROXIMADB_S3_ENDPOINT",
            "PROXIMADB_S3_REGION",
            "PROXIMADB_S3_FORCE_PATH_STYLE",
            "AWS_ENDPOINT",
            "AWS_ENDPOINT_URL",
            "AWS_ENDPOINT_URL_S3",
            "AWS_REGION",
            "AWS_DEFAULT_REGION",
            "AWS_ALLOW_HTTP",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
        ):
            environment.pop(inherited_gate, None)
        if self.s3_endpoint is not None:
            # The server's AwsS3FileSystem reads PROXIMADB_S3_ENDPOINT /
            # PROXIMADB_S3_FORCE_PATH_STYLE (mod.rs aws_s3_config_from_env);
            # MinIO requires path-style (no bucket DNS under the endpoint
            # host). AWS_ENDPOINT/creds additionally cover the object_store
            # parse_url_opts path, and plain HTTP needs the explicit allow
            # flag there.
            environment.update(
                {
                    "PROXIMADB_S3_ENDPOINT": self.s3_endpoint,
                    "PROXIMADB_S3_FORCE_PATH_STYLE": "1",
                    "AWS_ENDPOINT": self.s3_endpoint,
                    "AWS_REGION": self.s3_region,
                    "AWS_ACCESS_KEY_ID": os.environ["AWS_ACCESS_KEY_ID"],
                    "AWS_SECRET_ACCESS_KEY": os.environ["AWS_SECRET_ACCESS_KEY"],
                    **(
                        {"AWS_ALLOW_HTTP": "true"}
                        if self.s3_endpoint.startswith("http://")
                        else {}
                    ),
                }
            )
        if self.read_ranges_inflight > 0:
            environment["PROXIMADB_READ_RANGES_INFLIGHT"] = str(
                self.read_ranges_inflight
            )
        if self.read_ranges_wave_split_mb > 0:
            environment["PROXIMADB_READ_RANGES_WAVE_SPLIT_MB"] = str(
                self.read_ranges_wave_split_mb
            )
        if self.rank_degree > 0:
            environment["PROXIMADB_SEARCH_MORSEL_DEGREE"] = str(self.rank_degree)
        if self.adaptive_read_strategy:
            environment["PROXIMADB_STORAGE_READ_STRATEGY_CHOOSER"] = "1"
            print("[chooser] ON arm engaged: PROXIMADB_STORAGE_READ_STRATEGY_CHOOSER=1")
        else:
            # TD-IOBUDGET-2: an inherited gate must NOT leak into the OFF arm —
            # the 2026-08-31 A/B compared two un-engaged arms because the env
            # pop at construction was the only thing standing between an
            # operator's exported gate and the "OFF" baseline.
            if environment.get("PROXIMADB_STORAGE_READ_STRATEGY_CHOOSER") is not None:
                raise RuntimeError(
                    "chooser gate present in the OFF arm's server env; the "
                    "baseline would silently run engaged"
                )
            # Keep the planner fixed across local and Azure profiles so
            # backend choice does not silently change controlled sweeps.
            if self.coalesce_gap_bytes is not None:
                environment.update(
                    {
                        "PROXIMADB_PAX_VECTOR_COALESCE_GAP": str(
                            self.coalesce_gap_bytes
                        ),
                        "PROXIMADB_PAX_VECTOR_COALESCE_RANGE": str(
                            self.coalesce_range_bytes
                        ),
                        "PROXIMADB_PAX_COALESCE_GAP": str(self.coalesce_gap_bytes),
                        "PROXIMADB_PAX_COALESCE_RANGE": str(self.coalesce_range_bytes),
                    }
                )
        if self.ivf_k is not None:
            environment["PROXIMADB_IVF_K"] = str(self.ivf_k)
        if self.n_comp is not None:
            environment["PROXIMADB_IVF_NCOMP"] = str(self.n_comp)
        if self.centroid_directory == "on":  # "default" leaves them unset
            environment.update(dict.fromkeys(CENTROID_DIRECTORY_GATES, "1"))
        elif self.centroid_directory == "off":
            # The gates default ON since TD-PAXDIR-1 D8; the OFF arm must
            # disable them explicitly, not inherit the default.
            environment.update(dict.fromkeys(CENTROID_DIRECTORY_GATES, "0"))
        # "default": unset — the server's defaults apply (the point of the
        # D8 confirmation arm).
        if self.nprobe is not None:
            # An explicit per-segment probe count disables directory planning
            # (skipping a segment is only sound when every planned segment
            # runs the A0 probe), so the directory arm sets the global count.
            environment[
                "PROXIMADB_PAX_READ_CENTROID_DIRECTORY_NPROBE"
                if self.centroid_directory in ("on", "default")
                else "PROXIMADB_PAX_READ_COARSE_NPROBE"
            ] = str(self.nprobe)
        if self.probe_algorithm is not None:
            environment["PROXIMADB_PAX_READ_PROBE_ALGORITHM"] = self.probe_algorithm
        # The same decision result.json records (see probe_experimental_gate).
        if probe_experimental_gate(self.probe_algorithm, self.probe_base_mb, self.probe_cap_mb):
            environment["PROXIMADB_PAX_READ_PROBE_EXPERIMENTAL"] = "1"
        if self.probe_base_mb is not None:
            environment["PROXIMADB_PAX_READ_PROBE_BASE_MB"] = str(self.probe_base_mb)
        if self.probe_cap_mb is not None:
            environment["PROXIMADB_PAX_READ_PROBE_CAP_MB"] = str(self.probe_cap_mb)
        if self.training_compaction_min_mb is not None:
            environment["PROXIMADB_TRAINING_COMPACTION_MIN_MB"] = str(
                self.training_compaction_min_mb
            )
        if self.azure_emulator:
            environment.update(
                {
                    "PROXIMADB_AZURE_EMULATOR": "1",
                    "AZURE_STORAGE_USE_EMULATOR": "true",
                    "AZURE_ALLOW_HTTP": "true",
                    "AZURE_STORAGE_ACCOUNT": "devstoreaccount1",
                    "AZURE_STORAGE_ACCOUNT_NAME": "devstoreaccount1",
                }
            )
        if self.cache_on_write != "server-default":
            environment["PROXIMADB_CACHE_ON_WRITE"] = self.cache_on_write
        if self.local_disk_path != SERVER_DEFAULT_LOCAL_DISK or not self.replay_hot_ranges:
            # A restart loads the hot ranges again, which blurs a cold phase. It
            # belongs to the server's default and stays on when that is measured.
            environment["PROXIMADB_CACHE_PREFILL"] = "0"
        if self.local_disk_path is None:
            # Unset would mean the server's own default: on, over an object store.
            environment["PROXIMADB_CACHE_LOCAL_DISK_MAX_GB"] = "0"
        elif self.local_disk_path != SERVER_DEFAULT_LOCAL_DISK:
            environment["PROXIMADB_CACHE_LOCAL_DISK_PATH"] = str(self.local_disk_path)
            environment["PROXIMADB_CACHE_LOCAL_DISK_MAX_GB"] = "10"
        self.log_file = self.log_path.open("wb")
        self.process = subprocess.Popen(
            [str(self.binary), "-c", str(self.config)],
            cwd=self.log_path.parent,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
            env=environment,
            start_new_session=True,
        )
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"server exited with {self.process.returncode}; see {self.log_path}"
                )
            try:
                request_json(self.server + "/health/live", timeout=5)
                return
            except (OSError, urllib.error.URLError, json.JSONDecodeError):
                time.sleep(1)
        raise RuntimeError(f"server did not become live; see {self.log_path}")

    def startup(self, timeout: float = 300) -> dict[str, float]:
        """What the start took from the object store, once the server has loaded its
        hot ranges again (or said that it does not): the provider's requests,
        background work included, and the ranges and segments of that load."""
        deadline = time.monotonic() + timeout
        while True:
            log = re.sub(r"\x1b\[[0-9;]*m", "", self.log_path.read_text(errors="replace"))
            done = re.search(r"restart cache warming complete.*?ranges=(\d+) segments=(\d+)", log)
            if done or "cache warming disabled (PROXIMADB_CACHE_PREFILL=0)" in log:
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f"no end of the restart warming in {self.log_path}")
            time.sleep(1)
        time.sleep(3)  # scopes post their requests when they end
        name = "proximadb_object_store_provider_requests_total"
        ranges, segments = map(int, done.groups()) if done else (0, 0)
        kinds = labelled_totals(scrape_text(self.server), name, "kind")
        return {
            "provider_requests": sum(kinds.values()),
            "requests_by_kind": kinds,
            "ranges_loaded": ranges,
            "segments_fetched": segments,
        }

    def stop(self) -> None:
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            try:
                # Graceful shutdown flushes unflushed data, so the time needed
                # scales with collection size — a 30M bed logged "Storage engine
                # stop timeout" with a collection still draining. SIGKILL during
                # that drain leaves a half-written bed that only fails later, at
                # geometry validation, after the ingest cost is already sunk.
                self.process.wait(timeout=SHUTDOWN_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)
        if self.log_file is not None:
            self.log_file.close()
        self.process = None


class FlightUpsertStream:
    def __init__(
        self,
        host: str,
        port: int,
        collection_id: str,
        schema,
        flight_module=None,
    ):
        if flight_module is None:
            try:
                import pyarrow.flight as flight_module
            except ImportError as error:
                raise RuntimeError(
                    "Arrow Flight ingest requires PyArrow Flight; run the "
                    "harness with the repository Python environment"
                ) from error
        command = json.dumps(
            {
                "collection_id": collection_id,
                # The benchmark owns a fresh collection prefix and deterministic
                # unique IDs. UPSERT preserves that final state without paying
                # insert-only's required point lookup for every row.
                "operation": "upsert",
                "write_mode": "wal",
                "trigger_compaction": False,
            }
        ).encode()
        location = flight_module.Location.for_grpc_tcp(host, port)
        self.client = flight_module.FlightClient(location)
        descriptor = flight_module.FlightDescriptor.for_command(command)
        self.writer, self.reader = self.client.do_put(descriptor, schema)
        self.rows = 0
        self.closed = False

    def write_batch(self, batch) -> None:
        if self.closed:
            raise RuntimeError("cannot write to a closed Flight upsert stream")
        self.writer.write_batch(batch)
        self.rows += batch.num_rows

    def close(self) -> dict:
        if self.closed:
            raise RuntimeError("Flight upsert stream was already closed")
        self.closed = True
        try:
            self.writer.done_writing()
            payload = self.reader.read()
            encoded = payload.to_pybytes() if payload is not None else b""
            result = json.loads(encoded) if encoded else {}
        finally:
            self.writer.close()
            self.client.close()
        metrics = result.get("metrics", {})
        successful = metrics.get("successful_count")
        processed = metrics.get("total_processed")
        failed = metrics.get("failed_count")
        if (
            result.get("success") is not True
            or successful != self.rows
            or processed != self.rows
            or failed != 0
        ):
            raise RuntimeError(
                "Flight DoPut did not fully admit its stream: "
                f"rows={self.rows}, result={result}"
            )
        return result


def storage_action_via_flight(
    host: str,
    port: int,
    collection_id: str,
    action_type: str,
    expected_operation: str,
    flight_module=None,
    extra_body: dict | None = None,
) -> dict:
    if flight_module is None:
        try:
            import pyarrow.flight as flight_module
        except ImportError as error:
            raise RuntimeError(
                "--explicit-flush-every-rows requires PyArrow Flight; "
                "run the harness with the repository Python environment"
            ) from error

    location = flight_module.Location.for_grpc_tcp(host, port)
    client = flight_module.FlightClient(location)
    try:
        action = flight_module.Action(
            action_type,
            json.dumps({"collection_id": collection_id, **(extra_body or {})}).encode(),
        )
        responses = list(client.do_action(action))
    finally:
        client.close()
    if len(responses) != 1:
        raise RuntimeError(
            f"Flight {action_type} returned an unexpected response count: "
            f"{len(responses)}"
        )
    payload = json.loads(bytes(responses[0].body))
    if (
        payload.get("success") is not True
        or payload.get("operation") != expected_operation
    ):
        raise RuntimeError(
            f"Flight {action_type} did not succeed as expected: {payload}"
        )
    return payload


def force_flush_via_flight(
    host: str, port: int, collection_id: str, flight_module=None
) -> dict:
    return storage_action_via_flight(
        host,
        port,
        collection_id,
        "flush_collection",
        "flush",
        flight_module,
    )


def compact_via_flight(
    host: str,
    port: int,
    collection_id: str,
    flight_module=None,
    full: bool = False,
    target_segments: int | None = None,
) -> dict:
    """Trigger a compaction. ``full=True`` asks for the cross-level collapse
    (TD-COMPACT-14); ``target_segments`` overrides the FULL collapse target
    (TD-COMPACT-15 Experiment 3) — both ride the action body."""
    # Send `full` only when asked: a plain compaction keeps the exact body it
    # always had ({"collection_id": ...}), which the harness test pins.
    body: dict[str, object] = {"full": True} if full else {}
    if target_segments is not None:
        body["target_segments"] = target_segments
    return storage_action_via_flight(
        host,
        port,
        collection_id,
        "compact_collection",
        "compact",
        flight_module,
        extra_body=body,
    )


def wait_for_pax_epoch(
    server: str,
    collection_id: str,
    geometry: AzureCliPaxGeometry,
    before_inventory: dict,
    timeout_seconds: int = 300,
) -> tuple[float, dict, float | None]:
    started = time.monotonic()
    deadline = started + timeout_seconds
    before_signature = geometry.stable_signature(before_inventory)
    prior_signature = None
    stable_observations = 0
    unsettled = None
    while time.monotonic() < deadline:
        try:
            inventory = geometry.inventory()
        except UnsettledLayout as error:
            unsettled = str(error)
            prior_signature = None
            stable_observations = 0
            time.sleep(0.5)
            continue
        unsettled = None
        signature = geometry.stable_signature(inventory)
        if signature != before_signature:
            stable_observations = (
                stable_observations + 1 if signature == prior_signature else 1
            )
        else:
            stable_observations = 0
        prior_signature = signature
        wal_bytes = labelled_metric(
            scrape_text(server),
            "proximadb_wal_size_bytes",
            "collection",
            collection_id,
        )
        if stable_observations >= 2 and wal_is_quiescent(wal_bytes):
            return time.monotonic() - started, inventory, wal_bytes
        time.sleep(0.5)
    raise RuntimeError(
        "storage action did not publish a stable PAX epoch within "
        f"{timeout_seconds}s: collection={collection_id}, unsettled={unsettled!r}"
    )


def post_flush_compaction_observation(
    explicit_flush_every_rows: int | None,
) -> dict | None:
    if explicit_flush_every_rows is None:
        return None
    return {
        "requested": False,
        "reason": (
            "automatic threshold compaction is observed by the stable "
            "materialization gate"
        ),
    }


# The metric of the collection the harness creates; set from --distance-metric. Euclidean is the
# default and ranks unit-length vectors as cosine does; a corpus whose vectors are not of one
# length needs its own metric, and a ground truth made with it.
DISTANCE_METRIC = "euclidean"
# What the server said of the collection's distance when it was asked after the collection was
# made; None until then.
COLLECTION_METRIC: str | None = None


def vector_lengths(path: Path, vector_format: str, start: int, count: int) -> list[float]:
    """The lengths of `count` vectors of a corpus file from `start` on."""
    return [
        math.sqrt(sum(value * value for value in vector))
        for vector in read_vectors(path, vector_format, start, count)
    ]


def metric_refusal(distance_metric: str, truth_metric: str, lengths: list[float]) -> str | None:
    """Why a collection's distance and its ground truth's cannot go together, or None.

    A ground-truth file ranks by one distance. A collection of another distance ranks the same
    only when every vector has length 1, where the straight line and the angle order alike; else
    the recall of the file is not the recall of the collection.
    """
    if distance_metric == truth_metric or not lengths:
        return None
    shortest, longest = min(lengths), max(lengths)
    if abs(shortest - 1.0) <= 0.001 and abs(longest - 1.0) <= 0.001:
        return None
    return (
        f"--distance-metric {distance_metric} with a ground truth of {truth_metric} distance: "
        f"the vectors are not of length 1 (lengths {shortest:.4f} to {longest:.4f} in a sample of "
        f"{len(lengths)}), so the two distances rank differently. Give a ground truth of that "
        f"distance and name it with --truth-metric {distance_metric}"
    )


def metric_name(value: object) -> str:
    """`euclidean` or `cosine` for the names the server and this harness use, else what was given."""
    text = str(value).strip().lower()
    if text in {"euclidean", "euclidean_l2", "l2"}:
        return "euclidean"
    if text in {"cosine", "cosine_similarity", "cos"}:
        return "cosine"
    return text


def collection_distance(server: str, collection_id: str, wanted: str) -> str | None:
    """The distance the server says the collection has, after it was made; None when it does not say.

    A collection of another distance than the run asked for is refused: the recall of the run
    would be measured against a ranking the collection does not make.
    """
    global COLLECTION_METRIC
    answer = request_json(f"{server}/api/v2/collections/{collection_id}")
    record = answer.get("collection", answer) if isinstance(answer, dict) else {}
    said = record.get("distance_metric") if isinstance(record, dict) else None
    if said is None:
        return None
    if metric_name(said) != metric_name(wanted):
        raise RuntimeError(
            f"the collection {collection_id} has the distance {said!r}; the run asked for {wanted!r}"
        )
    COLLECTION_METRIC = metric_name(said)
    return COLLECTION_METRIC


def create_collection(
    server: str,
    base_path: Path,
    base_format: str,
    storage_class: str | None = None,
) -> str:
    """Create the (empty) benchmark collection and return its id — the same
    call ingest() makes, without inserting vectors. TD-TIER-1 E1 --skip-ingest
    uses it to register the collection in a fresh server's catalog so the
    object prefix a prior run built (which contains <id>/data/...) resolves.
    TD-TIER-1 SC6: `storage_class` (e.g. "performance") requests admitted
    residency at create (SC2 admission against the configured pool)."""
    _, dimension, _ = vector_source_geometry(base_path, base_format)
    body = {
            "name": "sift1m_get_reduction",
            "dimension": dimension,
            "engine": "sst",
            "enable_proxima_record": True,
            "distance_metric": DISTANCE_METRIC,
    }
    if storage_class is not None:
        body["storage_class"] = storage_class
    response = request_json(
        server + "/api/v2/collections",
        method="POST",
        body=body,
    )
    collection_id = str(response.get("collection_id") or response.get("id") or "")
    if not collection_id:
        raise RuntimeError(f"create response has no collection id: {response}")
    # The server is asked what it made: a collection of another distance than the run's is refused.
    collection_distance(server, collection_id, DISTANCE_METRIC)
    return collection_id


def ingest(
    server: str,
    base_path: Path,
    base_format: str,
    expected_rows: int,
    batch_size: int,
    flight_host: str,
    flight_port: int,
    ingest_transport: str,
    explicit_flush_every_rows: int | None,
    explicit_geometry: AzureCliPaxGeometry | None,
    metadata_cols: dict[str, str] | None = None,
    storage_class: str | None = None,
) -> tuple[str, float, dict[int, int], list[dict], dict | None]:
    _, dimension, _ = vector_source_geometry(base_path, base_format)
    create_body = {
        "name": "sift1m_get_reduction",
        "dimension": dimension,
        "engine": "sst",
        "enable_proxima_record": True,
        "distance_metric": DISTANCE_METRIC,
    }
    if storage_class is not None:
        create_body["storage_class"] = storage_class
    response = request_json(
        server + "/api/v2/collections",
        method="POST",
        body=create_body,
    )
    collection_id = str(response.get("collection_id") or response.get("id") or "")
    if not collection_id:
        raise RuntimeError(f"create response has no collection id: {response}")
    try:
        int(collection_id)
    except ValueError as error:
        raise RuntimeError(
            f"v2 create returned non-numeric catalog object id {collection_id!r}"
        ) from error
    started = time.perf_counter()
    inserted = 0
    retry_status_counts: dict[int, int] = {}
    explicit_flushes = []
    flight_stream = None
    if ingest_transport == "flight":
        if metadata_cols:
            raise RuntimeError(
                "--metadata-cols requires --ingest-transport rest (the Flight "
                "path carries no record props)"
            )
        batches = iter_vector_arrow_batches(
            base_path, base_format, expected_rows, batch_size
        )
    elif ingest_transport == "rest":
        batches = iter_vector_batches(
            base_path, base_format, expected_rows, batch_size, metadata_cols
        )
    else:
        raise RuntimeError(f"unsupported ingest transport: {ingest_transport}")
    for batch in batches:
        if ingest_transport == "flight":
            batch_rows = batch.num_rows
            if flight_stream is None:
                flight_stream = FlightUpsertStream(
                    flight_host,
                    flight_port,
                    collection_id,
                    batch.schema,
                )
            flight_stream.write_batch(batch)
        else:
            batch_rows = len(batch)
            for attempt in range(8):
                try:
                    response = request_json(
                        f"{server}/api/v2/collections/{collection_id}/records/batch",
                        method="POST",
                        body={"records": batch},
                        timeout=300,
                    )
                    require_complete_insert(response, batch_rows)
                    break
                except urllib.error.HTTPError as error:
                    if error.code not in (429, 503) or attempt == 7:
                        raise
                    retry_status_counts[error.code] = (
                        retry_status_counts.get(error.code, 0) + 1
                    )
                    time.sleep(min(10, 0.25 * (2**attempt)))
        inserted += batch_rows
        if (
            explicit_flush_every_rows is not None
            and inserted % explicit_flush_every_rows == 0
        ):
            flight_ack = None
            if flight_stream is not None:
                flight_ack = flight_stream.close()
                flight_stream = None
            if explicit_geometry is None:
                raise RuntimeError(
                    "explicit flush epochs require Azure PAX inventory evidence"
                )
            inventory_before = settled_inventory(explicit_geometry)
            wal_before = labelled_metric(
                scrape_text(server),
                "proximadb_wal_size_bytes",
                "collection",
                collection_id,
            )
            flush_started = time.perf_counter()
            response = force_flush_via_flight(
                flight_host,
                flight_port,
                collection_id,
            )
            action_seconds = time.perf_counter() - flush_started
            (
                publish_seconds,
                inventory_after,
                wal_after,
            ) = wait_for_pax_epoch(
                server,
                collection_id,
                explicit_geometry,
                inventory_before,
            )
            explicit_flushes.append(
                {
                    "after_rows": inserted,
                    "wal_bytes_before": wal_before,
                    "wal_bytes_after": wal_after,
                    "action_seconds": action_seconds,
                    "publish_seconds": publish_seconds,
                    "segments_before": inventory_before["segments"],
                    "segments_after": inventory_after["segments"],
                    "flight_ingest_ack": flight_ack,
                    "response": response,
                }
            )
            print(
                f"explicit flush: rows={inserted:,} "
                f"action={action_seconds:.3f}s "
                f"publish={publish_seconds:.3f}s "
                f"segments={inventory_after['segment_count']}",
                flush=True,
            )
        if inserted % 100_000 == 0:
            elapsed = time.perf_counter() - started
            print(
                f"ingest: {inserted:,}/{expected_rows:,} "
                f"({inserted / elapsed:,.0f} vectors/s)",
                flush=True,
            )
    if flight_stream is not None:
        flight_stream.close()
    if inserted != expected_rows:
        raise RuntimeError(
            f"ingest iterator admitted {inserted} rows, expected {expected_rows}"
        )
    # Do not issue a second compaction after the final explicit flush. The
    # fifth L0 epoch arms automatic compaction at the configured threshold,
    # and wait_for_materialization below is the authoritative quiescence gate.
    # If automatic compaction already finished, the operator action is a valid
    # no-op and therefore cannot produce the "new PAX epoch" this harness used
    # to wait for. Requiring one caused a false 300-second timeout; racing the
    # automatic morsel also risked measuring redundant work rather than the
    # settled write path.
    explicit_compaction = post_flush_compaction_observation(explicit_flush_every_rows)
    elapsed = time.perf_counter() - started
    return (
        collection_id,
        elapsed,
        retry_status_counts,
        explicit_flushes,
        explicit_compaction,
    )


def query_grid(
    nprobes: str,
    shortlists: str,
    top_ks: str,
    states: str,
    clients: str = "1",
    routes: str = "rest",
) -> list[dict]:
    """The points of ``--grid-*``: every combination, in the order given.
    ``default`` leaves the setting out of the request. ``clients`` lists the
    numbers of clients that send at once; ``routes`` the routes a point is
    sent on."""

    def values(raw: str, flag: str, default_allowed: bool = True) -> list[int | None]:
        parsed: list[int | None] = []
        for item in (part.strip() for part in raw.split(",")):
            if item == "default" and default_allowed:
                parsed.append(None)
            elif item.isdigit() and int(item) > 0:
                parsed.append(int(item))
            else:
                raise SystemExit(f"{flag}: {item!r} is not a positive number")
        if len(set(parsed)) != len(parsed):
            raise SystemExit(f"{flag} names a value twice")
        return parsed

    state_names = [part.strip() for part in states.split(",")]
    if not set(state_names) <= {"warm", "cold"} or len(set(state_names)) != len(state_names):
        raise SystemExit("--grid-states takes warm, cold or both")
    probes = values(nprobes, "--grid-nprobe")
    multipliers = values(shortlists, "--grid-shortlist")
    client_counts = values(clients, "--grid-clients", default_allowed=False)
    route_names = [part.strip() for part in routes.split(",")]
    if (
        not route_names
        or not set(route_names) <= {"rest", "sql"}
        or len(set(route_names)) != len(route_names)
    ):
        raise SystemExit("--grid-route takes rest, sql or both")
    if "sql" in route_names and (
        any(probe is not None for probe in probes)
        or any(multiplier is not None for multiplier in multipliers)
    ):
        raise SystemExit(
            "the SQL route takes no request setting: with --grid-route sql, "
            "--grid-nprobe and --grid-shortlist name default only"
        )
    return [
        {
            "state": state,
            "top_k": top_k,
            "clients": client_count,
            "route": route_name,
            "settings": {
                key: value
                for key, value in (("nprobe", nprobe), ("shortlist_multiplier", multiplier))
                if value is not None
            },
        }
        for state in state_names
        for top_k_index, top_k in enumerate(values(top_ks, "--grid-top-k", default_allowed=False))
        for client_count in client_counts
        # With two routes and several k, the routes change places from one k to the next, so that
        # neither is always the first to run after the points before it.
        for route_name in (route_names if top_k_index % 2 == 0 else route_names[::-1])
        for nprobe in probes
        for multiplier in multipliers
    ]


def restore_directory(snapshot: Path, target: Path) -> None:
    """Make ``target`` a copy of ``snapshot``."""
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(snapshot, target)


def require_empty_directory(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise RuntimeError(f"{path} is not empty; use a fresh benchmark root")
    path.mkdir(parents=True, exist_ok=True)


def require_groundtruth_scope(rows: int, groundtruth_scope: int) -> None:
    if groundtruth_scope != rows:
        raise RuntimeError(
            "ground-truth corpus mismatch: "
            f"--rows={rows}, groundtruth_scope={groundtruth_scope}; "
            "subset runs require an ivecs file generated against exactly the "
            "same corpus prefix"
        )


def gate_failures(
    phase: str,
    result: dict,
    max_gets: float | None,
    min_recall: float,
    max_p50_ms: float | None,
    require_local_hit: bool,
    max_requests: float | None = None,
    max_p50_waves: float | None = None,
) -> list[str]:
    failures = []
    if max_requests is not None and result["requests_per_query"] > max_requests:
        failures.append(
            f"{phase}: requests/q {result['requests_per_query']:.2f} > {max_requests:.2f}"
        )
    if max_p50_waves is not None:
        waves_p50 = result["waves"]["p50"]
        if waves_p50 is None:
            failures.append(f"{phase}: no per-query wave observations")
        elif waves_p50 > max_p50_waves:
            failures.append(
                f"{phase}: p50 waves {waves_p50:g} > {max_p50_waves:g}"
            )
    if max_gets is not None and result["gets_per_query"] > max_gets:
        failures.append(
            f"{phase}: GET/q {result['gets_per_query']:.2f} > {max_gets:.2f}"
        )
    if result["recall_at_k"] < min_recall:
        failures.append(
            f"{phase}: recall {result['recall_at_k']:.4f} < {min_recall:.4f}"
        )
    if max_p50_ms is not None and result["latency_ms"]["p50"] > max_p50_ms:
        failures.append(
            f"{phase}: p50 {result['latency_ms']['p50']:.2f}ms > {max_p50_ms:.2f}ms"
        )
    if require_local_hit and result["local_disk"]["hits"] <= 0:
        failures.append(f"{phase}: local-disk phase recorded zero local hits")
    return failures


def ivf_byte_attribution_failure(phase: str, result: dict) -> str | None:
    ivf = result["ivf"]
    if (
        ivf["cells_probed"] > 0
        and result["physical_gets"] > 0
        and ivf["region_a_bytes"] + ivf["region_b_bytes"] <= 0
    ):
        return (
            f"{phase}: IVF probe issued physical GETs but attributed zero "
            "Region-A/B bytes"
        )
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path("target/release-server/proximadb-server"),
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--sift-dir",
        type=Path,
        default=Path(os.environ.get("SIFT_DIR", "/Users/vijaysingh/sift1m")),
    )
    parser.add_argument(
        "--base-path",
        type=Path,
        help="base vectors; defaults to <sift-dir>/sift_base.fvecs",
    )
    parser.add_argument(
        "--base-format",
        choices=("fvecs", "u8bin"),
        default="fvecs",
    )
    parser.add_argument(
        "--query-path",
        type=Path,
        help="query vectors; defaults to <sift-dir>/sift_query.fvecs",
    )
    parser.add_argument(
        "--query-format",
        choices=("fvecs", "u8bin"),
        default="fvecs",
    )
    parser.add_argument(
        "--groundtruth-path",
        type=Path,
        help=(
            "ivecs ground truth for exactly --rows corpus rows; defaults to "
            "<sift-dir>/sift_groundtruth.ivecs (the full base corpus)"
        ),
    )
    parser.add_argument(
        "--groundtruth-format",
        choices=("ivecs", "bigann-bin"),
        default="ivecs",
    )
    parser.add_argument(
        "--distance-metric",
        choices=("euclidean", "cosine"),
        default="euclidean",
        help=(
            "the metric of the collection: euclidean (the default) or cosine, for a corpus "
            "whose vectors are not of one length; its ground truth must be made with the same"
        ),
    )
    parser.add_argument(
        "--truth-metric",
        choices=("euclidean", "cosine"),
        default="euclidean",
        help=(
            "the distance the ground-truth file ranks by: euclidean (the default: straight-line "
            "distance, as sift_exact_groundtruth.py makes it) or cosine; a collection of another "
            "distance than its truth is refused unless the vectors are of length 1"
        ),
    )
    parser.add_argument(
        "--groundtruth-scope-rows",
        type=int,
        help=(
            "corpus cardinality used to generate --groundtruth-path; required "
            "with a custom path and required to equal --rows"
        ),
    )
    parser.add_argument("--port", type=int, default=5690)
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--batch-size", type=int, default=2_000)
    parser.add_argument(
        "--ingest-transport",
        choices=("flight", "rest"),
        default="flight",
        help=(
            "bulk data-plane transport; Flight is the canonical columnar "
            "default, while REST is retained as an explicit control"
        ),
    )
    parser.add_argument("--write-buffer-mb", type=int, default=4096)
    parser.add_argument(
        "--metadata-cols",
        default=None,
        help=(
            "TD-TIER-1 E1 filter arm: comma-separated name:expr pairs "
            "(e.g. 'category:i%10,half:i%2'); expr is evaluated on the "
            "record index i and attached as record props at REST ingest"
        ),
    )
    parser.add_argument(
        "--search-filters",
        default=None,
        help=(
            "TD-TIER-1 E1 filter arm: a single typed-filter clause "
            "'field:op:value' (e.g. 'category:eq:3') applied to every query "
            "phase. Value parsed as int when numeric. Pair with a "
            "precomputed filtered ground-truth file via --groundtruth-path."
        ),
    )
    parser.add_argument(
        "--compaction-max-memory-mb",
        type=int,
        default=0,
        help=(
            "optional absolute ceiling for process-wide projected compaction "
            "memory; zero keeps cgroup/live-memory auto-sizing"
        ),
    )
    parser.add_argument(
        "--compaction-spill",
        action="store_true",
        help=(
            "enable deterministic application-managed local spill; defaults "
            "to a scratch directory below --root"
        ),
    )
    parser.add_argument(
        "--compaction-spill-directory",
        type=Path,
        help="explicit local/managed-disk scratch directory",
    )
    parser.add_argument(
        "--compaction-spill-working-memory-mb",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--compaction-spill-scratch-amplification-factor",
        type=float,
        default=10.0,
    )
    parser.add_argument(
        "--compaction-spill-available-disk-fraction",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--compaction-spill-max-disk-mb",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--flush-vector-threshold",
        type=int,
        default=100_000,
        help=(
            "RETIRED no-op (#1526): the server-side vector_count_threshold knob "
            "was removed; kept only for checkpoint-identity stability"
        ),
    )
    parser.add_argument(
        "--flush-interval-secs",
        type=int,
        help=(
            "time-based WAL flush interval; defaults to 12 without explicit "
            "epochs and 3600 with --explicit-flush-every-rows so the timer "
            "cannot race the controlled admission plan"
        ),
    )
    parser.add_argument(
        "--flush-floor-predicted-mb",
        type=int,
        default=128,
        help=(
            "minimum predicted quantized PAX MiB before an inline size flush; "
            "the production default is 128. For a single-segment geometry bed, "
            "set this above the corpus prediction and use one explicit flush"
        ),
    )
    parser.add_argument(
        "--explicit-flush-every-rows",
        type=int,
        help=(
            "issue the supported Arrow Flight flush action after each exact "
            "row interval; intended for controlled small-corpus geometry"
        ),
    )
    parser.add_argument("--queries", type=int, default=1_000)
    parser.add_argument(
        "--storage-class",
        default=None,
        help="TD-TIER-1 SC6: storage_class on collection create (e.g. performance; "
        "requires --reservation-pool-allocatable-gb for admission)",
    )
    parser.add_argument(
        "--reservation-pool-allocatable-gb",
        type=int,
        default=0,
        help="TD-TIER-1 SC6: [[storage.reservation_pools]] allocatable_bytes (GiB); 0 = no pool",
    )
    parser.add_argument(
        "--reservation-pool-grant-gb",
        type=int,
        default=0,
        help="TD-TIER-1 SC6: pool default_grant_bytes (GiB)",
    )
    parser.add_argument(
        "--residency-ready-timeout-secs",
        type=int,
        default=600,
        help="TD-TIER-1 SC6: wait for storage_class_status READY before the warm "
        "sweep when a storage_class was requested (0 = skip the wait)",
    )
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help=(
            "TD-TIER-1 E1 fixed-object mode: assume the collection named by "
            "--collection-id already exists at --storage-url with settled "
            "segments (built by a prior full run); skip ingest — the settle "
            "wait still validates geometry. Runs cap arms against "
            "byte-identical objects/model/query IDs"
        ),
    )
    parser.add_argument(
        "--collection-id",
        help="collection id for --skip-ingest runs (the build run records it in result.json)",
    )
    parser.add_argument(
        "--compact-full-before-measure",
        action="store_true",
        help=(
            "TD-COMPACT-15 S=1: after the bed settles, issue COMPACT FULL "
            "(cross-level collapse, #2339) via Arrow Flight and re-settle "
            "before any query arm. The pre/post geometries are pinned into "
            "result.json so the segment-count-vs-GET-cost delta is measured "
            "on byte-identical rows/model/queries — no external server or "
            "second bed. Combines with --skip-ingest to measure a prior "
            "bed collapsed in place"
        ),
    )
    parser.add_argument(
        "--compact-full-target-segments",
        type=int,
        help=(
            "TD-COMPACT-15 Experiment 3: per-request override of the FULL "
            "collapse target (server [storage.compaction_config] "
            "full_target_segments, default 1). Requires "
            "--compact-full-before-measure; --max-segments must match"
        ),
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--grid-nprobe",
        help=(
            "after the three phases, measure every combination of the --grid-* "
            "lists as request settings, for example default,8,16,32; each point "
            "starts a fresh server and uses the queries of the last phase. For the "
            "server's own load behaviour add --flush-interval-secs 300 and "
            "--write-buffer-mb 8192: this harness has other defaults"
        ),
    )
    parser.add_argument(
        "--grid-shortlist",
        help="the shortlist_multiplier values of the grid, for example default,10,20",
    )
    parser.add_argument("--grid-top-k", help="the grid's top_k values; 10 when not given")
    parser.add_argument(
        "--grid-clients",
        help=(
            "the grid's numbers of clients that send at once, for example 1,2,4,8; "
            "each point is measured for each; 1 when not given"
        ),
    )
    parser.add_argument(
        "--grid-route",
        help=(
            "the routes a point is sent on: rest (the search route) and sql (one "
            "statement of the federated SQL route, with its own limit); each point is "
            "measured on each; rest when not given"
        ),
    )
    parser.add_argument(
        "--grid-states",
        help=(
            "warm: the disk cache as the ingest server left it, restored for each "
            "point, and empty memory caches; cold: no disk cache. Both when not given"
        ),
    )
    parser.add_argument("--settle-timeout-secs", type=int, default=1_200)
    parser.add_argument(
        "--read-ranges-inflight",
        type=int,
        default=0,
        help="Arm PROXIMADB_READ_RANGES_INFLIGHT (bounded-concurrent wave width); 0 keeps the sequential default",
    )
    parser.add_argument(
        "--default-coalescing",
        action="store_true",
        help=(
            "leave the read coalescing gap and range unset, to measure the server's "
            "own values for its storage backend; result.json then records null"
        ),
    )
    parser.add_argument(
        "--coalesce-gap-mb",
        type=float,
        default=AZURE_COALESCE_GAP_BYTES / (1024 * 1024),
        help=(
            "Remote read coalescing gap (MiB) bridged between adjacent ranges "
            "(PROXIMADB_PAX_{VECTOR_,}COALESCE_GAP). TD-TIER-1 SC0: previously "
            "hard-coded to 1 MiB in every arm; exposed so the fixed-geometry "
            "range-cap sweep can vary it and every result records its value. "
            "Inert under --adaptive-read-strategy (the chooser owns planning "
            "there; these env vars are only set on the non-adaptive path)"
        ),
    )
    parser.add_argument(
        "--coalesce-range-mb",
        type=float,
        default=AZURE_COALESCE_RANGE_BYTES / (1024 * 1024),
        help=(
            "Remote read coalescing range cap (MiB) per physical GET "
            "(PROXIMADB_PAX_{VECTOR_,}COALESCE_RANGE). Previously hard-coded "
            "to 4 MiB; the sweep arms (4/16/40 first) vary it with geometry "
            "otherwise pinned. Inert under --adaptive-read-strategy (see "
            "--coalesce-gap-mb)"
        ),
    )
    parser.add_argument(
        "--read-ranges-wave-split-mb",
        type=int,
        default=0,
        help="Arm PROXIMADB_READ_RANGES_WAVE_SPLIT_MB (opt-in Region-B mega-GET wave split); 0 keeps the single-GET default",
    )
    parser.add_argument(
        "--rank-degree",
        type=int,
        default=0,
        help="Set PROXIMADB_SEARCH_MORSEL_DEGREE (coarse-probe rank workers, TD-RDSTRAT-13); 0 keeps the server default (adaptive)",
    )
    parser.add_argument("--stable-secs", type=int, default=30)
    parser.add_argument("--max-segments", type=int, default=2)
    parser.add_argument(
        "--require-layout-version",
        type=int,
        default=1,
        help=(
            "expected on-disk segment layout version asserted against settled "
            "footers; the current writer emits 1 (post-collapse single layout)"
        ),
    )
    parser.add_argument("--cache-on-write", choices=("none", "invariant", "all", "server-default"), default="all")
    parser.add_argument(
        "--rl-planner",
        choices=("on", "off"),
        default="on",
        help=(
            "the server's learning query planner, on by default in the server; off writes "
            "[query.rl_planner] enabled = false, so the plan's candidate count is not multiplied"
        ),
    )
    parser.add_argument(
        "--planner-trace",
        action="store_true",
        help=(
            "ask the server for the trace of its query optimizer, which names the planner's "
            "chosen action once a search; each grid point then holds a count of those actions"
        ),
    )
    parser.add_argument(
        "--distinct-queries",
        action="store_true",
        help=(
            "grid points send only the distinct vectors of their window (the first copy of each): "
            "a corpus whose queries repeat otherwise has some answers made without the engine"
        ),
    )
    parser.add_argument(
        "--mark-cache",
        action="store_true",
        help=(
            "grid points on the search route ask each answer whether it came from the result "
            "cache (the search is sent with debug); the point then counts the hits and the misses"
        ),
    )
    parser.add_argument(
        "--grid-repeat",
        type=int,
        default=1,
        help="how many times each grid point runs, each from its own server (default 1)",
    )
    parser.add_argument(
        "--survivor-cache-mb",
        type=int,
        default=1024,
        help=(
            "size in MB of the SST survivor cache, the cache of rows a search "
            "rebuilds; the server's default is 1024"
        ),
    )
    parser.add_argument(
        "--default-local-disk",
        action="store_true",
        help="leave the disk cache's path and budget unset, to measure the server's default",
    )
    parser.add_argument("--post-write-max-gets", type=float, default=12.5)
    parser.add_argument("--local-warm-max-gets", type=float, default=12.5)
    parser.add_argument("--object-cold-max-gets", type=float, default=20.0)
    # TD-PAXDIR-1 D7 (P5b design §4.2): G3 requests and G2 depth gates. Unset
    # = reported, not gated.
    parser.add_argument(
        "--object-cold-max-requests",
        type=float,
        help="gate object-cold requests/q (GET + LIST + HEAD), P5b G3",
    )
    parser.add_argument(
        "--object-cold-max-waves",
        type=float,
        help="gate object-cold p50 sequential waves per query, P5b G2",
    )
    parser.add_argument(
        "--warm-max-waves",
        type=float,
        help="gate local-disk-warm p50 sequential waves per query, P5b G2",
    )
    parser.add_argument(
        "--centroid-directory",
        choices=("off", "on", "default"),
        default="default",
        help=(
            "TD-PAXDIR-1 arm: 'on' sets the D2/D5/D6 gates explicitly; 'off' "
            "disables them explicitly (they default ON since D8); 'default' "
            "leaves them unset, proving the defaults end-to-end. --nprobe "
            "sets the directory's global cell count on the on/default arms"
        ),
    )
    # TD-IOBUDGET-2 (product decision 2026-09-03): the recall floor drops
    # 0.98 -> 0.975 to make the economical default geometry (k=122 on file://,
    # bytes/q -51%, GETs/q -13% at recall 0.9794) shippable. Paired deltas
    # remain REPORTED as context; the gate is the absolute floor.
    parser.add_argument("--min-recall", type=float, default=0.975)
    parser.add_argument("--max-p50-ms", type=float, default=50.0)
    parser.add_argument(
        "--storage-url",
        help=(
            "durable segment base URL; defaults to a file:// directory under "
            "--root. az:// requires Azure CLI for footer geometry."
        ),
    )
    parser.add_argument(
        "--azurite",
        action="store_true",
        help=(
            "run the production Azure backend against local Azurite; requires "
            "--storage-url az://... and AZURE_STORAGE_CONNECTION_STRING for "
            "out-of-process geometry snapshots"
        ),
    )
    parser.add_argument(
        "--s3-endpoint",
        help=(
            "S3-shaped endpoint URL for --storage-url s3://... (e.g. "
            "http://minio-host:9000); forwarded to the server as AWS_ENDPOINT"
        ),
    )
    parser.add_argument(
        "--s3-region",
        default="us-east-1",
        help="S3 region sentinel forwarded to the server as AWS_REGION (default us-east-1)",
    )
    parser.add_argument(
        "--local-warm-max-p50-ms",
        type=float,
        help=(
            "optional local-tier latency gate; unset by default because the "
            "acceptance latency target is object-cold and local file:// "
            "latency is not an Azure WAN proxy"
        ),
    )
    parser.add_argument(
        "--binary-source-revision",
        help=(
            "Git revision used to build --binary; defaults to current HEAD. "
            "Use only when later commits touch docs, benchmark harnesses, or "
            "the focused Python contract for this harness."
        ),
    )
    parser.add_argument(
        "--ivf-k",
        type=int,
        help="force compaction-time coarse cell count (scale experiments only)",
    )
    parser.add_argument(
        "--n-comp",
        type=int,
        help=(
            "force compaction-time coarse-PCA projection width (width "
            "experiments only). Forced AND verified against the persisted A0 "
            "model, unlike a bare PROXIMADB_IVF_NCOMP env var, whose value the "
            "bed never recorded (TD-IVF-3)"
        ),
    )
    parser.add_argument(
        "--nprobe",
        type=int,
        help="force query-time coarse cells (scale experiments only)",
    )
    parser.add_argument(
        "--probe-algorithm",
        # `fixed` is deliberately NOT offered: it probes exactly
        # `min_cells`, and the harness has no flag for that, so the arm
        # would silently always run at the default 3 cells. Set it via
        # TOML/collection property if you want a pinned-count arm.
        choices=["sqrt", "cbrt", "fourth_root", "log", "byte_budget"],
        help=(
            "TD-RDSTRAT-14 probe-band algorithm (PROXIMADB_PAX_READ_PROBE_ALGORITHM); "
            "default sqrt. The recall-vs-GETs dial for the ladder experiment"
        ),
    )
    parser.add_argument(
        "--probe-base-mb",
        type=int,
        help="byte_budget base probe budget in MiB; the root and log forms ignore it (PROXIMADB_PAX_READ_PROBE_BASE_MB)",
    )
    parser.add_argument(
        "--probe-cap-mb",
        type=int,
        help="byte_budget per-probe-POOL byte cap in MiB, 0 = none (PROXIMADB_PAX_READ_PROBE_CAP_MB); not per query: with the directory off each segment is its own pool",
    )
    parser.add_argument(
        "--adaptive-read-strategy",
        action="store_true",
        help=(
            "engage the read-strategy chooser in the spawned server "
            "(PROXIMADB_STORAGE_READ_STRATEGY_CHOOSER=1). TD-IOBUDGET-2: this "
            "flag is the ONLY wire from the CLI to the gate — the 2026-08-31 "
            "chooser A/B ran its ON arm un-engaged because nothing set it."
        ),
    )
    parser.add_argument(
        "--training-compaction-min-mb",
        type=int,
        help=(
            "override the production 32 MiB untrained-L0 floor; intended only "
            "to make sub-floor corpus points comparable in geometry experiments"
        ),
    )
    args = parser.parse_args()
    global DISTANCE_METRIC
    DISTANCE_METRIC = args.distance_metric
    if args.skip_ingest and not args.collection_id:
        raise SystemExit("--skip-ingest requires --collection-id")
    if args.grid_repeat < 1:
        raise SystemExit("--grid-repeat must be at least 1")
    grid = (
        query_grid(
            args.grid_nprobe or "default",
            args.grid_shortlist or "default",
            args.grid_top_k or "10",
            args.grid_states or "warm,cold",
            args.grid_clients or "1",
            args.grid_route or "rest",
        )
        if (
            args.grid_nprobe
            or args.grid_shortlist
            or args.grid_top_k
            or args.grid_states
            or args.grid_clients
            or args.grid_route
        )
        else []
    )
    if args.search_filters and any(point["route"] == "sql" for point in grid):
        # Said here, before a server boots and vectors are loaded: the SQL route takes no filter.
        raise SystemExit(
            "--search-filters cannot be used with --grid-route sql: the SQL route takes no filter"
        )
    if args.default_coalescing and any(
        getattr(args, name) != parser.get_default(name)
        for name in ("coalesce_gap_mb", "coalesce_range_mb")
    ):
        raise SystemExit("--default-coalescing excludes --coalesce-gap-mb and --coalesce-range-mb")
    # An ABSENT override DEFAULTS to --max-segments rather than erroring:
    # requiring it killed every previously valid invocation, including the
    # reproduce command TD-COMPACT-15 documents for this PR's own evidence
    # (#2418 review round 21). An override that DISAGREES with --max-segments
    # is still refused — that is the mismatch the gate exists for.
    # NOT defaulted to --max-segments (#2418 review round 22). --max-segments
    # defaults to 2 while the server's full_target_segments defaults to 1, so
    # defaulting here would silently change what an existing
    # --compact-full-before-measure invocation measures: the bed would settle
    # at two segments where it previously settled at one. Segment count is the
    # dominant variable in this harness's GET-reduction result, so runs
    # recorded before and after would both pass the gate while being
    # incomparable in BENCHMARK_EVIDENCE.toml. Unset keeps the server-resolved
    # behaviour; a STATED value must still agree with --max-segments below.
    if (
        # The override is ONLY read inside the --compact-full-before-measure
        # block, so stating it alone let the arm silently collapse to the
        # server default while result.json implied the geometry was pinned —
        # the accepted-then-dropped-knob class (#2418 review round 23).
        args.compact_full_target_segments is not None
        and not args.compact_full_before_measure
    ):
        raise SystemExit(
            "--compact-full-target-segments requires --compact-full-before-measure: "
            "without it the override is never sent and the bed collapses to the "
            "server default",
        )
    if (
        args.compact_full_before_measure
        # Only a STATED override is checked: unset means "let the server
        # resolve it", which is the pre-PR behaviour F8 preserves.
        and args.compact_full_target_segments is not None
        and args.compact_full_target_segments != args.max_segments
    ):
        # The post-compact settle gate uses the override, so a mismatch let an
        # arm settle at one geometry while result.json reported another. The
        # --help text only ADVISED consistency; enforce it.
        raise SystemExit(
            f"--compact-full-target-segments ({args.compact_full_target_segments}) "
            f"must equal --max-segments ({args.max_segments}): the post-compact "
            "settle gate asserts the override, so a mismatch records a geometry "
            "the run did not measure",
        )
    if not (
        args.coalesce_gap_mb >= 0
        and args.coalesce_range_mb > 0
        # NaN fails every comparison; inf would overflow the int() cast.
        and args.coalesce_gap_mb < float("inf")
        and args.coalesce_range_mb < float("inf")
    ):
        raise SystemExit(
            "--coalesce-gap-mb must be >= 0 and --coalesce-range-mb > 0"
        )
    if args.write_buffer_mb <= 0:
        raise RuntimeError("--write-buffer-mb must be positive")
    if args.compaction_max_memory_mb < 0:
        raise RuntimeError("--compaction-max-memory-mb must be non-negative")
    if args.survivor_cache_mb <= 0:
        raise RuntimeError("--survivor-cache-mb must be positive")
    if args.compaction_spill_directory is not None and not args.compaction_spill:
        raise RuntimeError("--compaction-spill-directory requires --compaction-spill")
    if args.compaction_spill_working_memory_mb <= 0:
        raise RuntimeError("--compaction-spill-working-memory-mb must be positive")
    if args.compaction_spill_scratch_amplification_factor < 1.0:
        raise RuntimeError(
            "--compaction-spill-scratch-amplification-factor must be at least 1"
        )
    if not 0 < args.compaction_spill_available_disk_fraction <= 1.0:
        raise RuntimeError(
            "--compaction-spill-available-disk-fraction must be in (0, 1]"
        )
    if args.compaction_spill_max_disk_mb < 0:
        raise RuntimeError("--compaction-spill-max-disk-mb must be non-negative")
    if args.flush_vector_threshold <= 0:
        raise RuntimeError("--flush-vector-threshold must be positive")
    if args.flush_floor_predicted_mb < 0:
        raise RuntimeError("--flush-floor-predicted-mb must be non-negative")
    if args.explicit_flush_every_rows is not None:
        if args.explicit_flush_every_rows <= 0:
            raise RuntimeError("--explicit-flush-every-rows must be positive")
        if args.explicit_flush_every_rows % args.batch_size:
            raise RuntimeError(
                "--explicit-flush-every-rows must be a multiple of --batch-size"
            )
        if args.rows % args.explicit_flush_every_rows:
            raise RuntimeError(
                "--rows must be a multiple of --explicit-flush-every-rows"
            )
    if args.ivf_k is not None and args.ivf_k <= 0:
        raise RuntimeError("--ivf-k must be positive")
    if args.n_comp is not None and args.n_comp <= 0:
        raise RuntimeError("--n-comp must be positive")
    if args.nprobe is not None and args.nprobe <= 0:
        raise RuntimeError("--nprobe must be positive")
    # #2419 review round 8: --nprobe sets a probe-count env override that
    # takes precedence over the probe policy, so combining it with a policy
    # flag ran a fixed-count probe while result.json recorded the algorithm.
    probe_policy_flags = [
        name
        for name, value in (
            ("--probe-algorithm", args.probe_algorithm),
            ("--probe-base-mb", args.probe_base_mb),
            ("--probe-cap-mb", args.probe_cap_mb),
        )
        if value is not None
    ]
    if args.nprobe is not None and probe_policy_flags:
        raise RuntimeError(
            f"--nprobe overrides the probe policy, so it cannot be combined with "
            f"{', '.join(probe_policy_flags)}: the arm would be labelled with an "
            "algorithm it never ran"
        )
    # Mirror the server's env bounds EXACTLY so result.json cannot record a
    # value the server warns about and ignores (it would run the default).
    # MAX_PROBE_MB mirrors segment_format.rs / MAX_PROBE_BUDGET_MB (1 TiB).
    max_probe_mb = 1024 * 1024
    if args.probe_base_mb is not None and not 0 < args.probe_base_mb <= max_probe_mb:
        raise RuntimeError(f"--probe-base-mb must be in 1..={max_probe_mb}")
    if args.probe_cap_mb is not None and not 0 <= args.probe_cap_mb <= max_probe_mb:
        raise RuntimeError(f"--probe-cap-mb must be in 0..={max_probe_mb} (0 = no cap)")
    # base/cap are read ONLY by byte_budget; recording them on another arm
    # labels it with knobs the server never consulted (#2419 review round 8).
    # Refused only when the arm EXPLICITLY picks another algorithm: with no
    # --probe-algorithm the server's TOML may already be byte_budget, which
    # does read them.
    if (
        args.probe_algorithm is not None
        and args.probe_algorithm != "byte_budget"
        and (args.probe_base_mb is not None or args.probe_cap_mb is not None)
    ):
        raise RuntimeError(
            "--probe-base-mb/--probe-cap-mb are read only by byte_budget; with "
            f"--probe-algorithm {args.probe_algorithm} they would be recorded but ignored"
        )
    if (
        args.training_compaction_min_mb is not None
        and args.training_compaction_min_mb <= 0
    ):
        raise RuntimeError("--training-compaction-min-mb must be positive")
    flush_interval_secs = effective_flush_interval(
        args.explicit_flush_every_rows,
        args.flush_interval_secs,
    )
    if args.azurite and not (
        args.storage_url
        and urlparse(args.storage_url).scheme in {"adls", "az", "azure"}
    ):
        raise RuntimeError(
            "--azurite requires canonical --storage-url az://... "
            "(azure:// and adls:// aliases are accepted)"
        )
    if args.azurite and not os.environ.get("AZURE_STORAGE_CONNECTION_STRING"):
        raise RuntimeError(
            "--azurite requires AZURE_STORAGE_CONNECTION_STRING for geometry"
        )
    if (
        urlparse(args.storage_url or "").scheme == "s3"
    ) and args.s3_endpoint is None:
        raise RuntimeError(
            "--storage-url s3://... requires --s3-endpoint (e.g. http://minio-host:9000)"
        )
    if args.s3_endpoint is not None and not (
        os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY")
    ):
        raise RuntimeError(
            "S3 storage requires AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY "
            "in the harness environment; they are forwarded to the server"
        )

    binary = args.binary.resolve()
    if not binary.is_file():
        raise RuntimeError(f"release binary not found: {binary}")
    binary_text = str(binary)
    if (
        "/target/release/" not in binary_text
        and "/target/release-server/" not in binary_text
    ):
        raise RuntimeError(
            "benchmark binary must come from target/release or target/release-server"
        )
    git_revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    tracked_status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if tracked_status:
        raise RuntimeError(
            "benchmark refuses a dirty worktree; commit the exact "
            "source state before building and measuring"
        )
    binary_source_revision = args.binary_source_revision or git_revision
    subprocess.run(
        [
            "git",
            "merge-base",
            "--is-ancestor",
            binary_source_revision,
            git_revision,
        ],
        check=True,
    )
    if binary_source_revision != git_revision:
        changed_since_build = subprocess.run(
            [
                "git",
                "diff",
                "--name-only",
                f"{binary_source_revision}..{git_revision}",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        # Python harness tests cannot alter the Rust release executable. Keep
        # the provenance boundary language-based instead of maintaining a
        # filename allowlist every time a new benchmark protocol lands.
        unsafe_changes = [
            path
            for path in changed_since_build
            if not path.startswith(("docs/", "scripts/", "tests/python/"))
        ]
        if unsafe_changes:
            raise RuntimeError(
                "binary source revision differs from executable source: "
                f"{unsafe_changes}; rebuild the release binary"
            )

    base_path = (
        args.base_path.resolve()
        if args.base_path is not None
        else args.sift_dir / "sift_base.fvecs"
    )
    query_path = (
        args.query_path.resolve()
        if args.query_path is not None
        else args.sift_dir / "sift_query.fvecs"
    )
    # The ground truth ranks by one distance; a collection of another ranks the same only when
    # every vector has length 1. Read from a sample of the vectors, before a server boots.
    lengths = vector_lengths(
        base_path, args.base_format, 0, min(2_000, args.rows)
    ) + vector_lengths(query_path, args.query_format, 0, min(900, args.queries * 3))
    if refusal := metric_refusal(args.distance_metric, args.truth_metric, lengths):
        raise SystemExit(refusal)
    vector_lengths_sample = {
        "vectors": len(lengths),
        "shortest": min(lengths) if lengths else None,
        "longest": max(lengths) if lengths else None,
    }
    (
        base_count,
        base_dimension,
        base_declared_rows,
    ) = vector_source_geometry(base_path, args.base_format)
    groundtruth_path = (
        args.groundtruth_path.resolve()
        if args.groundtruth_path is not None
        else args.sift_dir / "sift_groundtruth.ivecs"
    )
    if args.groundtruth_path is not None and args.groundtruth_scope_rows is None:
        raise RuntimeError(
            "--groundtruth-scope-rows is required with --groundtruth-path"
        )
    groundtruth_scope = (
        args.groundtruth_scope_rows
        if args.groundtruth_scope_rows is not None
        else base_count
    )
    require_groundtruth_scope(args.rows, groundtruth_scope)
    (
        query_count,
        query_dimension,
        query_declared_rows,
    ) = vector_source_geometry(query_path, args.query_format)
    gt_count, truth_width = count_truth_records(
        groundtruth_path, args.groundtruth_format
    )
    if args.rows > base_count:
        raise RuntimeError(
            f"base corpus too small: rows={base_count} < requested {args.rows}"
        )
    # Dimension is validated for plausibility, not pinned to SIFT's 128: the
    # geometry beds now cover neural-embedding corpora (384/768/1024-d) where
    # k_c = rows*dim/iop_target and the coarse-PCA width behave very differently.
    # Base/query agreement is asserted separately below and is the check that
    # actually protects correctness.
    if not 2 <= base_dimension <= 4096:
        raise RuntimeError(f"implausible base dimension: {base_dimension}")
    measured_queries = args.queries * 3
    if measured_queries > query_count or measured_queries > gt_count:
        raise RuntimeError(
            "not enough SIFT queries/ground-truth rows for three disjoint "
            f"{args.queries}-query phases"
        )
    if query_dimension != base_dimension:
        raise RuntimeError("base/query dimensions differ")
    run_started = time.monotonic()
    widest = max([args.top_k, *(point["top_k"] for point in grid)])
    if widest > truth_width:
        raise RuntimeError(f"top_k={widest} exceeds ground-truth width {truth_width}")

    coalesce_gap_bytes, coalesce_range_bytes = (
        (None, None)
        if args.default_coalescing
        else (
            int(args.coalesce_gap_mb * 1024 * 1024),
            int(args.coalesce_range_mb * 1024 * 1024),
        )
    )
    root = args.root.resolve()
    require_empty_directory(root)
    spill_directory = (
        args.compaction_spill_directory.resolve()
        if args.compaction_spill_directory is not None
        else root / "compaction-scratch"
    )
    storage_url = args.storage_url or f"file://{root / 'data' / 'sst'}"
    storage_scheme = urlparse(storage_url).scheme
    if storage_scheme not in {"file", "adls", "az", "azure", "s3"}:
        raise RuntimeError(
            f"unsupported benchmark storage URL scheme: {storage_scheme}"
        )
    # Remote geometry reader, duck-typed across backends: inventory /
    # require_empty_prefix / stable_signature / materialize. Azure uses the
    # az CLI; S3-shaped endpoints use boto3. Both read out-of-process and
    # cannot touch the measured server's counters.
    remote_geometry = None
    if storage_scheme in {"adls", "az", "azure"}:
        remote_geometry = AzureCliPaxGeometry(storage_url, root / "azure-pax-snapshot")
    elif storage_scheme == "s3":
        remote_geometry = S3PaxGeometry(
            storage_url, root / "s3-pax-snapshot", args.s3_endpoint, args.s3_region
        )
    if remote_geometry is not None and not args.skip_ingest:
        remote_geometry.require_empty_prefix()
    # Epoch proof for --explicit-flush-every-rows: remote readers use object
    # identity; a local (file://) bed proves the same epochs from the PAX
    # footers via the LocalPaxGeometry adapter (same inventory/signature
    # contract), so the deterministic settle protocol is not remote-only.
    epoch_geometry = remote_geometry
    if args.explicit_flush_every_rows is not None and epoch_geometry is None:
        if storage_url.startswith("file://"):
            epoch_geometry = LocalPaxGeometry(root / "data" / "sst")
        else:
            raise RuntimeError(
                "--explicit-flush-every-rows requires Azure/S3 remote storage "
                "or a local file:// bed so each durable PAX epoch can be "
                "proven by object identity"
            )
    config = root / "benchmark.toml"
    write_config(
        config,
        root,
        args.port,
        args.write_buffer_mb,
        args.flush_vector_threshold,
        storage_url,
        flush_interval_secs,
        args.flush_floor_predicted_mb,
        args.compaction_max_memory_mb,
        args.compaction_spill,
        spill_directory if args.compaction_spill else None,
        args.compaction_spill_working_memory_mb,
        args.compaction_spill_scratch_amplification_factor,
        args.compaction_spill_available_disk_fraction,
        args.compaction_spill_max_disk_mb,
        reservation_pool=(
            ("sc6", args.reservation_pool_allocatable_gb, args.reservation_pool_grant_gb)
            if args.reservation_pool_allocatable_gb > 0
            else None
        ),
        rl_planner_enabled=args.rl_planner == "on",
        survivor_cache_mb=args.survivor_cache_mb,
    )
    server_url = f"http://127.0.0.1:{args.port}"
    local_disk = (
        SERVER_DEFAULT_LOCAL_DISK if args.default_local_disk else root / "local-disk-cache"
    )
    backend_profile = (
        "azure_blob_azurite"
        if args.azurite
        else (
            "s3_endpoint"
            if storage_scheme == "s3"
            else ("azure_blob" if remote_geometry is not None else "local_file")
        )
    )
    filesystem_note = (
        "Azure backend and HTTP request-path evidence against Azurite. "
        "GET counters are emitted by the measured ProximaDB process. "
        "Out-of-process Azure CLI inventory/footer reads are excluded from "
        "those counters but may warm the emulator host page cache; latency is "
        "local-emulator evidence, not production Azure WAN evidence."
        if args.azurite
        else (
            "GET count is physical-I/O-seam evidence. Latency is local "
            "filesystem evidence, not Azure WAN evidence."
            if remote_geometry is None
            else (
                "S3-shaped backend (e.g. MinIO) over HTTP; GET counters are "
                "emitted by the measured ProximaDB process. Out-of-process "
                "boto3 inventory/footer reads are excluded from those "
                "counters but may warm the endpoint's host page cache; "
                "latency is endpoint-network evidence, not production-cloud "
                "evidence."
                if storage_scheme == "s3"
                else (
                    "Azure backend evidence. Out-of-process Azure CLI "
                    "inventory/footer reads are excluded from the measured "
                    "server counters."
                )
            )
        )
    )
    result = {
        "protocol": "pax_get_reduction",
        "git_revision": git_revision,
        "binary": {
            "path": str(binary),
            "sha256": sha256(binary),
            "bytes": binary.stat().st_size,
            "source_revision": binary_source_revision,
            "profile": (
                "release-server"
                if "/target/release-server/" in binary_text
                else "release"
            ),
        },
        "harness": {
            "git_revision": git_revision,
            "path": str(Path(__file__).resolve()),
            "sha256": sha256(Path(__file__).resolve()),
        },
        "dataset": {
            "base": str(base_path),
            "base_format": args.base_format,
            "available_rows": base_count,
            "base_declared_rows": base_declared_rows,
            "measured_rows": args.rows,
            "dimension": base_dimension,
            "queries_path": str(query_path),
            "query_format": args.query_format,
            "query_available_rows": query_count,
            "query_declared_rows": query_declared_rows,
            "query_count": args.queries,
            "phase_query_ranges": {
                "post_write": [0, args.queries],
                "local_disk_warm": [args.queries, args.queries * 2],
                "object_cold": [args.queries * 2, args.queries * 3],
            },
            "groundtruth": str(groundtruth_path),
            "groundtruth_format": args.groundtruth_format,
            "groundtruth_scope": groundtruth_scope,
            "groundtruth_width": truth_width,
        },
        "filesystem_profile": {
            "segment_backend": backend_profile,
            "storage_url": storage_url,
            "azurite": args.azurite,
            "s3_endpoint": args.s3_endpoint,
            "geometry_evidence": (
                (
                    "s3_boto3_inventory_and_footer_snapshot"
                    if storage_scheme == "s3"
                    else "azure_cli_inventory_and_footer_snapshot"
                )
                if remote_geometry is not None
                else "local_pax_footer"
            ),
            "local_disk_path": str(local_disk),
            "cache_on_write": args.cache_on_write,
            "range_planner": {
                "profile": "azure",
                # TD-TIER-1 SC0: derive from the CLI args — this block predates
                # the exposed cap/gap and downstream extracts read it; leaving
                # the constants here would record a stale planner in sweep arms.
                "max_gap_bytes": coalesce_gap_bytes,
                "max_range_bytes": coalesce_range_bytes,
            },
            "note": filesystem_note,
        },
        "probe_policy": {
            "ivf_k_override": args.ivf_k,
            "n_comp_override": args.n_comp,
            "nprobe_override": args.nprobe,
            # The PROXIMADB_PAX_READ_PROBE_* env OVERRIDES this run set
            # (None = not set). NOT the resolved policy: a server TOML
            # [storage.sst_config.coarse_probe] still applies beneath them,
            # so a None row is the control only against the default config
            # (#2419 review round 9).
            "probe_policy_env_overrides": {
                "experimental_gate": probe_experimental_gate(
                    args.probe_algorithm, args.probe_base_mb, args.probe_cap_mb
                ),
                "algorithm": args.probe_algorithm,
                "base_mb": args.probe_base_mb,
                "cap_mb": args.probe_cap_mb,
            },
            "training_compaction_min_mb_override": (
                args.training_compaction_min_mb
            ),
            "required_layout_version": args.require_layout_version,
            "metadata_cols_override": args.metadata_cols,
            "search_filters_override": args.search_filters,
        },
        "ingest_config": {
            "transport": args.ingest_transport,
            "flight_operation": (
                "upsert" if args.ingest_transport == "flight" else None
            ),
            "batch_size": args.batch_size,
            "write_buffer_mb": args.write_buffer_mb,
            "flush_vector_threshold": args.flush_vector_threshold,
            "flush_interval_secs": flush_interval_secs,
            "flush_floor_predicted_mb": args.flush_floor_predicted_mb,
            "explicit_flush_every_rows": args.explicit_flush_every_rows,
            "explicit_flush_flight_port": (
                args.port if args.explicit_flush_every_rows is not None else None
            ),
        },
        "query_config": {
            "transport": "rest_v2",
            "reason": (
                "REST v2 remains the fixed cross-scale reference transport; "
                "canonical Flight v2 parity and transport overhead are measured "
                "separately by flight_vs_rest_v2_bed.py"
            ),
        },
        "compute_profile": compute_profile(),
        "machine": machine(),
        # The distance the server said the collection has (None when it does not say), the distance
        # the ground truth is said to rank by, and the lengths of a sample of the vectors.
        "collection_distance": COLLECTION_METRIC,
        "ground_truth": {
            "distance": args.truth_metric,
            "note": "named by --truth-metric; the file itself is not read for it",
        },
        "vector_lengths": vector_lengths_sample,
        "planner_config": {
            "rl_planner": args.rl_planner,
            "setting": (
                "the server's default"
                if args.rl_planner == "on"
                else "[query.rl_planner] enabled = false"
            ),
            "trace": args.planner_trace,
        },
        # How the grid's points were run.
        "grid_options": {
            "distinct_queries": args.distinct_queries,
            "mark_cache": args.mark_cache,
            "repeat": args.grid_repeat,
        },
        "cache_config": {
            "survivor_cache_mb": args.survivor_cache_mb,
            "segment_invariants_cache_mb": 256,
        },
        "compaction_memory_policy": {
            "memory_amplification_factor": 12.0,
            "memory_budget_fraction": 0.25,
            "available_memory_fraction": 0.5,
            "max_memory_mb": args.compaction_max_memory_mb,
            "spill_enabled": args.compaction_spill,
            "spill_directory": (
                str(spill_directory) if args.compaction_spill else None
            ),
            "spill_working_memory_mb": (args.compaction_spill_working_memory_mb),
            "spill_scratch_amplification_factor": (
                args.compaction_spill_scratch_amplification_factor
            ),
            "spill_available_disk_fraction": (
                args.compaction_spill_available_disk_fraction
            ),
            "spill_max_disk_mb": args.compaction_spill_max_disk_mb,
        },
        "coalescing": {
            # TD-TIER-1 SC0: the cap/gap are experiment inputs, not constants.
            "gap_bytes": coalesce_gap_bytes,
            "range_cap_bytes": coalesce_range_bytes,
        },
        "thresholds": {
            "post_write_max_gets_per_query": args.post_write_max_gets,
            "local_disk_warm_max_gets_per_query": args.local_warm_max_gets,
            "object_cold_max_gets_per_query": args.object_cold_max_gets,
            "object_cold_max_requests_per_query": args.object_cold_max_requests,
            "object_cold_max_p50_waves": args.object_cold_max_waves,
            "local_disk_warm_max_p50_waves": args.warm_max_waves,
            "min_recall_at_k": args.min_recall,
            "post_write_max_p50_ms": args.max_p50_ms,
            "local_disk_warm_max_p50_ms": args.local_warm_max_p50_ms,
            "object_cold_max_p50_ms": args.max_p50_ms,
            "max_segments": args.max_segments,
        },
        "phases": {},
    }

    active: OwnedServer | None = None
    resource_sampler: ProcessScratchSampler | None = None
    failures: list[str] = []
    try:
        # The three phase servers differ only in log name and disk tier; one
        # builder keeps them identical (dup-ratchet).
        def spawn_server(log_name: str, disk, **options) -> OwnedServer:
            return OwnedServer(
                binary=binary,
                config=config,
                server=server_url,
                log_path=root / log_name,
                local_disk_path=disk,
                cache_on_write=args.cache_on_write,
                ivf_k=args.ivf_k,
                n_comp=args.n_comp,
                nprobe=args.nprobe,
                probe_algorithm=args.probe_algorithm,
                probe_base_mb=args.probe_base_mb,
                probe_cap_mb=args.probe_cap_mb,
                training_compaction_min_mb=args.training_compaction_min_mb,
                azure_emulator=args.azurite,
                s3_endpoint=args.s3_endpoint,
                s3_region=args.s3_region,
                rank_degree=args.rank_degree,
                read_ranges_inflight=args.read_ranges_inflight,
                read_ranges_wave_split_mb=args.read_ranges_wave_split_mb,
                adaptive_read_strategy=args.adaptive_read_strategy,
                centroid_directory=args.centroid_directory,
                coalesce_gap_bytes=coalesce_gap_bytes,
                coalesce_range_bytes=coalesce_range_bytes,
                planner_trace=args.planner_trace,
                **options,
            )

        active = spawn_server("server-ingest.log", local_disk)
        active.start()
        active_pid = active.process.pid if active.process is not None else None
        stage_ledger = StageLedger(server_url, active_pid)
        stage_ledger.mark("start")
        result["stages"] = stage_ledger.stages
        if args.compaction_spill:
            if active.process is None:
                raise RuntimeError("spill resource sampling requires a live server")
            resource_sampler = ProcessScratchSampler(
                active.process.pid,
                spill_directory,
            )
            resource_sampler.start()
        # TD-COMPACT-15 S=1: with --compact-full-before-measure the bed must
        # first settle at its CURRENT segment count; --max-segments asserts
        # the POST-compact geometry, so the pre-compact waits get a
        # permissive bound. FULL is bounded by full_max_passes (default 16
        # passes), so a bed beyond ~17 segments can never reach S=1 — fail
        # the PRE gate fast rather than burning the settle timeout after.
        pre_compact_max_segments = (
            17 if args.compact_full_before_measure else args.max_segments
        )
        # The three settle waits (skip-ingest, post-ingest, post-compact)
        # share every argument but the segment bound — one closure keeps
        # them from drifting apart (the file's phase_sweep pattern).
        def settle(max_segments: int) -> dict:
            return wait_for_materialization(
                root / "data" / "sst",
                server_url,
                collection_id,
                args.rows,
                max_segments,
                args.settle_timeout_secs,
                args.stable_secs,
                remote_geometry,
                required_layout_version=args.require_layout_version,
            )

        if args.skip_ingest:
            # TD-TIER-1 E1: reuse the settled OBJECT PREFIX a prior run built —
            # identical objects, model and query IDs across cap arms. The
            # catalog is per-run, so the collection must be registered in THIS
            # server too; its id must reproduce the fixture's (objects live
            # under <id>/data/) — a fresh catalog assigns the same first id;
            # anything else fails closed rather than querying a wrong prefix.
            collection_id = create_collection(
                server_url, base_path, args.base_format, storage_class=args.storage_class
            )
            if collection_id != args.collection_id:
                raise RuntimeError(
                    "skip-ingest id mismatch: fixture collection "
                    f"{args.collection_id}, this catalog assigned {collection_id}"
                )
            result["collection_id"] = collection_id
            # Read from the server after the collection was made; the result's blocks were built before.
            result["collection_distance"] = COLLECTION_METRIC
            result["compute_profile"] = compute_profile()
            result["ingest"] = {"skipped": True, "source_collection_id": collection_id}
            geometry = settle(pre_compact_max_segments)
            result["settled_geometry"] = geometry
        else:
            (
                collection_id,
                ingest_seconds,
                retry_status_counts,
                explicit_flushes,
                explicit_compaction,
            ) = ingest(
                server_url,
                base_path,
                args.base_format,
                args.rows,
                args.batch_size,
                "127.0.0.1",
                args.port,
                args.ingest_transport,
                args.explicit_flush_every_rows,
                epoch_geometry,
                metadata_cols=(
                    dict(
                        pair.split(":", 1)
                        for pair in args.metadata_cols.split(",")
                        if pair.strip()
                    )
                    if args.metadata_cols
                    else None
                ),
                storage_class=args.storage_class,
            )
            result["collection_id"] = collection_id
            # Read from the server after the collection was made; the result's blocks were built before.
            result["collection_distance"] = COLLECTION_METRIC
            result["compute_profile"] = compute_profile()
            result["ingest"] = {
                "seconds": ingest_seconds,
                "vectors_per_second": args.rows / ingest_seconds,
                "retry_status_counts": retry_status_counts,
                "explicit_flushes": explicit_flushes,
                "explicit_compaction": explicit_compaction,
            }
        geometry = settle(pre_compact_max_segments)
        # The load, its flushes and the compactions the server chose to run.
        stage_ledger.mark("settle" if args.skip_ingest else "load")
        if args.compact_full_before_measure:
            # TD-COMPACT-15 S=1: collapse the settled bed with COMPACT FULL
            # (#2339) and re-settle so every arm below measures the SAME
            # rows/model/queries against a smaller segment count. The
            # validations that follow (layout, trained, ivf_k, n_comp) then
            # gate the final measured geometry, and --max-segments turns
            # into the collapse assertion (S=1 arms pass --max-segments 1),
            # and --compact-full-target-segments must match it (enforced at
            # parse time) so the gate and the recorded config agree.
            before = {
                "segment_count": geometry["segment_count"],
                "bytes": geometry["bytes"],
                "segments": [
                    {"path": s["path"], "bytes": s.get("bytes")}
                    for s in geometry["segments"]
                ],
            }
            action = compact_via_flight(
                "127.0.0.1",
                args.port,
                collection_id,
                full=True,
                target_segments=args.compact_full_target_segments,
            )
            # The two are equal (enforced at parse time), so settle on the one.
            geometry = settle(args.max_segments)
            stage_ledger.mark("compact_full")
            result["compact_full_before_measure"] = {
                "before": before,
                "action": action,
                "after": {
                    "segment_count": geometry["segment_count"],
                    "bytes": geometry["bytes"],
                },
            }
        wrong_layouts = [
            segment
            for segment in geometry["segments"]
            if segment["layout_version"] != args.require_layout_version
        ]
        if wrong_layouts:
            raise RuntimeError(
                "settled segment layout mismatch: "
                f"required v{args.require_layout_version}, got {wrong_layouts}"
            )
        untrained = [
            segment["path"]
            for segment in geometry["segments"]
            if not segment.get("coarse_cells")
        ]
        if untrained:
            raise RuntimeError(
                "settled segment(s) lack a coarse A0 directory "
                f"(untrained flush artifact?): {untrained}"
            )
        if args.ivf_k is not None:
            wrong_cells = [
                segment
                for segment in geometry["segments"]
                if segment.get("coarse_cells") != args.ivf_k
            ]
            if wrong_cells:
                raise RuntimeError(
                    f"forced ivf_k={args.ivf_k} was not persisted: {wrong_cells}"
                )
        if args.n_comp is not None:
            wrong_width = [
                segment
                for segment in geometry["segments"]
                if segment.get("coarse_components") != args.n_comp
            ]
            if wrong_width:
                raise RuntimeError(
                    f"forced n_comp={args.n_comp} was not persisted: {wrong_width}"
                )
        result["settled_geometry"] = geometry
        # TD-PAXDIR-1 D7: the directory arm must actually serve from a
        # published directory, or it silently measures the per-segment path.
        directory_reader = remote_geometry or LocalPaxGeometry(root / "data" / "sst")
        directory_objects = directory_reader.directory_objects()
        result["centroid_directory"] = {
            "arm": args.centroid_directory,
            "objects": directory_objects,
        }
        if args.centroid_directory in ("on", "default") and not directory_objects:
            raise RuntimeError(
                "--centroid-directory on/default: no centroids-*.pxcd was published "
                "after the bed settled (directories publish after a compaction)"
            )
        if resource_sampler is not None:
            resource_sampler.stop()
            result["compaction_resource_observation"] = resource_sampler.snapshot()
            resource_sampler = None
        materialized_metrics = scrape(server_url)
        result["compaction_metrics_after_materialization"] = {
            name: materialized_metrics[name]
            for name in (
                "proximadb_compactions_total",
                "proximadb_compaction_bytes_read_total",
                "proximadb_compaction_bytes_written_total",
                "proximadb_compaction_memory_reserved_bytes",
                "proximadb_compaction_scratch_reserved_bytes",
                "proximadb_compaction_spill_total",
            )
        }
        # The three phase sweeps share every argument except the window and
        # name; one closure keeps them from drifting apart (dup-ratchet).
        def phase_sweep(
            phase: str,
            start: int,
            top_k=args.top_k,
            settings=None,
            clients: int = 1,
            route: str = "rest",
            distinct: bool = False,
            mark: bool = False,
        ):
            filters = None
            if args.search_filters:
                field, op, raw_value = args.search_filters.split(":", 2)
                value: int | str = raw_value
                try:
                    value = int(raw_value)
                except ValueError:
                    pass
                filters = [{"field": field, "op": op, "value": value}]
            return run_query_sweep(
                server_url,
                collection_id,
                query_path,
                groundtruth_path,
                start,
                args.queries,
                top_k,
                phase,
                args.query_format,
                args.groundtruth_format,
                server_pid=active_pid,
                search_filters=filters,
                request_settings=settings,
                concurrency=clients,
                route=route,
                # The three phases keep the window as it is and ask nothing of the answers; a grid point
                # may send only the distinct vectors and ask each answer about the result cache.
                distinct_queries=distinct,
                mark_cache=mark,
            )

        post_write = phase_sweep("post_write", 0)
        result["phases"]["post_write"] = post_write
        failures.extend(
            gate_failures(
                "post_write",
                post_write,
                args.post_write_max_gets,
                args.min_recall,
                args.max_p50_ms,
                require_local_hit=False,
            )
        )
        active.stop()
        # Every warm point starts from the cache as it is here, before any query of
        # the grid's window. The server also keeps a list of hot ranges in the object
        # store at each stop, and reads them back at the next start: grid points run
        # without that, or each would start with what the one before had read.
        cache_directory = (
            root / "data" / "pax-cache" if args.default_local_disk else Path(local_disk)
        )
        cache_snapshot = root / "disk-cache-snapshot"
        if any(point["state"] == "warm" for point in grid):
            if not cache_directory.is_dir():
                raise RuntimeError(f"no disk cache to start warm points from: {cache_directory}")
            restore_directory(cache_directory, cache_snapshot)

        active = spawn_server("server-local-disk-warm.log", local_disk)
        active.start()
        active_pid = active.process.pid if active.process is not None else None
        if args.storage_class and args.residency_ready_timeout_secs > 0:
            # TD-TIER-1 SC6: the granted arm serves from residency only once
            # the grant is READY(g) — poll storage_class_status, then pin the
            # status (state, coverage, generation) into the result.

            deadline = time.monotonic() + args.residency_ready_timeout_secs
            status = None
            while time.monotonic() < deadline:
                try:
                    detail = request_json(
                        f"{server_url}/api/v2/collections/{collection_id}",
                        method="GET",
                    )
                except Exception:
                    detail = None
                status = (
                    detail.get("storage_class_status") if isinstance(detail, dict) else None
                )
                if isinstance(status, dict) and str(status.get("state", "")).upper() == "READY":
                    break
                time.sleep(2.0)
            if not (isinstance(status, dict) and str(status.get("state", "")).upper() == "READY"):
                raise RuntimeError(
                    f"TD-TIER-1 SC6: residency never reached READY within "
                    f"{args.residency_ready_timeout_secs}s: {status!r}"
                )
            result["residency"] = {
                "ready_status": status,
                "waited_for": "storage_class_status.state == READY",
            }
        startup = active.startup() if args.default_local_disk else None
        local_warm = phase_sweep("local_disk_warm", args.queries)
        local_warm["startup"] = startup
        print(f"local_disk_warm: start-up {startup}")
        result["phases"]["local_disk_warm"] = local_warm
        failures.extend(
            gate_failures(
                "local_disk_warm",
                local_warm,
                args.local_warm_max_gets,
                args.min_recall,
                args.local_warm_max_p50_ms,
                require_local_hit=True,
                max_p50_waves=args.warm_max_waves,
            )
        )
        active.stop()

        active = spawn_server("server-object-cold.log", None)
        active.start()
        active_pid = active.process.pid if active.process is not None else None
        startup = active.startup()
        object_cold = phase_sweep("object_cold", args.queries * 2)
        object_cold["startup"] = startup
        print(f"object_cold: start-up {startup}")
        result["phases"]["object_cold"] = object_cold
        failures.extend(
            gate_failures(
                "object_cold",
                object_cold,
                args.object_cold_max_gets,
                args.min_recall,
                args.max_p50_ms,
                require_local_hit=False,
                max_requests=args.object_cold_max_requests,
                max_p50_waves=args.object_cold_max_waves,
            )
        )
        if attribution_failure := ivf_byte_attribution_failure(
            "object_cold", object_cold
        ):
            failures.append(attribution_failure)
        if failures:
            result["gate_failures"] = failures
            # The gates are for the three phases at their own settings. A grid is
            # there to measure settings that miss them as well.
            if not grid:
                raise RuntimeError("; ".join(failures))
        active.stop()
        result["seconds_before_grid"] = round(time.monotonic() - run_started, 1)
        result["grid"] = []
        for number, point in enumerate(grid):
          # A point that runs again (--grid-repeat) starts from its own server: a repeat measures
          # how far one setting differs from itself.
          for repetition in range(1, args.grid_repeat + 1):
            point_started = time.monotonic()
            warm = point["state"] == "warm"
            if warm:
                restore_directory(cache_snapshot, cache_directory)
            # The default route and one client are not named: the names of the earlier nights stay.
            named = point["state"]
            if point["route"] != "rest":
                named += f"-{point['route']}"
            if point["clients"] != 1:
                named += f"-c{point['clients']}"
            if args.grid_repeat > 1:
                named += f"-r{repetition}"
            label = f"grid-{number:03d}-{named}"
            active = spawn_server(
                f"server-{label}.log", local_disk if warm else None, replay_hot_ranges=False
            )
            active.start()
            active_pid = active.process.pid if active.process is not None else None
            startup = active.startup()
            measured = phase_sweep(
                label,
                args.queries * 2,
                point["top_k"],
                point["settings"],
                point["clients"],
                point["route"],
                distinct=args.distinct_queries,
                mark=args.mark_cache,
            )
            active.stop()
            # Read after the server stopped, so its log of this point is whole.
            planner = planner_note(
                (root / f"server-{label}.log").read_text(errors="replace"),
                setting=args.rl_planner,
                traced=args.planner_trace,
                top_k=point["top_k"],
                queries=measured["query_count"],
            )
            # The engine's k after the planner's action, as the server counted the candidates of a search
            # (null where it registered no such counter); before it, ten times k, as the code was read.
            planner["candidates_by_counter"] = (measured.get("candidates") or {}).get("per_search")
            planner["candidates_before_derived"] = point["top_k"] * 10
            seconds = round(time.monotonic() - point_started, 1)
            result["grid"].append(
                {
                    **point,
                    **measured,
                    "startup": startup,
                    "elapsed_seconds": seconds,
                    "planner": planner,
                    "repetition": repetition,
                }
            )
        result["status"] = "measured" if failures else "pass"
    except Exception as error:
        result["status"] = "fail"
        result["error"] = str(error)
        raise
    finally:
        if resource_sampler is not None:
            try:
                resource_sampler.stop()
                result["compaction_resource_observation"] = resource_sampler.snapshot()
            except Exception as sampler_error:
                result["resource_sampler_error"] = str(sampler_error)
        if active is not None:
            active.stop()
        output = root / "result.json"
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(f"result: {output}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        raise
