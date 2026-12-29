"""Focused contracts for the auditable SIFT GET-reduction harness."""

from __future__ import annotations

import importlib.util
import json
import struct
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
HARNESS_PATH = REPOSITORY_ROOT / "scripts" / "bench" / "sift1m_get_reduction.py"
SPEC = importlib.util.spec_from_file_location(
    "sift1m_get_reduction_harness", HARNESS_PATH
)
assert SPEC is not None and SPEC.loader is not None
HARNESS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HARNESS)
MATRIX_PATH = REPOSITORY_ROOT / "scripts" / "bench" / "nprobe_sweep.py"
MATRIX_SPEC = importlib.util.spec_from_file_location("sift_nprobe_matrix", MATRIX_PATH)
assert MATRIX_SPEC is not None and MATRIX_SPEC.loader is not None
MATRIX = importlib.util.module_from_spec(MATRIX_SPEC)
MATRIX_SPEC.loader.exec_module(MATRIX)


def test_matrix_contract_rejects_duplicate_probes_and_wrong_geometry() -> None:
    assert MATRIX.comma_separated_ints("1,2,4", "--nprobes") == [1, 2, 4]
    with pytest.raises(RuntimeError, match="duplicates"):
        MATRIX.comma_separated_ints("1,2,1", "--nprobes")
    with pytest.raises(RuntimeError, match="rows"):
        MATRIX.validate_geometry(
            {
                "row_count": 99,
                "segment_count": 1,
                "segments": [{"layout_version": 3, "coarse_cells": 4}],
            },
            rows=100,
            max_segments=1,
            layout_version=3,
        )


def test_matrix_rejects_port_different_from_immutable_bed(tmp_path: Path) -> None:
    config = tmp_path / "benchmark.toml"
    config.write_text(
        "[server]\nport = 1111\n\n[api]\nunified_port = 5790 # measured port\n"
    )

    MATRIX.require_config_port(config, 5790)
    with pytest.raises(RuntimeError, match="does not match"):
        MATRIX.require_config_port(config, 5800)


def test_object_cold_ivf_requires_physical_region_byte_attribution() -> None:
    result = {
        "physical_gets": 12,
        "ivf": {
            "cells_probed": 20,
            "region_a_bytes": 0,
            "region_b_bytes": 0,
        },
    }
    assert HARNESS.ivf_byte_attribution_failure("object_cold", result) == (
        "object_cold: IVF probe issued physical GETs but attributed zero "
        "Region-A/B bytes"
    )
    result["ivf"]["region_b_bytes"] = 4096
    assert HARNESS.ivf_byte_attribution_failure("object_cold", result) is None


def test_azure_geometry_uses_canonical_az_scheme(tmp_path: Path) -> None:
    geometry = HARNESS.AzureCliPaxGeometry(
        "az://benchmark-container/five-point/100k",
        tmp_path,
    )

    assert geometry.container == "benchmark-container"
    assert geometry.prefix == "five-point/100k"


def test_compute_profile_names_the_actual_pax_distance_dispatch() -> None:
    arm = HARNESS.compute_profile("arm64")
    x86 = HARNESS.compute_profile("x86_64")

    assert arm["region_b_sq8_l2_kernel"] == "neon_fused_decode_distance"
    assert arm["dispatch"] == "compile_time_aarch64"
    assert x86["region_b_sq8_l2_kernel"] == "avx2_or_scalar_fused_decode_distance"
    assert x86["dispatch"] == "runtime_feature_detection"
    assert arm["gpu_role"] == "not_used_by_pax_rabitq_sq8_search"


def test_prefix_quality_checkpoints_reuse_one_query_execution() -> None:
    recalls = [1.0] * 100 + [0.9] * 900 + [0.8] * 9_000
    latencies = [float(value) for value in range(1, 10_001)]

    checkpoints = HARNESS.prefix_quality_checkpoints(recalls, latencies)

    assert [point["query_count"] for point in checkpoints] == [100, 1_000, 10_000]
    assert checkpoints[0]["recall_at_k"] == 1.0
    assert checkpoints[1]["recall_at_k"] == pytest.approx(0.91)
    assert checkpoints[2]["recall_at_k"] == pytest.approx(0.811)
    assert checkpoints[0]["latency_ms"]["p50"] == 50.0
    assert checkpoints[1]["latency_ms"]["p95"] == 950.0


def test_query_result_identity_separates_membership_from_order() -> None:
    first = HARNESS.query_result_identity(["v2", "v1", "v1"])
    reordered = HARNESS.query_result_identity(["v1", "v2", "v1"])
    changed = HARNESS.query_result_identity(["v1", "v3", "v1"])

    assert first["ordered_ids_sha256"] != reordered["ordered_ids_sha256"]
    assert first["set_ids_sha256"] == reordered["set_ids_sha256"]
    assert first["set_ids_sha256"] != changed["set_ids_sha256"]
    assert first["result_count"] == 3
    assert first["unique_result_count"] == 2


def test_query_sweep_checks_progress_guard_before_queries_and_after_measurement() -> None:
    guard_calls = []
    metrics = dict.fromkeys(HARNESS.METRICS, 0.0)
    with (
        patch.object(HARNESS, "read_vectors", return_value=[[0.0, 1.0]]),
        patch.object(HARNESS, "read_truth_ids", return_value=[[1]]),
        patch.object(HARNESS, "scrape", side_effect=[metrics, metrics]),
        patch.object(
            HARNESS,
            "request_json",
            return_value={"results": [{"id": "v1"}]},
        ),
    ):
        result = HARNESS.run_query_sweep(
            "http://127.0.0.1:5678",
            "1",
            Path("queries.u8bin"),
            Path("truth.ivecs"),
            0,
            1,
            1,
            "guarded",
            "u8bin",
            "ivecs",
            lambda: guard_calls.append("checked"),
        )

    assert result["recall_at_k"] == 1.0
    assert guard_calls == ["checked", "checked"]


def test_query_sweep_runs_bounded_concurrency_and_preserves_query_order() -> None:
    metrics = dict.fromkeys(HARNESS.METRICS, 0.0)
    lock = threading.Lock()
    first_pair = threading.Barrier(2, timeout=1)
    request_count = 0

    def request(_url, *, method, body, timeout):
        nonlocal request_count
        assert method == "POST"
        assert timeout == 300
        query_id = int(body["vector"][0])
        with lock:
            request_count += 1
            ordinal = request_count
        if ordinal <= 2:
            first_pair.wait()
        time.sleep(0.01)
        return {"results": [{"id": f"v{query_id}"}]}

    with (
        patch.object(
            HARNESS,
            "read_vectors",
            return_value=[[float(index)] for index in range(4)],
        ),
        patch.object(HARNESS, "read_truth_ids", return_value=[[i] for i in range(4)]),
        patch.object(HARNESS, "scrape", side_effect=[metrics, metrics]),
        patch.object(HARNESS, "request_json", side_effect=request),
    ):
        result = HARNESS.run_query_sweep(
            "http://127.0.0.1:5678",
            "1",
            Path("queries.u8bin"),
            Path("truth.ivecs"),
            0,
            4,
            1,
            "concurrent",
            "u8bin",
            "ivecs",
            concurrency=2,
        )

    expected = [HARNESS.query_result_identity([f"v{i}"]) for i in range(4)]
    assert result["recall_at_k"] == 1.0
    assert result["result_identity"]["ordered_ids_sha256_by_query"] == [
        item["ordered_ids_sha256"] for item in expected
    ]
    assert result["load"] == {
        "model": "closed_loop_bounded",
        "configured_concurrency": 2,
        "peak_in_flight": 2,
        "wall_seconds": pytest.approx(result["load"]["wall_seconds"]),
        "qps": pytest.approx(4 / result["load"]["wall_seconds"]),
        # With several clients the latencies are taken in threads of this one process.
        "latency_measured_in": "threads of one process",
    }


def test_query_sweep_rejects_nonpositive_concurrency() -> None:
    with pytest.raises(RuntimeError, match="concurrency must be positive"):
        HARNESS.run_query_sweep(
            "http://127.0.0.1:5678",
            "1",
            Path("queries.u8bin"),
            Path("truth.ivecs"),
            0,
            1,
            1,
            "invalid",
            concurrency=0,
        )


def test_u8bin_prefix_uses_physical_rows_and_preserves_declared_rows(
    tmp_path: Path,
) -> None:
    pa = pytest.importorskip("pyarrow")
    path = tmp_path / "base-prefix.u8bin"
    path.write_bytes(
        struct.pack("<II", 1_000_000_000, 4)
        + bytes(
            [
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
            ]
        )
    )

    physical_rows, dimension, declared_rows = HARNESS.inspect_u8bin(path)

    assert (physical_rows, dimension, declared_rows) == (
        3,
        4,
        1_000_000_000,
    )
    assert HARNESS.read_vectors(path, "u8bin", 1, 2) == [
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
    ]
    assert list(HARNESS.iter_vector_batches(path, "u8bin", 3, 2)) == [
        [
            {"id": "v0", "vector": [1.0, 2.0, 3.0, 4.0]},
            {"id": "v1", "vector": [5.0, 6.0, 7.0, 8.0]},
        ],
        [{"id": "v2", "vector": [9.0, 10.0, 11.0, 12.0]}],
    ]
    arrow_batches = list(
        HARNESS.iter_vector_arrow_batches(path, "u8bin", 3, 2, arrow_module=pa)
    )
    assert [batch.num_rows for batch in arrow_batches] == [2, 1]
    assert arrow_batches[0].column("id").to_pylist() == ["v0", "v1"]
    assert arrow_batches[0].column("vector").to_pylist() == [
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
    ]


def test_u8bin_rejects_partial_dense_row(tmp_path: Path) -> None:
    path = tmp_path / "partial.u8bin"
    path.write_bytes(struct.pack("<II", 3, 4) + bytes([1, 2, 3, 4, 5]))

    with pytest.raises(RuntimeError, match="partial dense row"):
        HARNESS.inspect_u8bin(path)


def test_bigann_groundtruth_reads_id_matrix_before_distances(
    tmp_path: Path,
) -> None:
    path = tmp_path / "groundtruth.bin"
    ids = (7, 3, 9, 4, 2, 8)
    distances = (1.0, 2.0, 3.0, 0.5, 1.5, 2.5)
    path.write_bytes(
        struct.pack("<II", 2, 3)
        + struct.pack("<6i", *ids)
        + struct.pack("<6f", *distances)
    )

    assert HARNESS.count_truth_records(path, "bigann-bin") == (2, 3)
    assert HARNESS.read_truth_ids(path, "bigann-bin", 0, 2) == [
        [7, 3, 9],
        [4, 2, 8],
    ]


def test_a0_geometry_reports_cell_shape_and_verifies_checksum() -> None:
    dimension = 2
    components = 1
    rows = [3, 0]
    radii = [1.5, 0.0]
    encoded = bytearray(b"PXA0")
    encoded.extend(bytes([1, 0]))
    encoded.extend(
        struct.pack("<HIIQQQ", components, len(rows), dimension, 7, 5, sum(rows))
    )
    encoded.extend(struct.pack("<2f", 0.0, 0.0))
    encoded.extend(struct.pack("<2f", 1.0, 0.0))
    encoded.extend(struct.pack("<2f", 0.0, 2.0))
    encoded.extend(struct.pack("<2f", *radii))
    row_begin = 0
    for row_count in rows:
        row_end = row_begin + row_count
        encoded.extend(
            struct.pack(
                "<QQQQQQQQII",
                row_begin,
                row_end,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        )
        row_begin = row_end
    encoded.extend(struct.pack("<Q", HARNESS.fnv1a64(encoded)))

    geometry = HARNESS.parse_a0_geometry(bytes(encoded))

    assert geometry["coarse_cells"] == 2
    assert geometry["coarse_trained_rows"] == 5
    assert geometry["cell_rows"] == rows
    assert geometry["empty_cell_fraction"] == 0.5
    assert geometry["cell_row_max_to_mean"] == 2.0
    assert geometry["radii"] == radii

    encoded[-1] ^= 1
    with pytest.raises(RuntimeError, match="checksum"):
        HARNESS.parse_a0_geometry(bytes(encoded))


def test_azure_inventory_scopes_prefix_and_records_stable_identity(
    tmp_path: Path,
) -> None:
    payload = [
        {
            "name": "run-1/collections/7/segment.pax",
            "properties": {
                "contentLength": 1234,
                "etag": "etag-1",
                "lastModified": "2026-07-30T00:00:00Z",
            },
        },
        {
            "name": "run-1/collections/7/manifest.json",
            "properties": {"contentLength": 50, "etag": "etag-2"},
        },
        {
            "name": "run-1-sibling/collections/7/segment.pax",
            "properties": {
                "contentLength": 9999,
                "etag": "sibling-etag",
                "lastModified": "2026-07-30T00:00:00Z",
            },
        },
    ]
    completed = SimpleNamespace(stdout=json.dumps(payload))
    geometry = HARNESS.AzureCliPaxGeometry("adls://benchmarks/run-1", tmp_path)

    with patch.object(HARNESS.subprocess, "run", return_value=completed) as run:
        inventory = geometry.inventory()

    command = run.call_args.args[0]
    assert command[command.index("--container-name") + 1] == "benchmarks"
    assert command[command.index("--prefix") + 1] == "run-1"
    assert inventory == {
        "segment_count": 1,
        "bytes": 1234,
        "segments": [
            {
                "path": "run-1/collections/7/segment.pax",
                "bytes": 1234,
                "etag": "etag-1",
                "last_modified": "2026-07-30T00:00:00Z",
            }
        ],
    }
    assert geometry.stable_signature(inventory) == (
        ("run-1/collections/7/segment.pax", 1234, "etag-1"),
    )


STAGED = "run-1/data/t/n/c/__compact/L1_0002.pax"


def test_an_unpublished_segment_means_the_layout_is_not_settled() -> None:
    live = "runs/__mine/data/t/n/c/L1_0001.pax"

    assert HARNESS.published_segments([live, "data/centroids.pcd"]) == [live]
    for staged in (STAGED, "__flush/op/L0_0001.pax"):
        with pytest.raises(HARNESS.UnsettledLayout, match="unpublished segment"):
            HARNESS.published_segments([live, staged])


def test_every_inventory_reports_an_unpublished_segment(tmp_path: Path) -> None:
    azure = HARNESS.AzureCliPaxGeometry("adls://benchmarks/run-1", tmp_path)
    listing = SimpleNamespace(stdout=json.dumps([{"name": STAGED}]))
    with patch.object(HARNESS.subprocess, "run", return_value=listing):
        with pytest.raises(HARNESS.UnsettledLayout):
            azure.inventory()

    s3 = object.__new__(HARNESS.S3PaxGeometry)
    with patch.object(s3, "_list_objects", return_value=[{"name": STAGED}]):
        with pytest.raises(HARNESS.UnsettledLayout):
            s3.inventory()

    local = tmp_path / STAGED
    local.parent.mkdir(parents=True)
    local.write_bytes(b"")
    with pytest.raises(HARNESS.UnsettledLayout):
        HARNESS.pax_geometry(tmp_path)


def test_azure_inventory_forwards_explicit_connection_string(tmp_path: Path) -> None:
    completed = SimpleNamespace(stdout="[]")
    geometry = HARNESS.AzureCliPaxGeometry("az://benchmarks/run-1", tmp_path)

    with (
        patch.dict(
            HARNESS.os.environ,
            {"AZURE_STORAGE_CONNECTION_STRING": "emulator-connection"},
        ),
        patch.object(HARNESS.subprocess, "run", return_value=completed) as run,
    ):
        geometry.inventory()

    command = run.call_args.args[0]
    assert command[command.index("--connection-string") + 1] == (
        "emulator-connection"
    )


@pytest.mark.parametrize("blob_name", ["/absolute.pax", "../escape.pax"])
def test_azure_snapshot_rejects_paths_outside_evidence_root(
    tmp_path: Path, blob_name: str
) -> None:
    geometry = HARNESS.AzureCliPaxGeometry("adls://benchmarks/run-1", tmp_path)

    with pytest.raises(RuntimeError, match="unsafe Azure blob name"):
        geometry._snapshot_target(blob_name)


def test_config_preserves_object_store_url(tmp_path: Path) -> None:
    config_path = tmp_path / "benchmark.toml"
    storage_url = "adls://benchmarks/run-1"

    HARNESS.write_config(
        config_path,
        tmp_path,
        5690,
        128,
        20_000,
        storage_url,
        compaction_max_memory_mb=4096,
    )

    config = config_path.read_text()
    assert f'url = "{storage_url}"' in config
    assert "[storage.optimization]\nenable_mmap = false" in config
    assert "vector_count_threshold" not in config  # retired knob (#1526)
    assert "flush_floor_predicted_mb = 128" in config
    assert "memory_amplification_factor = 12.0" in config
    assert "memory_budget_fraction = 0.25" in config
    assert "available_memory_fraction = 0.5" in config
    assert "max_memory_mb = 4096" in config


def test_the_sql_route_sends_the_statement_and_says_its_counters_are_not_fed() -> None:
    metrics = dict.fromkeys(HARNESS.METRICS, 0.0)
    calls = []

    def request(url, *, method, body, timeout):
        calls.append((url, method, body, timeout))
        return {"rows": [{"id": "v0"}]}

    with (
        patch.object(HARNESS, "read_vectors", return_value=[[0.25, 0.5]]),
        patch.object(HARNESS, "read_truth_ids", return_value=[[0]]),
        patch.object(HARNESS, "scrape", side_effect=[metrics, metrics]),
        patch.object(HARNESS, "request_json", side_effect=request),
    ):
        result = HARNESS.run_query_sweep(
            "http://s",
            "7",
            Path("q"),
            Path("t"),
            0,
            1,
            1,
            "sql-point",
            concurrency=1,
            route="sql",
        )

    # One call, to the SQL endpoint, with the statement and one time for the route.
    assert len(calls) == 1
    url, method, body, timeout = calls[0]
    assert (url, method, timeout) == ("http://s/api/v2/sql", "POST", 300)
    assert body == {
        "query": "SELECT id, score FROM VECTOR_SEARCH('7', '[0.25,0.5]', 1) LIMIT 1",
        "timeout_ms": 300_000,
    }
    assert result["route"] == "sql"
    assert result["recall_at_k"] == 1.0
    # The statement as it was sent, with the vector's numbers left out and their number named.
    assert (
        result["statement"]
        == "SELECT id, score FROM VECTOR_SEARCH('7', '<2 numbers>', 1) LIMIT 1"
    )
    assert result["counters"]["server_counters"] != "read"
    assert "TD-METCOST-1" in result["counters"]["reason"]
    # Every key that comes from the server's counters is null there: a 0 would read as measured.
    for key in HARNESS.UNFED_KEYS:
        assert result[key] is None, key
    assert result["survivor"]["hits"] is None
    assert result["survivor"]["hit_ratio"] is None
    # What is read on this route stays a number.
    assert result["survivor"]["resident_bytes"] == 0.0
    assert result["latency_ms"]["p50"] >= 0.0
    assert result["tier_split"]["attributed_bytes_per_query"] == 0.0


def test_counters_that_moved_on_the_sql_route_are_read() -> None:
    # The route alone does not decide: when the server's counters move during the window they are
    # measured, whatever the route (they will, once TD-METCOST-1 is closed).
    name = "proximadb_object_store_requests_total"
    before = {**dict.fromkeys(HARNESS.METRICS, 0.0), name: 100.0, "_present": [name]}
    after = {**dict.fromkeys(HARNESS.METRICS, 0.0), name: 300.0, "_present": [name]}

    def request(_url, *, method, body, timeout):
        return {"rows": [{"id": "v0"}]}

    with (
        patch.object(HARNESS, "read_vectors", return_value=[[0.25]]),
        patch.object(HARNESS, "read_truth_ids", return_value=[[0]]),
        patch.object(HARNESS, "scrape", side_effect=[before, after]),
        patch.object(HARNESS, "request_json", side_effect=request),
    ):
        result = HARNESS.run_query_sweep(
            "http://s", "7", Path("q"), Path("t"), 0, 1, 1, "p", concurrency=1, route="sql"
        )
    assert result["counters"]["server_counters"] == "read"
    assert result["requests_per_query"] == 200.0
    assert isinstance(result["ivf"], dict)


def test_the_candidates_block_holds_the_servers_own_counts() -> None:
    # The two counters were not among the metrics the parser kept, so the block read 0 on every
    # point while it looked like a measurement.
    candidates = "proximadb_pax_deferred_candidates_agg_total"
    searches = "proximadb_pax_deferred_searches_agg_total"
    assert candidates in HARNESS.METRICS and searches in HARNESS.METRICS
    text = f"{candidates} 25000\n{searches} 300\n"
    parsed = HARNESS.parse_prometheus(text)
    assert (parsed[candidates], parsed[searches]) == (25000.0, 300.0)
    before = {**dict.fromkeys(HARNESS.METRICS, 0.0), candidates: 5000.0, searches: 100.0, "_present": [candidates, searches]}
    after = {**dict.fromkeys(HARNESS.METRICS, 0.0), candidates: 25000.0, searches: 300.0, "_present": [candidates, searches]}

    def request(_url, *, method, body, timeout):
        return {"results": [{"id": "v0"}]}

    with (
        patch.object(HARNESS, "read_vectors", return_value=[[0.25]]),
        patch.object(HARNESS, "read_truth_ids", return_value=[[0]]),
        patch.object(HARNESS, "scrape", side_effect=[before, after]),
        patch.object(HARNESS, "request_json", side_effect=request),
    ):
        result = HARNESS.run_query_sweep(
            "http://s", "7", Path("q"), Path("t"), 0, 1, 1, "p", concurrency=1
        )
    assert result["candidates"] == {
        "deferred_searches": 200.0,
        "deferred_candidates": 20000.0,
        "per_search": 100.0,
    }


def test_the_cold_cohort_is_the_first_queries_not_the_fastest() -> None:
    # The list of latencies is sorted for the percentiles; the cohort was taken after that, so it
    # held the ten fastest queries of the point and not its first ten.
    metrics = dict.fromkeys(HARNESS.METRICS, 0.0)

    def request(_url, *, method, body, timeout):
        if body["vector"][0] == 0.0:
            time.sleep(0.08)
        return {"results": [{"id": "v0"}]}

    with (
        patch.object(HARNESS, "read_vectors", return_value=[[float(i)] for i in range(12)]),
        patch.object(HARNESS, "read_truth_ids", return_value=[[0]] * 12),
        patch.object(HARNESS, "scrape", side_effect=[metrics, metrics]),
        patch.object(HARNESS, "request_json", side_effect=request),
    ):
        result = HARNESS.run_query_sweep(
            "http://s", "7", Path("q"), Path("t"), 0, 12, 1, "p", concurrency=1
        )
    # The first query took 80 ms, the others next to nothing: the first ten average about 8 ms.
    assert result["cold_cohort"]["query_count"] == 10
    assert result["cold_cohort"]["latency_ms"]["mean"] > 5.0
    # The whole point's median is one of the fast queries.
    assert result["latency_ms"]["p50"] < 5.0


def test_the_planner_block_counts_the_actions_in_the_log_of_a_point() -> None:
    line = (
        "\x1b[2m2026-12-29T15:34:08.080445Z\x1b[0m \x1b[35mTRACE\x1b[0m http_request: "
        "RL cost hint applied for collection 1: {action} "
        "request_id={request} method=POST uri={uri}"
    )
    fast = "Index: DirectScan, Mode: Approximate(exp=2), Quant: Binary→INT8→FP32"
    search = "/api/v2/collections/1/search"
    log = "\n".join(
        [
            "INFO something else",
            line.format(action=fast, request="a", uri=search),
            line.format(action=fast, request="b", uri="/api/v2/sql"),
            "INFO RL cost hint applied is only a part of this line: no request_id follows",
            line.format(action=fast, request="c", uri=search),
        ]
    )
    note = HARNESS.planner_note(log, setting="on", traced=True, top_k=100, queries=300)
    assert note == {
        "setting": "on",
        "traced": True,
        "queries": 300,
        "searches_logged": 3,
        "actions": {fast: 3},
        "routes": {search: 2, "/api/v2/sql": 1},
        "expansion_factor": 2.0,
        # Ten times k under the factor, as the code was read: derived, not measured.
        "candidates_derived": 2000,
    }
    # No line and the planner on: nothing is claimed.
    quiet_on = HARNESS.planner_note("INFO only\n", "on", False, 10, 300)
    assert quiet_on["searches_logged"] == 0 and quiet_on["expansion_factor"] is None
    assert quiet_on["candidates_derived"] is None and quiet_on["traced"] is False
    # No line and the planner off: no action, so the factor is 1.
    quiet_off = HARNESS.planner_note("INFO only\n", "off", True, 10, 300)
    assert quiet_off["expansion_factor"] == 1.0 and quiet_off["candidates_derived"] == 100
    # Two factors in one window: none is named.
    mixed = "\n".join(
        [
            line.format(action=fast, request="a", uri=search),
            line.format(action="Index: IVF, Mode: Approximate(exp=1.5)", request="b", uri=search),
        ]
    )
    assert HARNESS.planner_note(mixed, "on", True, 10, 2)["expansion_factor"] is None


def test_the_config_names_the_planner_only_when_it_is_off(tmp_path: Path) -> None:
    config_path = tmp_path / "benchmark.toml"
    HARNESS.write_config(config_path, tmp_path, 5690, 128, 20_000, "s3://bench/one")
    assert "rl_planner" not in config_path.read_text()
    HARNESS.write_config(
        config_path, tmp_path, 5690, 128, 20_000, "s3://bench/one", rl_planner_enabled=False
    )
    config = config_path.read_text()
    assert "[query.rl_planner]\nenabled = false\n" in config
    # The server still asks for the level info in its own configuration.
    assert 'log_level = "info"' in config


def test_filters_with_the_sql_route_are_refused_before_a_server_boots() -> None:
    import subprocess, sys as _sys

    proc = subprocess.run(
        [
            _sys.executable,
            str(REPOSITORY_ROOT / "scripts" / "bench" / "sift1m_get_reduction.py"),
            "--root",
            "/tmp/whatever",
            "--search-filters",
            "category:eq:3",
            "--grid-route",
            "rest,sql",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0
    assert "--search-filters cannot be used with --grid-route sql" in (
        proc.stderr or proc.stdout
    )


def test_a_collection_of_another_distance_than_its_truth_is_refused() -> None:
    # The same distance on both sides, or vectors of length 1 (where straight line and angle order
    # alike): nothing to refuse. Other lengths under two distances: the recall of the file is not
    # the recall of the collection.
    assert HARNESS.metric_refusal("euclidean", "euclidean", [0.5, 2.0]) is None
    assert HARNESS.metric_refusal("cosine", "cosine", [0.5, 2.0]) is None
    assert HARNESS.metric_refusal("cosine", "euclidean", [1.0, 0.9997, 1.0004]) is None
    refused = HARNESS.metric_refusal("cosine", "euclidean", [0.81, 1.2])
    assert refused is not None
    assert "a ground truth of euclidean distance" in refused
    assert "lengths 0.8100 to 1.2000 in a sample of 2" in refused
    assert "--truth-metric cosine" in refused


def test_the_lengths_of_the_vectors_are_read_from_the_corpus_file(tmp_path: Path) -> None:
    import struct

    path = tmp_path / "base.fvecs"
    rows = [[3.0, 4.0], [0.0, 2.0], [1.0, 0.0]]
    path.write_bytes(
        b"".join(struct.pack("<i", len(row)) + struct.pack(f"<{len(row)}f", *row) for row in rows)
    )
    assert HARNESS.vector_lengths(path, "fvecs", 0, 3) == pytest.approx([5.0, 2.0, 1.0])
    assert HARNESS.vector_lengths(path, "fvecs", 1, 2) == pytest.approx([2.0, 1.0])


def test_the_collection_is_asked_for_its_distance_after_it_is_made() -> None:
    def server_says(record):
        answers = [record]

        def request(_url, *, method="GET", body=None, timeout=180):
            return answers[0]

        return request

    try:
        HARNESS.COLLECTION_METRIC = None
        # The server's own name of the distance is taken; the profile follows it.
        with patch.object(HARNESS, "request_json", side_effect=server_says({"distance_metric": "cosine"})):
            assert HARNESS.collection_distance("http://s", "1", "cosine") == "cosine"
        assert HARNESS.compute_profile()["distance_metric"] == "cosine"
        HARNESS.COLLECTION_METRIC = None
        with patch.object(HARNESS, "request_json", side_effect=server_says({"collection": {"distance_metric": "euclidean_l2"}})):
            assert HARNESS.collection_distance("http://s", "1", "euclidean") == "euclidean"
        assert HARNESS.compute_profile()["distance_metric"] == "euclidean_l2"
        # A collection of another distance than the run asked for is refused.
        with patch.object(HARNESS, "request_json", side_effect=server_says({"distance_metric": "cosine"})):
            with pytest.raises(RuntimeError, match="has the distance 'cosine'; the run asked for 'euclidean'"):
                HARNESS.collection_distance("http://s", "1", "euclidean")
        # A server that does not say: nothing is claimed.
        HARNESS.COLLECTION_METRIC = None
        with patch.object(HARNESS, "request_json", side_effect=server_says({"collection_id": "1"})):
            assert HARNESS.collection_distance("http://s", "1", "euclidean") is None
        assert HARNESS.COLLECTION_METRIC is None
    finally:
        HARNESS.COLLECTION_METRIC = None


def test_the_window_s_fingerprint_and_its_distinct_vectors() -> None:
    vectors = [[1.0, 2.0], [3.0, 4.0], [1.0, 2.0]]
    fingerprint = HARNESS.query_fingerprint(vectors)
    assert fingerprint["vectors"] == 3 and fingerprint["distinct"] == 2
    assert len(fingerprint["sha256"]) == 64
    # The fingerprint is over the 32-bit floats of the corpus file, in their order.
    import hashlib, struct

    packed = b"".join(struct.pack("<2f", *vector) for vector in vectors)
    assert fingerprint["sha256"] == hashlib.sha256(packed).hexdigest()
    kept, positions = HARNESS.distinct_first(vectors)
    assert positions == [0, 1] and kept == vectors[:2]


def sweep_with(scrapes, answers, **options):
    """One sweep of three queries over patched reads; returns the result."""
    with (
        patch.object(HARNESS, "read_vectors", return_value=[[1.0], [2.0], [1.0]]),
        patch.object(HARNESS, "read_truth_ids", return_value=[[1], [2], [3]]),
        patch.object(HARNESS, "scrape", side_effect=scrapes),
        patch.object(HARNESS, "request_json", side_effect=answers),
    ):
        return HARNESS.run_query_sweep(
            "http://s", "7", Path("q"), Path("t"), 0, 3, 1, "p", concurrency=1, **options
        )


def test_only_the_distinct_vectors_are_sent_when_asked() -> None:
    metrics = dict.fromkeys(HARNESS.METRICS, 0.0)
    bodies = []

    def request(_url, *, method, body, timeout):
        bodies.append(body)
        return {"results": [{"id": "v1"}]}

    natural = sweep_with([metrics, metrics], request)
    assert len(bodies) == 3 and natural["query_count"] == 3
    assert natural["query_fingerprint"]["distinct"] == 2 and natural["query_fingerprint"]["used"] == 3
    assert natural["distinct_only"] is False
    bodies.clear()
    distinct = sweep_with([metrics, metrics], request, distinct_queries=True)
    # The third vector is the first again: it is not sent, and its truth is left out with it.
    assert len(bodies) == 2 and distinct["query_count"] == 2
    assert distinct["distinct_only"] is True
    assert distinct["query_fingerprint"] == {"sha256": natural["query_fingerprint"]["sha256"], "vectors": 3, "distinct": 2, "used": 2}
    assert distinct["recall_denominator"] == 2


def test_executions_are_counted_against_the_queries_submitted() -> None:
    name = "proximadb_ivf_probe_rank_calls_agg_total"
    before = {**dict.fromkeys(HARNESS.METRICS, 0.0), name: 10.0, "_present": [name]}
    after = {**dict.fromkeys(HARNESS.METRICS, 0.0), name: 12.0, "_present": [name]}

    def request(_url, *, method, body, timeout):
        return {"results": [{"id": "v1"}]}

    result = sweep_with([before, after], request)
    # Three queries, two rankings by the engine: one query was answered without it.
    assert result["executions"]["queries"] == 3
    assert result["executions"]["engine_ranked"] == 2.0
    assert result["executions"]["not_ranked"] == 1.0


def test_the_answers_are_asked_about_the_result_cache_only_when_asked() -> None:
    metrics = dict.fromkeys(HARNESS.METRICS, 0.0)
    seen = []
    asked = set()

    def answer(url, *, method, body, timeout):
        seen.append(body)
        # A vector's first answer is computed; when it comes again, the cache's answers it.
        first = body["vector"][0] not in asked
        asked.add(body["vector"][0])
        return {
            "results": [{"id": "v1"}],
            "search_plan_trace": {"cache_result": "miss" if first else "hit"},
        }

    unmarked = sweep_with([metrics, metrics], answer)
    assert all("debug" not in body for body in seen)
    assert unmarked["result_cache"]["marked"] is False
    assert unmarked["result_cache"]["hits"] is None
    seen.clear()
    asked.clear()
    marked = sweep_with([metrics, metrics], answer, mark_cache=True)
    assert all(body["debug"] is True for body in seen)
    assert marked["result_cache"] == {
        "marked": True, "hits": 1, "misses": 2, "unmarked": 0, "note": None,
    }
    # The SQL route's answers carry no trace: nothing is claimed there.
    with (
        patch.object(HARNESS, "read_vectors", return_value=[[1.0]]),
        patch.object(HARNESS, "read_truth_ids", return_value=[[1]]),
        patch.object(HARNESS, "scrape", side_effect=[metrics, metrics]),
        patch.object(HARNESS, "request_json", return_value={"rows": [{"id": "v1"}]}),
    ):
        sql = HARNESS.run_query_sweep("http://s", "7", Path("q"), Path("t"), 0, 1, 1, "p", concurrency=1, route="sql", mark_cache=True)
    assert sql["result_cache"]["marked"] is False and sql["result_cache"]["hits"] is None
    assert sql["executions"] is None


def test_a_server_without_the_candidates_counter_says_so() -> None:
    searches = "proximadb_pax_deferred_searches_agg_total"
    metrics = dict.fromkeys(HARNESS.METRICS, 0.0)
    before = {**metrics, searches: 5.0, "_present": [searches]}
    after = {**metrics, searches: 8.0, "_present": [searches]}

    def request(_url, *, method, body, timeout):
        return {"results": [{"id": "v1"}]}

    result = sweep_with([before, after], request)
    # The searches were counted and the candidates never were: that is not a count of 0.
    assert result["candidates"]["deferred_searches"] == 3.0
    assert result["candidates"]["deferred_candidates"] is None
    assert result["candidates"]["per_search"] is None
    assert "registered no counter" in result["candidates"]["note"]


def test_config_names_the_size_of_the_survivor_cache(tmp_path: Path) -> None:
    # The cache of rebuilt rows is sized in the server's configuration: with
    # the server's default when the option is not given, with the option's
    # value otherwise.
    config_path = tmp_path / "benchmark.toml"

    HARNESS.write_config(config_path, tmp_path, 5690, 128, 20_000, "s3://bench/cache")
    config = config_path.read_text()
    assert "survivor_cache_mb = 1024\n" in config
    assert "segment_invariants_cache_mb = 256\n" in config

    HARNESS.write_config(
        config_path,
        tmp_path,
        5690,
        128,
        20_000,
        "s3://bench/cache",
        survivor_cache_mb=8192,
    )
    config = config_path.read_text()
    assert "survivor_cache_mb = 8192\n" in config
    assert "survivor_cache_mb = 1024" not in config


def test_survivor_cache_size_must_be_positive() -> None:
    # Refused before a server boots, like the other options.
    import subprocess, sys as _sys

    proc = subprocess.run(
        [
            _sys.executable,
            str(REPOSITORY_ROOT / "scripts" / "bench" / "sift1m_get_reduction.py"),
            "--root",
            "/tmp/whatever",
            "--survivor-cache-mb",
            "0",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0
    assert "--survivor-cache-mb must be positive" in (proc.stderr or proc.stdout)


def test_config_arms_bounded_local_spill_explicitly(tmp_path: Path) -> None:
    config_path = tmp_path / "benchmark.toml"
    scratch = tmp_path / "managed-disk" / "compaction"

    HARNESS.write_config(
        config_path,
        tmp_path,
        5690,
        128,
        20_000,
        "az://benchmarks/spill",
        compaction_max_memory_mb=4096,
        compaction_spill_enabled=True,
        compaction_spill_directory=scratch,
        compaction_spill_working_memory_mb=384,
        compaction_spill_scratch_amplification_factor=3.5,
        compaction_spill_available_disk_fraction=0.4,
        compaction_spill_max_disk_mb=8192,
    )

    config = config_path.read_text()
    assert "spill_enabled = true" in config
    assert f'spill_directory = "{scratch}"' in config
    assert "spill_working_memory_mb = 384" in config
    assert "spill_scratch_amplification_factor = 3.5" in config
    assert "spill_available_disk_fraction = 0.4" in config
    assert "spill_max_disk_mb = 8192" in config


def test_resource_sampler_reports_process_and_scratch_peaks(tmp_path: Path) -> None:
    sampler = HARNESS.ProcessScratchSampler(123, tmp_path, interval_seconds=0.25)

    with (
        patch.object(sampler, "_process_rss_bytes", side_effect=[100, 180, 140]),
        patch.object(sampler, "_scratch_bytes", side_effect=[10, 70, 20]),
    ):
        sampler.sample_once()
        sampler.sample_once()
        sampler.sample_once()

    assert sampler.snapshot() == {
        "sample_interval_seconds": 0.25,
        "sample_count": 3,
        "baseline_process_rss_bytes": 100,
        "peak_process_rss_bytes": 180,
        "peak_process_rss_delta_bytes": 80,
        "baseline_scratch_bytes": 10,
        "peak_scratch_bytes": 70,
        "peak_scratch_delta_bytes": 60,
    }


def test_scratch_sampler_tolerates_run_retirement_during_scan(tmp_path: Path) -> None:
    run = tmp_path / "retired.pxrun"
    run.write_bytes(b"run")

    def disappearing_stat(*, follow_symlinks: bool):
        assert not follow_symlinks
        run.unlink()
        raise FileNotFoundError(run)

    entry = SimpleNamespace(
        path=str(run),
        is_dir=lambda *, follow_symlinks: False,
        is_file=lambda *, follow_symlinks: True,
        stat=disappearing_stat,
    )

    class Entries:
        def __enter__(self):
            return iter([entry])

        def __exit__(self, *_args):
            return False

    with patch.object(HARNESS.os, "scandir", return_value=Entries()):
        assert HARNESS.directory_size_bytes(tmp_path) == 0


def test_config_records_controlled_geometry_flush_floor(tmp_path: Path) -> None:
    config_path = tmp_path / "benchmark.toml"

    HARNESS.write_config(
        config_path,
        tmp_path,
        5690,
        2048,
        2_000_000,
        "az://benchmarks/run-1",
        flush_interval_secs=3600,
        flush_floor_predicted_mb=256,
    )

    config = config_path.read_text()
    assert "flush_interval_secs = 3600" in config
    assert "flush_floor_predicted_mb = 256" in config


def test_explicit_flush_disables_timer_races_by_default() -> None:
    assert HARNESS.effective_flush_interval(None, None) == 12
    assert HARNESS.effective_flush_interval(20_000, None) == 3600
    assert HARNESS.effective_flush_interval(20_000, 60) == 60
    with pytest.raises(RuntimeError, match="positive"):
        HARNESS.effective_flush_interval(20_000, 0)


def test_flight_upsert_stream_writes_batches_and_validates_ack() -> None:
    calls = {"rows": 0}

    class FakeLocation:
        @staticmethod
        def for_grpc_tcp(host: str, port: int) -> tuple[str, int]:
            return host, port

    class FakeDescriptor:
        @staticmethod
        def for_command(command: bytes):
            calls["command"] = json.loads(command)
            return command

    class FakeWriter:
        def write_batch(self, batch) -> None:
            calls["rows"] += batch.num_rows

        def done_writing(self) -> None:
            calls["done_writing"] = True

        def close(self) -> None:
            calls["writer_closed"] = True

    class FakeReader:
        @staticmethod
        def read():
            return SimpleNamespace(
                to_pybytes=lambda: json.dumps(
                    {
                        "success": True,
                        "metrics": {
                            "total_processed": 5,
                            "successful_count": 5,
                            "failed_count": 0,
                        },
                    }
                ).encode()
            )

    class FakeClient:
        def __init__(self, location):
            calls["location"] = location

        @staticmethod
        def do_put(descriptor, schema):
            calls["descriptor"] = descriptor
            calls["schema"] = schema
            return FakeWriter(), FakeReader()

        @staticmethod
        def close() -> None:
            calls["client_closed"] = True

    flight = SimpleNamespace(
        Location=FakeLocation,
        FlightDescriptor=FakeDescriptor,
        FlightClient=FakeClient,
    )
    stream = HARNESS.FlightUpsertStream(
        "127.0.0.1",
        5692,
        "7",
        schema="vector-schema",
        flight_module=flight,
    )

    stream.write_batch(SimpleNamespace(num_rows=2))
    stream.write_batch(SimpleNamespace(num_rows=3))
    result = stream.close()

    assert calls["location"] == ("127.0.0.1", 5692)
    assert calls["command"] == {
        "collection_id": "7",
        "operation": "upsert",
        "write_mode": "wal",
        "trigger_compaction": False,
    }
    assert calls["schema"] == "vector-schema"
    assert calls["rows"] == 5
    assert calls["done_writing"] is True
    assert calls["writer_closed"] is True
    assert calls["client_closed"] is True
    assert result["metrics"]["successful_count"] == 5


def test_explicit_flush_uses_supported_flight_action() -> None:
    calls = {}

    class FakeLocation:
        @staticmethod
        def for_grpc_tcp(host: str, port: int) -> tuple[str, int]:
            return host, port

    class FakeClient:
        def __init__(self, location: tuple[str, int]):
            calls["location"] = location

        def do_action(self, action):
            calls["action"] = action
            return [
                SimpleNamespace(
                    body=json.dumps(
                        {
                            "success": True,
                            "collection_id": "7",
                            "operation": "flush",
                        }
                    ).encode()
                )
            ]

        def close(self) -> None:
            calls["closed"] = True

    class FakeAction:
        def __init__(self, action_type: str, body: bytes):
            self.type = action_type
            self.body = body

    flight = SimpleNamespace(
        Location=FakeLocation,
        FlightClient=FakeClient,
        Action=FakeAction,
    )

    response = HARNESS.force_flush_via_flight("127.0.0.1", 5692, "7", flight)

    assert response["success"] is True
    assert calls["location"] == ("127.0.0.1", 5692)
    assert calls["action"].type == "flush_collection"
    assert json.loads(calls["action"].body) == {"collection_id": "7"}
    assert calls["closed"] is True


def test_explicit_compaction_uses_supported_flight_action() -> None:
    calls = {}

    class FakeLocation:
        @staticmethod
        def for_grpc_tcp(host: str, port: int) -> tuple[str, int]:
            return host, port

    class FakeClient:
        def __init__(self, location: tuple[str, int]):
            calls["location"] = location

        def do_action(self, action):
            calls["action"] = action
            return [
                SimpleNamespace(
                    body=json.dumps(
                        {
                            "success": True,
                            "collection_id": "7",
                            "operation": "compact",
                        }
                    ).encode()
                )
            ]

        def close(self) -> None:
            calls["closed"] = True

    class FakeAction:
        def __init__(self, action_type: str, body: bytes):
            self.type = action_type
            self.body = body

    flight = SimpleNamespace(
        Location=FakeLocation,
        FlightClient=FakeClient,
        Action=FakeAction,
    )

    response = HARNESS.compact_via_flight("127.0.0.1", 5690, "7", flight)

    assert response["success"] is True
    assert calls["location"] == ("127.0.0.1", 5690)
    assert calls["action"].type == "compact_collection"
    assert json.loads(calls["action"].body) == {"collection_id": "7"}
    assert calls["closed"] is True


def test_explicit_flush_bed_relies_on_automatic_compaction_quiescence() -> None:
    assert HARNESS.post_flush_compaction_observation(None) is None
    observation = HARNESS.post_flush_compaction_observation(20_000)

    assert observation is not None
    assert observation["requested"] is False
    assert "materialization gate" in observation["reason"]


def test_explicit_flush_waits_for_stable_new_pax_epoch() -> None:
    before = {"segments": [], "segment_count": 0, "bytes": 0}
    after = {
        "segments": [{"path": "7/data/L0.pax", "bytes": 4096, "etag": "e1"}],
        "segment_count": 1,
        "bytes": 4096,
    }

    class FakeGeometry:
        def __init__(self):
            self.calls = 0

        def inventory(self) -> dict:
            self.calls += 1
            return after

        @staticmethod
        def stable_signature(inventory: dict) -> tuple:
            return tuple(
                (item["path"], item["bytes"], item["etag"])
                for item in inventory["segments"]
            )

    with (
        patch.object(HARNESS, "scrape_text", return_value=""),
        patch.object(HARNESS.time, "sleep") as sleep,
    ):
        geometry = FakeGeometry()
        elapsed, observed, wal_bytes = HARNESS.wait_for_pax_epoch(
            "http://server", "7", geometry, before
        )

    assert elapsed >= 0
    assert observed == after
    assert wal_bytes is None
    assert geometry.calls == 2
    sleep.assert_called_once_with(0.5)


class UnsettledAt:
    """One new segment, with an unpublished one beside it at the calls named."""

    after = {"segments": [{"path": "L0.pax", "bytes": 1, "etag": "e1"}]}

    def __init__(self, *unsettled: int):
        self.calls = 0
        self.unsettled = unsettled

    def inventory(self) -> dict:
        self.calls += 1
        if self.calls in self.unsettled:
            raise HARNESS.UnsettledLayout(f"unpublished segment present: {STAGED}")
        return self.after

    stable_signature = staticmethod(lambda inventory: len(inventory["segments"]))


def test_the_epoch_wait_starts_over_after_an_unpublished_segment() -> None:
    geometry = UnsettledAt(2)
    with (
        patch.object(HARNESS, "scrape_text", return_value=""),
        patch.object(HARNESS.time, "sleep"),
    ):
        HARNESS.wait_for_pax_epoch("http://server", "7", geometry, {"segments": []})

    assert geometry.calls == 4, "seen, unsettled, then two equal sights"


def test_an_unpublished_segment_that_stays_is_named_in_the_timeout() -> None:
    for wait in (
        lambda geometry: HARNESS.settled_inventory(geometry, 25),
        lambda geometry: HARNESS.wait_for_pax_epoch(
            "http://server", "7", geometry, {"segments": []}, 25
        ),
    ):
        with (
            patch.object(HARNESS.time, "sleep"),
            patch.object(HARNESS.time, "monotonic", side_effect=range(0, 100, 10)),
            pytest.raises(RuntimeError, match="__compact/L1_0002.pax"),
        ):
            wait(UnsettledAt(1, 2, 3))


def test_the_inventory_before_a_flush_waits_for_a_settled_layout() -> None:
    geometry = UnsettledAt(1)
    with patch.object(HARNESS.time, "sleep"):
        assert HARNESS.settled_inventory(geometry) == UnsettledAt.after
    assert geometry.calls == 2


def test_materialization_accepts_absent_wal_gauge_after_exact_azure_footer(
    tmp_path: Path,
) -> None:
    inventory = {
        "segments": [{"path": "7/data/L0.pax", "bytes": 4096, "etag": "e1"}],
        "segment_count": 1,
        "bytes": 4096,
    }

    class FakeGeometry:
        @staticmethod
        def inventory() -> dict:
            return inventory

        @staticmethod
        def stable_signature(observed: dict) -> tuple:
            return tuple(
                (item["path"], item["bytes"], item["etag"])
                for item in observed["segments"]
            )

        @staticmethod
        def materialize(observed: dict) -> dict:
            return {
                **observed,
                "row_count": 100,
                "segments": [
                    {
                        **observed["segments"][0],
                        "rows": 100,
                        "layout_version": 3,
                    }
                ],
            }

    with (
        patch.object(HARNESS, "scrape_text", return_value=""),
        patch.object(HARNESS.time, "sleep"),
        patch.object(HARNESS.time, "monotonic", side_effect=[0, 1, 1, 2, 2]),
    ):
        settled = HARNESS.wait_for_materialization(
            tmp_path,
            "http://server",
            "7",
            expected_rows=100,
            max_segments=1,
            timeout_seconds=10,
            stable_seconds=0,
            azure_geometry=FakeGeometry(),
        )

    assert settled["row_count"] == 100
    assert settled["wal_unflushed_bytes"] is None
    assert HARNESS.wal_is_quiescent(None)
    assert HARNESS.wal_is_quiescent(0)
    assert not HARNESS.wal_is_quiescent(1)


def test_v3_azure_settle_treats_l0_as_transient_until_training_compaction() -> None:
    l0 = {
        "segments": [{"path": "7/data/L0_20260731T000000_a.pax"}],
        "segment_count": 1,
    }
    l1 = {
        "segments": [{"path": "7/data/L1_20260731T000100_b.pax"}],
        "segment_count": 1,
    }
    parsed_l1_v1 = {
        "segments": [{"path": l1["segments"][0]["path"], "layout_version": 1}],
        "segment_count": 1,
    }

    assert not HARNESS.layout_candidate_is_ready(l0, 3, azure_inventory=True)
    assert HARNESS.layout_candidate_is_ready(l1, 3, azure_inventory=True)
    assert not HARNESS.layout_candidate_is_ready(
        parsed_l1_v1, 3, azure_inventory=False
    )


def started_environment(tmp_path: Path, inherited=None, local_disk=None, **options) -> dict:
    """The environment a server is started with, given the shell's."""
    server = HARNESS.OwnedServer(
        tmp_path / "proximadb-server",
        tmp_path / "benchmark.toml",
        "http://127.0.0.1:5790",
        tmp_path / "server.log",
        local_disk,
        **options,
    )
    process = SimpleNamespace(poll=lambda: None)
    with (
        patch.dict(HARNESS.os.environ, inherited or {}),
        patch.object(HARNESS.subprocess, "Popen", return_value=process) as popen,
        patch.object(HARNESS, "request_json", return_value={}),
    ):
        server.start()
    return popen.call_args.kwargs["env"]


@pytest.mark.parametrize(
    ("local_disk", "path", "budget", "on_write", "prefill"),
    [
        (None, None, "0", "invariant", "0"),
        (Path("/cache"), "/cache", "10", "all", "0"),
        (HARNESS.SERVER_DEFAULT_LOCAL_DISK, None, None, None, None),
    ],
)
def test_the_disk_cache_is_off_explicit_or_the_servers_default(
    tmp_path: Path, local_disk, path, budget, on_write, prefill
) -> None:
    """Unset means "on" over an object store, so a phase without it says 0. The
    server's default includes loading the hot ranges again after a restart."""
    environment = started_environment(
        tmp_path,
        {
            "PROXIMADB_CACHE_LOCAL_DISK_PATH": "/shell",
            "PROXIMADB_CACHE_ON_WRITE": "none",
            "PROXIMADB_CACHE_PREFILL": "0",
        },
        local_disk,
        cache_on_write=on_write or "server-default",
    )
    assert environment.get("PROXIMADB_CACHE_LOCAL_DISK_PATH") == path
    assert environment.get("PROXIMADB_CACHE_LOCAL_DISK_MAX_GB") == budget
    assert environment.get("PROXIMADB_CACHE_ON_WRITE") == on_write
    assert environment.get("PROXIMADB_CACHE_PREFILL") == prefill


@pytest.mark.parametrize(
    ("line", "ranges", "segments"),
    [
        ("restart cache warming complete \x1b[3mtargets\x1b[0m=2 ranges=758 segments=1", 758, 1),
        ("cache warming disabled (PROXIMADB_CACHE_PREFILL=0)", 0, 0),
    ],
)
def test_the_start_is_measured_when_the_hot_ranges_are_loaded(
    tmp_path: Path, line, ranges, segments
) -> None:
    log = tmp_path / "server.log"
    log.write_text("starting\n")
    server = HARNESS.OwnedServer(
        tmp_path / "proximadb-server", tmp_path / "c.toml", "http://127.0.0.1:5790", log, None
    )
    text = (
        'proximadb_object_store_provider_requests_total{tenant_id="_operator",kind="list_page"} 5\n'
        'proximadb_object_store_provider_requests_total{tenant_id="default",kind="get"} 2\n'
        "proximadb_object_store_requests_total 1\n"
    )
    # The line appears while it waits.
    with (
        patch.object(HARNESS.time, "sleep", side_effect=lambda _: log.write_text(line)),
        patch.object(HARNESS, "scrape_text", return_value=text),
    ):
        assert server.startup() == {
            "provider_requests": 7,
            "requests_by_kind": {"list_page": 5, "get": 2},
            "ranges_loaded": ranges,
            "segments_fetched": segments,
        }


def test_a_grid_point_keeps_the_disk_cache_and_does_not_replay_hot_ranges(tmp_path: Path) -> None:
    environment = started_environment(
        tmp_path,
        local_disk=HARNESS.SERVER_DEFAULT_LOCAL_DISK,
        cache_on_write="server-default",
        replay_hot_ranges=False,
    )
    assert environment["PROXIMADB_CACHE_PREFILL"] == "0"
    assert "PROXIMADB_CACHE_LOCAL_DISK_MAX_GB" not in environment


def test_server_records_explicit_sub_floor_training_override(tmp_path: Path) -> None:
    environment = started_environment(
        tmp_path,
        {"PROXIMADB_TRAINING_COMPACTION_MIN_MB": "99"},
        training_compaction_min_mb=1,
    )
    assert environment["PROXIMADB_TRAINING_COMPACTION_MIN_MB"] == "1"


def test_server_records_explicit_query_range_policy(tmp_path: Path) -> None:
    environment = started_environment(
        tmp_path,
        coalesce_gap_bytes=1024 * 1024,
        coalesce_range_bytes=16 * 1024 * 1024,
    )
    assert environment["PROXIMADB_PAX_VECTOR_COALESCE_GAP"] == "1048576"
    assert environment["PROXIMADB_PAX_COALESCE_GAP"] == "1048576"
    assert environment["PROXIMADB_PAX_VECTOR_COALESCE_RANGE"] == "16777216"
    assert environment["PROXIMADB_PAX_COALESCE_RANGE"] == "16777216"


def test_the_server_keeps_its_own_range_policy_when_none_is_given(tmp_path: Path) -> None:
    environment = started_environment(
        tmp_path,
        {"PROXIMADB_PAX_COALESCE_GAP": "7"},
        coalesce_gap_bytes=None,
        coalesce_range_bytes=None,
    )
    assert not [name for name in environment if "COALESCE" in name]
    with pytest.raises(RuntimeError, match="or neither"):
        started_environment(tmp_path, coalesce_gap_bytes=None)


def test_server_adaptive_range_policy_removes_inherited_overrides(tmp_path: Path) -> None:
    ranges = (
        "PROXIMADB_PAX_VECTOR_COALESCE_GAP",
        "PROXIMADB_PAX_VECTOR_COALESCE_RANGE",
        "PROXIMADB_PAX_COALESCE_GAP",
        "PROXIMADB_PAX_COALESCE_RANGE",
    )
    inherited = {"PROXIMADB_STORAGE_READ_STRATEGY_CHOOSER": "0", **dict.fromkeys(ranges, "7")}
    environment = started_environment(tmp_path, inherited, adaptive_read_strategy=True)
    assert environment["PROXIMADB_STORAGE_READ_STRATEGY_CHOOSER"] == "1"
    for name in ranges:
        assert name not in environment


def _wave_scrape(counts: dict[str, float]) -> str:
    """A Prometheus text body carrying one wave histogram (cumulative)."""
    lines = ["# TYPE proximadb_pax_query_waves histogram"]
    for bound, count in counts.items():
        lines.append(f'proximadb_pax_query_waves_bucket{{le="{bound}"}} {count}')
    return "\n".join(lines) + "\n"


def test_wave_quantiles_come_from_the_histogram_delta() -> None:
    # TD-PAXDIR-1 D7: before the sweep 5 queries took 7 waves; the sweep adds
    # 4 queries at 3 waves and 1 at 4. The delta, not the totals, is measured.
    before = _wave_scrape({"2": 0, "3": 0, "4": 0, "7": 5, "+Inf": 5})
    after = _wave_scrape({"2": 0, "3": 4, "4": 5, "7": 10, "+Inf": 10})
    waves = HARNESS.histogram_delta_quantiles(
        before, after, HARNESS.WAVES_HISTOGRAM, (0.5, 0.95)
    )
    assert waves == {"observed": 5.0, "p50": 3.0, "p95": 4.0}
    empty = HARNESS.histogram_delta_quantiles(
        after, after, HARNESS.WAVES_HISTOGRAM, (0.5,)
    )
    assert empty == {"observed": 0.0, "p50": None}
    with pytest.raises(RuntimeError, match="backwards"):
        HARNESS.histogram_delta_quantiles(
            after, before, HARNESS.WAVES_HISTOGRAM, (0.5,)
        )


def test_request_and_wave_gates_report_breaches_and_missing_waves() -> None:
    result = {
        "gets_per_query": 10.0,
        "requests_per_query": 21.5,
        "recall_at_k": 0.99,
        "latency_ms": {"p50": 1.0},
        "waves": {"observed": 10.0, "p50": 4.0, "p95": 5.0},
    }
    failures = HARNESS.gate_failures(
        "object_cold",
        result,
        20.0,
        0.98,
        None,
        require_local_hit=False,
        max_requests=20.0,
        max_p50_waves=3.0,
    )
    assert failures == [
        "object_cold: requests/q 21.50 > 20.00",
        "object_cold: p50 waves 4 > 3",
    ]
    result["waves"] = {"observed": 0.0, "p50": None, "p95": None}
    assert HARNESS.gate_failures(
        "object_cold",
        result,
        None,
        0.98,
        None,
        require_local_hit=False,
        max_p50_waves=3.0,
    ) == ["object_cold: no per-query wave observations"]
    # Unset gates only report.
    assert HARNESS.gate_failures(
        "object_cold", result, None, 0.98, None, require_local_hit=False
    ) == []


def test_centroid_directory_arm_sets_every_gate_and_the_global_nprobe(
    tmp_path: Path,
) -> None:
    process = SimpleNamespace(poll=lambda: None)

    def environment(centroid_directory: str) -> dict:
        server = HARNESS.OwnedServer(
            tmp_path / "proximadb-server",
            tmp_path / "benchmark.toml",
            "http://127.0.0.1:5790",
            tmp_path / "server.log",
            None,
            nprobe=12,
            centroid_directory=centroid_directory,
        )
        inherited = dict.fromkeys(HARNESS.CENTROID_DIRECTORY_GATES, "1")
        inherited["PROXIMADB_PAX_READ_CENTROID_DIRECTORY_NPROBE"] = "99"
        with (
            patch.dict(HARNESS.os.environ, inherited),
            patch.object(HARNESS.subprocess, "Popen", return_value=process) as popen,
            patch.object(HARNESS, "request_json", return_value={}),
        ):
            server.start()
        return popen.call_args.kwargs["env"]

    on = environment("on")
    for gate in HARNESS.CENTROID_DIRECTORY_GATES:
        assert on[gate] == "1", gate
    # An explicit per-segment nprobe would disable directory planning.
    assert "PROXIMADB_PAX_READ_COARSE_NPROBE" not in on
    assert on["PROXIMADB_PAX_READ_CENTROID_DIRECTORY_NPROBE"] == "12"

    # The gates default ON since D8: the off arm disables them explicitly.
    off = environment("off")
    for gate in HARNESS.CENTROID_DIRECTORY_GATES:
        assert off[gate] == "0", gate
    assert off["PROXIMADB_PAX_READ_COARSE_NPROBE"] == "12"

    # The default arm scrubs inherited exports and leaves the gates unset,
    # so the server's (D8 default-ON) behavior applies.
    unset = environment("default")
    for gate in HARNESS.CENTROID_DIRECTORY_GATES:
        assert gate not in unset, f"inherited {gate} leaked into the default arm"
    assert unset["PROXIMADB_PAX_READ_CENTROID_DIRECTORY_NPROBE"] == "12"


def test_local_geometry_lists_published_directories(tmp_path: Path) -> None:
    collection = tmp_path / "t" / "c"
    collection.mkdir(parents=True)
    (collection / "L1_a.pax").write_bytes(b"x")
    (collection / "centroids-0000000000000002.pxcd").write_bytes(b"d")
    geometry = HARNESS.LocalPaxGeometry(tmp_path)
    assert geometry.directory_objects() == ["t/c/centroids-0000000000000002.pxcd"]


def test_unready_segments_name_untrained_tails_and_wrong_layouts() -> None:
    # TD-PAXDIR-1 D7 finding: a bed can settle on a small untrained L0 flush
    # tail that training compaction never replaces; the settle loop must name
    # it instead of timing out silently.
    geometry = {
        "segments": [
            {"path": "L2_a.pax", "layout_version": 1, "coarse_cells": 7, "bytes": 9},
            {"path": "L0_b.pax", "layout_version": 1, "coarse_cells": 0, "bytes": 2_950_953},
            {"path": "L1_c.pax", "layout_version": 3, "coarse_cells": 4, "bytes": 5},
            {"path": "unparsed.pax"},
        ]
    }
    assert HARNESS.unready_segments(geometry, 1) == [
        "L0_b.pax: untrained (no coarse A0; 2,950,953 bytes)",
        "L1_c.pax: layout v3",
    ]
    # Downloaded (materialized) geometry is fully parsed; there the untrained
    # tail alone keeps the settle loop waiting.
    parsed = {"segments": geometry["segments"][:2]}
    assert not HARNESS.layout_candidate_is_ready(parsed, 1, azure_inventory=False)
    assert HARNESS.unready_segments(parsed, 1) == [
        "L0_b.pax: untrained (no coarse A0; 2,950,953 bytes)"
    ]


def test_coalesce_cap_and_gap_come_from_the_cli_and_reach_the_server(
    tmp_path: Path,
) -> None:
    # TD-TIER-1 SC0: the range cap/gap were hard-coded constants in every
    # arm; they are experiment inputs now, so a sweep arm must actually
    # change what the server sees (and result.json must record it).
    process = SimpleNamespace(poll=lambda: None)

    def environment(gap_mb: float, range_mb: float) -> dict:
        server = HARNESS.OwnedServer(
            tmp_path / "proximadb-server",
            tmp_path / "benchmark.toml",
            "http://127.0.0.1:5790",
            tmp_path / "server.log",
            None,
            coalesce_gap_bytes=int(gap_mb * 1024 * 1024),
            coalesce_range_bytes=int(range_mb * 1024 * 1024),
        )
        with (
            patch.object(HARNESS.subprocess, "Popen", return_value=process) as popen,
            patch.object(HARNESS, "request_json", return_value={}),
        ):
            server.start()
        return popen.call_args.kwargs["env"]

    arm = environment(0.5, 16.0)
    for name in (
        "PROXIMADB_PAX_VECTOR_COALESCE_GAP",
        "PROXIMADB_PAX_COALESCE_GAP",
    ):
        assert arm[name] == str(int(0.5 * 1024 * 1024)), name
    for name in (
        "PROXIMADB_PAX_VECTOR_COALESCE_RANGE",
        "PROXIMADB_PAX_COALESCE_RANGE",
    ):
        assert arm[name] == str(int(16.0 * 1024 * 1024)), name

    # The default arm keeps the historical 1 MiB / 4 MiB constants, so old
    # arms reproduce byte-for-byte until a sweep opts in.
    default = environment(
        HARNESS.AZURE_COALESCE_GAP_BYTES / (1024 * 1024),
        HARNESS.AZURE_COALESCE_RANGE_BYTES / (1024 * 1024),
    )
    assert default["PROXIMADB_PAX_COALESCE_GAP"] == str(HARNESS.AZURE_COALESCE_GAP_BYTES)
    assert default["PROXIMADB_PAX_COALESCE_RANGE"] == str(HARNESS.AZURE_COALESCE_RANGE_BYTES)


def test_server_proc_sampler_parses_rss_and_cpu() -> None:
    # TD-TIER-1 E1 telemetry: the sampler must parse real /proc shapes and
    # derive CPU seconds from the tick delta, never from a silent zero.
    status = "Name: server\nVmRSS:      1234 kB\nThreads: 8\n"
    # comm contains spaces+parens; utime=100, stime=50 ticks at the start.
    stat_start = "1 (proximadb server) R 2 3 4 5 6 7 8 9 10 11 100 50 0 0\n"
    stat_end = "1 (proximadb server) R 2 3 4 5 6 7 8 9 10 11 250 90 0 0\n"

    files = {}

    def fake_read(path: str) -> str:
        return files[path]

    sampler = HARNESS.ServerProcSampler(pid=99, interval_s=0.001, read=fake_read)
    files[f"/proc/99/status"] = status
    files[f"/proc/99/stat"] = stat_start
    sampler.start()  # real background thread (daemon); start samples once
    # utime 100->250, stime 50->90 = 190 ticks.
    files[f"/proc/99/stat"] = stat_end
    import time as _time
    _time.sleep(0.01)  # let the thread observe the end state
    files[f"/proc/99/stat"] = stat_end  # terminal sample sees the same end
    out = sampler.stop()
    assert out["peak_rss_bytes"] == 1234 * 1024
    assert out["cpu_seconds"] == 1.9
    assert out["complete"] is True


def test_server_proc_sampler_reports_unavailable_not_zero() -> None:
    # Tracker correction: an unreadable process counter must surface as
    # unavailable (None / complete=false), never as a plausible zero.
    def always_failing(path: str) -> str:
        raise FileNotFoundError(path)  # an OSError subclass

    sampler = HARNESS.ServerProcSampler(pid=404, interval_s=0.001, read=always_failing)
    sampler.start()
    out = sampler.stop()
    assert out["peak_rss_bytes"] is None
    assert out["cpu_seconds"] is None
    assert out["complete"] is False


def test_server_proc_sampler_stop_without_start_returns_unavailable() -> None:
    # stop() on a never-started sampler must not crash (failure paths in
    # run_query_sweep can reach it) and must not invent values.
    sampler = HARNESS.ServerProcSampler(pid=1, interval_s=0.001, read=lambda p: "")
    out = sampler.stop()
    assert out["complete"] is False
    assert out["peak_rss_bytes"] is None
    assert out["cpu_seconds"] is None


def test_skip_ingest_requires_collection_id() -> None:
    # The fixed-object mode is unusable without the collection to reuse —
    # fail at argparse time, not after a server has booted.
    import subprocess, sys as _sys

    proc = subprocess.run(
        [
            _sys.executable,
            str(REPOSITORY_ROOT / "scripts" / "bench" / "sift1m_get_reduction.py"),
            "--root",
            "/tmp/whatever",
            "--skip-ingest",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0
    assert "--skip-ingest requires --collection-id" in (proc.stderr or proc.stdout)


def test_query_sweep_stops_sampler_when_reads_fail() -> None:
    # Tracker correction: run_query_sweep must stop the sampler on the
    # read/HTTP failure paths too. A query file that cannot be read raises
    # inside the try; the sampler's stop() must have run (terminal sample
    # taken) by the time the exception propagates.
    import tempfile
    sampler_calls: list[dict] = []

    class RecordingSampler:
        def __init__(self, pid: int, interval_s: float = 0.25, read=None):
            self.pid = pid

        def start(self) -> None:
            sampler_calls.append({"event": "start"})

        def stop(self) -> dict:
            sampler_calls.append({"event": "stop"})
            return {"peak_rss_bytes": None, "cpu_seconds": None, "complete": False}

    with tempfile.NamedTemporaryFile(suffix=".missing", delete=True) as fh:
        missing = Path(fh.name)
        with patch.object(HARNESS, "ServerProcSampler", RecordingSampler):
            with pytest.raises(Exception):
                HARNESS.run_query_sweep(
                    "http://127.0.0.1:1",
                    "1",
                    missing,
                    missing,
                    0,
                    1,
                    1,
                    "fvecs",
                    "ivecs",
                    server_pid=123,
                )
    assert sampler_calls[0]["event"] == "start"
    assert sampler_calls[-1]["event"] == "stop", (
        "sampler.stop() must run on the read-failure path"
    )
    assert sampler_calls.count({"event": "stop"}) == 1


def _scrape_from(text: str) -> dict:
    totals = HARNESS.parse_prometheus(text)
    totals["_text"] = text
    return totals


def test_tier_split_reads_each_tier_and_sums_region_d() -> None:
    """TD-FPRUNE-1 PR-A: per-tier deltas come from the labelled series, a
    tier absent on both sides is zero, and Region D = OID + FiltD + Rehyd."""
    before = _scrape_from(
        'proximadb_pax_tier_get_ops_agg_total{tier="OID"} 10\n'
        'proximadb_pax_tier_get_bytes_agg_total{tier="OID"} 1000\n'
    )
    after = _scrape_from(
        'proximadb_pax_tier_get_ops_agg_total{tier="OID"} 14\n'
        'proximadb_pax_tier_get_bytes_agg_total{tier="OID"} 1400\n'
        'proximadb_pax_tier_get_ops_agg_total{tier="FiltD"} 400\n'
        'proximadb_pax_tier_get_bytes_agg_total{tier="FiltD"} 80000\n'
        'proximadb_pax_tier_get_ops_agg_total{tier="IdxA"} 2\n'
        'proximadb_pax_tier_get_bytes_agg_total{tier="IdxA"} 9000\n'
    )
    split = HARNESS.tier_split(before, after, query_count=2)
    assert split["tiers"]["OID"] == {"gets_per_query": 2.0, "bytes_per_query": 200.0}
    assert split["tiers"]["FiltD"]["gets_per_query"] == 200.0
    assert split["tiers"]["Rehyd"] == {"gets_per_query": 0.0, "bytes_per_query": 0.0}
    assert split["region_d_bytes_per_query"] == 200.0 + 40000.0
    assert split["attributed_bytes_per_query"] == 200.0 + 40000.0 + 4500.0
    assert set(split["tiers"]) == set(HARNESS.PAX_TIER_LABELS)


def test_request_cost_prices_lists_separately_from_get_rate_requests() -> None:
    """$/M queries = GET and HEAD at the GET price, LIST at the LIST price;
    HEADs are requests that are neither GETs nor LISTs."""
    cost = HARNESS.request_cost_per_million_queries(
        gets=2770.0, requests=2786.0, lists=10.0, query_count=10
    )
    assert cost["per_query"] == {
        "ranged_gets": 277.0,
        "heads_and_whole_gets": 0.6,
        "lists": 1.0,
    }
    assert cost["usd_per_million_queries"] == pytest.approx(277.0 * 0.40 + 0.6 * 0.40 + 5.0)
    assert cost["prices"]["as_of"] == "2026-10-29"


def test_stage_f_summary_is_zero_on_an_unfiltered_phase() -> None:
    empty = _scrape_from("")
    summary = HARNESS.stage_f_summary(empty, empty, query_count=5)
    assert set(summary.values()) == {0.0}
    after = _scrape_from(
        "proximadb_stage_f_calls_agg_total 10\n"
        "proximadb_stage_f_fetch_us_agg_total 50000\n"
    )
    summary = HARNESS.stage_f_summary(empty, after, query_count=5)
    assert summary["builds_per_query"] == 2.0
    assert summary["fetch_ms_per_query"] == 10.0
