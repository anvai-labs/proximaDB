"""Contracts of the settings grid and of the frontier computed from it."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

BENCH = Path(__file__).resolve().parents[2] / "scripts" / "bench"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, BENCH / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HARNESS = load("sift1m_get_reduction")
FRONTIER = load("cost_frontier")
TOLERANCE = {"usd_per_million_queries": 0.03, "recall": 0.002, "p95_ms": 0.05}


def grid_point(settings: dict, *, recall: float, p95: float, cpu, kinds: dict) -> dict:
    return {
        "phase": "grid-000-cold",
        "state": "cold",
        "top_k": 10,
        "settings": settings,
        "query_count": 100,
        "queries_path": "q",
        "groundtruth": "t",
        "recall_at_k": recall,
        "latency_ms": {"p50": p95 / 2, "p95": p95},
        "bytes_per_query": 1e6,
        "startup": {"requests_by_kind": {"list_page": 2}},
        "server_process": {"cpu_seconds": cpu},
        "provider": {"requests_by_kind": kinds},
    }


def write_run(path: Path, grid: list[dict], binary: str = "one") -> Path:
    run = {
        "status": "pass",
        "binary": {"sha256": binary},
        "machine": {"cpu_model": "m", "cpus": 4},
        "probe_policy": {"search_filters_override": None},
        "dataset": {
            "base": "/d/a.fvecs",
            "measured_rows": 9,
            "query_count": 100,
            "queries_path": "q",
            "groundtruth": "t",
        },
        "filesystem_profile": {"storage_url": "s3://bucket/prefix"},
        "grid": grid,
    }
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(run))
    return path


def frontier(*arguments: str) -> int:
    with patch.object(sys, "argv", ["cost_frontier", *arguments]):
        return FRONTIER.main()


def test_provider_usage_is_the_difference_by_kind_over_all_owners() -> None:
    name = "proximadb_object_store_provider_requests_total"
    before = f'{name}{{tenant_id="a",kind="put",status="2xx"}} 2\n'
    after = (
        f'{name}{{tenant_id="a",kind="put",status="2xx"}} 5\n'
        f'{name}{{kind="put",tenant_id="_operator",status="5xx"}} 1\n'
        f'{name}{{tenant_id="a",kind="get",status="2xx"}} 7\n'
        'proximadb_object_store_provider_bytes_total{direction="in",tier=""} 9\n'
    )
    assert HARNESS.provider_usage(before, after) == {
        "requests_by_kind": {"get": 7.0, "put": 4.0},
        "requests_by_status": {"2xx": 10.0, "5xx": 1.0},
        "requests_by_reason": {},
        "bytes_by_direction": {"in": 9.0},
    }
    assert HARNESS.provider_usage(after, after)["requests_by_kind"] == {}


def test_each_stage_holds_only_its_own_work() -> None:
    def scraped(puts: int, flushes: int) -> dict:
        text = (
            f'proximadb_object_store_provider_requests_total{{kind="put"}} {puts}\n'
            f'proximadb_wal_flush_total{{result="success"}} {flushes}\n'
        )
        return {**HARNESS.parse_prometheus(text), "_text": text}

    ledger = HARNESS.StageLedger("http://server", 1)
    with (
        patch.object(HARNESS, "scrape", side_effect=[scraped(3, 0), scraped(11, 2)]),
        patch.object(ledger, "_cpu_seconds", side_effect=[1.5, 4.0]),
    ):
        ledger.mark("start")
        ledger.mark("load")
    assert ledger.stages["start"]["requests_by_kind"] == {"put": 3.0}
    assert ledger.stages["load"]["requests_by_kind"] == {"put": 8.0}
    assert ledger.stages["load"]["flushes_by_result"] == {"success": 2}
    assert [stage["cpu_seconds"] for stage in ledger.stages.values()] == [1.5, 2.5]


def test_the_grid_is_every_combination_and_leaves_defaults_out_of_the_request() -> None:
    grid = HARNESS.query_grid("default,8", "default,20", "10,100", "warm,cold")
    assert len(grid) == 16
    assert grid[0] == {
        "state": "warm",
        "top_k": 10,
        "clients": 1,
        "route": "rest",
        "settings": {},
    }
    assert grid[3]["settings"] == {"nprobe": 8, "shortlist_multiplier": 20}
    # A point names how many clients send at once and the route it takes; each list multiplies the points.
    by_clients = HARNESS.query_grid("default", "default", "10", "warm", clients="1,4")
    assert [(point["clients"], point["route"]) for point in by_clients] == [(1, "rest"), (4, "rest")]
    by_route = HARNESS.query_grid("default", "default", "10", "warm", routes="rest,sql")
    assert [point["route"] for point in by_route] == ["rest", "sql"]
    assert by_route[0]["settings"] == by_route[1]["settings"] == {}
    for wrong in (
        ("0", "1", "10", "warm"),
        ("8,8", "1", "10", "warm"),
        ("8", "1", "10", "hot"),
    ):
        with pytest.raises(SystemExit):
            HARNESS.query_grid(*wrong)
    # The SQL route takes no request setting, and a number of clients is never "default".
    for keywords in (
        {"clients": "default"},
        {"clients": "0"},
        {"routes": "rest,rest"},
        {"routes": "grpc"},
    ):
        with pytest.raises(SystemExit):
            HARNESS.query_grid("default", "default", "10", "warm", **keywords)
    with pytest.raises(SystemExit):
        HARNESS.query_grid("8", "default", "10", "warm", routes="sql")
    with pytest.raises(SystemExit):
        HARNESS.query_grid("default", "20", "10", "warm", routes="rest,sql")


def test_the_request_carries_the_settings_of_its_point() -> None:
    bodies = []

    def request(_url, *, method, body, timeout):
        bodies.append(body)
        return {"results": [{"id": "v1"}]}

    metrics = dict.fromkeys(HARNESS.METRICS, 0.0)
    with (
        patch.object(HARNESS, "read_vectors", return_value=[[0.5]]),
        patch.object(HARNESS, "read_truth_ids", return_value=[[1]]),
        patch.object(HARNESS, "scrape", return_value=metrics),
        patch.object(HARNESS, "request_json", side_effect=request),
    ):
        HARNESS.run_query_sweep(
            "http://s",
            "1",
            Path("q"),
            Path("t"),
            0,
            1,
            1,
            "p",
            request_settings={"nprobe": 8},
        )
    assert bodies == [{"vector": [0.5], "top_k": 1, "nprobe": 8}]


def test_a_warm_point_starts_from_the_snapshot_not_from_the_point_before(
    tmp_path: Path,
) -> None:
    snapshot, cache = tmp_path / "snapshot", tmp_path / "cache"
    snapshot.mkdir()
    (snapshot / "kept").write_text("1")
    cache.mkdir()
    (cache / "left-by-the-last-point").write_text("2")
    HARNESS.restore_directory(snapshot, cache)
    assert [entry.name for entry in cache.iterdir()] == ["kept"]


def test_requests_are_priced_by_class_and_an_unknown_kind_as_a_write() -> None:
    kinds = {"get_range": 1e6, "head": 1e6, "put": 1e6, "delete": 1e6, "new_kind": 1e6}
    assert FRONTIER.request_usd(kinds, 0.4, 5.0) == pytest.approx(0.4 * 2 + 5.0 * 2)


def row(cost: float, recall: float, p95: float, **more) -> dict:
    return {
        "usd_per_million_queries": cost,
        "recall": recall,
        "p95_ms": p95,
        **dict.fromkeys(FRONTIER.COMPARED_WITHIN, "same"),
        "run": f"{cost}",
        "nprobe": None,
        "shortlist_multiplier": None,
        **more,
    }


def test_a_gap_inside_the_tolerance_neither_beats_nor_protects() -> None:
    base = row(10, 0.98, 100)
    assert FRONTIER.dominates(row(5, 0.98, 100), base, TOLERANCE)
    # Half the cost, and slower or less exact by noise only.
    assert FRONTIER.dominates(row(5, 0.98, 100.1), base, TOLERANCE)
    assert FRONTIER.dominates(row(5, 0.9799, 100), base, TOLERANCE)
    assert not FRONTIER.dominates(row(9.9, 0.98, 100), base, TOLERANCE)
    # A trade: cheaper, and really less exact or slower.
    assert not FRONTIER.dominates(row(5, 0.97, 100), base, TOLERANCE)
    assert not FRONTIER.dominates(row(5, 0.98, 110), base, TOLERANCE)


def test_points_that_beat_each_other_in_a_circle_leave_one() -> None:
    a, b, c = row(104, 0.983, 93), row(102, 0.980, 90), row(100, 0.9815, 96)
    for better, worse in ((a, b), (b, c), (c, a)):
        assert FRONTIER.dominates(better, worse, TOLERANCE)
        assert not FRONTIER.dominates(worse, better, TOLERANCE)
    FRONTIER.mark_frontier([a, b, c], TOLERANCE)
    assert [point["dominated_by"] is None for point in (a, b, c)] == [
        False,
        True,
        False,
    ]


def test_small_gaps_do_not_add_up_to_drop_the_most_exact_point() -> None:
    chain = [row(10, 0.983, 100), row(9, 0.9815, 100), row(8, 0.980, 100)]
    FRONTIER.mark_frontier(chain, TOLERANCE)
    assert [point["dominated_by"] is None for point in chain] == [True, False, True]
    ladder = [row(10 - step, 0.99 - 0.0015 * step, 100) for step in range(6)]
    kept = FRONTIER.frontier_of(ladder, TOLERANCE)
    assert max(point["recall"] for point in kept) >= 0.99 - TOLERANCE["recall"]
    for point in ladder:
        assert any(point is o or FRONTIER.dominates(o, point, TOLERANCE) for o in kept)


def test_points_of_another_store_state_or_query_set_are_not_compared() -> None:
    for name in FRONTIER.COMPARED_WITHIN:
        rows = [row(5, 0.98, 100), row(10, 0.98, 100, **{name: "other"})]
        FRONTIER.mark_frontier(rows, TOLERANCE)
        assert [point["dominated_by"] for point in rows] == [None, None], name


def test_points_under_another_number_of_clients_are_not_compared() -> None:
    # The list is asked by its content, not only looped over: with the name dropped from it the
    # loop above visits nothing, and two such rows are then compared.
    assert "clients" in FRONTIER.COMPARED_WITHIN
    one_client = row(5, 0.98, 100, clients=1)
    sixteen = row(10, 0.98, 100, clients=16)
    assert (one_client["clients"], sixteen["clients"]) == (1, 16)
    FRONTIER.mark_frontier([one_client, sixteen], TOLERANCE)
    # A point measured under sixteen clients is not beaten by one measured under one.
    assert [point["dominated_by"] for point in (one_client, sixteen)] == [None, None]


def test_a_point_whose_counters_are_not_fed_is_left_out_and_said(
    tmp_path: Path, capsys
) -> None:
    fed = grid_point({}, recall=0.98, p95=100, cpu=1.0, kinds={"get": 200})
    unfed = {
        **grid_point({}, recall=0.98, p95=90, cpu=0.5, kinds={"get": 100}),
        "route": "sql",
        "counters": {"server_counters": "not fed: null, not 0"},
    }
    path = write_run(tmp_path / "routes" / "result.json", [fed, unfed])
    out = tmp_path / "rows.json"
    assert frontier(str(path), "--vcpu-hour", "1", "--utilization", "1", "--json", str(out)) == 0
    said = capsys.readouterr().err
    assert "1 point(s) left out" in said and "'sql'" in said
    rows = json.loads(out.read_text())
    # Only the point whose counters were fed is priced: with zeros in place of its bytes and
    # requests the other would beat it on every axis.
    assert len(rows) == 1 and rows[0].get("route", "rest") == "rest"


def test_two_routes_change_places_from_one_k_to_the_next() -> None:
    # Neither route is always the first to run after the points before it.
    grid = HARNESS.query_grid("default", "default", "10,100", "warm", routes="rest,sql")
    assert [(point["top_k"], point["route"]) for point in grid] == [
        (10, "rest"), (10, "sql"), (100, "sql"), (100, "rest"),
    ]
    one_k = HARNESS.query_grid("default", "default", "10", "warm", clients="1,2", routes="rest,sql")
    assert [(point["clients"], point["route"]) for point in one_k] == [
        (1, "rest"), (1, "sql"), (2, "rest"), (2, "sql"),
    ]
    alone = HARNESS.query_grid("default", "default", "10,100", "warm", routes="sql")
    assert [point["route"] for point in alone] == ["sql", "sql"]


def test_the_table_prices_the_points_and_names_the_run_that_beats_one(
    tmp_path: Path, capsys
) -> None:
    default = write_run(
        tmp_path / "default" / "result.json",
        [grid_point({}, recall=0.98, p95=100, cpu=1.0, kinds={"get": 200})],
    )
    tuned = write_run(
        tmp_path / "tuned" / "result.json",
        [grid_point({"nprobe": 8}, recall=0.98, p95=90, cpu=0.5, kinds={"get": 100})],
    )
    out = tmp_path / "rows.json"
    prices = ("--vcpu-hour", "0.036", "--utilization", "0.5", "--json", str(out))
    assert frontier(str(default), str(tuned), *prices) == 0
    cheap, dear = json.loads(out.read_text())
    # 100 queries: 2 GETs and 10 ms of CPU each.
    assert dear["usd_requests"] == pytest.approx(0.8)
    assert dear["usd_compute"] == pytest.approx(0.2)
    assert dear["dominated_by"] == "tuned: nprobe 8 / shortlist default"
    assert cheap["dominated_by"] is None
    assert "frontier" in capsys.readouterr().out

    write_run(
        tuned, [grid_point({}, recall=1, p95=1, cpu=1.0, kinds={"get": 1})], "two"
    )
    with pytest.raises(SystemExit, match="different server"):
        frontier(str(default), str(tuned), *prices)


def test_runs_under_different_cpu_limits_are_not_compared() -> None:
    def limited(text: str) -> dict:
        def read(path: Path, *_args, **_kwargs) -> str:
            if path.name == "cpu.max":
                return text
            raise OSError

        with patch.object(Path, "read_text", read):
            return HARNESS.machine()

    machines = [limited("1200000 100000\n"), limited("max 100000\n")]
    runs = [
        {"run": f"{n}", "server_and_machine": ("one", json.dumps(machine))}
        for n, machine in enumerate(machines)
    ]
    with pytest.raises(SystemExit, match="CPU limits"):
        FRONTIER.require_comparable(runs)


def test_a_point_without_cpu_time_or_request_counts_is_missing_and_not_ranked(
    tmp_path: Path, capsys
) -> None:
    path, out = tmp_path / "run" / "result.json", tmp_path / "rows.json"
    prices = ("--vcpu-hour", "1", "--utilization", "1", "--json", str(out))
    uncounted = grid_point({}, recall=1, p95=1, cpu=1.0, kinds={})
    from_the_disk_cache = grid_point({}, recall=1, p95=1, cpu=1.0, kinds={})
    uncounted["startup"] = {"requests_by_kind": {}}
    no_cpu = grid_point({}, recall=1, p95=1, cpu=None, kinds={"get": 1})
    write_run(path, [no_cpu, uncounted, from_the_disk_cache])
    assert frontier(str(path), *prices) == 0
    good, first, second = json.loads(out.read_text())
    assert good["dominated_by"] is None and good["usd_requests"] == 0
    assert first["dominated_by"] == "not ranked: no CPU time"
    assert first["usd_compute"] is first["usd_per_million_queries"] is None
    assert second["dominated_by"] == "not ranked: no request counts"
    assert second["usd_requests"] is second["reads_per_query"] is None
    # This made-up run has no segment sizes and no times either.
    assert good["bytes_per_vector"] is good["elapsed_seconds"] is None
    assert capsys.readouterr().out.count("missing") >= 6


def test_runs_that_do_not_name_their_machine_are_not_compared(tmp_path: Path) -> None:
    paths = []
    for name in ("one", "two"):
        point = grid_point({}, recall=1, p95=1, cpu=1.0, kinds={"get": 1})
        path = write_run(tmp_path / name / "result.json", [point])
        run = json.loads(path.read_text())
        del run["machine"]
        path.write_text(json.dumps(run))
        paths.append(str(path))
    prices = ("--vcpu-hour", "1", "--utilization", "1")
    assert frontier(paths[0], *prices) == 0
    with pytest.raises(SystemExit, match="CPU types"):
        frontier(*paths, *prices)


def test_storage_and_store_come_from_the_run(tmp_path: Path) -> None:
    path = write_run(
        tmp_path / "run" / "result.json",
        [grid_point({}, recall=1, p95=1, cpu=1.0, kinds={"get": 1})],
    )
    run = json.loads(path.read_text())
    run["settled_geometry"] = {"bytes": 36_000, "row_count": 9}
    run["filesystem_profile"]["s3_endpoint"] = "http://emulator:9000"
    path.write_text(json.dumps(run))
    out = tmp_path / "rows.json"
    frontier(str(path), "--vcpu-hour", "1", "--utilization", "1", "--json", str(out))
    (row,) = json.loads(out.read_text())
    assert row["bytes_per_vector"] == 4000
    assert row["usd_storage_per_million_vectors_month"] == pytest.approx(0.092)
    assert row["store"] == "S3 API at emulator:9000"


def test_the_plan_scales_the_load_and_not_the_point(tmp_path: Path) -> None:
    grid = [{"elapsed_seconds": 30.0}, {"elapsed_seconds": 50.0}]
    run = {
        "grid": grid,
        "rows": 1000,
        "dimension": 10,
        "seconds_before_grid": 360.0,
        "seconds_from": "the harness",
    }
    text = FRONTIER.eta([run], [FRONTIER.plan_item("big:20000:10:90:2")])
    assert "| big | 20000 | 10 | 90 | 2 | 4.0 | 1.0 | 5.0 |" in text
    assert "missing" in FRONTIER.eta(
        [{**run, "seconds_before_grid": None}], [("big", 1, 1, 1, 1)]
    )


def test_times_of_an_older_run_come_from_its_logs_or_are_missing(
    tmp_path: Path,
) -> None:
    names = ("benchmark.toml", "server-object-cold.log", "server-grid-000-warm.log")
    for name, written in zip(names, (100, 700, 725), strict=True):
        (tmp_path / name).write_text("")
        os.utime(tmp_path / name, (written, written))
    result = {"grid": [{}]}
    assert "logs" in FRONTIER.add_seconds_from_logs(result, tmp_path)
    assert result["seconds_before_grid"] == 600
    assert result["grid"][0]["elapsed_seconds"] == 25
    os.utime(tmp_path / names[0], (800, 800))
    assert FRONTIER.add_seconds_from_logs({"grid": [{}]}, tmp_path) == "missing"


def small_bed_result(compactions: float) -> dict:
    """A made-up result: two collections, two flushes of 50 rows each."""

    def stage(kinds: dict, flushes: int = 0, merges: float = 0) -> dict:
        return {
            "requests_by_kind": kinds,
            "flushes_by_result": {"success": flushes} if flushes else {},
            "compactions": merges,
            "compaction_bytes_read": merges,
            "cpu_seconds": 1.0,
        }

    return {
        "collections": 2,
        "rounds": 2,
        "rows_per_flush": 50,
        "storage": {"segment_bytes": 800_000},
        "write_stages": {
            "start": stage({"list_page": 99}),
            "create": stage({"get": 99}),
            "insert_0": stage({}),
            "flush_0": stage({"put": 4, "get": 2}, flushes=2),
            "insert_1": stage({}),
            "flush_1": stage({"put": 4, "get": 2}, flushes=2),
            "settle": stage({"put": compactions}, merges=compactions),
        },
    }


def test_small_collections_count_merges_per_row_and_never_per_flush() -> None:
    bed = load("small_collections_bed")
    quiet = small_bed_result(0)
    assert bed.requests_per_flush(quiet) == {"get": 1.0, "put": 2.0}
    costs = bed.write_costs(quiet, 0.4, 5.0)
    assert costs["requests_by_kind"] == {"get": 20_000, "put": 40_000}
    assert costs["usd_requests"] == pytest.approx(0.208)
    assert costs["cpu_seconds"] == 25_000 and costs["stored_bytes_per_row"] == 4000

    merged = small_bed_result(2)
    assert bed.requests_per_flush(merged) is None
    assert bed.write_costs(merged, 0.4, 5.0)["requests_by_kind"]["put"] == 50_000
    merged["write_stages"]["flush_0"]["flushes_by_result"] = {"success": 1}
    with pytest.raises(RuntimeError, match="3 of 4 flushes"):
        bed.requests_per_flush(merged)


def test_flush_sizes_are_different_whole_numbers() -> None:
    bed = load("small_collections_bed")
    assert bed.flush_sizes("100,250,1000") == [100, 250, 1000]
    for wrong in ("", "0,5", "5,5", "a"):
        with pytest.raises(argparse.ArgumentTypeError):
            bed.flush_sizes(wrong)


def test_small_collections_share_no_row_and_leave_none_out() -> None:
    bed = load("small_collections_bed")
    ranges = [bed.row_range(c, r, 2, 5) for c in range(3) for r in range(2)]
    assert sorted(row for rows in ranges for row in rows) == list(range(30))
    assert bed.exact_neighbours([[0.0], [5.0], [1.0]], [0.9], 2) == {0, 2}
