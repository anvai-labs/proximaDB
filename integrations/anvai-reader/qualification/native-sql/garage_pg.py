"""Loopback-only PGWire evidence on the published inventory fixture."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from controls import toggle
from derive_fee import snapshot_reader
from evidence import csv_rows, route, same_json, sha
from garage_proof import check_arm, match_scans
from garage_publish import MAX_DATA_FILES, distinct_keys, read_input
from pg_schema import connection
from psycopg import pq
from runner import Server, append, fresh, port_environment, psql, write_json

from report import check_sql, require


def validate_meters(samples, scans, first, expected_metadata, reuse=True):
    require(
        scans > 0 and expected_metadata >= 3 and first > 0 and len(samples) == scans,
        "missing or duplicated scan meter",
    )
    ids = {s["run"] for s in samples}
    require(ids == set(range(first, first + scans)), "unaccounted scan")
    for s in samples:
        require(
            s["ok"] is True and s["grants"] >= 2 and s["resolutions"] == 1,
            "missing grant or resolution",
        )
        require(
            s["bad"] == 0 and min(s["whole"], s["ranges"]) >= 0, "provider failures"
        )
        # This fixture has no deletes. All admission GETs here are for
        # metadata. Never let data traffic mask a missing child check.
        require(
            s["open_us"] >= 0
            and s["open_whole"] + s["open_ranges"] == expected_metadata,
            "incomplete or extra admission reads",
        )
        # Pin metadata and the manifest list use range reads even on a miss.
        # Child manifests alone use whole GETs on a cold or uncached read.
        expected_whole = expected_metadata - 2 if not reuse or first == 1 else 0
        require(
            s["open_whole"] == s["whole"] == expected_whole
            and s["ranges"] > s["open_ranges"],
            "unexpected manifest mode or missing Parquet read",
        )
        require(s["fill"] == int(reuse), "unexpected inventory fills")
        # Two sides of a self-join can finish concurrently and both
        # observe the final owner total. Neither may predate this statement.
        require(s["hit"] >= (first - 1 if reuse else 0), "stale hit counter")
    require(
        max(s["hit"] for s in samples) == (first + scans - 2 if reuse else 0),
        "missing or unexpected receipt for inventory hits",
    )


def validate_data(key, samples, files, ranges, cold):
    reads = [s["ranges"] - s["open_ranges"] for s in samples]
    require(files > 1 and min(reads) > 0, "missing Parquet reads")
    if key == "cold":
        require(reads[0] > files, "cold scan unexpectedly warm")
    elif key == "warm":
        require(reads == [files if ranges else cold], "wrong full-scan range policy")
    else:
        # All selected tickets in this fixture are in one file.
        require(
            all(n == 1 if ranges else 1 < n < cold for n in reads),
            "wrong selective range policy",
        )
    return sum(reads)


def publication(raw):
    fixture = json.loads(raw.decode("utf-8"), object_pairs_hook=distinct_keys)
    tags = fixture.get("data_validators")
    require(
        isinstance(tags, dict) and len(tags) == fixture["files"] <= MAX_DATA_FILES,
        "missing, incomplete or oversized Garage data proof",
    )
    return fixture


def check_layouts(scale, files, layouts):
    widths = {1: (1, 4, 13), 10: (1, 4, 16, 64, 123)}[scale]
    expected = [(i, w, (files+w-1)//w) for i, w in enumerate(widths, 1)]
    require(files == widths[-1] and same_json(expected, [
        (layout["pin"], layout["width"], layout["manifests"]) for layout in layouts
    ]) and len({layout["list_sha256"] for layout in layouts}) == len(widths),
            "incomplete or changed publication matrix")


def freeze_fixture(path, out):
    raw = read_input(path)
    fixture = publication(raw)
    layouts = fixture["layouts"]
    require(
        len(layouts) >= 2
        and layouts[0]["manifests"] == fixture["files"] > 1
        and layouts[-1]["manifests"] == 1
        and len({layout["pin"] for layout in layouts}) == len(layouts)
        and layouts[0]["list_sha256"] != layouts[-1]["list_sha256"],
        "expected distinct fragmented and packed snapshots",
    )
    with (out / "fixture.json").open("xb") as frozen:
        frozen.write(raw)
    return fixture, sha256(raw).hexdigest()


class GarageServer(Server):
    def __init__(
        self,
        fixture,
        output,
        binary,
        scale,
        stock,
        folder,
        digest,
        layout,
        inventory,
        ranges,
        scan_coverage=False,
        paired=False,
        *,
        coalesce=False,
        wait_group=False,
        cold_window=False,
    ):
        require(not cold_window or (inventory and ranges and scan_coverage and not paired),
                "cold window requires a single subject, both caches and scan evidence")
        require(not wait_group or (paired and scan_coverage and coalesce),
                "waiter trial requires paired grants, scan coverage and shared ranges")
        self.wait_group = wait_group
        self.paired = paired
        self.scan_coverage = scan_coverage
        super().__init__(fixture, output, binary, scale, stock)
        local = output.resolve().parent / "fixture.json"
        raw = read_input(local)
        require(sha256(raw).hexdigest() == digest, "changed publication")
        f = publication(raw)
        self.location = f"s3://published-inventory/scale-{scale}a"
        require(
            self.location == f["root"]
            and f["metadata"] == self.location + "/metadata/table.metadata.json",
            "unrecognized public shape",
        )
        self.env["PROXIMADB_EXTERNAL_TABLE_ROOTS"] = self.location + "/"
        self.pins = self.path / "garage-qualification.json"
        write_json(
            self.pins,
            {
                "fixture": str(local),
                "fixture_sha256": digest,
                "client": str(folder / "garage" / "client.json"),
                "pin": layout["pin"],
                "inventory": inventory,
                # The fixed comparison expects hits throughout the multi-statement arm.
                "inventory_ttl_ms": 60_000,
                "ranges": ranges,
                **({"cold_window": True} if cold_window else {}),
                **({"coalesce": True} if coalesce else {}),
            },
        )
        self.meters = self.path / "meters.jsonl"

    def command(self):
        binary, *args = super().command()
        flags = ["--scan-coverage", self.path / "attempts.db"] if self.scan_coverage else []
        mode = "--garage-pair" if self.paired else "--garage"
        return [binary, "--garage-waiters" if self.wait_group else mode, *flags, *args]

    def register(self):
        uri = self.location
        sql = f"CREATE TABLE sales (ss_ticket_number BIGINT) WITH (authority='external',format='iceberg',external_location='{uri}',iceberg_metadata_location='{uri}/metadata/table.metadata.json')"
        rc, _, err, _ = psql(self.stock, self.port, sql, 60)
        require(rc == 0, f"rejected Garage DDL {err[:260]}")
        require(
            not self.receipts.stat().st_size and not self.meters.stat().st_size,
            "registration read a table",
        )


def independent(root, layout, scale):
    pin = json.loads((root / f"sf{scale}-bindings.json").read_bytes())["store_sales"]
    digest = sha256()
    counts = Counter()
    total = present = amount = 0
    minimum = maximum = None
    with snapshot_reader(pin, ("ss_ticket_number",)) as batches:
        for batch in batches:
            col = batch.column(0)
            encoded = np.zeros(len(col), dtype=[("present", "u1"), ("value", "<i8")])
            encoded["present"] = col.is_valid().to_numpy(zero_copy_only=False)
            encoded["value"] = col.fill_null(0).to_numpy(zero_copy_only=False)
            digest.update(encoded.tobytes())
            valid = encoded["value"][encoded["present"] == 1]
            if len(valid):
                lo, hi = int(valid.min()), int(valid.max())
                minimum = lo if minimum is None else min(minimum, lo)
                maximum = hi if maximum is None else max(maximum, hi)
                require(
                    0 <= lo <= hi <= 100_000_000, "outside reference summation bounds"
                )
                counts.update(map(int, valid[valid <= 100]))
            total += len(col)
            present += len(valid)
            amount += int(valid.sum())
    require(
        total == pin["rows"] == layout["rows"]
        and digest.hexdigest() == layout["digest"],
        "wrong ticket snapshot",
    )
    require(all(counts[k] for k in [1, 10, 20, 90]), "unpopulated selective control")
    c = "ss_ticket_number"
    yield (
        "cold",
        f"select count(*) as n, count({c}) as present, min({c}) as lo, max({c}) as hi, sum({c}) as total from sales",
        [total, present, minimum, maximum, amount],
        1,
    )
    yield (
        "warm",
        f"select sum({c}) as total, count(*) as n from sales",
        [amount, total],
        1,
    )
    yield (
        "selective",
        f"select count(*) as n, sum({c}) as total from sales where {c} between 10 and 20",
        [
            sum(counts[k] for k in range(10, 21)),
            sum(counts[k] * k for k in range(10, 21)),
        ],
        1,
    )
    yield (
        "join",
        f"select count(*) as n from sales a join sales b on a.{c}=b.{c} where a.{c} between 10 and 20 and b.{c} between 10 and 20",
        [sum(counts[k] ** 2 for k in range(10, 21))],
        2,
    )
    yield (
        "restored",
        f"select count(*) as n from sales where {c} in (1,20,90)",
        [sum(counts[k] for k in (1, 20, 90))],
        1,
    )


def denied(server, child):
    sizes = (server.meters.stat().st_size, server.receipts.stat().st_size)
    toggle(server, child, False)
    with connection(port_environment(server.port)) as conn:
        result = conn.exec_(b"SELECT count(*) AS n FROM sales")
        require(
            result.error_field(pq.DiagnosticField.SQLSTATE) == b"42501",
            "denial missing SQLSTATE",
        )
    require(
        sizes == (server.meters.stat().st_size, server.receipts.stat().st_size),
        "denied read got meter or receipt",
    )
    toggle(server, child, True)


def validate_mismatch(row, samples):
    require(
        row["rc"] == 1 and row["rows"] == row["columns"] == 0 and not row["evidence"],
        "expected SQL failure without a result or completion",
    )
    require(len(samples) == 1, "missing or duplicate failed scan")
    s = samples[0]
    require(
        s["run"] == 1
        and s["ok"] is False
        and s["grants"] >= 2
        and s["resolutions"] == 1
        and s["bad"] == s["range_4xx"] == 1
        and s["whole"] == s["open_whole"] == 1
        and s["ranges"] == s["open_ranges"] == 2
        and s["hit"] == s["fill"] == 0,
        "expected packed admission followed by one refused range and no retry",
    )


def mismatch(root, folder, binary, stock, scale, out, fixture, layout):
    # The negative control gets its own cold host, input and receipts. It
    # changes only the expected generation, never the shared Garage data.
    negative = out / "mismatch"
    fresh(negative)
    path = negative / "fixture.json"
    tags = fixture["data_validators"]
    require(len(tags) == fixture["files"], "incomplete publication")
    wrong = {
        uri: '"' + ("0" if tag[1] != "0" else "1") + tag[2:]
        for uri, tag in tags.items()
    }
    write_json(path, dict(fixture, data_validators=wrong))
    arm = negative / "cold"
    fresh(arm)
    digest = sha256(read_input(path)).hexdigest()
    host = GarageServer(
        root, arm, binary, scale, stock, folder, digest, layout, False, False
    )
    sql = "select count(*) as n from sales"
    with host.running():
        row = host.run(
            "mismatch", {"sql": sql, "sha": sha256(sql.encode()).hexdigest()}, 1800
        )
    samples = [json.loads(line) for line in host.meters.read_text().splitlines()]
    validate_mismatch(row, samples)
    require(sha256(read_input(path)).hexdigest() == digest, "changed control input")
    write_json(
        out / "mismatch.json",
        {
            "program": sha(binary),
            "fixture_sha256": digest,
            "scale": scale,
            "meter": samples[0],
            "rc": row["rc"],
            "csv": row["csv_sha"],
            "receipts": len(row["evidence"]),
        },
    )


READ_WINDOWS = ("off", "budgeted", "bulk", "auto", "on")
TARGET_ROWS = 8192
BYTE_FIELDS = ("whole", "range", "stream", "memory", "disk", "handle")


def window_samples(meters, mode, previous):
    """Split optional diagnostics from strict scan meters on a dedicated serial host."""
    require(meters and mode in READ_WINDOWS, "missing read window trial")
    expected = dict(window_growth=mode, target_rows=TARGET_ROWS)
    current = previous.copy()
    stripped = []
    for meter in meters:
        sample = meter.copy()
        require(same_json(sample.pop("read_settings", None), expected), "wrong read settings")
        counts = sample.pop("process_bytes_at_finish", None)
        require(isinstance(counts, dict) and counts.keys() == previous.keys(),
                "missing or unknown byte counters")
        for field, value in counts.items():
            require(type(value) is int and value >= previous[field], "invalid byte counter")
            # Join siblings may finish in either order. Never add cumulative snapshots.
            current[field] = max(current[field], value)
        stripped.append(sample)
    require(any(sample["process_bytes_at_finish"] == current for sample in meters),
            "inconsistent sibling snapshots")
    return stripped, current, {k: v - previous[k] for k, v in current.items()}


def check_window_work(meters, delivered, delta):
    from concurrent_proof import check_grants

    # These controls have one scan or two identical, fully drained inputs.
    rows, remainder = divmod(delivered, len(meters))
    require(not remainder and rows > 0, "unexpected scan cardinality")
    check_grants(meters, rows, target_rows=TARGET_ROWS)
    whole = sum(m["whole"] for m in meters)
    ranges = sum(m["ranges"] for m in meters)
    # Bounded metadata streams use HTTP ranges. Process byte totals are not
    # Garage's byte totals: a one-byte body already satisfies bytes >= reads.
    # What this pins is that every metered read has a nonempty body (bytes >=
    # count, and bytes are present exactly when reads are), that the host did
    # range and stream reads, and that nothing went through disk or handles.
    require(delta["whole"] >= whole and bool(delta["whole"]) == bool(whole)
            and delta["range"] + delta["stream"] >= ranges
            and delta["range"] > 0 and delta["stream"] > 0
            and delta["disk"] == delta["handle"] == 0,
            "process byte totals do not show a nonempty body for every Garage "
            "read, positive range and stream bytes, and zero disk and handle bytes")


def trial_settings(compare_cold_window, smoke, scan_coverage, compare_read_windows=False):
    """Inventory, ranges and whole-manifest overlap for each fresh host."""
    if compare_read_windows:
        require(scan_coverage and not smoke and not compare_cold_window,
                "read window comparison needs its own complete scan evidence")
        return [(True, True, False) for _ in READ_WINDOWS]
    if compare_cold_window:
        require(scan_coverage and not smoke, "window comparison needs complete scan evidence")
        return [(True, True, enabled) for enabled in (False, True, True, False)]
    return [(True, True, False), (False, True, False), (True, False, False), (False, False, False)]


def comparable(results, *, compare_read_windows=False):
    """Ignore elapsed time, attempt IDs and interleaving of sibling meters."""
    return [
        [r["key"], r["pin"], r["fixture_sha256"], r["list_sha256"], r["csv"],
         r["metadata_requests"],
         (sorted((m["run"], m["grants"]) for m in r["meters"])
          if compare_read_windows else r["data_requests"]),
         r["native"]["receipt"],
         r["native"]["scan_coverage"]]
        for r in results
    ]


def run(root, folder, binary, stock, scale, out, smoke, scan_coverage=False,
        compare_cold_window=False, compare_read_windows=False):
    trials = trial_settings(compare_cold_window, smoke, scan_coverage, compare_read_windows)
    folder = folder.resolve()
    fresh(out)
    f, digest = freeze_fixture(folder / f"layout-{scale}a" / "fixture.json", out)
    cases = list(independent(root, f, scale))
    layouts = [f["layouts"][0], f["layouts"][-1]]
    if compare_cold_window:
        layouts = f["layouts"]
        check_layouts(scale, f["files"], layouts)
    program = sha(binary)
    write_json(
        out / "identity.json",
        {
            "program": program,
            "tickets": f["digest"],
            "scale": scale,
            "smoke": smoke,
            **({"compare_cold_window": True} if compare_cold_window else {}),
            **({"read_windows": READ_WINDOWS, "target_rows": TARGET_ROWS}
               if compare_read_windows else {}),
            "scan_coverage": scan_coverage,
            "fixture_sha256": digest,
            "table_uuid": f["table_uuid"],
            "layouts": layouts,
            "files": f["files"],
            "data_validators": len(f["data_validators"]),
            "rows": f["rows"],
        },
    )
    mismatch(root, folder, binary, stock, scale, out, f, layouts[-1])
    observations = []
    for layout in layouts:
        need = layout["manifests"] + 2
        reference = None
        for index, (reuse, ranges, cold_window) in enumerate(trials):
            label = f"pin-{layout['pin']}-inventory-{int(reuse)}-ranges-{int(ranges)}"
            if compare_cold_window:
                label += f"-trial-{index}-window-{int(cold_window)}"
            if compare_read_windows:
                mode = READ_WINDOWS[index]
                label += f"-read-{mode}"
            arm = out / label
            fresh(arm)
            require(sha(binary) == program, "qualification binary changed")
            host = GarageServer(
                root, arm, binary, scale, stock, folder, digest, layout, reuse, ranges,
                scan_coverage=scan_coverage, cold_window=cold_window,
            )
            if compare_read_windows:
                host.env["PROXIMADB_ANVAI_WINDOW_GROWTH"] = mode
                host.env["PROXIMADB_ANVAI_BATCH_ROWS"] = str(TARGET_ROWS)
                previous = dict.fromkeys(BYTE_FIELDS, 0)
            results = []
            with host.running() as child, host.meters.open() as log:
                first = 1
                cold = None
                for key, sql, want, scans in cases:
                    if key == "restored":
                        denied(host, child)
                    row = host.run(
                        key, {"sql": sql, "sha": sha256(sql.encode()).hexdigest()}, 1800
                    )
                    require(route(row) == "native", "missing native route")
                    ev = row["evidence"][0]
                    check_sql(sql, ev)
                    require(ev["receipt"]["scans"] == scans, "scan count drift")
                    filtered = key not in {"cold", "warm"}
                    require(
                        ev["receipt"]["hinted_scans"]
                        == ev["receipt"]["filter_bindings"]["bound"]
                        == (scans if filtered else 0),
                        "unexpected predicate coverage",
                    )
                    delivered = ev["receipt"]["rows_read"]
                    require(
                        0 < delivered < f["rows"] * scans
                        if filtered
                        else delivered == f["rows"],
                        "unexpected delivered rows",
                    )
                    answers = csv_rows(arm / f"{key}.csv")[1]
                    require(
                        answers == [[str(v) for v in want]], "wrong native aggregate"
                    )
                    meters = [json.loads(line) for line in log]
                    validate_meters(meters, scans, first, need, reuse)
                    data = validate_data(key, meters, f["files"], ranges, cold)
                    if key == "cold":
                        cold = data
                    first += scans
                    gets = sum(m["whole"] + m["ranges"] for m in meters)
                    samples = meters
                    if compare_read_windows:
                        samples, previous, delta = window_samples(meters, mode, previous)
                        check_window_work(samples, delivered, delta)
                    if scan_coverage:
                        match_scans(ev, samples, key, scale, cold_window=cold_window)
                    results.append(
                        {
                            "arm": label,
                            "fixture_sha256": digest,
                            "pin": layout["pin"],
                            "list_sha256": layout["list_sha256"],
                            "key": key,
                            "seconds": row["s"],
                            "metadata_requests": gets - data,
                            "data_requests": data,
                            "requests": gets,
                            "meters": meters,
                            **({"byte_delta": delta} if compare_read_windows else {}),
                            "native": ev,
                            "csv": row["csv_sha"],
                        },
                    )
                    print(label, key, gets, flush=True)
            require(
                sha(binary) == program
                and sha256(read_input(out / "fixture.json")).hexdigest() == digest,
                "input changed during measurement",
            )
            if scan_coverage:
                check_arm(host, results)
            if compare_cold_window or compare_read_windows:
                workload = comparable(results, compare_read_windows=compare_read_windows)
                if reference is None:
                    reference = workload
                require(same_json(reference, workload), "window comparison changed work or answers")
            if compare_cold_window:
                observations.append(dict(
                    arm=label, pin=layout["pin"], manifests=layout["manifests"],
                    window=cold_window, cold_open_us=results[0]["meters"][0]["open_us"],
                    cold_seconds=results[0]["seconds"], gets=sum(r["requests"] for r in results),
                ))
            for result in results:
                append(out / "summary.jsonl", result)
            if smoke:
                return
    if compare_cold_window:
        write_json(out / "cold-windows.json", dict(
            scale=scale, program=program, fixture_sha256=digest, observations=observations,
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "folder", "binary", "stock", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("scale", type=int, choices=(1, 10))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--scan-coverage", action="store_true")
    parser.add_argument("--compare-cold-window", action="store_true")
    parser.add_argument("--compare-read-windows", action="store_true")
    run(**vars(parser.parse_args()))
