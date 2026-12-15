"""Join two overlapping identical PGWire SELECTs by private attempt ID."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from uuid import UUID

from attempts import events
from evidence import csv_rows, lines, sha
from garage_proof import check_runs
from report import check_sql, require
from runner import fresh, psql, write_json
from scan_proof import check_conversion, drained


def verify(journal, receipts, meters, sql, scale, rows, metadata):
    # Both starts must commit before either terminal. Never infer overlap
    # from two client processes or require their completions in launch order.
    require(len(journal) == 4 and len(receipts) == len(meters) == 2, "incomplete pair")
    principal = journal[0][1]
    require(type(principal) is bytes and len(principal) == 32, "invalid principal")
    pending = set()
    terminals = {}
    for seq, row in enumerate(journal, 1):
        n, owner, key, step, body, _ = row
        require(n == seq and owner == principal and step == int(seq > 2),
                "wrong owner or no overlap")
        identifier = str(UUID(bytes=key))
        if step == 0:
            require(identifier not in pending and json.loads(body) ==
                    {"event": "started", "mode": "select"}, "invalid start")
            pending.add(identifier)
        else:
            require(identifier in pending, "unmatched terminal")
            pending.remove(identifier)
            terminals[identifier] = json.loads(body)

    runs = {1, 2}
    files, groups = {1: (13, 49), 10: (123, 490)}[scale]
    require(metadata == files + 2, "expected the fragmented snapshot")
    expected = drained(None, groups, 0)
    for event in receipts:
        identifier = event["attempt_id"]
        require(identifier in terminals, "unmatched completion")
        check_sql(sql, event)
        samples = [m for m in meters if m["attempt_id"] == identifier]
        require(len(samples) == 1, "unmatched meter")
        meter = samples[0]
        run = meter["run"]
        require(run in runs, "repeated or missing run")
        runs.remove(run)
        check_runs(event, samples, [run], expected)
        check_conversion(identifier, terminals.pop(identifier), event, 1)
        # The pinned S3 path has seven admission checks and two checks
        # per pull, including EOF. Require at least one nonempty pull.
        require(event["receipt"]["rows_read"] == rows and meter["grants"] >= 11
                and meter["resolutions"] == 1
                and meter["ranges"] - meter["open_ranges"] >= files
                and meter["open_whole"] in (0, files) and meter["open_ranges"] >= 2
                and meter["open_whole"] == meter["whole"]
                and meter["open_whole"] + meter["open_ranges"] == metadata,
                "incomplete scan or missing independent validation")
    # Both clients may miss concurrently. At least one must fetch the
    # manifests, and together they must do more than warm file probes.
    hits = sum(m["open_whole"] == 0 for m in meters)
    # Each successful hit precedes its own meter snapshot. A concurrent
    # miss can see the shared total either before or after that hit.
    require(all(m["fill"] == 1 and int(m["open_whole"] == 0) <= m["hit"] <= hits
                for m in meters), "wrong inventory totals")
    require(any(m["open_whole"] == files for m in meters)
            and any(m["ranges"] - m["open_ranges"] > files for m in meters),
            "missing cold reads")


def run(root, folder, binary, stock, scale, out):
    from garage_pg import GarageServer, freeze_fixture, independent, read_input
    from hashlib import sha256

    folder = folder.resolve()
    fresh(out)
    fixture, digest = freeze_fixture(folder / f"layout-{scale}a" / "fixture.json", out)
    layout = fixture["layouts"][0]
    _, sql, want, _ = next(independent(root, fixture, scale))
    arm = out / "pair"
    fresh(arm)
    host = GarageServer(root, arm, binary, scale, stock, folder, digest, layout,
                        True, True, scan_coverage=True)
    ready = Barrier(2)

    def client(index):
        ready.wait(timeout=30)
        status, data, _, seconds = psql(stock, host.port, sql, 1800)
        require(status == 0, "client failed")
        path = arm / f"client-{index}.csv"
        path.write_bytes(data)
        require(csv_rows(path)[1] == [[str(v) for v in want]], "wrong aggregate")
        return seconds

    program = sha(binary)
    with host.running(), ThreadPoolExecutor(max_workers=2) as pool:
        durations = list(pool.map(client, (1, 2)))
    require(program == sha(binary) and sha256(read_input(out / "fixture.json")).hexdigest()
            == digest, "binary or fixture changed")
    meters = lines(host.meters)
    verify(events(arm.resolve() / "attempts.db"), lines(host.receipts), meters,
           sql, scale, fixture["rows"], layout["manifests"] + 2)
    write_json(out / "verified.json", dict(program=program, fixture_sha256=digest,
               scale=scale, rows=fixture["rows"], client_seconds=durations,
               gets=sum(m["whole"] + m["ranges"] for m in meters)))


if __name__ == "__main__":
    root, folder, binary, stock, scale, output = sys.argv[1:]
    run(Path(root), Path(folder), Path(binary), Path(stock), int(scale), Path(output))
