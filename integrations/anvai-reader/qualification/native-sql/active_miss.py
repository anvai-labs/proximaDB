"""Interrupt a live PGWire statement in the middle of a cold Parquet range."""

import argparse
import json
import select
import time
from collections import Counter
from pathlib import Path
from uuid import UUID

from psycopg import pq

from active_origin import origin
from attempts import events
from concurrent_proof import check_grants, owner
from controls import change_grant
from evidence import csv_rows, lines, sha
from garage_pg import GarageServer, freeze_fixture, independent
from garage_proof import COUNTERS, check_runs
from pg_schema import connection
from report import check_sql, require
from runner import fresh, port_environment, psql, write_json
from scan_proof import check_conversion, drained


def check_requests(phases, held, meters, scale, files, chunk):
    """Compare every phase with the publisher's fragmented snapshot keys."""
    prefix = f"/published-inventory/scale-{scale}a/"
    data = {prefix + f"data/{i:06d}.parquet" for i in range(files)}
    names = ["table.metadata.json", "list-001.avro",
             *(f"m-001-{i:06d}.avro" for i in range(files))]
    metadata = {prefix + "metadata/" + name for name in names}
    require(held is not None and held[0] in data and 0 < chunk[0] <= held[1]
            and held[1] + 2 <= held[2] <= chunk[1],
            "held range outside ticket column")
    failed, recovery, warm = phases
    for requests, meter in zip(phases, meters, strict=True):
        require(len(set(map(tuple, requests))) == len(requests) == meter["whole"] + meter["ranges"],
                "unattributed phase requests")
        require(Counter(p for p, _, _ in requests if p not in data) == Counter(metadata),
                "missing or repeated metadata")
    require(failed.count(held) == 1 and recovery.count(held) == 1,
            "wrong interrupted range or duplicate retry")
    require(Counter(p for p, _, _ in warm) == Counter(metadata | data)
            and all(start == 0 and 0 < stop <= 2048 for p, start, stop in warm if p in data),
            "expected one warm validation prefix per file")


def verify(journal, receipts, meters, sql, scale, rows):
    """One interrupted attempt, two complete attempts and no hidden retries."""
    require(len(journal) == 6 and len(receipts) == 2 and len(meters) == 3,
            "missing or late evidence")
    files, groups = {1: (13, 49), 10: (123, 490)}[scale]
    seen = set()
    for i, original in enumerate(meters):
        meter = dict(original)
        peer = i == 0
        slot = meter.pop("slot", None)
        require(type(slot) is int and slot == int(peer), "wrong grant slot")
        start, end = journal[2*i:2*i+2]
        key = start[2]
        uid = str(UUID(bytes=key))
        scope = owner("reader_peer" if peer else "postgres")
        require(key not in seen and start[:4] == (2*i+1, scope, key, 0)
                and end[:4] == (2*i+2, scope, key, 1)
                and json.loads(start[4]) == {"event": "started", "mode": "select"}
                and meter["attempt_id"] == uid, "attempt or principal mismatch")
        seen.add(key)
        terminal = json.loads(end[4])
        if peer:
            require(terminal == {"event": "failed", "stage": "execution", "reason": "cancelled"},
                    "missing execution cancellation")
            require(set(meter) == COUNTERS | {"ok", "attempt_id"} and meter["ok"] is False
                    and all(type(meter[k]) is int and meter[k] >= 0 for k in COUNTERS)
                    and meter["run"] == 1 and meter["bad"] == meter["range_4xx"] == 0
                    and meter["open_whole"] == meter["whole"] == files
                    and meter["open_ranges"] == 2 and meter["ranges"] == 5
                    and meter["grants"] == 8, "missing interrupted cold scan")
        else:
            event = receipts[i-1]
            check_sql(sql, event)
            check_conversion(uid, terminal, event, 1)
            check_runs(event, [meter], [i+1], drained(None, groups, 0))
            require(event["receipt"]["rows_read"] == rows and meter["whole"] == 0
                    and meter["open_whole"] == 0 and meter["open_ranges"] == files + 2,
                    "missing revalidation")
            data_reads = meter["ranges"] - meter["open_ranges"]
            require(data_reads > files if i == 1 else data_reads == files,
                    "unexpected recovery range count")
        require(meter["resolutions"] == 1 and meter["fill"] == 1 and meter["hit"] == i,
                "inventory or resolution drift")
    check_grants(meters[1:], rows)


def interrupt(host, child, gate, sql, mode):
    with connection(dict(port_environment(host.port), PGUSER="reader_peer")) as conn:
        conn.send_query(sql.encode())
        try:
            require(gate.partial.wait(30), "no active partial range")
            conn.consume_input()
            require(conn.is_busy(), "query already completed")
            started = time.monotonic()
            if mode == "cancel":
                conn.get_cancel().cancel()
            else:
                change_grant(host, child, b"peer-off")
            while conn.is_busy():
                left = 10 - (time.monotonic() - started)
                require(left > 0 and select.select([conn.socket], [], [], left)[0],
                        "interruption timed out")
                conn.consume_input()
            result = conn.get_result()
            require(result is not None and result.status == pq.ExecStatus.FATAL_ERROR
                    and result.ntuples == 0
                    and result.error_field(pq.DiagnosticField.SQLSTATE) == b"57014",
                    "missing PGWire cancellation")
            require(not gate.expired.is_set() and not host.receipts.stat().st_size,
                    "range expired or a receipt was emitted")
            elapsed = time.monotonic() - started
        finally:
            gate.release.set()
    # Wait for the failed read call to flush its meter before the next
    # statement. This does not establish that the detached thread exited.
    deadline = time.monotonic() + 10
    while not host.meters.read_bytes().endswith(b"\n"):
        require(time.monotonic() < deadline, "missing failed read meter")
        time.sleep(0.01)
    failed, = lines(host.meters)
    require(failed["ok"] is False, "interrupted scan appeared successful")
    return elapsed


def run(root, output, binary, stock, scale, mode):
    output = output.resolve()
    fresh(output)
    program = sha(binary)
    arm = output / "arm"
    fresh(arm)
    with origin(root, output, scale) as gate:
        fixture, digest = freeze_fixture(output / f"layout-{scale}a/fixture.json", output)
        _, sql, want, _ = next(independent(root, fixture, scale))
        host = GarageServer(root, arm, binary, scale, stock, output, digest,
                            fixture["layouts"][0], True, True, scan_coverage=True, paired=True)
        with host.running() as child:
            elapsed = interrupt(host, child, gate, sql, mode)
            phases = [gate.take_requests()]
            for phase in ("recovery", "warm"):
                status, data, _, _ = psql(stock, host.port, sql, 1800)
                require(status == 0, "failed recovery query")
                phases.append(gate.take_requests())
                path = arm / f"{phase}.csv"
                path.write_bytes(data)
                require(csv_rows(path)[1] == [[str(v) for v in want]], "wrong aggregate")
        meters = lines(host.meters)
        verify(events(arm.resolve() / "attempts.db"), lines(host.receipts), meters,
               sql, scale, fixture["rows"])
        require(not gate.take_requests(), "unexpected late request")
        chunk = gate.chunks[gate.held[0]]
        check_requests(phases, gate.held, meters, scale, fixture["files"], chunk)
        write_json(arm / "requests.json", dict(held=gate.held, phases=phases, chunk=chunk))
    require(program == sha(binary) and sha(output / "fixture.json") == digest,
            "program or fixture changed")
    write_json(output / "verified.json", dict(mode=mode, scale=scale, program=program,
               fixture_sha256=digest, rows=fixture["rows"], interruption_seconds=elapsed,
               gets=[m["ranges"] + m["whole"] for m in meters], refetched=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "binary", "stock"):
        parser.add_argument(name, type=Path)
    parser.add_argument("scale", type=int, choices=(1, 10))
    parser.add_argument("mode", choices=("revoke", "cancel"))
    run(**vars(parser.parse_args()))
