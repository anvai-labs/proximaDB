"""Interrupt a live PGWire statement in the middle of a cold Parquet range."""

import argparse
import json
import select
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import UUID

from psycopg import pq

from active_origin import origin, publication_keys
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
from shared_miss import check_traffic, take_waits, trace


def check_requests(phases, held, meters, scale, files, chunk):
    """Compare every phase with the publisher's fragmented snapshot keys."""
    data, metadata = publication_keys(scale, files)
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


def check_overlap(phases, held, meters, scale, files, chunk, timing):
    """The first client stays blocked until cancellation. Only the survivor can retry."""
    first, blocked, after, warm = phases
    require(timing in ("probe", "retry"), "unknown interruption boundary")
    gets = [m["whole"] + m["ranges"] for m in meters]
    check_traffic(phases[:3], held, chunk, scale, files, gets[:2],
                       retry_phase="after" if timing == "probe" else "blocked")
    # The origin holds the retry too. Neither client can advance beyond
    # that column until the producer reports cancellation.
    boundary = after[:1] if timing == "probe" else blocked[-1:]
    require(len(blocked) == files + 3 + int(timing == "retry") and boundary == [held],
            "unexpected retry boundary")
    data, _ = publication_keys(scale, files)
    require({p for p, _, _ in blocked + after if p.endswith(".parquet")} == data,
            "incomplete survivor file coverage")
    check_requests([first, blocked + after, warm], held, meters, scale, files, chunk)
    require(all(b == 2048 for p, _, b in warm if p.endswith(".parquet")),
            "wrong warm prefix size")


def check_waits(meter, index, overlap):
    w = take_waits(meter)
    if index != 1:
        require(not any(w.values()), "producer or warm repeat inherited another wait")
        return
    # Only one range can be contested before the producer is interrupted.
    require(w["joined"] + w["expired"] == 1 and not w["recheck_hits"],
            "survivor did not refetch after one contested miss")
    if overlap == "probe":
        require(w["notified"] == 1, "producer retirement did not wake the survivor")
    else:
        require(overlap == "retry" and w["timed_out"] + w["expired"] == 1,
                "retry without timeout or late arrival")


def check_failed_producer(terminal, meter, files):
    require(terminal == {"event": "failed", "stage": "execution", "reason": "cancelled"},
            "missing execution cancellation")
    require(set(meter) == COUNTERS | {"ok", "attempt_id"} and meter["ok"] is False
            and all(type(meter[k]) is int and meter[k] >= 0 for k in COUNTERS)
            and meter["run"] == 1 and meter["bad"] == meter["range_4xx"] == 0
            and meter["open_whole"] == meter["whole"] == files
            and meter["open_ranges"] == 2 and meter["ranges"] == 5
            and meter["grants"] == 8 and meter["resolutions"] == 1,
            "missing interrupted cold scan")


def verify(journal, receipts, meters, sql, scale, rows, *, overlap=None):
    """One interrupted attempt, two complete attempts and no hidden retries."""
    require(len(journal) == 6 and len(receipts) == 2 and len(meters) == 3,
            "missing or late evidence")
    files, groups = {1: (13, 49), 10: (123, 490)}[scale]
    seen = set()
    # Each journal offset is fixed by the origin barriers. In the overlap
    # case the follower starts before the failed terminal can be emitted.
    concurrent = overlap is not None
    offsets = ((0, 2), (1, 3), (4, 5)) if concurrent else ((0, 1), (2, 3), (4, 5))
    for i, original in enumerate(meters):
        meter = dict(original)
        if concurrent:
            check_waits(meter, i, overlap)
        peer = i == 0
        slot = meter.pop("slot", None)
        require(type(slot) is int and slot == int(peer), "wrong grant slot")
        a, b = offsets[i]
        start, end = journal[a], journal[b]
        key = start[2]
        uid = str(UUID(bytes=key))
        scope = owner("reader_peer" if peer else "postgres")
        require(key not in seen and start[:4] == (a+1, scope, key, 0)
                and end[:4] == (b+1, scope, key, 1)
                and json.loads(start[4]) == {"event": "started", "mode": "select"}
                and meter["attempt_id"] == uid, "attempt or principal mismatch")
        seen.add(key)
        terminal = json.loads(end[4])
        if peer:
            check_failed_producer(terminal, meter, files)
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
        expected_hits = max(1, i) if concurrent else i
        require(meter["resolutions"] == 1 and meter["fill"] == 1 and meter["hit"] == expected_hits,
                "inventory or resolution drift")
    check_grants(meters[1:], rows)


def interrupt(host, child, gate, sql, mode, *, after_send=None, before_signal=None):
    with connection(dict(port_environment(host.port), PGUSER="reader_peer")) as conn:
        conn.send_query(sql.encode())
        try:
            if after_send is not None:
                after_send()
            require(gate.partial.wait(30), "no active partial range")
            if before_signal is not None:
                before_signal()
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
    # The survivor cannot finish until this meter is visible. This does
    # not establish that the detached thread exited.
    deadline = time.monotonic() + 10
    while not host.meters.read_bytes().endswith(b"\n"):
        require(time.monotonic() < deadline, "missing failed read meter")
        time.sleep(0.01)
    failed, = lines(host.meters)
    require(failed["ok"] is False, "interrupted scan appeared successful")
    return elapsed


def exercise(host, child, gate, stock, sql, want, mode, timing, phases):
    def primary(phase):
        status, data, _, _ = psql(stock, host.port, sql, 1800)
        require(status == 0, "failed recovery query")
        path = host.path / f"{phase}.csv"
        path.write_bytes(data)
        require(csv_rows(path)[1] == [[str(v) for v in want]], "wrong aggregate")

    if timing is None:
        elapsed = interrupt(host, child, gate, sql, mode)
        phases.append(gate.take_requests())
        primary("recovery")
    else:
        gate.pause_retry = True
        with ThreadPoolExecutor(max_workers=1) as pool:
            survivor = None

            def start_survivor():
                nonlocal survivor
                phases.append(gate.take_requests())
                survivor = pool.submit(primary, "recovery")
                require(gate.probed.wait(10), "missing independent file probe")
                if timing == "retry":
                    require(gate.retry.wait(10), "missing fallback GET")
                else:
                    require(not gate.retry.wait(0.030), "early refetch before interruption")
                # This sample is the decision boundary. A refetch can begin
                # during cancellation, before the producer connection closes.
                phases.append(gate.take_requests())
                require(not survivor.done(), "survivor already finished")

            try:
                elapsed = interrupt(host, child, gate, sql, mode, before_signal=start_survivor)
            finally:
                gate.resume_retry.set()
            survivor.result()
        require(gate.retry.is_set() and gate.retry_sent.wait(2) and not gate.expired.is_set(),
                "missing live retry or incomplete retry response")
    phases.append(gate.take_requests())
    primary("warm")
    phases.append(gate.take_requests())
    return elapsed


def run(root, output, binary, stock, scale, mode, overlap=None):
    output = output.resolve()
    fresh(output)
    program = sha(binary)
    arm = output / "arm"
    fresh(arm)
    with origin(root, output, scale) as gate:
        fixture, digest = freeze_fixture(output / f"layout-{scale}a/fixture.json", output)
        _, sql, want, _ = next(independent(root, fixture, scale))
        host = GarageServer(root, arm, binary, scale, stock, output, digest,
                            fixture["layouts"][0], True, True, scan_coverage=True,
                            paired=True, coalesce=overlap is not None)
        with trace(arm, gate) as phases:
            with host.running() as child:
                elapsed = exercise(host, child, gate, stock, sql, want, mode, overlap, phases)
            meters = lines(host.meters)
            verify(events(arm / "attempts.db"), lines(host.receipts), meters,
                   sql, scale, fixture["rows"], overlap=overlap)
            with gate.lock:
                require(not gate.requests, "unexpected late request")
            chunk = gate.chunks[gate.held[0]]
            if overlap is None:
                check_requests(phases, gate.held, meters, scale, fixture["files"], chunk)
            else:
                check_overlap(phases, gate.held, meters, scale, fixture["files"], chunk, overlap)
    require(program == sha(binary) and sha(output / "fixture.json") == digest,
            "program or fixture changed")
    write_json(output / "verified.json", dict(mode=mode, overlap=overlap, scale=scale, program=program,
               fixture_sha256=digest, rows=fixture["rows"], interruption_seconds=elapsed,
               gets=[m["ranges"] + m["whole"] for m in meters], refetched=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "binary", "stock"):
        parser.add_argument(name, type=Path)
    parser.add_argument("scale", type=int, choices=(1, 10))
    parser.add_argument("mode", choices=("revoke", "cancel"))
    parser.add_argument("--overlap", choices=("probe", "retry"),
                        help="start a second query before interrupting the producer")
    run(**vars(parser.parse_args()))
