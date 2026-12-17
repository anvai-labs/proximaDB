"""Join two overlapping identical PGWire SELECTs by private attempt ID."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Barrier
from uuid import UUID

from attempts import events
from controls import change_grant
from pg_schema import connection
from psycopg import pq
from evidence import csv_rows, lines, same_json, sha
from garage_proof import check_runs
from report import check_sql, require
from runner import fresh, port_environment, psql, write_json
from scan_proof import check_conversion, drained


def check_grants(samples, rows):
    # This pin uses Arrow's default 1,024-row Parquet batches. Seven admission
    # checks, then two per pull including EOF. File tails can add pulls.
    minimum = 9 + 2 * ((rows + 1023) // 1024)
    checks = samples[0]["grants"]
    require(checks >= minimum and checks % 2 == 1
            and all(m["grants"] == checks for m in samples),
            "grant checks do not cover identical full scans")


def check_overlapping(journal, receipts, meters, sql, scale, rows, metadata, *, offset, owners, width=2):
    require(width in (2, 4) and len(receipts) == len(meters) == width, "incomplete overlap")
    terminals = collect_terminals(journal, offset=offset, owners=owners, width=width)
    return check_completed(terminals, receipts, meters, sql, scale, rows, metadata,
                           first_run=offset // 2 + 1)


def collect_terminals(journal, *, offset, owners, width):
    # All starts must commit before any terminal. Completion order is free.
    require(len(journal) == 2*width, "wrong journal size")
    principal = journal[0][1]
    require(type(principal) is bytes and len(principal) == 32, "invalid principal")
    pending = set()
    terminals = {}
    for seq, row in enumerate(journal, 1):
        n, owner, key, step, body, _ = row
        identifier = str(UUID(bytes=key))
        expected_owner = principal if owners is None else owners.get(identifier)
        require(expected_owner is not None and n == seq + offset
                and owner == expected_owner and step == int(seq > width),
                "wrong owner or no overlap")
        if step == 0:
            require(identifier not in pending and json.loads(body) ==
                    {"event": "started", "mode": "select"}, "invalid start")
            pending.add(identifier)
        else:
            require(identifier in pending, "unmatched terminal")
            pending.remove(identifier)
            terminals[identifier] = json.loads(body)

    return terminals


def check_completed(terminals, receipts, meters, sql, scale, rows, metadata, *, first_run):
    require(len(terminals) == len(receipts) == len(meters) > 0, "incomplete conversions")
    runs = set(range(first_run, first_run + len(meters)))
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
        require(event["receipt"]["rows_read"] == rows
                and meter["resolutions"] == 1
                and meter["ranges"] - meter["open_ranges"] >= files
                and meter["open_whole"] in (0, files) and meter["open_ranges"] >= 2
                and meter["open_whole"] == meter["whole"]
                and meter["open_whole"] + meter["open_ranges"] == metadata,
                "incomplete scan or missing independent validation")
    check_grants(meters, rows)
    return files


def verify(journal, receipts, meters, sql, scale, rows, metadata):
    files = check_overlapping(journal, receipts, meters, sql, scale, rows, metadata,
                       offset=0, owners=None)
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


def owner(subject):
    # Mirror the journal's private v1 encoding for this fixed local tenant.
    scope = ["native-attempt-v1", "default", subject, 1, "trust-asserted"]
    return sha256(json.dumps(scope, separators=(",", ":")).encode()).digest()


def revoke_peer(host, child, sql):
    """Deny the same statement on an already-open connection after warming."""
    with connection(dict(port_environment(host.port), PGUSER="reader_peer")) as conn:
        change_grant(host, child, b"peer-off")
        result = conn.exec_(sql.encode())
        require(result.error_field(pq.DiagnosticField.SQLSTATE) == b"42501",
                "peer did not receive an access denial")


def verify_principals(journal, receipts, meters, sql, scale, rows, metadata):
    require(len(journal) == 10 and len(meters) == len(receipts) == 4,
            "unexpected evidence after peer revocation")
    primary, peer = owner("postgres"), owner("reader_peer")
    samples = [dict(m) for m in meters]
    slots = [m.pop("slot", None) for m in samples]
    require(all(type(slot) is int for slot in slots) and slots[0] == slots[3] == 0
            and sorted(slots[1:3]) == [0, 1], "wrong grant slots")
    owners = {m["attempt_id"]: (primary, peer)[slot]
              for m, slot in zip(samples[1:3], slots[1:3], strict=True)}
    files = check_overlapping(journal[2:6], receipts[1:3], samples[1:3], sql, scale, rows,
                       metadata, offset=2, owners=owners)
    groups = {1: 49, 10: 490}[scale]

    # The primer, denied SELECT and survivor are serial. Require disjoint IDs
    # even across phases, including the attempt with no receipt or scan.
    seen = {row[2] for row in journal[2:6]}
    for index, expected in [(0, primary), (6, peer), (8, primary)]:
        first, last = journal[index:index+2]
        key = first[2]
        require(key not in seen and first[:4] == (index+1, expected, key, 0)
                and last[:4] == (index+2, expected, key, 1)
                and json.loads(first[4]) == {"event": "started", "mode": "select"},
                "owner or attempt changed")
        seen.add(key)
    require(json.loads(journal[7][4]) ==
            {"event": "failed", "reason": "denied", "stage": "binding"},
            "peer denial is missing")
    for i, seq in [(0, 0), (3, 8)]:
        event, meter = receipts[i], samples[i]
        check_sql(sql, event)
        check_conversion(str(UUID(bytes=journal[seq][2])), json.loads(journal[seq+1][4]), event, 1)
        check_runs(event, [meter], [i+1], drained(None, groups, 0))
        require(event["receipt"]["rows_read"] == rows
                and meter["resolutions"] == 1, "missing independent validation")
    check_grants(samples, rows)
    first = samples[0]
    require(first["open_whole"] == first["whole"] == files and first["open_ranges"] == 2
            and first["ranges"] > metadata and first["fill"] == 1 and first["hit"] == 0,
            "expected a cold primer")
    # Inventory counters are shared. A concurrent client may see both hits.
    require(all(m["fill"] == 1 and m["open_whole"] == m["whole"] == 0
                and m["open_ranges"] == metadata and m["ranges"] == metadata + files
                for m in samples[1:]) and sorted(m["hit"] for m in samples[1:3]) in
            ([1, 2], [2, 2]) and samples[3]["hit"] == 3, "expected revalidated warm reads")


def paired_samples(meters):
    """Require a budgeted override on each peer. Process totals cannot identify a tenant."""
    samples = []
    for meter in meters:
        sample = meter.copy()
        require(same_json(sample.pop("read_settings", None),
                          dict(window_growth="budgeted", target_rows=1024))
                and "process_bytes_at_finish" not in sample, "wrong paired diagnostics")
        samples.append(sample)
    return samples


def run(root, folder, binary, stock, scale, out, *, paired=False, budgeted=False):
    from garage_pg import GarageServer, freeze_fixture, independent, read_input

    require(not budgeted or paired, "budgeted control requires distinct principals")
    folder = folder.resolve()
    fresh(out)
    fixture, digest = freeze_fixture(folder / f"layout-{scale}a" / "fixture.json", out)
    layout = fixture["layouts"][0]
    _, sql, want, _ = next(independent(root, fixture, scale))
    arm = out / "pair"
    fresh(arm)
    host = GarageServer(root, arm, binary, scale, stock, folder, digest, layout,
                        True, True, scan_coverage=True, paired=paired)
    if budgeted:
        host.env["PROXIMADB_ANVAI_WINDOW_GROWTH"] = "budgeted"
    ready = Barrier(2)

    def client(index):
        if index in (1, 2):
            ready.wait(timeout=30)
        user = "reader_peer" if paired and index == 2 else "postgres"
        status, data, _, seconds = psql(stock, host.port, sql, 1800, user=user)
        require(status == 0, "client failed")
        path = arm / f"client-{index}.csv"
        path.write_bytes(data)
        require(csv_rows(path)[1] == [[str(v) for v in want]], "wrong aggregate")
        return seconds

    program = sha(binary)
    with host.running() as child, ThreadPoolExecutor(max_workers=2) as pool:
        durations = [client(0)] if paired else []
        durations.extend(pool.map(client, (1, 2)))
        if paired:
            revoke_peer(host, child, sql)
            durations.append(client(3))
    require(program == sha(binary) and sha256(read_input(out / "fixture.json")).hexdigest()
            == digest, "binary or fixture changed")
    meters = lines(host.meters)
    if budgeted:
        meters = paired_samples(meters)
    check = verify_principals if paired else verify
    check(events(arm.resolve() / "attempts.db"), lines(host.receipts), meters,
           sql, scale, fixture["rows"], layout["manifests"] + 2)
    write_json(out / "verified.json", dict(program=program, fixture_sha256=digest,
               scale=scale, rows=fixture["rows"], client_seconds=durations,
               **({"window_growth": "budgeted"} if budgeted else {}),
               gets=sum(m["whole"] + m["ranges"] for m in meters)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "binary", "stock"):
        parser.add_argument(name, type=Path)
    parser.add_argument("scale", type=int, choices=(1, 10))
    parser.add_argument("out", type=Path)
    parser.add_argument("--paired", action="store_true",
                        help="Use distinct local grants and revoke the second after the pair.")
    parser.add_argument("--budgeted", action="store_true")
    run(**vars(parser.parse_args()))
