"""Exercise a single shared reader permit through two native PGWire sessions."""
import argparse
import select
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from uuid import UUID

from psycopg import pq

from active_origin import origin
from attempts import events
from concurrent_proof import check_grants, collect_terminals, owner
from evidence import csv_rows, lines, same_json, sha
from garage_pg import GarageServer, freeze_fixture, independent
from garage_proof import check_runs
from garage_publish import read_input
from manifest_sweep import check_layouts, check_requests, metadata_lengths
from pg_schema import connection
from report import check_sql, require
from runner import fresh, port_environment, psql, write_json
from scan_proof import check_conversion, drained


class SingleStream(GarageServer):
    def command(self):
        binary, mode, *args = super().command()
        require(mode == "--garage-pair" and self.scan_coverage, "requires paired coverage")
        return [binary, "--garage-pressure", *args]


def verify(journal, receipts, meters, sql, scale, manifests):
    """The contender fails before the holder drains, then retries on the same session."""
    require(len(journal) == 6 and len(receipts) == 2 and len(meters) == 3,
            "missing or late attempt evidence")
    failed, holder, retry = (dict(m) for m in meters)
    ids = [m["attempt_id"] for m in (holder, failed, retry)]
    require(len(set(ids)) == 3 and [str(UUID(bytes=row[2])) for row in journal]
            == [ids[i] for i in (0, 1, 1, 0, 2, 2)], "unrelated or reordered attempts")
    owners = dict(zip(ids, map(owner, ("reader_peer", "postgres", "postgres")), strict=True))
    terminals = collect_terminals(journal[:4], offset=0, owners=owners, width=2)
    terminals.update(collect_terminals(journal[4:], offset=4, owners=owners, width=1))
    require(terminals[ids[1]] == dict(event="failed", stage="execution", reason="other"),
            "unexpected contender terminal")
    require(same_json(failed, dict(
        attempt_id=ids[1], run=2, slot=0, ok=False, grants=2, resolutions=0,
        open_us=0, open_whole=0, open_ranges=0, ranges=0, whole=0, bad=0,
        range_4xx=0, hit=0, fill=1, pressure=dict(active=1, batches=0, bytes=0, refused=True)
    )), "missing pre-resolution stream refusal")
    files = {1: 13, 10: 123}[scale]
    for m, event, run in zip((holder, retry), receipts, (1, 3), strict=True):
        require(same_json(m.pop("pressure", None),
                          dict(active=0, batches=0, bytes=0, refused=False))
                and same_json(m.pop("slot", None), int(run == 1)), "leaked permit or wrong grant")
        check_sql(sql, event)
        check_runs(event, [m], [run], drained((files, 1), 4, 3))
        check_conversion(ids[run-1], terminals[ids[run-1]], event, 1)
        require(m["resolutions"] == m["fill"] == 1 and m["hit"] == int(run == 3)
                and m["open_whole"] == m["whole"] == (manifests if run == 1 else 0)
                and m["open_ranges"] + m["open_whole"] == manifests + 2,
                "unexpected inventory or metadata reads")
    check_grants([holder, retry], 65536)
    require(retry["ranges"] == manifests + 3, "retry did not validate one warm file")
    return [holder["ranges"] + holder["whole"], 0, retry["ranges"]]


def check_hold(before, held, path, chunk, metadata):
    require(len(before) == metadata + 3 and before[-1] == held
            and held == (path, chunk[0], chunk[0] + 8192) and held[2] <= chunk[1],
            "expected the first 8 KiB of the selected column")


def one_result(conn, sql):
    """Bound both the statement and the final ReadyForQuery on this local connection."""
    deadline = time.monotonic() + 10
    conn.send_query(sql.encode())

    def read():
        while conn.is_busy():
            left = deadline - time.monotonic()
            require(left > 0 and select.select([conn.socket], [], [], left)[0],
                    "PGWire response deadline exceeded")
            conn.consume_input()
        return conn.get_result()

    result = read()
    require(result is not None and read() is None, "expected exactly one result")
    return result


def refused(conn, sql):
    result = one_result(conn, sql)
    require(result.status == pq.ExecStatus.FATAL_ERROR and not result.ntuples,
            "expected one failed statement")
    diagnostic = b"recorded reader stream limit reached"
    require(all(diagnostic not in (result.error_field(field) or b"").lower()
                for field in pq.DiagnosticField), "private reader diagnostic in PGWire response")
    state = result.error_field(pq.DiagnosticField.SQLSTATE)
    require(state is not None, "missing SQLSTATE")
    return state.decode()


def exercise(host, gate, stock, sql, want, data_path, metadata):
    expected = [str(v) for v in want]
    gate.arm_pair()
    with host.running(), connection(port_environment(host.port)) as conn, ThreadPoolExecutor(1) as pool:
        holder = pool.submit(psql, stock, host.port, sql, 1800, user="reader_peer")
        try:
            require(gate.partial.wait(30), "no held column read")
            before = gate.take_requests()
            check_hold(before, gate.held, data_path, gate.chunks[data_path], metadata)
            state = refused(conn, sql)
            blocked = gate.take_requests()
            # The host owns the exclusive journal lock until shutdown.
            sample = lines(host.meters)
            require(not blocked and not holder.done() and not lines(host.receipts)
                    and len(sample) == 1, "unexpected progress during hold")
        finally:
            gate.release.set()
        rc, csv, _, _ = holder.result()
        path = host.path / "holder.csv"
        path.write_bytes(csv)
        require(rc == 0 and csv_rows(path)[1] == [expected], "wrong holder aggregate")
        after = gate.take_requests()
        result = one_result(conn, sql)
        require(result.status == pq.ExecStatus.TUPLES_OK and result.ntuples == 1
                and result.nfields == len(expected), "wrong retry shape")
        answer = [result.get_value(0, i) for i in range(len(expected))]
        require(answer == [v.encode() for v in expected], "wrong retry aggregate")
        warm = gate.take_requests()
    require(not gate.expired.is_set() and not gate.take_requests(), "expired or late traffic")
    require(same_json(sample, lines(host.meters)[:1]), "live meter changed")
    write_json(host.path / "observed.json", dict(
        state=state, before=before, blocked=blocked, after=after, warm=warm, held=gate.held,
        refused=sample[0]["attempt_id"], retry=[v.decode() for v in answer]))
    require(state == "XX000", f"unexpected PGWire refusal {state}")
    return before + after, warm


def run(root, out, binary, stock, scale):
    out = out.resolve()
    fresh(out)
    program = sha(binary)
    records = []
    with origin(root, out, scale) as gate:
        folder = out / f"layout-{scale}a"
        fixture, digest = freeze_fixture(folder / "fixture.json", out)
        layouts = fixture["layouts"]
        check_layouts(scale, fixture["files"], layouts)
        _, sql, want, _ = next(case for case in independent(root, fixture, scale)
                               if case[0] == "selective")
        prefix = f"/published-inventory/scale-{scale}a/"
        path = prefix + "data/000000.parquet"
        for layout in layouts:
            arm = out / f"pin-{layout['pin']}"
            fresh(arm)
            lengths = metadata_lengths(folder, fixture, layout)
            host = SingleStream(root, arm, binary, scale, stock, out, digest, layout,
                                True, True, scan_coverage=True, paired=True)
            cold, warm = exercise(host, gate, stock, sql, want, path, len(lengths))
            gets = verify(events(arm / "attempts.db"), lines(host.receipts), lines(host.meters),
                          sql, scale, layout["manifests"])
            for requests, run_id in ((cold, 1), (warm, 3)):
                check_requests(requests, prefix, lengths, gate.file_sizes[path],
                               gate.footer_sizes[path], gate.chunks[path], run_id, 1,
                               gets[run_id-1])
            records.append(dict(pin=layout["pin"], width=layout["width"], gets=gets))
    require(not gate.take_requests() and gate.get_count == sum(sum(r["gets"]) for r in records),
            "unmetered origin traffic")
    require(sha(binary) == program and sha256(read_input(out / "fixture.json")).hexdigest() == digest,
            "program or publication changed")
    write_json(out / "verified.json", dict(program=program, scale=scale, fixture_sha256=digest,
                                            answer=want, results=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out", "binary", "stock"):
        parser.add_argument(name, type=Path)
    parser.add_argument("scale", type=int, choices=(1, 10))
    run(**vars(parser.parse_args()))
