"""Four PGWire attempts, three live first waits, one held Parquet interval."""
import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from uuid import UUID

from active_origin import RangeGate, origin, publication_keys
from attempts import events
from concurrent_proof import check_overlapping, owner
from evidence import csv_rows, lines, sha
from garage_pg import GarageServer, freeze_fixture, independent
from report import require
from runner import fresh, psql, write_json
from shared_miss import check_traffic, take_waits, trace


class GroupGate(RangeGate):
    """Stage the followers before the first column reservation exists."""

    def __init__(self, chunks):
        super().__init__(chunks)
        self.footer = Event()
        self.finish_footer = Event()
        self.prefixes = Event()
        self.finish_prefixes = Event()
        self.count = 0

    def send_body(self, stream, key, data):
        path, start, stop = key
        # Only the producer is running when its first footer arrives.
        # Hold the three validated prefix responses outside the origin lock.
        if path in self.chunks and not self.partial.is_set():
            if (start, stop) == (0, 2048):
                with self.lock:
                    self.count += 1
                    if self.count == 3:
                        self.prefixes.set()
                resume = self.finish_prefixes
            elif stop - start > 8:
                self.footer.set()
                resume = self.finish_footer
            else:
                return super().send_body(stream, key, data)
            if not resume.wait(15):
                self.expired.set()
        super().send_body(stream, key, data)


def verify(journal, receipts, meters, live, sql, scale, rows, files):
    samples = sorted((dict(m) for m in meters), key=lambda m: m["run"])
    require(len(samples) == 4 and len(journal) == 8, "incomplete group")
    owners = {}
    for run, m in enumerate(samples, 1):
        lead = run == 1
        slot = m.pop("slot", None)
        require(type(slot) is int and slot == int(lead) and m["run"] == run
                and m["open_whole"] == (files if lead else 0)
                and m["fill"] == 1 and m["hit"] == 3, "wrong subject or inventory")
        owners[m["attempt_id"]] = owner("reader_peer" if lead else "postgres")
        w = take_waits(m)
        require(w["joined"] == w["notified"] == w["recheck_hits"]
                and (lead or w["joined"] > 0) and not w["expired"],
                "missing reuse or subscriber fallback")
    require(str(UUID(bytes=journal[0][2])) == samples[0]["attempt_id"]
            and type(live) is list and len(live) == 3
            and all(type(row) is list and len(row) == 2 and type(row[0]) is int
                    and row == [m["run"], m["attempt_id"]]
                    for row, m in zip(live, samples[1:], strict=True)),
            "missing or unrelated live waiters")
    check_overlapping(journal, receipts, samples, sql, scale, rows, files+2,
                      offset=0, owners=owners, width=4)
    # The producer alone fetched the first trailer, footer and column.
    # Its per-file validation floor includes just one of those three GETs.
    lead = samples[0]
    require(lead["ranges"] - lead["open_ranges"] >= files + 2,
            "producer missing cold footer or column")
    return [m["whole"] + m["ranges"] for m in samples]


def traffic(phases, held, chunk, scale, files, gets, sizes):
    cold, probes, column, waiting, after = phases
    require(column == [held] and not waiting, "traffic while followers should be waiting")
    # Keep the chronological trace. Validate the producer's two slices
    # together using the same footer and interval checks as the pair.
    check_traffic([cold + column, probes, after], held, chunk, scale, files, gets,
                  retry_phase=None, followers=3)
    data, _ = publication_keys(scale, files)
    # Use registered lengths, never the largest offset in the supplied
    # trace. Payload ranges cannot substitute for first-handle checks.
    require(set(sizes) == data and all(type(n) is int and n > 2048 for n in sizes.values()),
            "missing file lengths")
    transfers = Counter()
    unseen = set(data)
    for phase in phases:
        for path, start, stop in phase:
            require(type(start) is type(stop) is int and 0 <= start < stop
                    and (path not in data or stop <= sizes[path]), "invalid range")
            if path in unseen:
                require((start, stop) == (sizes[path]-8, sizes[path]), "missing cold trailer")
                unseen.remove(path)
            transfers[path, start, stop] += 1
    for path, end in sizes.items():
        trailers = transfers[path, end-8, end]
        require(trailers >= 1 and trailers + transfers[path, 0, 2048] == 4,
                "missing independent trailer or prefix reads")


def observe(child, arm):
    """The host samples admission twice while the producer is blocked."""
    child.stdin.write(b"observe\n")
    child.stdin.flush()
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        require(child.poll() is None, "host exited before live evidence")
        for line in (arm / "server.out").read_bytes().splitlines(keepends=True):
            if line.startswith(b"WAITERS ") and line.endswith(b"\n"):
                group = json.loads(line[len(b"WAITERS "):])
                require(group is not None, "no simultaneous first waits")
                return group
        time.sleep(.001)
    raise TimeoutError("missing live wait evidence")


def overlap(host, gate, stock, sql, want, phases):
    ready = Barrier(3, timeout=10)

    def query(index):
        if index:
            ready.wait()
        subject = "postgres" if index else "reader_peer"
        rc, data, _, _ = psql(stock, host.port, sql, 1800, user=subject)
        path = host.path / f"client-{index}.csv"
        path.write_bytes(data)
        require(rc == 0 and csv_rows(path)[1] == [[str(v) for v in want]],
                "missing or incorrect aggregate")

    with host.running() as child, ThreadPoolExecutor(max_workers=4) as pool:
        producer = pool.submit(query, 0)
        try:
            require(gate.footer.wait(30), "missing cold footer")
            phases.append(gate.take_requests())
            followers = [pool.submit(query, i) for i in range(1, 4)]
            require(gate.prefixes.wait(10), "missing three independent probes")
            phases.append(gate.take_requests())
            gate.finish_footer.set()
            require(gate.partial.wait(10), "missing held response")
            phases.append(gate.take_requests())
            gate.finish_prefixes.set()
            live = observe(child, host.path)
            phases.append(gate.take_requests())
        finally:
            gate.finish_footer.set()
            gate.finish_prefixes.set()
            gate.release.set()
        write_json(host.path / "waiting.json", live)
        for client in [producer, *followers]:
            client.result()
    require(child.returncode == 0 and not gate.expired.is_set(), "failed host or expired barrier")
    phases.append(gate.take_requests())
    return live


def run(root, output, binary, stock, scale):
    output = output.resolve()
    fresh(output)
    program = sha(binary)
    with origin(root, output, scale, gate_type=GroupGate) as gate:
        fixture, digest = freeze_fixture(output / f"layout-{scale}a/fixture.json", output)
        _, sql, want, _ = next(independent(root, fixture, scale))
        arm = output / "shared"
        fresh(arm)
        gate.arm_pair()
        host = GarageServer(root, arm, binary, scale, stock, output, digest,
                            fixture["layouts"][0], True, True, scan_coverage=True,
                            paired=True, coalesce=True, wait_group=True)
        with trace(arm, gate) as phases:
            live = overlap(host, gate, stock, sql, want, phases)
            gets = verify(events(arm / "attempts.db"), lines(host.receipts), lines(host.meters),
                          live, sql, scale, fixture["rows"], fixture["files"])
            write_json(arm / "file_sizes.json", gate.file_sizes)
            traffic(phases, gate.held, gate.chunks[gate.held[0]], scale, fixture["files"],
                    gets, gate.file_sizes)
            require(not gate.take_requests(), "late origin traffic")
    require(sha(binary) == program and sha(output / "fixture.json") == digest,
            "host or publication changed")
    write_json(output / "verified.json", dict(scale=scale, rows=fixture["rows"], program=program,
                                             fixture_sha256=digest, followers=len(live),
                                             held=gate.held, gets=gets))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "binary", "stock"):
        parser.add_argument(name, type=Path)
    parser.add_argument("scale", type=int, choices=(1, 10))
    run(**vars(parser.parse_args()))
