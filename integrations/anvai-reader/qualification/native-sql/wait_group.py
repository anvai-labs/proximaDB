"""Four PGWire attempts, three live first waits, one held Parquet interval."""
import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from uuid import UUID

from active_miss import check_failed_producer, interrupt
from active_origin import RangeGate, origin, publication_keys
from attempts import events
from concurrent_proof import check_completed, check_overlapping, collect_terminals, owner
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
        self.retry_writes = 0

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
        if self.pause_retry and key == self.held:
            with self.lock:
                self.retry_writes += 1

    def blocked_retries(self):
        # No follower may progress until all three retries reach the
        # origin. This exposes duplicate fallback without racing a fill.
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with self.lock:
                if len(self.requests) >= 3:
                    require(self.requests == [self.held] * 3, "unexpected retry traffic")
                    return
            time.sleep(.001)
        raise TimeoutError("missing three independent retries")


def verify(journal, receipts, meters, live, sql, scale, rows, files, *, recovery=False):
    samples = sorted((dict(m) for m in meters), key=lambda m: m["run"])
    count = 5 if recovery else 4
    require(len(samples) == count and len(journal) == 2*count, "incomplete group")
    owners = {}
    for run, m in enumerate(samples, 1):
        lead = run == 1
        slot = m.pop("slot", None)
        require(type(slot) is int and slot == int(lead) and m["run"] == run
                and m["open_whole"] == (files if lead else 0)
                and m["fill"] == 1 and m["hit"] == (4 if run == 5 else 3),
                "wrong subject or inventory")
        owners[m["attempt_id"]] = owner("reader_peer" if lead else "postgres")
        w = take_waits(m)
        if recovery and (lead or run == 5):
            require(not any(w.values()), "producer or repeat inherited waits")
        else:
            require(w["joined"] == w["notified"] and w["recheck_misses"] == int(recovery)
                    and (lead or w["joined"] > 0) and not w["expired"],
                    "missing reuse or unexpected fallback")
    require(len(owners) == count, "reused attempt ID")
    require(str(UUID(bytes=journal[0][2])) == samples[0]["attempt_id"]
            and type(live) is list and len(live) == 3
            and all(type(row) is list and len(row) == 2 and type(row[0]) is int
                    and row == [m["run"], m["attempt_id"]]
                    for row, m in zip(live, samples[1:4], strict=True)),
            "missing or unrelated live waiters")
    if recovery:
        # No follower can finish until its retry is released after the
        # producer terminal. A fifth, independent scan must start last.
        terminals = collect_terminals(journal[:8], offset=0, owners=owners, width=4)
        lead = samples[0]
        require(str(UUID(bytes=journal[4][2])) == lead["attempt_id"]
                and str(UUID(bytes=journal[8][2])) == samples[4]["attempt_id"],
                "early follower completion or unrelated warm repeat")
        check_failed_producer(terminals.pop(lead["attempt_id"]), lead, files)
        terminals.update(collect_terminals(journal[8:], offset=8, owners=owners, width=1))
        check_completed(terminals, receipts, samples[1:], sql, scale, rows, files+2, first_run=2)
        require(all(m["ranges"] > 2*files+2 for m in samples[1:4])
                and samples[4]["ranges"] == 2*files+2, "missing retry or cold repeat")
    else:
        check_overlapping(journal, receipts, samples, sql, scale, rows, files+2,
                          offset=0, owners=owners, width=4)
        # The producer alone fetched the first trailer, footer and column.
        lead = samples[0]
        require(lead["ranges"] - lead["open_ranges"] >= files + 2,
                "producer missing cold footer or column")
    return [m["whole"] + m["ranges"] for m in samples]


def traffic(phases, held, chunk, scale, files, gets, sizes, *, retry_writes=None):
    cold, probes, column, waiting, *rest = phases
    require(column == [held] and not waiting, "traffic while followers should be waiting")
    data, metadata = publication_keys(scale, files)
    recovery = retry_writes is not None
    if recovery:
        retries, after, warm = rest
        require(type(retry_writes) is int and retry_writes == 3 and retries == [held]*3,
                "missing exact blocked retries or full body writes")
        require(len(gets) == 5 and gets[0] == len(cold)+1 and gets[-1] == len(warm)
                and Counter(p for p, _, _ in warm) == Counter(data | metadata)
                and all(type(a) is type(b) is int and a == 0 and b > 0
                        and (p in metadata or b == 2048) for p, a, b in warm),
                "invalid warm revalidation")
        require(Counter(r for r in probes if r[0] in metadata)
                == Counter({r: 3 for r in warm if r[0] in metadata}),
                "metadata revalidation ranges changed")
        # Account for warm traffic separately from first reads and retries.
        phases = phases[:-1]
        after = retries + after
    else:
        after, = rest
        require(len(gets) == 4, "wrong healthy opening count")
    check_traffic([cold + column, probes, after], held, chunk, scale, files, gets[:4],
                  retry_phase="after" if recovery else None, followers=3)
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
        clients = 3 if recovery and path != held[0] else 4
        require(trailers >= 1 and trailers + transfers[path, 0, 2048] == clients,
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


def overlap(host, gate, stock, sql, want, phases, mode):
    ready = Barrier(3, timeout=10)

    def query(index):
        if 1 <= index <= 3:
            ready.wait()
        subject = "postgres" if index else "reader_peer"
        rc, data, _, _ = psql(stock, host.port, sql, 1800, user=subject)
        path = host.path / f"client-{index}.csv"
        path.write_bytes(data)
        require(rc == 0 and csv_rows(path)[1] == [[str(v) for v in want]],
                "missing or incorrect aggregate")

    with host.running() as child, ThreadPoolExecutor(max_workers=4) as pool:
        followers = []
        live = None
        elapsed = None

        def stage():
            nonlocal live
            require(gate.footer.wait(30), "missing cold footer")
            phases.append(gate.take_requests())
            followers.extend(pool.submit(query, i) for i in range(1, 4))
            require(gate.prefixes.wait(10), "missing three independent probes")
            phases.append(gate.take_requests())
            gate.finish_footer.set()
            require(gate.partial.wait(10), "missing held response")
            phases.append(gate.take_requests())
            gate.finish_prefixes.set()
            live = observe(child, host.path)
            phases.append(gate.take_requests())
            require(not phases[-1], "traffic before producer decision")

        try:
            if mode is None:
                producer = pool.submit(query, 0)
                stage()
            else:
                elapsed = interrupt(host, child, gate, sql, mode, after_send=stage)
                gate.blocked_retries()
                phases.append(gate.take_requests())
        finally:
            gate.finish_footer.set()
            gate.finish_prefixes.set()
            gate.release.set()
            gate.resume_retry.set()
        write_json(host.path / "waiting.json", live)
        if mode is None:
            producer.result()
        for client in followers:
            client.result()
        if mode is not None:
            phases.append(gate.take_requests())
            query(4)
    require(child.returncode == 0 and not gate.expired.is_set(), "failed host or expired barrier")
    phases.append(gate.take_requests())
    return live, elapsed


def run(root, output, binary, stock, scale, mode=None):
    require(mode in (None, "revoke", "cancel"), "unknown producer action")
    output = output.resolve()
    fresh(output)
    program = sha(binary)
    with origin(root, output, scale, gate_type=GroupGate) as gate:
        fixture, digest = freeze_fixture(output / f"layout-{scale}a/fixture.json", output)
        _, sql, want, _ = next(independent(root, fixture, scale))
        arm = output / "shared"
        fresh(arm)
        gate.arm_pair()
        if mode is not None:
            gate.pause_retry = True
            gate.complete = False
        host = GarageServer(root, arm, binary, scale, stock, output, digest,
                            fixture["layouts"][0], True, True, scan_coverage=True,
                            paired=True, coalesce=True, wait_group=True)
        with trace(arm, gate) as phases:
            live, elapsed = overlap(host, gate, stock, sql, want, phases, mode)
            gets = verify(events(arm / "attempts.db"), lines(host.receipts), lines(host.meters),
                          live, sql, scale, fixture["rows"], fixture["files"], recovery=mode is not None)
            write_json(arm / "file_sizes.json", gate.file_sizes)
            traffic(phases, gate.held, gate.chunks[gate.held[0]], scale, fixture["files"],
                    gets, gate.file_sizes,
                    retry_writes=gate.retry_writes if mode is not None else None)
            require(not gate.take_requests(), "late origin traffic")
    require(sha(binary) == program and sha(output / "fixture.json") == digest,
            "host or publication changed")
    result = dict(scale=scale, rows=fixture["rows"], program=program, fixture_sha256=digest,
                  followers=len(live), held=gate.held, gets=gets)
    if mode is not None:
        result.update(mode=mode, interruption_seconds=elapsed, retry_writes=gate.retry_writes)
    write_json(output / "verified.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "binary", "stock"):
        parser.add_argument(name, type=Path)
    parser.add_argument("scale", type=int, choices=(1, 10))
    parser.add_argument("--mode", choices=("cancel", "revoke"))
    run(**vars(parser.parse_args()))
