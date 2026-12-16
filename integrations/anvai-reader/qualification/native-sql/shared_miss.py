"""Compare two cold PGWire clients with and without validated range sharing."""
import argparse
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from active_origin import origin, publication_keys
from attempts import events
from concurrent_proof import check_overlapping, owner
from evidence import csv_rows, lines, sha
from garage_pg import GarageServer, freeze_fixture, independent
from report import require
from runner import fresh, psql, write_json

SUBJECTS = ("reader_peer", "postgres")


WAIT_FIELDS = {"joined", "pending", "notified", "timed_out", "abandoned", "elapsed_us",
               "expired", "limited", "recheck_hits", "recheck_misses"}


def take_waits(sample):
    """Only for the fixed fixture. Successful reads drain every admitted wait."""
    w = sample.pop("range_waits", None)
    require(type(w) is dict and set(w) == WAIT_FIELDS
            and all(type(n) is int and 0 <= n < 2**64 for n in w.values()),
            "missing or malformed range wait counters")
    require(w["pending"] == w["abandoned"] == w["limited"] == 0
            and w["joined"] == w["notified"] + w["timed_out"]
            and w["joined"] == w["recheck_hits"] + w["recheck_misses"]
            and (w["joined"] or not w["elapsed_us"]), "unbalanced range waits")
    return w


def verify(journal, receipts, meters, sql, scale, rows, files, *, shared=False):
    samples = sorted((dict(m) for m in meters), key=lambda m: m["run"])
    require(len(samples) == 2 and [j[1] for j in journal[:2]] == list(map(owner, SUBJECTS)),
            "wrong launch order")
    owners = {}
    waits = [take_waits(m) for m in samples] if shared else []
    for i, (meter, subject) in enumerate(zip(samples, SUBJECTS, strict=True)):
        slot = meter.pop("slot", None)
        require(type(slot) is int and slot == 1-i and meter["run"] == i+1
                and meter["open_whole"] == (0 if i else files)
                and meter["fill"] == meter["hit"] == 1, "wrong subject or inventory")
        owners[meter["attempt_id"]] = owner(subject)
    check_overlapping(journal, receipts, samples, sql, scale, rows, files+2, offset=0, owners=owners)
    if shared:
        require(waits[1]["recheck_hits"] > 0, "no follower reuse after waiting")
        # Each handle validates the file once before joining any reservation.
        # In a drained scan every missed recheck then issues its own GET.
        for meter, w in zip(samples, waits, strict=True):
            available = meter["ranges"] - meter["open_ranges"] - files
            require(w["recheck_misses"] <= available, "recheck misses exceed possible GETs")
    return [m["ranges"] + m["whole"] for m in samples]


def check_requests(phases, held, chunk, scale, files, shared, gets):
    check_traffic(phases, held, chunk, scale, files, gets,
                       retry_phase=None if shared else "blocked")


def check_traffic(phases, held, chunk, scale, files, gets, *, retry_phase, followers=1):
    """While the first transfer is blocked, new requests belong to the followers."""
    data, metadata = publication_keys(scale, files)
    first, blocked, after = phases
    path, start, stop = held
    require(path in data and 0 < chunk[0] <= start < stop <= chunk[1]
            and stop-start == 8192 and first and first[-1] == held, "wrong held column range")
    require(followers in (1, 3) and len(gets) == followers + 1, "wrong client count")
    for requests, count in ((first, 1), (blocked, followers)):
        require(Counter(p for p, _, _ in requests if p not in data)
                == Counter({p: count for p in metadata})
                and all(a == 0 and b > 0 for p, a, b in requests if p in metadata),
                "missing independent metadata reads")
    require(len(first) == len(metadata) + 3
            and all(p in metadata for p, _, _ in first[:len(metadata)]),
            "unexpected producer metadata order")
    probe = (path, 0, 2048)
    if followers == 1:
        require(len(blocked) > len(metadata) and blocked[len(metadata)] == probe
                and all(p in metadata for p, _, _ in blocked[:len(metadata)]),
                "missing initial follower probe")
    else:
        # Metadata requests can interleave. Only the independent prefix
        # probes can reach data before all three subscribers are observed.
        require(retry_phase in (None, "after")
                and [r for r in blocked if r[0] in data] == [probe] * followers,
                "unexpected traffic before release")
    trailer, footer = first[-3:-1]
    require(trailer[0] == footer[0] == path and trailer[2] - trailer[1] == 8
            and stop <= footer[1] < footer[2] == trailer[1], "missing cold footer")
    # A widened or split read can fetch the same bytes under different keys.
    require(retry_phase in (None, "blocked", "after"), "invalid retry phase")
    for name, phase in zip(("first", "blocked", "after"), phases, strict=True):
        expected = [held] if name == "first" else ([held]*followers if name == retry_phase else [])
        overlaps = [r for r in phase if r[0] == path and r[1] < stop and start < r[2]]
        require(overlaps == expected, "unexpected transfer of held bytes")
    require(all(p in data for p, _, _ in after) and len(first) <= gets[0]
            and len(blocked) <= sum(gets[1:]) and sum(map(len, phases)) == sum(gets),
            "unattributed origin traffic")


@contextmanager
def trace(arm, gate):
    phases = []
    verified = False
    try:
        yield phases
        verified = True
    finally:
        chunk = gate.chunks[gate.held[0]] if gate.held else None
        write_json(arm / "requests.json", dict(
            verified=verified, phases=phases, held=gate.held, chunk=chunk,
            **({"retry_sent": gate.retry_sent.is_set()} if gate.pause_retry else {}),
            unassigned=[] if verified else gate.take_requests(), expired=gate.expired.is_set(),
        ))


def overlap(host, gate, stock, sql, want, phases):
    def query(subject):
        status, data, _, _ = psql(stock, host.port, sql, 1800, user=subject)
        require(status == 0, "client failed")
        path = host.path / f"{subject}.csv"
        path.write_bytes(data)
        require(csv_rows(path)[1] == [[str(v) for v in want]], "wrong aggregate")

    with host.running(), ThreadPoolExecutor(max_workers=2) as pool:
        peer = pool.submit(query, SUBJECTS[0])
        try:
            require(gate.partial.wait(30), "missing cold range")
            phases.append(gate.take_requests())
            other = pool.submit(query, SUBJECTS[1])
            require(gate.probed.wait(10), "no independent file validation")
            # Same observation window in both arms. Scheduling or bounded
            # fallback can miss it. Never infer an internal wait from timing.
            time.sleep(0.1)
            phases.append(gate.take_requests())
        finally:
            gate.release.set()
        peer.result()
        other.result()
    require(not gate.expired.is_set(), "origin timed out")
    phases.append(gate.take_requests())


def run(root, output, binary, stock, scale):
    output = output.resolve()
    fresh(output)
    program = sha(binary)
    results = {}
    with origin(root, output, scale) as gate:
        fixture, digest = freeze_fixture(output / f"layout-{scale}a/fixture.json", output)
        _, sql, want, _ = next(independent(root, fixture, scale))
        for label, shared in (("probe", False), ("shared", True)):
            arm = output / label
            fresh(arm)
            gate.arm_pair()
            host = GarageServer(root, arm, binary, scale, stock, output, digest,
                                fixture["layouts"][0], True, True, scan_coverage=True,
                                paired=True, coalesce=shared)
            with trace(arm, gate) as phases:
                overlap(host, gate, stock, sql, want, phases)
                chunk = gate.chunks[gate.held[0]]
                gets = verify(events(arm / "attempts.db"), lines(host.receipts), lines(host.meters),
                              sql, scale, fixture["rows"], fixture["files"], shared=shared)
                check_requests(phases, gate.held, chunk, scale, fixture["files"], shared, gets)
            results[label] = dict(gets=gets, held=gate.held,
                                  held_gets=sum(phase.count(gate.held) for phase in phases))
        require(results["probe"]["held"] == results["shared"]["held"]
                and not gate.take_requests(), "different ranges or late traffic")
    require(program == sha(binary) and sha(output / "fixture.json") == digest,
            "program or publication changed")
    write_json(output / "verified.json", dict(scale=scale, rows=fixture["rows"], program=program,
                                             fixture_sha256=digest, arms=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "binary", "stock"):
        parser.add_argument(name, type=Path)
    parser.add_argument("scale", type=int, choices=(1, 10))
    run(**vars(parser.parse_args()))
