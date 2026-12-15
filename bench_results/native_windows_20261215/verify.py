"""Reconcile process-wide reader counters with serial PGWire attempts."""
import csv
import re
from pathlib import Path

COUNTERS = ("whole", "range", "stream", "whole_bytes", "range_bytes", "stream_bytes")
DELIVERY = ("memory_bytes", "disk_bytes", "handle_bytes")
MODES = ("Off", "Auto", "On", "Budgeted")
ROWS = {1: 2_880_404, 10: 28_800_991}
CLIENTS = ("client1", "client2")
COLUMNS = (
    "sf columns mode query scans eof rows gets admission_gets whole range stream whole_bytes "
    "range_bytes stream_bytes origin_bytes admission_bytes memory_bytes arrow_bytes peak_reserved "
    "examined pruned considered selected rss_kib hwm_kib elapsed_ns overlap_ns answer"
).split()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def natural(value):
    require(type(value) is int and value >= 0, "invalid counter")
    return value


def size(counters):
    return sum(counters.get(k, 0) for k in COUNTERS[3:])


def reconcile(attempt, runs, meters, samples, previous):
    """Use the last process snapshot, even when sibling reads overlap."""
    require(attempt and len(runs) in (1, 2) and len(set(runs)) == len(runs), "runs")
    for rows in (meters, samples):
        require(sorted(natural(r["run"]) for r in rows) == sorted(runs), "run drift")
    for m in meters:
        require(m["attempt_id"] == attempt and natural(m["bad"]) == 0, "attempt")
    # Every counter is monotone. A later-finishing reader may log first.
    current = {k: max(natural(x[k]) for x in samples) for k in COUNTERS + DELIVERY}
    for x in samples:
        for k in COUNTERS + DELIVERY:
            natural(x[k] - previous.get(k, 0))
    require(any(all(x[k] == current[k] for k in COUNTERS + DELIVERY) for x in samples),
            "incomparable process snapshots")
    delta = {k: current[k] - previous.get(k, 0) for k in COUNTERS + DELIVERY}
    require(delta["whole"] == sum(natural(m["whole"]) for m in meters)
            and delta["stream"] == 2 * len(runs)
            and delta["range"] + delta["stream"] == sum(natural(m["ranges"]) for m in meters),
            "process and S3 meter disagree")
    metadata = None
    if len(samples) == 1:
        metadata = natural(samples[0]["admission"]) - size(previous)
        require(0 < metadata < size(delta), "admission outside statement")
    return current, metadata


def cases(columns, mode):
    yield from ("cold", "warm", "short", "filtered")
    if mode == "Budgeted":
        yield from ("packed", "repeat")
    if columns == 1:
        yield from ("selective", "join", "restored")
        if mode != "On":
            yield from CLIENTS


def metadata_reads(sf, query):
    return 3 if query in ("packed", "repeat") else {1: 15, 10: 125}[sf]


def is_cold(query):
    return query in ("cold", "short", "filtered", "packed", *CLIENTS)


def geometry(sf, query, scans):
    """Totals across scans. None means that no observation is available."""
    if query == "short":
        return None, None, None, None
    if query in ("filtered", "selective", "join", "restored", "packed", "repeat"):
        return 4 * scans, 3 * scans, {1: 13, 10: 123}[sf] * scans, scans
    return {1: 49, 10: 490}[sf], 0, None, None


def load():
    with Path(__file__).with_name("measurements.csv").open(newline="") as file:
        reader = csv.DictReader(file)
        require(reader.fieldnames == COLUMNS, "columns")
        result = []
        for row in reader:
            require(set(row) == set(COLUMNS), "unexpected field")
            for key in COLUMNS:
                if key not in ("mode", "query", "answer"):
                    row[key] = None if row[key] == "" else int(row[key])
            result.append(row)
        return result


def audit(rows):
    expected = {(sf, n, mode, q) for sf in ROWS for n in (1, 6)
                for mode in MODES for q in cases(n, mode)}
    answers = {}
    deliveries = {}
    overlap = {}
    for r in rows:
        sf, n, mode, q = (r[k] for k in COLUMNS[:4])
        key = sf, n, mode, q
        require(key in expected, f"extra or duplicated {key}")
        expected.remove(key)
        for k in COLUMNS[4:-1]:
            if k not in {"admission_bytes", "examined", "pruned", "considered", "selected"}:
                natural(r[k])
        observed = tuple(r[k] for k in ("examined", "pruned", "considered", "selected"))
        require(observed == geometry(sf, q, r["scans"]), "scan observations")
        require(r["scans"] == 1 + (q == "join") and r["eof"] == (q != "short"), "drain")
        count = 1024 if q == "short" else 65536 * r["scans"] if q in (
            "selective", "join", "restored", "filtered", "packed", "repeat") else ROWS[sf]
        require(r["rows"] == count, "rows")
        metadata = metadata_reads(sf, q)
        require(r["gets"] > r["admission_gets"] == metadata * r["scans"], "admission GETs")
        cold = is_cold(q)
        require(r["whole"] == (metadata - 2 if cold else 0), "manifest retrieval")
        require(r["gets"] == sum(r[k] for k in COUNTERS[:3]) and r["range"] > 0
                and r["stream"] == 2 * r["scans"], "GETs")
        require(r["origin_bytes"] == size(r) and r["range_bytes"] and r["stream_bytes"]
                and bool(r["whole_bytes"]) == bool(r["whole"]), "response bytes")
        # The frozen fixture validates each retained manifest and file
        # with one 2048-byte range. Cold manifests use whole GETs.
        expected_bytes = r["stream_bytes"] + r["whole_bytes"]
        if not cold:
            selected = r["selected"] or {1: 13, 10: 123}[sf]
            require(r["gets"] == r["admission_gets"] + selected
                    and r["range_bytes"] == 2048 * r["range"], "warm validation")
            expected_bytes += 2048 * (metadata - 2)
        if q == "join":
            require(r["admission_bytes"] is None, "ambiguous join admission")
        else:
            require(0 < r["admission_bytes"] == expected_bytes < size(r), "admission size")
        require(r["hwm_kib"] >= r["rss_kib"] > 0 and r["peak_reserved"] > 0
                and r["arrow_bytes"] > 0 and r["elapsed_ns"] > 0, "resource observations")
        deliveries[key] = r["memory_bytes"], r["range_bytes"]
        if q in CLIENTS:
            ns = r["overlap_ns"]
            require(0 < ns <= r["elapsed_ns"] and ns == overlap.setdefault(key[:3], ns),
                    "client overlap")
        else:
            require(r["overlap_ns"] == 0, "unexpected overlap")
        digest = r["answer"]
        require(re.fullmatch("[0-9a-f]{64}", digest), "digest")
        if q != "short":
            group = sf, n, "cold" if q in CLIENTS else "filtered" if q == "packed" else q
            require(digest == answers.setdefault(group, digest), "answers disagree")
    require(not expected, f"missing {expected}")
    for (sf, n, mode, q), (hits, _) in deliveries.items():
        if q in ("warm", "repeat"):
            before = "cold" if q == "warm" else "packed"
            require(hits == sum(deliveries[sf, n, mode, before]), "cache delivery drift")


if __name__ == "__main__":
    records = load()
    audit(records)
    print(f"Verified {len(records)} statements including "
          f"{sum(not r['eof'] for r in records)} early stops")
