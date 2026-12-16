"""Correlate successful serial Garage reads, private conversions and request meters."""

from attempts import attempt_pairs, events
from evidence import lines, same_json
from report import require
from scan_proof import check_conversion, check_scans, drained

# The five aggregate queries have fixed source openings and one denied bind.
RUNS = {"cold": [1], "warm": [2], "selective": [3], "join": [4, 5], "restored": [6]}
COUNTERS = {"run", "grants", "resolutions", "open_us", "whole", "ranges",
            "open_whole", "open_ranges", "bad", "range_4xx", "hit", "fill"}


def match_scans(event, samples, key, scale, *, cold_window=False):
    """Require full drain on these controls. Meter lines can arrive in either order."""
    files, groups = {1: (13, 49), 10: (123, 490)}[scale]
    runs = RUNS[key]
    expected = (drained(None, groups, 0) if key in {"cold", "warm"}
                else drained((files, 1), 4, 3))
    check_runs(event, samples, runs, expected, cold_window=cold_window)


def check_runs(event, samples, runs, expected, *, cold_window=False):
    """Check a known set of runs in opening order against unordered meters."""
    require(same_json(event.get("scan_coverage"),
                      [{"run": run, "eof": expected} for run in runs]),
            "missing or unexpected reader observation")
    require(len(samples) == len(runs), "meter count drift")
    fields = COUNTERS | {"ok", "attempt_id"}
    if cold_window:
        fields.add("cold_manifest_window")
    for sample in samples:
        if cold_window:
            require(same_json(sample.get("cold_manifest_window"), {"slots": 4, "bytes": 1 << 20}),
                    "missing or wrong cold manifest policy")
        require(set(sample) == fields
                and all(type(sample[k]) is int and sample[k] >= 0 for k in COUNTERS)
                and sample["ok"] is True and sample["bad"] == sample["range_4xx"] == 0
                and sample["attempt_id"] == event["attempt_id"], "unrelated or invalid meter")
    require(sorted(m["run"] for m in samples) == runs, "meter run drift")
    coverage = [s["eof"] for s in event["scan_coverage"]]
    check_scans(dict(event, scan_coverage=coverage), [expected] * len(runs))
    if expected["filter"]:
        require(event["receipt"]["rows_read"] == 65536 * len(runs), "candidate count drift")


def check_arm(host, results):
    """Verify the complete private arm after shutdown, including the denied attempt."""
    require([r["key"] for r in results] == list(RUNS), "wrong statement sequence")
    check_serial(host, results)


def check_serial(host, results):
    """Both serial fixtures deny one bind immediately before the restored scan."""
    require([r["key"] for r in results] in (list(RUNS), list(RUNS)[2:]), "wrong probe sequence")
    receipts = [r["native"] for r in results]
    meters = [m for r in results for m in r["meters"]]
    require(same_json(lines(host.receipts), receipts)
            and same_json(lines(host.meters), meters), "late or altered evidence")
    modes = ["select"] * (len(results) - 1) + ["denied", "select"]
    pairs = attempt_pairs(events(host.path / "attempts.db"), [], modes)
    successes = []
    for identifier, mode, terminal in pairs:
        if mode == "denied":
            require(terminal == {"event": "failed", "stage": "binding", "reason": "denied"},
                    "missing denied bind")
        else:
            successes.append((identifier, terminal))
    for (identifier, terminal), receipt in zip(successes, receipts, strict=True):
        check_conversion(identifier, terminal, receipt, 1)
