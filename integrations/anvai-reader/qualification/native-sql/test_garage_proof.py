"""Join Garage observations by attempt and run, never by delivery order."""

import copy
import unittest
from uuid import UUID

from garage_proof import match_scans
from scan_proof import drained
from test_evidence import native


class GarageProofTest(unittest.TestCase):
    def setUp(self):
        self.event = native()["evidence"][0]
        owner = str(UUID(int=10))
        self.event["receipt"].update(
            hinted_scans=2, rows_read=131072,
            filter_bindings={"bound": 2, "declined": 0, "unreported": 0})
        self.event.update(attempt_id=owner, scan_coverage=[
            {"run": i, "eof": drained((13, 1), 4, 3)} for i in (4, 5)])
        self.samples = [dict(run=i, attempt_id=owner, ok=True, grants=4, resolutions=1,
                             open_us=10, open_whole=0, open_ranges=3, whole=0, ranges=4,
                             bad=0, range_4xx=0, hit=i-1, fill=1) for i in (5, 4)]

    def test_window_requires_exact_policy_evidence_on_every_open(self):
        policy = {"slots": 4, "bytes": 1 << 20}
        window = [dict(s, cold_manifest_window=policy) for s in self.samples]
        match_scans(self.event, window, "join", 1, cold_window=True)
        with self.assertRaises(ValueError):
            match_scans(self.event, window, "join", 1)
        for value in [None, True, {"slots": 4}, dict(policy, slots=4.0),
                      dict(policy, bytes=0), dict(policy, extra=True)]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                match_scans(self.event, [window[0], dict(window[1], cold_manifest_window=value)],
                            "join", 1, cold_window=True)
        with self.assertRaises(ValueError):
            match_scans(self.event, [window[0], self.samples[1]], "join", 1, cold_window=True)

    def test_join_accepts_reordered_meters_but_not_foreign_or_reused_ids(self):
        match_scans(self.event, self.samples, "join", 1)
        for field, value in (("attempt_id", str(UUID(int=20))), ("run", 4),
                             ("run", 5.0), ("range_4xx", 1), ("ranges", True)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                match_scans(self.event, [dict(self.samples[0], **{field: value}),
                                         self.samples[1]], "join", 1)

    def test_no_credit_for_partial_cross_scale_or_false_pruning(self):
        for change in ({"run": 5}, {"run": 4.0}, {"eof": None},
                       {"eof": drained((123, 1), 4, 3)}, {"eof": drained((13, 1), 4, 2)}):
            event = copy.deepcopy(self.event)
            event["scan_coverage"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                match_scans(event, self.samples, "join", 1)
        self.event["receipt"]["rows_read"] = 65536
        with self.assertRaises(ValueError):
            match_scans(self.event, self.samples, "join", 1)

    def test_shutdown_rechecks_denial_owner_and_complete_logs(self):
        from types import SimpleNamespace
        from pathlib import Path
        from unittest.mock import patch
        import json

        from garage_proof import RUNS, check_arm

        host = SimpleNamespace(path=Path("."), receipts="receipts", meters="meters")
        results, data = [], []
        for i, key in enumerate(["cold", "warm", "selective", "join", "denial", "restored"]):
            uid = UUID(int=i+1)
            if key == "denial":
                terminal = {"event": "failed", "stage": "binding", "reason": "denied"}
            else:
                event = copy.deepcopy(self.event)
                runs = RUNS[key]
                full = key in ("cold", "warm")
                bound = 0 if full else len(runs)
                event["attempt_id"] = str(uid)
                event["receipt"].update(scans=len(runs), hinted_scans=bound,
                                        rows_read=2880404 if full else 65536 * len(runs),
                                        operators={"scan": len(runs)},
                                        filter_bindings={"bound": bound, "declined": 0,
                                                         "unreported": 0})
                eof = drained(None, 49, 0) if full else drained((13, 1), 4, 3)
                event["scan_coverage"] = [{"run": k, "eof": eof} for k in runs]
                meters = [dict(self.samples[0], run=k, attempt_id=str(uid), hit=k-1,
                               whole=int(k == 1), open_whole=int(k == 1),
                               open_ranges=2 if k == 1 else 3,
                               ranges=209 if k == 1 else (16 if full else 4)) for k in runs]
                match_scans(event, meters, key, 1)
                results.append({"key": key, "native": event, "meters": meters})
                terminal = {k: event["receipt"][k] for k in (
                    "scans", "rows_read", "peak_reserved", "filter_bindings")}
                terminal.update(event="converted", rows=1, elapsed_us=17)
            for step, record in enumerate(({"event": "started", "mode": "select"}, terminal)):
                data.append((len(data)+1, b"x"*32, uid.bytes, step, json.dumps(record), 10))

        logs = copy.deepcopy({"receipts": [r["native"] for r in results],
                              "meters": [m for r in results for m in r["meters"]]})
        with patch("garage_proof.events", return_value=data), patch(
                "garage_proof.lines", side_effect=logs.__getitem__):
            check_arm(host, results)
            for record, field in ((logs["meters"][3], "run"),
                                  (logs["receipts"][1]["receipt"], "rows_read")):
                record[field] += 1
                with self.assertRaisesRegex(ValueError, "late or altered evidence"):
                    check_arm(host, results)
                record[field] -= 1
            logs["meters"].append(logs["meters"][0])
            with self.assertRaises(ValueError):
                check_arm(host, results)
            logs["meters"].pop()
            denial = data[8:10]
            for i in (8, 9):
                data[i] = (data[i][0], b"y"*32, *data[i][2:])
            with self.assertRaises(ValueError):
                check_arm(host, results)
            data[8:10] = denial
            data[9] = (*data[9][:4], data[9][4].replace("denied", "other"), 10)
            with self.assertRaises(ValueError):
                check_arm(host, results)
