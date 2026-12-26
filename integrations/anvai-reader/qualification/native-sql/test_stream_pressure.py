"""A refusal cannot conceal provider IO, a denied bind or an abandoned stream."""
import json
import unittest
from copy import deepcopy

from concurrent_proof import owner
from scan_proof import drained
from stream_pressure import verify
from test_concurrent_proof import samples


def trial():
    records, receipts, meters = samples(3)
    # Holder starts, contender starts and fails, holder drains, contender retries.
    records = [records[i] for i in (0, 1, 4, 5, 2, 3)]
    for i, row in enumerate(records):
        who = "reader_peer" if i in (0, 3) else "postgres"
        body = json.loads(row[4])
        if i == 2:
            body = dict(event="failed", reason="other", stage="execution")
        elif row[3]:
            r = receipts[0 if i == 3 else 2]
            r["receipt"]["filter_bindings"]["bound"] = 1
            r["receipt"].update(hinted_scans=1, rows_read=65536)
            body.update(rows_read=65536, filter_bindings=r["receipt"]["filter_bindings"])
            r["scan_coverage"][0]["eof"] = drained((13, 1), 4, 3)
        records[i] = (i+1, owner(who), row[2], row[3], json.dumps(body), 1)
    retry, failed, holder = meters
    for m in meters:
        m.update(slot=int(m is holder), pressure=dict(active=int(m is failed), batches=0,
                                                       bytes=0, refused=m is failed))
    holder.update(ranges=8, whole=4, open_whole=4)
    retry.update(ranges=7, open_ranges=6, hit=1)
    failed.update(ranges=0, open_ranges=0, grants=2, resolutions=0, open_us=0, hit=0, ok=False)
    return records, receipts[::2], [failed, holder, retry]


class TestPressure(unittest.TestCase):
    def test_only_a_real_refusal_followed_by_release_counts(self):
        def check(args):
            return verify(*args, "query", 1, 4)

        data = trial()
        self.assertEqual(check(data), [12, 0, 7])
        for mutate in (
            lambda j, r, m: j.reverse(),
            lambda j, r, m: j.__setitem__(2, (*j[2][:4], j[3][4], 1)),
            lambda j, r, m: j.__setitem__(1, (2, j[0][1], *j[1][2:])),
            lambda j, r, m: r.reverse(),
            lambda j, r, m: r.append(r[0]),
            lambda j, r, m: r[0].update(route="fallback"),
            lambda j, r, m: r[1].update(attempt_id=m[0]["attempt_id"]),
            lambda j, r, m: m.reverse(),
            lambda j, r, m: m[0].update(resolutions=1),
            lambda j, r, m: m[0].update(grants=0),
            lambda j, r, m: m[0].update(slot=1),
            lambda j, r, m: m[0].update(ok=True),
            lambda j, r, m: m[0].update(ranges=1),
            lambda j, r, m: m[0].update(bad=1),
            lambda j, r, m: m[0]["pressure"].update(active=0),
            lambda j, r, m: m[0]["pressure"].update(refused=1),
            lambda j, r, m: m[1]["pressure"].update(active=1),
            lambda j, r, m: m[1]["pressure"].update(bytes=8),
            lambda j, r, m: m[2]["pressure"].update(batches=1),
            lambda j, r, m: m[2].update(hit=0),
            lambda j, r, m: m[2].update(grants=1),
        ):
            args = deepcopy(data)
            mutate(*args)
            with self.subTest(line=mutate.__code__.co_firstlineno), self.assertRaises(ValueError):
                check(args)

    def test_hold_cannot_move_to_a_footer_or_a_later_request(self):
        from stream_pressure import check_hold

        first = ("data", 3000, 11192)
        before = [("table", 0, 3), ("list", 0, 8), ("child", 0, 4),
                  ("data", 20000, 20008), ("data", 18000, 20000), first]
        check_hold(before, first, "data", (3000, 16000), 3)
        for changed in (before[:-1], before + [first], before[:-1] + [("data", 3001, 11193)],
                        before[:-1] + [("data", 3000, 3150)]):
            with self.assertRaises(ValueError):
                check_hold(changed, changed[-1], "data", (3000, 16000), 3)


class TestSession(unittest.TestCase):
    def test_bound_the_first_result_and_the_drain(self):
        from unittest.mock import Mock, patch
        from stream_pressure import one_result

        for ready in ([True], [False, True]):
            conn = Mock(socket=10)
            conn.is_busy.side_effect = ready
            with patch("stream_pressure.select.select", return_value=([], [], [])):
                with self.assertRaisesRegex(ValueError, "deadline"):
                    one_result(conn, "query")
            self.assertEqual(conn.get_result.call_count, len(ready)-1)
        for replies in ([None], [object(), object()]):
            conn = Mock()
            conn.is_busy.return_value = False
            conn.get_result.side_effect = replies
            with self.assertRaises(ValueError):
                one_result(conn, "query")
        conn = Mock()
        conn.is_busy.return_value = False
        result = object()
        conn.get_result.side_effect = [result, None]
        self.assertIs(one_result(conn, "query"), result)

    def test_refusal_keeps_the_reader_diagnostic_private(self):
        from unittest.mock import Mock, patch
        from psycopg import pq
        from stream_pressure import refused

        fields = {pq.DiagnosticField.SQLSTATE: b"XX000",
                  pq.DiagnosticField.MESSAGE_PRIMARY: b"query execution failed"}
        result = Mock(status=pq.ExecStatus.FATAL_ERROR, ntuples=0, error_message=b"ERROR")
        result.error_field.side_effect = fields.get
        with patch("stream_pressure.one_result", return_value=result):
            self.assertEqual(refused(None, "query"), "XX000")
            for field in (pq.DiagnosticField.MESSAGE_PRIMARY, pq.DiagnosticField.MESSAGE_DETAIL,
                          pq.DiagnosticField.MESSAGE_HINT, pq.DiagnosticField.CONTEXT):
                with self.subTest(field=field), patch.dict(fields, {
                    field: b"Cause: recorded reader stream limit reached"
                }), self.assertRaisesRegex(ValueError, "private reader diagnostic"):
                    refused(None, "query")
