"""Negative controls for an interrupted cold range and the subsequent full reads."""

import json
import unittest
from copy import deepcopy
from hashlib import sha256
from uuid import UUID

from active_miss import verify
from concurrent_proof import owner
from scan_proof import drained
from test_evidence import native


def counters(**values):
    zero = dict(joined=0, pending=0, notified=0, timed_out=0, abandoned=0,
                elapsed_us=0, expired=0, limited=0, recheck_hits=0, recheck_misses=0)
    return dict(zero, **values)


def evidence():
    journal, receipts, meters = [], [], []
    for run in range(1, 4):
        uid = UUID(int=run)
        peer = run == 1
        scope = owner("reader_peer" if peer else "postgres")
        start = json.dumps(dict(event="started", mode="select"))
        journal.append((2*run-1, scope, uid.bytes, 0, start, 1))
        if peer:
            end = dict(event="failed", stage="execution", reason="cancelled")
        else:
            binding = dict(bound=0, declined=0, unreported=0)
            event = native()["evidence"][0]
            event.update(attempt_id=str(uid), sql=sha256(b"query").hexdigest(),
                         scan_coverage=[dict(run=run, eof=drained(None, 49, 0))])
            event["receipt"].update(operators={"scan": 1}, scans=1, hinted_scans=0,
                                    filter_bindings=binding, peak_reserved=run)
            receipts.append(event)
            end = dict(event="converted", scans=1, rows=1, rows_read=3,
                       peak_reserved=run, filter_bindings=binding, elapsed_us=1)
        journal.append((2*run, scope, uid.bytes, 1, json.dumps(end), 2))
        meters.append(dict(run=run, attempt_id=str(uid), slot=int(peer), ok=not peer,
                           resolutions=1, grants=8 if peer else 11, open_us=5, hit=run-1,
                           fill=1, open_whole=13 if peer else 0, whole=13 if peer else 0,
                           open_ranges=2 if peer else 15, ranges=[5, 33, 28][run-1],
                           bad=0, range_4xx=0))
    return journal, receipts, meters


class ActiveMissTest(unittest.TestCase):
    def test_failed_range_is_not_a_completion(self):
        data = evidence()
        verify(*data, "query", 1, 3)
        for mutate in (
            lambda j, r, m: j.__setitem__(1, (*j[1][:4], j[3][4], 2)),
            lambda j, r, m: j.__setitem__(0, (1, j[2][1], *j[0][2:])),
            lambda j, r, m: j.__setitem__(1, (2, j[2][1], *j[1][2:])),
            lambda j, r, m: m[0].update(ok=True),
            lambda j, r, m: m[0].update(slot=True),
            lambda j, r, m: m[0].update(attempt_id=m[2]["attempt_id"]),
            lambda j, r, m: m[0].update(ranges=3),
            lambda j, r, m: m[0].update(ranges=4),
            lambda j, r, m: m[0].update(grants=7),
            lambda j, r, m: m[0].update(bad=1),
            lambda j, r, m: m[0].update(grants=0),
            lambda j, r, m: m[1].update(slot=1),
            lambda j, r, m: m[1].update(ranges=28),
            lambda j, r, m: m[2].update(ranges=29),
            lambda j, r, m: m[2].update(hit=1),
            lambda j, r, m: m[2].update(grants=9),
            lambda j, r, m: r.append(r[0]),
            lambda j, r, m: r[0].update(attempt_id=m[0]["attempt_id"]),
            lambda j, r, m: r[1].update(route="fallback"),
            lambda j, r, m: r[1].update(scan_coverage=[]),
        ):
            args = deepcopy(data)
            mutate(*args)
            with self.assertRaises(ValueError):
                verify(*args, "query", 1, 3)

    def test_refetch_requires_the_same_range_after_cancellation(self):
        from active_miss import check_requests

        prefix = "/published-inventory/scale-1a/"
        a, b = [prefix + f"data/{i:06d}.parquet" for i in range(2)]
        names = ["table.metadata.json", "list-001.avro", "m-001-000000.avro",
                 "m-001-000001.avro"]
        metadata = [(prefix + "metadata/" + name, 0, 2048) for name in names]
        held = (a, 4096, 8192)
        warm = metadata + [(a, 0, 2048), (b, 0, 2048)]
        phases = [metadata + [held], warm + [held], warm]
        meters = [dict(whole=0, ranges=len(phase)) for phase in phases]
        check_requests(phases, held, meters, 1, 2, (4096, 8200))
        with self.assertRaises(ValueError):
            check_requests(phases, held, meters, 1, 2, (4096, 8191))
        for phase, index, replacement in [
            (0, 0, held), (1, -1, (a, 4096, 8193)), (1, -1, (b, 4096, 8192)),
            (2, -1, (a, 0, 2048)), (2, -1, (b, 1, 2048)), (2, 0, metadata[1]),
        ]:
            bad = deepcopy(phases)
            bad[phase][index] = replacement
            with self.assertRaises(ValueError):
                check_requests(bad, held, meters, 1, 2, (4096, 8200))
        meters[1]["ranges"] -= 1
        meters[2]["ranges"] += 1
        with self.assertRaises(ValueError):
            check_requests(phases, held, meters, 1, 2, (4096, 8200))

    def test_origin_serves_only_registered_conditional_ranges_and_truncates_once(self):
        import tempfile
        from http.client import HTTPConnection, IncompleteRead
        from http.server import ThreadingHTTPServer
        from pathlib import Path
        from threading import Thread

        from active_origin import RangeGate, handler, identity

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "one.parquet"
            path.write_bytes(b"abcdefgh")
            gate = RangeGate({"/one.parquet": (2, 8)})
            self.assertFalse(gate.claim("/one.parquet", 8, 16))  # trailer
            self.assertFalse(gate.claim("/one.parquet", 0, 4))  # crosses boundary
            self.assertFalse(gate.claim("/one.parquet", 4, 9))
            gate.take_requests()
            objects = {"/one.parquet": (path, '"test"', identity(path.stat()))}
            with ThreadingHTTPServer(("127.0.0.1", 0), handler(objects, gate)) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()

                def request(url, tag, span="bytes=2-7"):
                    client = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                    self.addCleanup(client.close)
                    client.request("GET", url, headers={"If-Match": tag, "Range": span})
                    return client.getresponse()

                try:
                    for url, tag, error in [("/not-published", '"test"', 404),
                                            ("/one.parquet", '"wrong"', 412)]:
                        with request(url, tag) as response:
                            self.assertEqual(response.status, error)
                            response.read()
                    self.assertEqual(gate.get_count, 2)
                    self.assertFalse(gate.partial.is_set())
                    with request("/one.parquet", '"test"') as response:
                        self.assertEqual(response.status, 206)
                        self.assertTrue(gate.partial.wait(5))
                        gate.release.set()
                        with self.assertRaises(IncompleteRead) as failure:
                            response.read()
                        self.assertEqual(failure.exception.partial, b"cde")
                    self.assertEqual(gate.take_requests(), [gate.held])
                    with request("/one.parquet", '"test"') as response:
                        self.assertEqual(response.read(), b"cdefgh")
                    self.assertEqual(gate.take_requests(), [gate.held])
                    for _ in range(2):
                        gate.arm_pair()
                        self.assertFalse(gate.probed.is_set() or gate.release.is_set())
                        with request("/one.parquet", '"test"') as response:
                            self.assertTrue(gate.partial.wait(5))
                            self.assertEqual(response.read(3), b"cde")
                            with request("/one.parquet", '"wrong"', "bytes=0-1") as denied:
                                self.assertEqual(denied.status, 412)
                                denied.read()
                            self.assertFalse(gate.probed.is_set())
                            with request("/one.parquet", '"test"', "bytes=0-1") as probe:
                                self.assertEqual(probe.read(), b"ab")
                            self.assertTrue(gate.probed.is_set())
                            gate.release.set()
                            self.assertEqual(response.read(), b"fgh")
                        self.assertEqual(gate.take_requests(), [gate.held, ("/one.parquet", 0, 2)])
                finally:
                    gate.release.set()
                    server.shutdown()
                    thread.join()

    def test_shared_producer_loss_requires_real_overlap_and_owner_continuity(self):
        j, r, m = evidence()
        j[1], j[2] = (2, *j[2][1:]), (3, *j[1][1:])
        m[0]["hit"] = 1
        for sample in m:
            sample["range_waits"] = counters()
        m[1]["range_waits"] = counters(joined=1, notified=1, recheck_misses=1)
        verify(j, r, m, "query", 1, 3, overlap="probe")
        with self.assertRaises(ValueError):
            verify(*evidence(), "query", 1, 3, overlap="probe")
        with self.assertRaises(ValueError):
            verify(j, r, m, "query", 1, 3)
        for mutate in (
            lambda j, r, m: j.__setitem__(1, (2, j[0][1], *j[1][2:])),
            lambda j, r, m: j.__setitem__(2, (3, j[1][1], *j[2][2:])),
            lambda j, r, m: m[0].update(hit=0),
            lambda j, r, m: m[1].update(slot=1),
            lambda j, r, m: m[1].update(attempt_id=m[0]["attempt_id"]),
            lambda j, r, m: m[1].update(grants=1),
            lambda j, r, m: r[0].update(route="fallback"),
            lambda j, r, m: r[0].update(scan_coverage=[]),
            lambda j, r, m: r.append(r[0]),
        ):
            data = deepcopy((j, r, m))
            mutate(*data)
            with self.assertRaises(ValueError):
                verify(*data, "query", 1, 3, overlap="probe")

    def test_retry_requires_the_right_file_and_phase_and_a_warm_repeat(self):
        from active_miss import check_overlap

        prefix = "/published-inventory/scale-1a/"
        path = prefix + "data/000000.parquet"
        meta = [(prefix + "metadata/" + name, 0, 100) for name in
                ("table.metadata.json", "list-001.avro", "m-001-000000.avro")]
        held = (path, 3000, 11192)
        warm = meta + [(path, 0, 2048)]
        cold = meta + [(path, 19000, 19008), (path, 18000, 19000), held]
        rest = [(path, 11192, 12000)]
        meters = [dict(whole=0, ranges=n) for n in (6, 6, 4)]

        def check(phases, timing, counts=meters):
            check_overlap(phases, held, counts, 1, 1, (3000, 12000), timing)

        early = [cold, warm, [held] + rest, warm]
        late = [cold, warm + [held], rest, warm]
        for phases, timing, wrong in [(early, "probe", "retry"), (late, "retry", "probe")]:
            check(phases, timing)
            with self.assertRaises(ValueError):
                check(phases, wrong)
            for change in (
                lambda p: p[1].__setitem__(-1, (path, 0, 2047)),
                lambda p: p[2].__setitem__(-1, (path, 3000, 11193)),
                lambda p: p[2].__setitem__(-1, (path, 8000, 9000)),
                lambda p: p[3].__setitem__(-1, held),
                lambda p: p[3].__setitem__(-1, (path, 0, 1)),
                lambda p: p[1].__setitem__(0, p[1][1]),
                lambda p: p[1].append(p[2].pop()),
            ):
                altered = deepcopy(phases)
                change(altered)
                with self.assertRaises(ValueError):
                    check(altered, timing)
            with self.assertRaises(ValueError):
                check(phases, timing, [dict(whole=0, ranges=n) for n in (7, 5, 4)])

    def test_retry_barrier_is_independent_of_producer_release(self):
        from concurrent.futures import ThreadPoolExecutor
        from active_origin import RangeGate

        gate = RangeGate({"/file": (3000, 12000)})
        gate.pause_retry = True
        held = ("/file", 3000, 11192)
        self.assertTrue(gate.claim(*held))
        self.assertFalse(gate.claim("/file", 0, 2048))
        self.assertFalse(gate.claim("/file", 11192, 12000))
        self.assertFalse(gate.retry.is_set())
        with ThreadPoolExecutor(max_workers=1) as pool:
            retry = pool.submit(gate.claim, *held)
            try:
                self.assertTrue(gate.retry.wait(2))
                gate.release.set()
                self.assertFalse(retry.done())
                self.assertEqual(gate.take_requests().count(held), 2)
            finally:
                gate.resume_retry.set()
            self.assertFalse(retry.result(timeout=2))
        self.assertFalse(gate.expired.is_set())

    def test_survivor_must_read_every_file_even_when_totals_match(self):
        from active_miss import check_overlap
        from active_origin import publication_keys

        paths, keys = publication_keys(1, 2)
        a, b = sorted(paths)
        meta = [(key, 0, 100) for key in sorted(keys)]
        held = (a, 3000, 11192)
        first = meta + [(a, 19000, 19008), (a, 18000, 19000), held]
        probed = meta + [(a, 0, 2048)]
        warm = probed + [(b, 0, 2048)]
        meters = [dict(whole=0, ranges=n) for n in (7, 7, 6)]
        for timing in ("probe", "retry"):
            phases = [first, probed[:], [(b, 20000, 20008)], warm]
            if timing == "probe":
                phases[2].insert(0, held)
            else:
                phases[1].append(held)
            check_overlap(phases, held, meters, 1, 2, (3000, 12000), timing)
            phases[2][-1] = (a, 20000, 20008)
            with self.assertRaisesRegex(ValueError, "survivor file coverage"):
                check_overlap(phases, held, meters, 1, 2, (3000, 12000), timing)

    def test_failed_retry_body_write_cannot_certify_delivery(self):
        from io import BytesIO
        from unittest.mock import Mock
        from active_origin import RangeGate

        gate = RangeGate({"/file": (2, 8)})
        gate.pause_retry = True
        held = ("/file", 2, 8)
        self.assertTrue(gate.claim(*held))
        gate.resume_retry.set()
        self.assertFalse(gate.claim(*held))
        broken = Mock()
        broken.write.side_effect = BrokenPipeError
        with self.assertRaises(BrokenPipeError):
            gate.send_body(broken, held, b"cdefgh")
        self.assertFalse(gate.retry_sent.is_set())
        gate.send_body(BytesIO(), ("/file", 0, 2), b"ab")
        self.assertFalse(gate.retry_sent.is_set())
        gate.send_body(BytesIO(), held, b"cdefgh")
        self.assertTrue(gate.retry_sent.is_set())
