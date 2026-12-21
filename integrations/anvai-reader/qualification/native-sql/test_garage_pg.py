"""No cache hit qualifies without a fresh, independent scan meter."""

import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

from garage_pg import freeze_fixture, validate_data, validate_meters, validate_mismatch
from garage_publish import upload_once


class TestMeter(unittest.TestCase):
    def test_warm_matrix_sets_an_explicit_inventory_lifetime(self):
        from garage_pg import GarageServer
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp, patch("runner.reserve_ports", return_value=[1]):
            root = Path(tmp)
            uri = "s3://published-inventory/scale-1a"
            raw = json.dumps(dict(root=uri, metadata=uri + "/metadata/table.metadata.json",
                                  files=1, data_validators={"one": "tag"})).encode()
            (root / "fixture.json").write_bytes(raw)
            arm = root / "warm"
            arm.mkdir()
            host = GarageServer(root, arm, root, 1, root, root, sha256(raw).hexdigest(),
                                {"pin": 1}, True, True)
            self.assertEqual(json.loads(host.pins.read_text())["inventory_ttl_ms"], 60_000)

    def test_window_comparison_is_complete_and_coverage_bound(self):
        from garage_pg import trial_settings

        for smoke, coverage in [(True, True), (False, False)]:
            with self.assertRaises(ValueError):
                trial_settings(True, smoke, coverage)
        self.assertEqual(trial_settings(True, False, True),
                         [(True, True, enabled) for enabled in [False, True, True, False]])
        self.assertEqual(trial_settings(False, False, False),
                         [(True, True, False), (False, True, False),
                          (True, False, False), (False, False, False)])

    def test_window_rejects_changed_work_and_ignores_runtime(self):
        from garage_pg import comparable

        event = {"receipt": {"rows_read": 100}, "scan_coverage": [{"run": 1}]}
        row = dict(key="cold", pin=1, csv="abc", list_sha256="list", fixture_sha256="same",
                   metadata_requests=5, data_requests=8, native=event, seconds=1.0,
                   meters=[dict(run=1, grants=11)])
        reference = comparable([row])
        windows = comparable([row], compare_read_windows=True)
        self.assertEqual(windows, comparable([dict(row, data_requests=3)], compare_read_windows=True))
        for diff in [dict(metadata_requests=4), dict(csv="other"), dict(pin=2),
                     dict(meters=[dict(run=1, grants=13)])]:
            self.assertNotEqual(windows, comparable([dict(row, **diff)], compare_read_windows=True))
        self.assertEqual(reference, comparable([dict(row, seconds=2.0)]))
        for change in [dict(pin=2), dict(csv="other"), dict(key="warm"),
                       dict(fixture_sha256="changed"), dict(list_sha256="different"),
                       dict(data_requests=9, metadata_requests=4),
                       dict(native=dict(event, scan_coverage=[])),
                       dict(native=dict(event, receipt={"rows_read": 0}))]:
            with self.subTest(change=change):
                self.assertNotEqual(reference, comparable([dict(row, **change)]))

    def test_only_publication_responses_can_supply_the_file_validators(self):
        class Publisher:
            result = {}
            writes = 0

            def put_object(self, *, Bucket, Key, Body, IfNoneMatch):
                self.writes += 1
                self.params = (Bucket, Key, Body.read(), IfNoneMatch)
                return self.result

        client = Publisher()
        tags = {}
        bucket = "published-inventory"
        key = "scale-1a/data/000000.parquet"
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "file"
            source.write_bytes(b"input")
            for response in [{}, {"ETag": "*"}, {"ETag": 'W/"bad"'}]:
                client.result = response
                with self.assertRaises(ValueError):
                    upload_once(client, tags, bucket, key, source)
                self.assertFalse(tags)
            tag = '"' + "f" * 32 + '"'
            client.result = {"ETag": tag}
            upload_once(client, tags, bucket, key, source)
            self.assertEqual(client.params, (bucket, key, b"input", "*"))
            self.assertEqual(tags, {"s3://" + bucket + "/" + key: tag})
            with self.assertRaises(ValueError):
                upload_once(client, tags, bucket, key, source)
            self.assertEqual(client.writes, 4)
            full = {str(i): tag for i in range(256)}
            with self.assertRaises(ValueError):
                upload_once(client, full, bucket, key, source)
            self.assertEqual(client.writes, 4)

    def test_publication_is_fixed_before_starting_any_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "input.json"
            pin = {"pin": 1, "manifests": 5, "list_sha256": "1" * 64}
            packed = {"pin": 2, "manifests": 1, "list_sha256": "2" * 64}
            data = {
                "files": 5,
                "layouts": [pin, packed],
                "data_validators": {str(i): "tag" for i in range(5)},
            }
            raw = json.dumps(data).encode()
            path.write_bytes(raw)
            fixture, digest = freeze_fixture(path, root)
            path.write_text("{}")
            self.assertEqual(fixture, data)
            self.assertEqual(digest, sha256(raw).hexdigest())
            self.assertEqual((root / "fixture.json").read_bytes(), raw)
            path.write_text(json.dumps({**data, "layouts": [pin, pin]}))
            with self.assertRaises(ValueError):
                freeze_fixture(path, root)

    def test_freeze_rejects_ambiguous_or_oversized_input_before_any_arm(self):
        def publication(n):
            return json.dumps(
                {
                    "files": n,
                    "layouts": [
                        {"pin": 1, "manifests": n, "list_sha256": "a" * 64},
                        {"pin": 2, "manifests": 1, "list_sha256": "b" * 64},
                    ],
                    "data_validators": {str(i): "tag" for i in range(n)},
                }
            ).encode()

        raw = publication(256).ljust(65536)
        small = publication(2)
        for bad in (
            raw + b" ",
            publication(257),
            small.replace(b'"0":', b'"0": "first", "0":'),
            small.replace(
                b'"data_validators":', b'"data_validators": {}, "data_validators":'
            ),
            small.replace(b'"1": "tag"', b'"0": "tag"'),
        ):
            with self.subTest(size=len(bad)), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                path = root / "publication.json"
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    freeze_fixture(path, root)
                self.assertFalse((root / "fixture.json").exists())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "publication.json"
            path.write_bytes(raw)
            self.assertEqual(freeze_fixture(path, root)[1], sha256(raw).hexdigest())

    def setUp(self):
        self.sample = {
            "ok": True,
            "run": 2,
            "grants": 2,
            "resolutions": 1,
            "whole": 0,
            "ranges": 4,
            "open_whole": 0,
            "open_ranges": 3,
            "open_us": 128,
            "bad": 0,
            "hit": 1,
            "fill": 1,
        }

    def test_reject_timeout_early_error_or_retry_as_mismatch_evidence(self):
        failed = dict(
            self.sample,
            run=1,
            ok=False,
            bad=1,
            range_4xx=1,
            ranges=3,
            whole=1,
            open_whole=1,
            open_ranges=2,
            hit=0,
            fill=0,
        )
        row = {"rc": 1, "evidence": [], "rows": 0, "columns": 0}
        with self.assertRaises(ValueError):
            validate_mismatch(row, [failed])
        failed["ranges"] = 2
        validate_mismatch(row, [failed])
        for k, v in (
            ("rc", 124),
            ("rc", 0),
            ("evidence", [{}]),
            ("rows", 1),
            ("columns", 1),
        ):
            with self.assertRaises(ValueError):
                validate_mismatch({**row, k: v}, [failed])
        for k, v in (
            ("ok", True),
            ("grants", 0),
            ("bad", 2),
            ("range_4xx", 0),
            ("ranges", 1),
        ):
            with self.assertRaises(ValueError):
                validate_mismatch(row, [{**failed, k: v}])
        for samples in ([], [failed, failed]):
            with self.assertRaises(ValueError):
                validate_mismatch(row, samples)

    def test_only_complete_fresh_attempts(self):
        validate_meters([self.sample], 1, 2, 3)
        for k, v in [
            ("run", 1),
            ("resolutions", 0),
            ("grants", 0),
            ("bad", 1),
            ("ok", False),
            ("grants", 1),
            ("ranges", 2),
            ("open_us", -1),
            ("open_ranges", 4),
            ("fill", 0),
            ("hit", 0),
        ]:
            with self.assertRaises(ValueError, msg=k):
                validate_meters([{**self.sample, k: v}], 1, 2, 3)
        for samples in [[], [self.sample, self.sample]]:
            with self.assertRaises(ValueError):
                validate_meters(samples, 1, 2, 3)

    def test_cold_and_uncached_cannot_claim_saved_requests(self):
        cold = {
            **self.sample,
            "run": 1,
            "hit": 0,
            "whole": 1,
            "open_whole": 1,
            "open_ranges": 2,
            "ranges": 4,
        }
        validate_meters([cold], 1, 1, 3)
        off = {**cold, "run": 2, "fill": 0}
        validate_meters([off], 1, 2, 3, False)
        with self.assertRaises(ValueError):
            validate_meters([off], 1, 2, 3, True)

    def test_data_reads_cannot_hide_a_missing_manifest_validation(self):
        warm = {**self.sample, "ranges": 120, "open_ranges": 2}
        with self.assertRaises(ValueError):
            validate_meters([warm], 1, 2, 3)
        with self.assertRaises(ValueError):
            validate_meters([{**warm, "open_whole": 1}], 1, 2, 3)
        with self.assertRaises(ValueError):
            validate_meters([{**self.sample, "ranges": 3}], 1, 2, 3)

    def test_warm_full_scan_requires_the_requested_cache_mode(self):
        hot = [{**self.sample, "ranges": 16}]
        remote = [{**self.sample, "ranges": 127}]
        validate_data("warm", hot, 13, True, 124)
        validate_data("warm", remote, 13, False, 124)
        for meters, enabled in [(hot, False), (remote, True)]:
            with self.assertRaises(ValueError):
                validate_data("warm", meters, 13, enabled, 124)
        with self.assertRaises(ValueError):
            validate_data("cold", hot, 13, True, None)
        with self.assertRaises(ValueError):
            validate_data("join", hot, 13, True, 124)

    def test_self_join_checks_two_meter_ids_without_assuming_order(self):
        warm = {**self.sample, "run": 3, "hit": 2}
        validate_meters([warm, self.sample], 2, 2, 3)
        with self.assertRaises(ValueError):
            validate_meters([warm, warm], 2, 2, 3)
        with self.assertRaises(ValueError):
            validate_meters([warm, {**self.sample, "hit": 0}], 2, 2, 3)


class TestReadWindows(unittest.TestCase):
    def test_comparison_requires_complete_isolated_trials(self):
        from garage_pg import trial_settings

        for cold, smoke, coverage in [(True, False, True), (False, True, True),
                                      (False, False, False)]:
            with self.assertRaises(ValueError):
                trial_settings(cold, smoke, coverage, True)
        self.assertEqual(trial_settings(False, False, True, True), [(True, True, False)] * 5)

    def test_process_totals_are_differenced_once_even_for_reordered_siblings(self):
        from garage_pg import window_samples

        settings = dict(window_growth="budgeted", target_rows=8192)
        previous = dict(whole=1, range=5, stream=0, memory=0, disk=0, handle=0)
        end = dict(previous, range=12, disk=4)
        one = dict(run=1, read_settings=settings, process_bytes_at_finish=end)
        two = dict(one, run=2, process_bytes_at_finish=dict(previous, range=9))
        stripped, current, delta = window_samples([two, one], "budgeted", previous)
        self.assertEqual(stripped, [dict(run=2), dict(run=1)])
        self.assertEqual(current, end)
        self.assertEqual(delta, dict(whole=0, range=7, stream=0, memory=0, disk=4, handle=0))
        self.assertIn("read_settings", one)
        for bad in [dict(read_settings=dict(settings, window_growth="off")),
                    dict(read_settings=dict(settings, target_rows=1024)),
                    dict(process_bytes_at_finish={}), dict(process_bytes_at_finish=None),
                    *(dict(process_bytes_at_finish=dict(end, range=x)) for x in (True, 4, -1)),
                    dict(process_bytes_at_finish=dict(end, extra=3))]:
            with self.assertRaises(ValueError):
                window_samples([one, dict(two, **bad)], "budgeted", previous)
        # A bool or a float at or above the previous total satisfies the
        # monotonic comparison; only the strict type check rejects it.
        base = dict(whole=1, range=0, stream=0, memory=0, disk=0, handle=0)
        for counts in [dict(base, range=True), dict(base, range=12.0),
                       dict(base, whole=1.0)]:
            with self.assertRaises(ValueError):
                window_samples([dict(run=1, read_settings=settings,
                                     process_bytes_at_finish=counts)], "budgeted", base)

    def test_sibling_snapshots_must_be_comparable(self):
        from garage_pg import BYTE_FIELDS, window_samples

        start = dict.fromkeys(BYTE_FIELDS, 0)
        samples = [dict(read_settings=dict(window_growth="on", target_rows=8192),
                        process_bytes_at_finish=dict(start, whole=a, range=b))
                   for a, b in [(5, 4), (4, 5)]]
        with self.assertRaises(ValueError):
            window_samples(samples, "on", start)

    def test_window_observations_require_grants_and_nonempty_bodies(self):
        from garage_pg import BYTE_FIELDS, check_window_work

        meter = dict(whole=2, ranges=4, grants=13)
        valid = dict(dict.fromkeys(BYTE_FIELDS, 0), whole=2, range=3, stream=1)
        check_window_work([meter], 8193, valid)
        for diff in [dict(whole=0), dict(range=0), dict(stream=0), dict(disk=1),
                     dict(handle=1), dict.fromkeys(BYTE_FIELDS, 0)]:
            with self.assertRaises(ValueError):
                check_window_work([meter], 8193, dict(valid, **diff))
        for grants in [2, 11, 14]:
            with self.assertRaises(ValueError):
                check_window_work([dict(meter, grants=grants)], 8193, valid)
        with self.assertRaises(ValueError):
            check_window_work([dict(meter, whole=0)], 8193, valid)


if __name__ == "__main__":
    unittest.main()
