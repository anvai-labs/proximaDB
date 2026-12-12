"""Negative controls against a real, fully audited object-store replay."""

import csv
import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cloud_replay as replay
import cloud_report as report


class TestAudit(unittest.TestCase):
    def test_request_scope(self):
        log = "GET /pax-growth/f32-123.bin\nGET /pax-growth/?list-type=2\nGET /pax-growth/f32-1234.bin"
        replay.check_log(log, {123: (1, 512)}, "garage")
        with self.assertRaises(ValueError):
            replay.check_log(log, {123: (2, 512)}, "garage")

    def test_azurite_log_bytes(self):
        line = (
            '"GET /devstoreaccount1/pax-growth/payload-55/payload.pax HTTP/1.1" 206 76'
        )
        replay.check_log(line, {55: (1, 76)}, "azurite")
        for bad in (line.replace("206", "200"), line.replace("76", "0")):
            with self.assertRaises(ValueError):
                replay.check_log(bad, {55: (1, 76)}, "azurite")

    def test_fake_gcs_zero_log_bytes(self):
        line = r"\"GET /storage/v1/b/pax-growth/o/payload-55%2Fpayload.pax?alt=media HTTP/1.1\" 206 0\n"
        replay.check_log(line, {55: (1, 76)}, "fake-gcs")
        for bad in (
            line.replace("206", "200"),
            line.replace("206 0", "206 75"),
            line + "\n" + line,
        ):
            with self.assertRaises(ValueError):
                replay.check_log(bad, {55: (1, 76)}, "fake-gcs")

    def test_trial_order(self):
        self.assertEqual(sorted(replay.order_for(2)), sorted(report.LIMITS))
        self.assertEqual(replay.order_for(2), replay.order_for(1)[::-1])
        self.assertEqual(sorted(replay.order_for(3)), sorted(report.LIMITS))
        with self.assertRaises(ValueError):
            replay.order_for(4)


class TestReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(report.HERE / "cloud_raw.csv.gz", "rt") as f:
            cls.rows = list(csv.DictReader(f))

    def test_complete_matrix(self):
        self.assertEqual(report.validate(self.rows), 3 * 4 * 66435)

    def test_reject_stranded_exact_budget_before_reference_comparison(self):
        rows = [r.copy() for r in self.rows if r["backend"] == "garage"]
        for r in rows:
            if r["route"] == "exact" and r["cap"] == "1048576":
                r.update(gets="167", bytes="50520064")
        with self.assertRaisesRegex(ValueError, "inconsistent exact plan"):
            report.validate_backend(rows)

    def test_fail_incomplete_or_repeated_arm(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                report.validate(rows)

    def test_fail_width_mismatch(self):
        rows = [{**row, "inflight": "16"} for row in self.rows]
        with self.assertRaises(ValueError):
            report.validate(rows)

    def test_fail_backend_disagreement_with_equal_means(self):
        rows = [r.copy() for r in self.rows]
        for row in rows:
            if (
                row["backend"] == "azurite"
                and row["route"] == "ann"
                and row["cap"] == "1024"
            ):
                if row["sequence"] in ("2", "3"):
                    row["gets"] = str(
                        int(row["gets"]) + (1 if row["sequence"] == "2" else -1)
                    )
        with self.assertRaisesRegex(ValueError, "per-query GET count"):
            report.validate(rows)

    def test_fail_overspend_even_when_means_and_backends_match(self):
        rows = [r.copy() for r in self.rows]
        for row in rows:
            if row["route"] == "ann" and row["cap"] == "1024":
                if row["sequence"] in ("2", "3"):
                    self.assertEqual(int(row["bytes"]), 65536 + 1024)
                    delta = 512 if row["sequence"] == "2" else -512
                    row["bytes"] = str(int(row["bytes"]) + delta)
        with self.assertRaisesRegex(ValueError, "per-query growth"):
            report.validate(rows)

    def test_fail_bad_control(self):
        for route in ("cold", "full", "warm", "exact"):
            rows = [
                {**r, "bytes": "1"} if r["route"] == route else r for r in self.rows
            ]
            with self.assertRaises(ValueError):
                report.validate(rows)

    def test_fail_missing_reference(self):
        with patch.object(report, "read_reference", return_value=[]):
            with self.assertRaises(ValueError):
                report.validate(self.rows)

    def test_audit_failure_cannot_publish(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(replay, "audit", side_effect=ValueError("incomplete")),
        ):
            path = Path(tmp) / "counts.csv"
            with self.assertRaises(ValueError):
                replay.publish(path, "test", [], 16, 1, "garage", 0)
            self.assertFalse(path.exists())
