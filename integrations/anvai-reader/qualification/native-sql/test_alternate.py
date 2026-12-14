"""Independent direct SQL evidence has a separate, narrow scope."""

import unittest

from alternate import permitted, verify_answer
from derive_fee import FEE_SHA


class AlternateReference(unittest.TestCase):
    def test_only_predeclared_timeouts_with_a_checked_native_run(self):
        row = {
            "key": "pg103.001",
            "sql_sha256": FEE_SHA,
            "route": "native",
            "result": "independent_match",
            "metadata": "match",
            "references": {
                "postgres": {"result": "reference_timeout"},
                "independent": {"result": "match"},
            },
        }
        permitted(row)
        for key, value in [
            ("route", "fallback"),
            ("metadata", "different"),
            ("key", "pg103.085"),
            ("sql_sha256", "other"),
            ("references", {"postgres": {"result": "reference_error"}}),
        ]:
            with self.assertRaises(ValueError, msg=key):
                permitted({**row, key: value})

    def test_preserve_labels_order_duplicates_nulls_and_exact_strings(self):
        expected = (["id"], [["1"], [None], ["1"]])
        verify_answer(expected, expected)
        for actual in [
            (["n"], expected[1]),
            (["id"], [[None], ["1"], ["1"]]),
            (["id"], [["1"], [None]]),
            (["id"], [["1"], [""], ["1"]]),
            (["id"], [["1"], [None], ["1.0"]]),
        ]:
            with self.assertRaises(ValueError):
                verify_answer(expected, actual)
