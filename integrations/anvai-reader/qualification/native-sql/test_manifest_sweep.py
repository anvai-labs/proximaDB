"""The origin must corroborate each selective layout's scan meters."""
import unittest

from manifest_sweep import check_layouts, check_requests


class TestLayout(unittest.TestCase):
    def setUp(self):
        self.prefix = "/published-inventory/scale-1a/"
        self.data = self.prefix + "data/000000.parquet"
        self.lengths = {"table.metadata.json": 4000, "list-002.avro": 3000,
                        "m-002-000000.avro": 5000, "m-002-000004.avro": 6000}
        self.meta = [(self.prefix + "metadata/" + k, 0, v) for k, v in self.lengths.items()]
        self.probes = self.meta[:2] + [(p, 0, 2048) for p, _, _ in self.meta[2:]]
        self.cold = [(self.data, 19992, 20000), (self.data, 19000, 19992),
                     (self.data, 3000, 9000), (self.data, 9000, 12000)]
        self.warm = [(self.data, 0, 2048)]

    def verify(self, requests, run=1, scans=1, reads=None):
        return check_requests(requests, self.prefix, self.lengths, 20000, 992, (3000, 12000),
                              run, scans, len(requests) if reads is None else reads)

    def test_each_source_has_its_own_metadata_and_file_reads(self):
        self.assertEqual(self.verify(self.meta + self.cold), (4, 18000, 4, 10000))
        self.assertEqual(self.verify(self.probes * 2 + self.warm * 2, 2, 2),
                         (8, 22192, 2, 4096))
        for requests in (self.probes + self.warm, self.probes * 2 + self.warm,
                         self.probes * 2 + self.warm + self.cold[2:3]):
            with self.assertRaises(ValueError):
                self.verify(requests, 2, 2)

    def test_each_warm_read_follows_a_complete_validation_set(self):
        self.verify(self.probes + self.warm + self.probes + self.warm, 2, 2)
        self.verify(self.probes * 2 + self.warm * 2, 2, 2)
        for trace in (self.warm + self.probes,
                      self.probes + self.warm * 2 + self.probes,
                      self.probes[:-1] * 2 + self.warm + self.probes[-1:] * 2 + self.warm):
            with self.assertRaises(ValueError):
                self.verify(trace, 4, trace.count(self.warm[0]))

    def test_wrong_child_pin_or_duplicate_cannot_replace_a_validation(self):
        for probe in (self.probes[2], self.meta[3],
                      (self.probes[3][0].replace("002-", "003-"), 0, 2048),
                      (self.probes[3][0], 1, 2049)):
            with self.subTest(probe=probe), self.assertRaises(ValueError):
                self.verify(self.probes[:-1] + [probe] + self.warm, 4)
        with self.assertRaises(ValueError):
            self.verify(self.probes + self.warm, 4, reads=6)

    def test_missing_or_unrelated_data_and_short_reads_are_rejected(self):
        for replacement in ((self.data, 9001, 12000), (self.data, 8999, 12000),
                            (self.data, 9000, 20001), (self.data, 9000, 9000),
                            (self.data.replace("000000", "000001"), 9000, 12000),
                            self.cold[2], (self.data, 9000, 12000.0)):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                self.verify(self.meta + self.cold[:-1] + [replacement])
        for reads in (self.cold[1:], self.cold[:-1], self.cold + self.cold[-1:]):
            with self.assertRaises(ValueError):
                self.verify(self.meta + reads)

    def test_footer_length_is_checked_against_the_file(self):
        for offset in (18999, 19001):
            changed = [self.cold[0], (self.data, offset, 19992), *self.cold[2:]]
            with self.assertRaises(ValueError):
                self.verify(self.meta + changed)

    def test_full_publisher_matrix_and_distinct_snapshots_are_required(self):
        layouts = [dict(pin=i, width=w, manifests=(13+w-1)//w, list_sha256=str(i)*64)
                   for i, w in enumerate([1, 4, 13], 1)]
        check_layouts(1, 13, layouts)
        for change in (dict(width=3), dict(pin=1), dict(manifests=3), dict(pin=2.0),
                       dict(list_sha256="1"*64)):
            with self.assertRaises(ValueError):
                check_layouts(1, 13, [layouts[0], dict(layouts[1], **change), layouts[2]])
        with self.assertRaises(ValueError):
            check_layouts(1, 13, layouts[::2])
        with self.assertRaises(ValueError):
            check_layouts(10, 13, layouts)
