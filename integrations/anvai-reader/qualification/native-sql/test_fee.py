"""Independent checks for the timed-out fee variant of DS template 1."""
import unittest
from decimal import Decimal

from derive_fee import fee_answer, greater_than_threshold, catalog_answer


class FeeTest(unittest.TestCase):
    def test_catalog_threshold_uses_return_state_and_filters_current_state_last(self):
        tn = ("1", "Main", "Rd", None, "A", "B", "TN", "123", "US", Decimal("-6"), "x")
        ca = ("2", "Elm", "St", None, "A", "B", "CA", "456", "US", Decimal("-8"), "y")
        rows, proof = catalog_answer(
            [(1, 2001), (2, 2000)],
            [(10, *tn), (20, *ca)],
            [(1, 20, 1, Decimal("6")), (1, 20, 2, Decimal("5")),
             (1, 20, None, Decimal("0")), (1, 20, 3, None),
             (1, 10, 1, Decimal("8")), (1, 10, 2, Decimal("0")),
             (2, 20, 1, Decimal("5000"))],
            [(1, 10, "a", "Dr", "Sam", None), (2, 20, "b", "Ms", "Joy", "Li")],
        )
        self.assertEqual(rows, [("a","Dr","Sam",None,*tn,Decimal(v)) for v in ("6","8")])
        self.assertEqual(proof["nonnull_groups"], 5)

    def test_missing_return_state_cannot_satisfy_the_correlated_predicate(self):
        addr = ("1", "Main", "St", None, "A", "B", "TN", "123", "US", Decimal("-6"), "x")
        missing = (*addr[:6],None,*addr[7:])
        rows, _ = catalog_answer(
            [(1, 2001)], [(1,*addr),(2,*missing)],
            [(1,2,7,Decimal("20")), (1,2,8,Decimal("1"))],
            [(7,1,"id","Mx","Robin","K")],
        )
        self.assertEqual(rows, [])

    def test_null_customer_is_still_in_the_store_average(self):
        # Customer A totals 6, and B totals 5. A is below 1.2 times 5.5.
        # The zero belonging to a NULL customer lowers that threshold to 4.4.
        # All-null fee groups do not participate. Each store remains separate.
        result, evidence = fee_answer(
            [(1, 2000), (2, 1999)],
            [(1, "TN"), (2, "AK"), (3, "TN")],
            [(1, 1, 1, Decimal("3.50")), (1, 1, 1, Decimal("2.50")),
             (1, 1, 2, Decimal("5.00")), (1, 1, None, Decimal("0")),
             (1, 1, 3, None), (1, 2, 3, Decimal("7.00")),
             (1, 2, None, Decimal("0")), (2, 1, 3, Decimal("50.00")),
             (1, 3, 1, Decimal("2")), (1, 3, 2, Decimal("0"))],
            [(1, "ZZ"), (2, "AA"), (3, "CC")],
        )
        self.assertEqual(result, ["AA", "ZZ", "ZZ"])
        self.assertEqual(evidence["nonnull_groups"], 5)

    def test_strict_cut_and_large_numbers(self):
        self.assertFalse(greater_than_threshold(6, 10, 2))
        self.assertTrue(greater_than_threshold(7, 10, 2))
        self.assertFalse(greater_than_threshold(5, 10, 2))
        self.assertFalse(greater_than_threshold(0, 0, 3))
        self.assertTrue(greater_than_threshold(4_000_000, 9_999_999, 3))

    def test_fail_instead_of_assuming_rounding_will_never_matter(self):
        with self.assertRaises(ArithmeticError):
            greater_than_threshold(6 * 10**17, 10**18 + 1, 2)

    def test_dimension_keys_are_checked(self):
        with self.assertRaises(ValueError):
            fee_answer([(1, 2000), (1, 2000)], [], [], [])
