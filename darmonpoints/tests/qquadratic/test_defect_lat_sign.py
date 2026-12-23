"""Defect 1 (VENDORED.md, patch lat-sign): lat_smallvectors with a positive lower bound did not return."""
import unittest

from . import brute, gpproc


class TestLatSmallvectorsLowerBound(unittest.TestCase):
    def test_reported_reproducer(self):
        # no vector x has 26 < x^T A x <= 31 (the norms are 19, 26, ...); upstream: no return
        self.assertEqual(gpproc.result('print("RESULT ", lat_smallvectors([26,-3;-3,19], 26, 31, 1, 1));'), "[]")

    def test_two_dimensional_lattices_with_lower_bound(self):
        cases = brute.random_cases(seed=20261223, count=60, dims=[2], lower_bound=True)
        outcomes = brute.check(cases)
        self.assertEqual([o for o in outcomes if o != "match"], [])
        self.assertEqual(len(outcomes), 60)

    def test_four_dimensional_lattices_with_lower_bound(self):
        cases = brute.random_cases(seed=20261224, count=30, dims=[4], lower_bound=True)
        outcomes = brute.check(cases)
        self.assertEqual([o for o in outcomes if o not in ("match",)], [])


if __name__ == "__main__":
    unittest.main()
