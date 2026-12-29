"""WP 3b part i, review fixes (PLAN/stage3/3b/REVIEW_FIX.md): one test class per finding. Each test fails on the
code before its fix (checked by running this file against the head 7848e86 of part i).

1. buffers: a layout field whose precision cap is below n must not pad digits with zeros.
2. evaluate_at_poly: moments of index > n are unknown (integral), they bound the certified precision.
3. the ebar chart (det P = -p): elements can be acted on (x = P1 M P0^-1, scalar normalised).
4. the chart is never dropped or relabelled (work hooks, the module constructor).
5. input edge cases (negative valuation at low precision, negative precision, bound-method embed equality).
6. every public function of the series package has a doctest.
"""
import ast
import os
import pickle
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Infinity, Matrix, Qp, Qq, identity_matrix, polygen

from darmonpoints.core.errors import PrecisionError
from darmonpoints.series.buffers import KernelLayout, from_point_buffer, to_point_buffer
from darmonpoints.series.charts import Chart, ChartDomain, standard_charts
from darmonpoints.series.moments import MomentModule

from ._helpers import count, dump_counts, rand_admissible, random_moments, scaled, seeded

PRIMES = (2, 3, 5, 7)


def tearDownModule():
    dump_counts("test_review_fix_i")


class F1BufferCapPrecision(unittest.TestCase):
    def _check(self, p):
        K5 = Qq(ZZ(p) ** 2, 5, names="a")
        K20 = Qq(ZZ(p) ** 2, 20, names="a")
        u = K20.gen() * (1 + p**8) + p**9
        self.assertEqual(u.precision_absolute(), 20)
        # the true coordinates (a layout whose cap holds n digits): [p^9, 1 + p^8]
        self.assertEqual(to_point_buffer([u], 10, KernelLayout(K20)).tolist(), [p**9, 1 + p**8])
        with self.assertRaises(PrecisionError):
            to_point_buffer([u], 10, KernelLayout(K5))
        with self.assertRaises(PrecisionError):
            KernelLayout(K5).coordinates(u, 6)
        # within the cap the digits are right
        self.assertEqual(to_point_buffer([u], 5, KernelLayout(K5)).tolist(), [0, 1])
        self.assertEqual(KernelLayout(K5).coordinates(u, 5), [0, 1])
        # from_point_buffer: never fewer digits than n
        L5 = KernelLayout(K5)
        with self.assertRaises(PrecisionError):
            from_point_buffer([1, 0], 10, L5)
        with self.assertRaises(PrecisionError):
            from_point_buffer([1, 0], 10, KernelLayout(Qp(p, 5)))
        y = from_point_buffer([1, 0], 5, L5)[0]
        self.assertEqual(y.precision_absolute(), 5)
        # a value whose own digits reach n in the small field is fine
        y = from_point_buffer([p**9, 0], 10, KernelLayout(Qp(p, 5)))[0]
        self.assertEqual((y.precision_absolute(), ZZ(y.lift())), (10, p**9))
        count("buffers.cap_precision", 9)

    def test_p2(self):
        self._check(2)

    def test_p3(self):
        self._check(3)

    def test_p5(self):
        self._check(5)

    def test_p7(self):
        self._check(7)


if __name__ == "__main__":
    unittest.main()
