"""WP 3b part i: ``series.module`` (``SeriesModule``, ``SeriesElement`` structure, ``ActionCache``, ``CacheKeys``) and the
moment charts (push-forward between charts), independently of the old code where no old object exists.
"""
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Matrix, Qp, Qq, vector

from darmonpoints.core.errors import PrecisionError
from darmonpoints.series.charts import Chart, ChartDomain, standard_charts
from darmonpoints.series.module import KINDS, ActionCache, CacheKeys, SeriesElement, SeriesModule
from darmonpoints.series.moments import MomentModule

from ._helpers import adj, count, dump_counts, rand_admissible, random_moments, scaled, seeded


def tearDownModule():
    dump_counts("test_module")


class TestConstruction(unittest.TestCase):
    def test_validation(self):
        K = Qp(5, 10)
        with self.assertRaises(ValueError):
            SeriesModule(None, 5, 3, "eta")
        with self.assertRaises(ValueError):
            SeriesModule(None, 6, 3, "moments")
        with self.assertRaises(ValueError):
            SeriesModule(None, 5, -1, "moments")
        with self.assertRaises(TypeError):
            SeriesModule(None, 5, 3, "log")
        with self.assertRaises(ValueError):
            SeriesModule(Qp(7, 10), 5, 3, "mer")
        with self.assertRaises(ValueError):
            SeriesModule(K, 5, 0, "log")
        with self.assertRaises(TypeError):
            SeriesModule(None, 5, 3, "moments", chart="e0")
        with self.assertRaises(TypeError):
            SeriesModule(None, 5, 3, "moments", embed=3)
        with self.assertRaises(TypeError):
            SeriesModule(None, 5, 3, "moments", cache={})
        with self.assertRaises(ValueError):
            MomentModule(5, 0)
        self.assertEqual(KINDS, ("moments", "log", "dlog", "mer"))

    def test_value_equality(self):
        K = Qp(5, 10)
        for kind in KINDS:
            M1 = SeriesModule(K, 5, 4, kind)
            M2 = SeriesModule(Qp(5, 10), 5, 4, kind)
            self.assertEqual(M1, M2)
            self.assertEqual(hash(M1), hash(M2))
            self.assertIsNot(M1, M2)
            self.assertNotEqual(M1, SeriesModule(K, 5, 5, kind))
            if kind != "moments":
                self.assertNotEqual(M1, SeriesModule(Qp(5, 11), 5, 4, kind))
                self.assertNotEqual(M1, SeriesModule(Qq(ZZ(25), 10, names="a"), 5, 4, kind))
                self.assertNotEqual(M1, SeriesModule(K, 5, 4, kind, weight=7))
            eb = standard_charts(K, 5)["ebar"]
            self.assertNotEqual(M1, SeriesModule(K, 5, 4, kind, chart=eb))
            self.assertNotEqual(M1, None)
        # moments ignore the field
        self.assertEqual(SeriesModule(Qq(ZZ(25), 10, names="a"), 5, 4, "moments"), MomentModule(5, 5))
        self.assertIsNone(MomentModule(5, 5).K)

    def test_part_ii_kinds_refuse_elements(self):
        # part i placeholder test, updated in part ii: the kinds log/dlog/mer now have elements (zero, __call__);
        # the operations of the moments kind still raise NotImplementedError on them
        K = Qp(3, 10)
        for kind in ("log", "dlog", "mer"):
            M = SeriesModule(K, 3, 4, kind)
            self.assertTrue(M.zero().is_zero())
            self.assertEqual(len(M([0, 3]).coefficients()), 4) if kind != "mer" else M([1, 3])
            for f in (M.basis, M.rank, lambda: M.action_matrix(Matrix(ZZ, 2, 2, [1, 0, 3, 1]))):
                with self.assertRaises(NotImplementedError):
                    f()

    def test_element_construction(self):
        p = 5
        K = Qp(p, 10)
        V = MomentModule(p, 4)
        data = [1, QQ(1) / 2, K(3).add_bigoh(1), K(0).add_bigoh(5)]
        v = V(data)
        self.assertEqual(v.precisions(), [3, 2, 1, 0])
        self.assertEqual(v.list()[1], ZZ(1) * ZZ(2).inverse_mod(p**3))
        self.assertEqual(V(vector(ZZ, [1, 2, 3, 4])), V([1, 2, 3, 4]))
        self.assertEqual(V([Zmod_elt for Zmod_elt in [sage.all.Zmod(p**3)(7), 1, 2, 3]]).list(), [7, 1, 2, 3])
        with self.assertRaises(PrecisionError):
            V([sage.all.Zmod(p**2)(7), 1, 2, 3])
        with self.assertRaises(ValueError):
            V([1, 2, 3])
        with self.assertRaises(ValueError):
            V([K(1) / p, 0, 0, 0])
        with self.assertRaises(ValueError):
            V([QQ(1) / p, 0, 0, 0])
        with self.assertRaises(TypeError):
            V(5)
        with self.assertRaises(ValueError):
            MomentModule(p, 5)(V.zero())  # a shallower vector cannot be extended
        with self.assertRaises(ValueError):
            MomentModule(7, 3)(V.zero())
        with self.assertRaises(AttributeError):
            v._data = ()
        self.assertEqual(len(v), 4)
        self.assertIsInstance(v, SeriesElement)
        self.assertEqual(v.kind, "moments")
        self.assertIs(v.parent(), V)


class TestActionCache(unittest.TestCase):
    def test_lru_and_stats(self):
        C = ActionCache(maxsize=3)
        for k in range(5):
            C.lookup(k, lambda k=k: k * k)
        self.assertEqual(len(C), 3)
        self.assertNotIn(0, C)
        self.assertEqual(C.lookup(4, lambda: -1), 16)
        self.assertEqual((C.hits, C.misses), (1, 5))
        with self.assertRaises(ZeroDivisionError):
            C.lookup("x", lambda: 1 / 0)
        self.assertNotIn("x", C)
        with self.assertRaises(ValueError):
            ActionCache(maxsize=0)

    def test_module_cache_bounded(self):
        V = MomentModule(3, 5, cache=ActionCache(maxsize=4))
        r = seeded("bounded_cache")
        gs = [rand_admissible(r, 3, 4, "int") for _ in range(10)]
        first = [V.action_matrix(g) for g in gs]
        self.assertLessEqual(len(V.cache), 4)
        self.assertEqual([V.action_matrix(g) for g in gs], first)

    def test_keys(self):
        g = Matrix(ZZ, 2, 2, [1, 2, 3, 1])
        K = Qp(3, 10)
        gk = Matrix(K, 2, 2, [1, 2, 3, 1])
        V, W = MomentModule(3, 4), MomentModule(3, 5)
        ch = standard_charts(None, 3)
        keys = {CacheKeys.action(V, "t", g), CacheKeys.action(W, "t", g), CacheKeys.action(V, "t", gk),
                CacheKeys.action(V, "u", g), CacheKeys.action(V, "t", g, ch["e0"], ch["ebar"]),
                CacheKeys.action(V, "t", g, ch["ebar"], ch["e0"]),
                CacheKeys.action(V, "t", Matrix(K, 2, 2, [1, 2, 3, K(1).add_bigoh(5)]))}
        self.assertEqual(len(keys), 7)


def _charts(p):
    """Charts with parameter matrices in Gamma_0(p) (so that the moments action between them is admissible)."""
    D = ChartDomain(p, included=((0, 0),))
    return [standard_charts(None, p)["e0"], Chart("T", Matrix(ZZ, 2, 2, [1, 1, 0, 1]), D),
            Chart("S", Matrix(ZZ, 2, 2, [1, 0, p, 1]), D), Chart("U", Matrix(ZZ, 2, 2, [1 + p, 2, p, 1]), D)]


class TestMomentCharts(unittest.TestCase):
    """act(g, to_chart) on moments = push-forward along P1 g adj(P0); independent check by the matrix in one chart."""

    def test_push_forward_between_charts(self):
        for p in (2, 3, 5, 7):
            r = seeded("moment_charts_p%s" % p)
            charts = _charts(p)
            for _ in range(scaled(30)):
                depth = r.choice([2, 5, 9])
                n = depth - 1
                V = MomentModule(p, depth)
                c0, c1 = r.choice(charts), r.choice(charts)
                g = rand_admissible(r, p, n, "int", det_p=False)
                reps, _ = random_moments(r, p, n)
                v = V(reps, chart=c0)
                w = v.act(g, to_chart=c1)
                self.assertEqual(w.chart, c1)
                x = c1.matrix * g * adj(c0.matrix)
                ref = V(reps).act(x)  # in the module's chart e0, by the matrix x
                self.assertEqual(w.list(), ref.list())
                self.assertEqual(w.precisions(), ref.precisions())
                count("moment_charts.push_forward")

    def test_chart_mismatch(self):
        p = 3
        V = MomentModule(p, 3)
        c = _charts(p)
        with self.assertRaises(ValueError):
            V([1, 2, 3], chart=c[1]) + V([1, 2, 3])
        self.assertNotEqual(V([1, 2, 3], chart=c[1]), V([1, 2, 3]))
        with self.assertRaises(TypeError):
            V([1, 2, 3], chart="T")


if __name__ == "__main__":
    unittest.main()
