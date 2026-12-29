"""WP 3b, the state requirements of S3_COMMON (review items 1-4), part i: what exists after part i (charts, layouts,
modules of every kind, moment elements, caches). Parts ii and iii add the other kinds here.

* ``CacheKeys``: the same g acted from different source charts, into different target charts, with two precisions
  sharing one cache, and two matrices equal modulo p^n but different modulo p^(n+1), from the SAME module instance,
  compared with a fresh module and an independent computation.
* After ``clear``: values and precisions equal.
* Pickle round trips: equal objects, equal hashes, equal precisions, equal action results; unpickled elements compared
  with freshly built ones (not only coefficient lists).
* Mutable inputs are never modified; returned matrices are immutable; lists are not aliased.
* No hidden global state: no mutable container at module level in ``darmonpoints.series.*``; using modules leaves those
  modules unchanged.
"""
import ast
import os
import pickle
import unittest

import sage.all  # noqa: F401
from sage.all import ZZ, Matrix, Qp

from darmonpoints.series.buffers import KernelLayout
from darmonpoints.series.charts import Chart, ChartDomain, standard_charts
from darmonpoints.series.module import ActionCache, SeriesModule
from darmonpoints.series.moments import MomentModule

from ._helpers import adj, count, dump_counts, isolated, rand_admissible, random_moments, scaled, seeded
from .test_module import _charts
from .test_protocol import embed_elt


def tearDownModule():
    dump_counts("test_pickle_state")


class CacheKeys(unittest.TestCase):
    def test_source_and_target_charts(self):
        for p in (3, 5):
            r = seeded("keys_charts_p%s" % p)
            charts = _charts(p)
            V = MomentModule(p, 6)
            g = rand_admissible(r, p, 5, "int", det_p=False)
            reps, _ = random_moments(r, p, 5)
            results = {}
            for c0 in charts:
                for c1 in charts:
                    results[c0.name, c1.name] = V(reps, chart=c0).act(g, to_chart=c1)
            for (a, b), w in results.items():
                c0 = [c for c in charts if c.name == a][0]
                c1 = [c for c in charts if c.name == b][0]
                fresh = MomentModule(p, 6)(reps, chart=c0).act(g, to_chart=c1)
                indep = MomentModule(p, 6)(reps).act(c1.matrix * g * adj(c0.matrix))
                self.assertEqual(w.list(), fresh.list())
                self.assertEqual(w.list(), indep.list())
                self.assertEqual(w.precisions(), fresh.precisions())
            self.assertGreater(len({tuple(w.list()) for w in results.values()}), len(charts))  # really different
            count("cachekeys.charts", len(results))

    def test_two_precisions_one_cache(self):
        shared = ActionCache()
        for p in (3, 7):
            r = seeded("keys_prec_p%s" % p)
            g = rand_admissible(r, p, 20, "int")
            V10, V20 = MomentModule(p, 11, cache=shared), MomentModule(p, 21, cache=shared)
            A10, A20 = V10.action_matrix(g), V20.action_matrix(g)
            self.assertEqual(A10.nrows(), 11)
            self.assertEqual(A20.nrows(), 21)
            self.assertEqual(A10, MomentModule(p, 11).action_matrix(g))
            self.assertEqual(A20, MomentModule(p, 21).action_matrix(g))
            v10, v20 = V10(random_moments(r, p, 10)[0]), V20(random_moments(r, p, 20)[0])
            self.assertEqual(v10.act(g), MomentModule(p, 11)(v10.list()).act(g))
            self.assertEqual(v20.act(g).list(), MomentModule(p, 21)(v20.list()).act(g).list())
            self.assertEqual(V10.unfiltered_matrix(g), MomentModule(p, 11).unfiltered_matrix(g))
            self.assertEqual(V20.unfiltered_matrix(g), MomentModule(p, 21).unfiltered_matrix(g))
            count("cachekeys.precisions")

    def test_matrices_equal_mod_pn(self):
        p, n = 5, 6
        V = MomentModule(p, n + 1)
        g1 = Matrix(ZZ, 2, 2, [2, 3, 5, 7])
        g2 = Matrix(ZZ, 2, 2, [2 + p**n, 3, 5, 7])
        A1, A2 = V.action_matrix(g1), V.action_matrix(g2)
        self.assertEqual(len(V.cache), 2)  # different keys
        self.assertEqual(A1, A2)  # moments only depend on g modulo p^n: equal and correct
        self.assertEqual(A2, MomentModule(p, n + 1).action_matrix(g2))
        K = Qp(p, 20)
        g3 = Matrix(K, 2, 2, [K(2).add_bigoh(n), 3, 5, 7])
        g4 = Matrix(K, 2, 2, [K(2).add_bigoh(n + 1), 3, 5, 7])
        self.assertEqual(V.action_matrix(g3), V.action_matrix(g4))
        self.assertEqual(len(V.cache), 4)

    def test_clear(self):
        p = 3
        r = seeded("clear")
        V = MomentModule(p, 9)
        g = rand_admissible(r, p, 8, "int")
        K = Qp(p, 20)
        v_low = V([K(1).add_bigoh(1)] + [1] * 8)
        v = V(random_moments(r, p, 8)[0])
        for f in (lambda: V.action_matrix(g), lambda: V.unfiltered_matrix(g), lambda: V.action_matrix(g, 4),
                  lambda: v.act(g), lambda: v_low.act(g)):
            x = f()
            V.cache.clear()
            self.assertEqual(len(V.cache), 0)
            y = f()
            self.assertEqual(x, y)
            if hasattr(x, "precisions"):
                self.assertEqual(x.precisions(), y.precisions())
        # a low-precision element first does not make a later full-precision result lose digits
        V.cache.clear()
        a = v_low.act(g)
        b = v.act(g)
        self.assertEqual(b.precisions(), [8 - m for m in range(9)])
        self.assertNotEqual(a.precisions(), b.precisions())


class Pickling(unittest.TestCase):
    def _round(self, x):
        y = pickle.loads(pickle.dumps(x))
        self.assertEqual(y, x)
        self.assertEqual(hash(y), hash(x))
        return y

    def test_charts_layouts_caches(self):
        K = Qp(5, 10)
        for c in list(standard_charts(K, 5).values()) + [Chart("c", Matrix(K, 2, 2, [1, 2, 5, 1]), ChartDomain(5))]:
            self._round(c)
        self._round(ChartDomain.standard_affinoid(5))
        self._round(KernelLayout(K))
        C = ActionCache(maxsize=7)
        C.lookup(1, lambda: 2)
        D = pickle.loads(pickle.dumps(C))
        self.assertEqual((len(D), D.maxsize), (0, 7))

    def test_modules(self):
        K = Qp(3, 10)
        for M in (MomentModule(3, 5), SeriesModule(None, 3, 4, "moments"), MomentModule(3, 5, embed=embed_elt),
                  SeriesModule(K, 3, 6, "log"), SeriesModule(K, 3, 6, "dlog"), SeriesModule(K, 3, 6, "mer"),
                  SeriesModule(K, 3, 6, "mer", chart=standard_charts(K, 3)["ebar"])):
            N = self._round(M)
            self.assertIs(type(N), type(M))
            self.assertEqual(len(N.cache), 0)

    def test_moment_elements(self):
        for p in (2, 3, 7):
            r = seeded("pickle_elements_p%s" % p)
            charts = _charts(p) + [standard_charts(None, p)["ebar"]]
            V = MomentModule(p, 6)
            V.action_matrix(Matrix(ZZ, 2, 2, [1, 0, p, 1]))  # a filled cache must not travel
            K = Qp(p, 20)
            for c in charts:
                reps, _ = random_moments(r, p, 5)
                data = [K(reps[0]).add_bigoh(2)] + reps[1:]
                x = V(data, chart=c)
                y = self._round(x)
                fresh = MomentModule(p, 6)(data, chart=c)
                self.assertEqual(y, fresh)
                self.assertEqual(hash(y), hash(fresh))
                self.assertEqual(y.chart, c)
                self.assertEqual(y.precisions(), x.precisions())
                self.assertEqual(y.list(), x.list())
                self.assertEqual(len(y.module().cache), 0)
                if c.name != "ebar":
                    g = rand_admissible(r, p, 5, "int", det_p=False)
                    self.assertEqual(y.act(g), fresh.act(g))
                    self.assertEqual(y.act(g).precisions(), fresh.act(g).precisions())
                # the element in another chart is a different element
                other = MomentModule(p, 6)(data, chart=charts[0] if c != charts[0] else charts[1])
                self.assertNotEqual(y, other)
                count("pickle.moment_elements")


class MutableInputs(unittest.TestCase):
    def test_matrices_not_modified(self):
        p = 5
        V = MomentModule(p, 5)
        v = V([1, 2, 3, 4, 5])
        ch = _charts(p)
        for f in (lambda g: V.action_matrix(g), lambda g: V.action_matrix(g, 3), lambda g: V.unfiltered_matrix(g),
                  lambda g: V.act(g, v), lambda g: v.act(g, to_chart=ch[1]), lambda g: V.right_act(v, g),
                  lambda g: Chart("c", g, ChartDomain(p)), lambda g: V.unscaled_action_matrices([g]),
                  lambda g: V.act_work(g, V.to_work(v))):
            g = Matrix(ZZ, 2, 2, [1, 2, p, 3])
            out = f(g)
            self.assertFalse(g.is_immutable())
            self.assertEqual(g.list(), [1, 2, p, 3])
            for M in (out if isinstance(out, list) else [out]):
                if hasattr(M, "is_immutable") and hasattr(M, "nrows") and M.ncols() > 1:
                    self.assertTrue(M.is_immutable())
            count("mutable.matrices")

    def test_lists_not_aliased(self):
        V = MomentModule(3, 4)
        data = [1, 2, 3, 4]
        v = V(data)
        data[0] = 99
        self.assertEqual(v.list()[0], 1)
        lst = v.list()
        lst[1] = 77
        self.assertEqual(v.list()[1], 2)
        pr = v.precisions()
        pr[0] = -1
        self.assertEqual(v.precisions()[0], 3)
        w = v.reduce_mod(3)
        self.assertEqual(v.list(), [1, 2, 3, 4])
        self.assertIsNot(w, v)


SERIES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "series")
SERIES_MODULES = ["buffers", "charts", "module", "moments", "mer"]  # mer: part ii


class NoHiddenState(unittest.TestCase):
    def test_no_module_level_mutable_containers(self):
        import importlib

        for name in SERIES_MODULES:
            mod = importlib.import_module("darmonpoints.series." + name)
            for k, v in vars(mod).items():
                if k == "__all__" or k.startswith("__"):
                    continue
                self.assertNotIsInstance(v, (list, dict, set, bytearray), (name, k))
            # and in the source: no module-level assignment of a list/dict/set display except __all__
            tree = ast.parse(open(os.path.join(SERIES_DIR, name + ".py")).read())
            for node in tree.body:
                if isinstance(node, ast.Assign) and isinstance(node.value, (ast.List, ast.Dict, ast.Set)):
                    targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
                    self.assertEqual(targets, ["__all__"], (name, targets))
            count("state.modules_checked")

    def test_using_modules_changes_nothing(self):
        import importlib

        mods = [importlib.import_module("darmonpoints.series." + n) for n in SERIES_MODULES]
        before = [dict(vars(m)) for m in mods]
        V = MomentModule(3, 6)
        W = MomentModule(3, 6)
        g = Matrix(ZZ, 2, 2, [1, 1, 3, 1])
        V([1, 2, 3, 4, 5, 6]).act(g)
        self.assertEqual(len(W.cache), 0)  # two modules over the same data are independent
        self.assertEqual(len(V.cache), 1)
        after = [dict(vars(m)) for m in mods]
        for b, a in zip(before, after):
            self.assertEqual(set(b), set(a))
            for k in b:
                self.assertIs(b[k], a[k])


@isolated
class Threads(unittest.TestCase):
    """In a forked child: no FLINT thread pool in the parent of forked tests."""

    def test_batch_independent_of_threads(self):
        from darmonpoints.padic.kernels.threads import KernelContext
        from darmonpoints.series.moments import accumulate_scaled_products

        p, n = 3, 8
        r = seeded("threads")
        V = MomentModule(p, n + 1)
        gs = [rand_admissible(r, p, n, "int") for _ in range(5)]
        self.assertEqual(V.unscaled_action_matrices(gs, ctx=KernelContext(1)),
                         V.unscaled_action_matrices(gs, ctx=KernelContext(8)))
        prods = []
        for g in gs:
            h = rand_admissible(r, p, n, "int", det_p=True)
            prods.append(tuple(ZZ(x) % p**n for x in h.list()) + ([(0, 0, 1), (n + 1, 0, 2)],))
        U1, U8 = Matrix(ZZ, 2 * (n + 1), n + 1), Matrix(ZZ, 2 * (n + 1), n + 1)
        accumulate_scaled_products(U1, prods, p, n, n + 1, ctx=KernelContext(1))
        accumulate_scaled_products(U8, prods, p, n, n + 1, ctx=KernelContext(8))
        self.assertEqual(U1, U8)


if __name__ == "__main__":
    unittest.main()
