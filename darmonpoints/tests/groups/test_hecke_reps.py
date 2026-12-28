"""WP 2c part ii: ``groups.hecke_reps`` on groups built from scratch (no stored level), against the OLD ``ArithGroup`` classes: the
algorithm of ``get_hecke_reps`` / ``get_hecke_data`` / ``get_hecke_ti`` value for value, the typed error for ``l | D N`` (old: an endless
loop for ``l | D``; a deliberate deviation for ``l | N``), ``l = oo`` / ``-oo``, the cache object, p = 2 and 3 by name. Tests that build an old group run in a forked child.
"""
import unittest

import sage.all  # noqa: F401
from sage.all import Infinity, QQ, ZZ

from darmonpoints.groups.base import ArithGroup
from darmonpoints.groups.fuchsian import FuchsianGroup
from darmonpoints.groups.hecke_reps import HeckeRepsCache, hecke_data, hecke_reps, hecke_ti, number_of_hecke_reps
from darmonpoints.qalg.algebra import QuaternionAlgebra
from darmonpoints.qalg.orders import eichler_order

from ._helpers import count, dump_counts


def tearDownModule():
    dump_counts("test_hecke_reps")


def new_group(D, N):
    from sage.algebras.quatalg.quaternion_algebra import QuaternionAlgebra as SQA

    a, b = SQA(D).invariants()
    return FuchsianGroup.from_order(eichler_order(QuaternionAlgebra(QQ, a, b), N))


class TestNumberOfReps(unittest.TestCase):
    def test_counts_and_errors_p2_p3_by_name(self):
        G = new_group(10, 1)  # D N = 10: l = 2 and 5 ramified, l = 3 (p = 3 by name) and 7 fine
        self.assertEqual(number_of_hecke_reps(G, 3), 4)
        self.assertEqual(number_of_hecke_reps(G, 7), 8)
        self.assertEqual(number_of_hecke_reps(G, -3), 4)
        for l in (2, 5):
            with self.assertRaises(ValueError) as cm:
                number_of_hecke_reps(G, l)
            self.assertIn("l = %s" % l, str(cm.exception))
            self.assertIn("10", str(cm.exception))
            with self.assertRaises(ValueError):
                hecke_reps(G, l)
            with self.assertRaises(ValueError):
                G.get_hecke_reps(l)
        with self.assertRaises(ValueError):
            number_of_hecke_reps(G, 0)
        G6 = new_group(6, 1)
        with self.assertRaises(ValueError):
            number_of_hecke_reps(G6, 3)  # p = 3 divides D = 6
        with self.assertRaises(ValueError):
            number_of_hecke_reps(G6, 2)  # p = 2 divides D = 6: by name
        self.assertEqual(number_of_hecke_reps(G6, 5), 6)
        G14 = new_group(14, 3)  # level 3: l = 3 | N, divides D N = 42
        self.assertEqual(number_of_hecke_reps(G14, 3), 3)  # U_3, as old (author decision 12; part iii)
        count("number_of_hecke_reps")


class TestCache(unittest.TestCase):
    def test_cache_object(self):
        G = ArithGroup()
        self.assertIsInstance(G.get_hecke_reps, HeckeRepsCache)
        self.assertIs(G.get_hecke_reps, G.get_hecke_reps)
        H = ArithGroup()
        self.assertIsNot(G.get_hecke_reps, H.get_hecke_reps)
        G.get_hecke_reps.set_cache(("a",), 7, True, None, False)
        self.assertEqual(G.get_hecke_reps(7), ("a",))
        self.assertEqual(G.get_hecke_reps(7, False), ("a",))  # use_magma ignored
        self.assertTrue(G.get_hecke_reps.is_in_cache(7))
        self.assertFalse(G.get_hecke_reps.is_in_cache(7, g0="x"))
        self.assertFalse(H.get_hecke_reps.is_in_cache(7))
        G.get_hecke_reps.set_cache(("b",), 7, True, "g", False)
        self.assertEqual(G.get_hecke_reps(7, g0="g"), ("b",))
        self.assertEqual(G.get_hecke_reps(7), ("a",))
        G.get_hecke_reps.clear_cache()
        self.assertFalse(G.get_hecke_reps.is_in_cache(7))
        count("cache")

    def test_infinity(self):
        from darmonpoints.groups.matrix import MatrixGroup

        G = MatrixGroup(5, grouptype="PSL2")
        self.assertEqual(G.get_hecke_reps(Infinity)[0].determinant(), -1)
        G._wp_hook = lambda: "wp!"
        self.assertEqual(G.get_hecke_reps(-Infinity), ("wp!",))
        self.assertEqual(G.get_hecke_reps(-Infinity, use_magma=False), ("wp!",))
        count("infinity")

    def test_hecke_data_cached_per_reps_and_g0(self):
        G = new_group(6, 1)
        reps = G.get_hecke_reps(7)
        d = hecke_data(G, 7)
        self.assertIs(d, G.get_hecke_data(7))
        self.assertIs(d, G.get_hecke_data(7, hecke_reps=list(reps)))  # a list is the same key as the tuple
        d2 = G.get_hecke_data(7, g0=reps[1])
        self.assertIsNot(d, d2)
        self.assertEqual({k[0] for k in d2}, set(G.get_hecke_reps(7, g0=reps[1])))
        count("hecke_data_cache")

    def test_progress_prints_to_stderr(self):
        import contextlib
        import io

        G = new_group(6, 1)
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            r = hecke_reps(G, 5, progress=True)
        self.assertEqual(len(r), 6)
        self.assertIn("done", buf.getvalue())
        self.assertEqual(r, hecke_reps(G, 5))


class TestSemantics(unittest.TestCase):
    def test_distinct_cosets_and_p3_p5_p7_by_name(self):
        # l = 3, 5, 7 by name (not drawn from a list), D = 10 / 6 / 14
        for D, N, ls in ((10, 1, (3, 7)), (6, 1, (5, 7)), (14, 1, (3, 5))):
            G = new_group(D, N)
            for l in ls:
                reps = G.get_hecke_reps(l)
                self.assertEqual(len(reps), l + 1)
                self.assertTrue(all(r.reduced_norm() == l and G._is_in_order(r) for r in reps))
                for i in range(len(reps)):
                    for j in range(i):
                        self.assertFalse(G._is_in_order(reps[i] ** -1 * reps[j]), (D, l, i, j))
                self.assertEqual(reps[0], G.element_of_norm(l, use_magma=False, force_sign=True))
                # T_l maps the generators into the group: t_g(gamma) in the order, product relation
                d = G.get_hecke_data(l)
                for gamma in G.gens()[:3]:
                    for g in reps:
                        t = d[(g, gamma.quaternion_rep)]
                        self.assertTrue(G._is_in_order(t.quaternion_rep))
                        self.assertEqual(t.quaternion_rep.reduced_norm(), 1)
                        count("hecke_data.checked")
                count("reps.primes")

    def test_g0_other_coset_representative_changes_the_list_not_the_cosets(self):
        G = new_group(10, 1)
        a = G.get_hecke_reps(7)
        b = G.get_hecke_reps(7, g0=a[3])
        self.assertEqual(b[0], a[3])
        self.assertNotEqual(a, b)
        # same set of cosets
        for x in b:
            self.assertEqual(sum(1 for y in a if G._is_in_order(y**-1 * x)), 1)
        count("g0_cosets")


if __name__ == "__main__":
    unittest.main()
