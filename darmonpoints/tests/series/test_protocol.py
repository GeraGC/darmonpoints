"""WP 3b part i, binding correction B1 and the director note on the C4 hooks: the coefficient-module protocol of 3a
(``coh.actions.CoefficientModule``) implemented by duck typing, checked on a stub cocycle harness written here (no
import of ``coh``).

The harness evaluates a cocycle on a Tietze word in the two ways of 3a: Horner through the four work hooks of a
``composable`` module (reduce after every step, act without reduction, wrap once: 3a correction C4 / old
``cohomology_abstract._evaluate_word_tietze_horner``), and the sum of terms ``sum_k s_k h_k . c(g_k)`` with the prefixes
``h_k`` composed in the group and ``act``. On moments the two agree to the filtration (the claim that makes 3a's Horner
valid for this module), and both agree with an independent evaluation by explicit matrices.
"""
import pickle
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Matrix, Qp

from darmonpoints.core.errors import PrecisionError
from darmonpoints.series.module import SeriesModule
from darmonpoints.series.moments import MomentModule

from ._helpers import count, dump_counts, rand_admissible, random_moments, scaled, seeded


def tearDownModule():
    dump_counts("test_protocol")


class Elt:
    """A stand-in group element: a 2x2 matrix with group multiplication and inverse (hashable, picklable)."""

    def __init__(self, M):
        self.M = Matrix(M.base_ring(), 2, 2, M.list())
        self.M.set_immutable()

    def __mul__(self, other):
        return Elt(self.M * other.M)

    def __pow__(self, k):
        if k == -1:
            return Elt(self.M.adjugate())
        if k == 1:
            return self
        raise NotImplementedError

    def __eq__(self, other):
        return isinstance(other, Elt) and self.M == other.M

    def __hash__(self):
        return hash(self.M)


def embed_elt(g):
    """A module-level (picklable) embed: the matrix of an ``Elt``."""
    return g.M


def horner_hooks(V, values, gens, word, left_act_by=None):
    """The Horner evaluation of 3a correction C4 (old cohomology_abstract.py:289-324) through the work hooks."""
    if len(word) == 0:
        return V.zero()
    ans = None
    for g in reversed(word):
        if g > 0:
            val = V.to_work(values[g - 1])
            ans = val if ans is None else val + V.act_work(gens[g - 1], ans)
        else:
            g0 = -g - 1
            ginv = gens[g0] ** -1
            val = -V.act_work(ginv, V.to_work(values[g0]))
            ans = val if ans is None else val + V.act_work(ginv, ans)
        ans = V.reduce_work(ans)
    if left_act_by is not None:
        ans = V.act_work(left_act_by, ans)
    return V.from_work(ans)


def word_terms(word, gens):
    """[(i, h, s)]: Phi(w) = sum s h . c(g_i), as darmonvonk._word_terms (h None for the identity)."""
    terms = []
    prefix = None
    for g in word:
        if g > 0:
            terms.append((g - 1, prefix, 1))
            prefix = gens[g - 1] if prefix is None else prefix * gens[g - 1]
        else:
            g0 = -g - 1
            ginv = gens[g0] ** -1
            prefix = ginv if prefix is None else prefix * ginv
            terms.append((g0, prefix, -1))
    return terms


def sum_of_terms(V, values, gens, word):
    ans = V.zero()
    for i, h, s in word_terms(word, gens):
        v = values[i] if h is None else V.act(h, values[i])
        ans = ans + v if s == 1 else ans - v
    return ans


class TestProtocolAttributes(unittest.TestCase):
    def test_composable_exact_per_kind(self):
        K = Qp(5, 10)
        self.assertTrue(MomentModule(5, 4).composable)
        self.assertTrue(SeriesModule(None, 5, 3, "moments").composable)
        for kind in ("log", "dlog", "mer"):
            M = SeriesModule(K, 5, 4, kind)
            self.assertFalse(M.composable, kind)
            self.assertFalse(M.exact, kind)
            # part i asserted NotImplementedError here (placeholder); part ii: the zero of the module law
            self.assertTrue(M.zero().is_zero())
            self.assertFalse(bool(M.zero()))
        self.assertFalse(MomentModule(5, 4).exact)
        # director note 2026-12-29 18:15 (3a part i reads them with getattr)
        self.assertTrue(MomentModule(5, 4).finite_free)
        for kind in ("log", "dlog", "mer"):
            self.assertFalse(getattr(SeriesModule(K, 5, 4, kind), "finite_free", False))
        V = MomentModule(5, 4)
        V.action_matrix(Matrix(ZZ, 2, 2, [1, 0, 5, 1]))
        x = V([1, 2, 3, 4]).act(Matrix(ZZ, 2, 2, [1, 1, 5, 2]))
        self.assertGreater(len(V.cache), 0)
        V.clear_cache()
        self.assertEqual(len(V.cache), 0)
        y = V([1, 2, 3, 4]).act(Matrix(ZZ, 2, 2, [1, 1, 5, 2]))
        self.assertEqual((x, x.precisions()), (y, y.precisions()))
        SeriesModule(K, 5, 4, "mer").clear_cache()  # exists on every kind
        self.assertEqual(SeriesModule(K, 5, 4, "dlog").weight, 2)
        count("protocol.kinds", 4)

    def test_duck_type_items(self):
        for p in (2, 3, 5, 7):
            V = MomentModule(p, 5, embed=embed_elt)
            v = V([1, 2, 3, 4, 5])
            self.assertTrue(V.is_zero(V.zero()))
            self.assertFalse(V.is_zero(v))
            self.assertEqual(V.coerce(v), v)
            self.assertEqual(V.coerce([1, 2, 3, 4, 5]), v)
            with self.assertRaises(TypeError):
                V.coerce("abc")
            with self.assertRaises(ValueError):
                V.coerce([1, 2])
            with self.assertRaises(ValueError):
                V.coerce(MomentModule(p, 4).zero())
            self.assertEqual(v + V.zero(), v)
            self.assertEqual(v - v, V.zero())
            self.assertEqual(-(-v), v)
            self.assertEqual(3 * v, v + v + v)
            g = Elt(Matrix(ZZ, 2, 2, [1, 2, p, 1 + p]))
            self.assertEqual(V.act(g, v), V.act(g.M, v))
            self.assertEqual(V.right_act(v, g), V.act(g.M.adjugate(), v))
            # finite free items
            self.assertEqual(V.rank(), 5)
            self.assertEqual(V.base_ring().order(), p**4)
            self.assertEqual(V.from_vector(V.to_vector(v)), v)
            self.assertEqual(len(V.basis()), 5)
            A = V.action_matrix(g)
            self.assertEqual(V.from_vector(A * V.to_vector(v)), V.act(g, v))
            self.assertEqual(V.action_matrix(g), V.action_matrix(g.M))
            with self.assertRaises(TypeError):
                MomentModule(p, 5).act(g, v)  # no embed: a group element is refused
            count("protocol.duck", 1)

    def test_embed_in_equality_and_pickle(self):
        V1 = MomentModule(5, 4, embed=embed_elt)
        V2 = MomentModule(5, 4, embed=embed_elt)
        V3 = MomentModule(5, 4, embed=lambda g: g.M)
        self.assertEqual(V1, V2)
        self.assertEqual(hash(V1), hash(V2))
        self.assertNotEqual(V1, V3)
        self.assertNotEqual(V1, MomentModule(5, 4))
        W = pickle.loads(pickle.dumps(V1))
        self.assertEqual(W, V1)
        self.assertEqual(hash(W), hash(V1))
        with self.assertRaises(Exception):
            pickle.dumps(V3)  # a lambda is not picklable: documented

    def test_hooks(self):
        p = 3
        V = MomentModule(p, 6, embed=embed_elt)
        r = seeded("hooks")
        reps, _ = random_moments(r, p, 5)
        v = V(reps)
        w = V.to_work(v)
        self.assertEqual(w.list(), v.list())
        g = Elt(rand_admissible(r, p, 5, "int"))
        aw = V.act_work(g, w)
        self.assertEqual(aw, V.action_matrix(g) * w)  # not reduced
        self.assertEqual(V.from_work(V.reduce_work(aw)), V.act(g, v))
        self.assertEqual(V.reduce_work(aw).list(), [x % p**5 for x in aw.list()])
        K = Qp(p, 10)
        with self.assertRaises(PrecisionError):
            V.to_work(V([K(1).add_bigoh(1), 0, 0, 0, 0, 0]))
        with self.assertRaises(ValueError):
            V.act_work(Elt(Matrix(ZZ, 2, 2, [1, 1, 1, 2])), w)


class _Horner:
    P = None

    def test_horner_equals_sum_of_terms(self):
        p = self.P
        r = seeded("horner_p%s" % p)
        for _ in range(scaled(40)):
            depth = r.choice([2, 4, 8, 15])
            n = depth - 1
            V = MomentModule(p, depth, embed=embed_elt)
            ngens = r.randint(1, 4)
            gens = [Elt(rand_admissible(r, p, n, "int", det_p=False)) for _ in range(ngens)]
            values = [V(random_moments(r, p, n)[0]) for _ in range(ngens)]
            word = tuple(r.choice([1, -1]) * r.randint(1, ngens) for _ in range(r.randint(0, 7)))
            h = horner_hooks(V, values, gens, word)
            s = sum_of_terms(V, values, gens, word)
            self.assertEqual(h, s, word)
            self.assertEqual(h.precisions(), [n - m for m in range(depth)])
            self.assertEqual(s.precisions(), h.precisions())
            # independent: explicit integer matrices, no hooks and no act
            ref = Matrix(ZZ, depth, 1, [0] * depth)
            for i, hh, sg in word_terms(word, gens):
                col = Matrix(ZZ, depth, 1, values[i].list())
                if hh is not None:
                    from darmonpoints.moments import moebius_moment_matrix

                    a, b, c, d = [ZZ(x) % p**n for x in hh.M.list()]
                    col = moebius_moment_matrix(a, b, c, d, p**n, depth) * col
                ref += sg * col
            for m in range(depth):
                self.assertEqual((h[m] - ref[m, 0]) % p ** (n - m), 0)
            # with left_act_by
            g0 = Elt(rand_admissible(r, p, n, "int"))
            self.assertEqual(horner_hooks(V, values, gens, word, left_act_by=g0), V.act(g0, s) if word else V.zero())
            count("horner.vs_terms")


class TestHornerP2(_Horner, unittest.TestCase):
    P = 2


class TestHornerP3(_Horner, unittest.TestCase):
    P = 3


class TestHornerP5(_Horner, unittest.TestCase):
    P = 5


class TestHornerP7(_Horner, unittest.TestCase):
    P = 7


if __name__ == "__main__":
    unittest.main()
