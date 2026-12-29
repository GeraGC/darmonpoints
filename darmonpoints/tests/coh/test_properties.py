"""Test 5 (independent checks) and the state / cache / pickle / precision tests of the WP prompt."""
import os
import pickle
import subprocess
import sys
import tempfile
import unittest

import sage.all  # noqa: F401
from sage.all import GF, QQ, ZZ, Qp, Qq, Zmod, Zp, dumps, identity_matrix, loads, vector

from darmonpoints.coh.actions import ActionModule, MatrixModule, TrivialModule, copy_value
from darmonpoints.coh.cocycle import Cocycle, word_terms
from darmonpoints.coh.cohomology import CohomologyGroup, fox_gradient
from darmonpoints.coh.homology import Abelianization, HomologyGroup

from . import _padic
from ._helpers import (Conjugation, count, d1_pair, dump_counts, fuchsian_groups, is_matrix_group, level_pair, nontrivial_data, random_word, rng,
                       sarith_groups, seed_of, d1_groups)
from ._modules import Scalar, act_integer_matrix


def tearDownModule():
    dump_counts("test_properties")


def vals(c):
    return [tuple(v) for v in c.values()]


def modules(lab, new):
    n, m = nontrivial_data(lab, new)
    return [TrivialModule(ZZ, 1), TrivialModule(ZZ, 3), MatrixModule(ZZ, n, m)]


def rand_values(r, V, ng):
    return [[r.randint(-6, 6) for _ in range(V.rank())] for _ in range(ng)]


class TestIndependentChecks(unittest.TestCase):
    def test_identities_on_all_groups(self):
        for lab, p, old, new in fuchsian_groups() + sarith_groups() + d1_groups():
            r = rng(seed_of(lab + "ind"))
            ng = len(new.gens())
            for V in modules(lab, new):
                H = CohomologyGroup(new, V)
                c = H(rand_values(r, V, ng))
                for _ in range(15):
                    w = random_word(r, ng, 14)
                    # Horner = the sum of the terms = sum D_i c(g_i)
                    a = c.evaluate_word(w)
                    if w:
                        self.assertEqual(c._horner(tuple(w), None), c._terms_sum(tuple(w), None), (lab, w))
                    D = fox_gradient(H, w)
                    self.assertEqual(a, sum((Di * v for Di, v in zip(D, c.values())), V.zero()), (lab, w))
                    count("horner = terms = fox")
                # cocycles: relators give 0 and Phi(g1 g2) = Phi(g1) + g1 Phi(g2) through the word problem
                for i in range(len(H.space().invariants())):
                    z = H.gen(i)
                    if H.space().invariants()[i] == 0:
                        self.assertTrue(z.check_cocycle_property(), (lab, i))
                        for rel in new.get_relation_words():
                            self.assertTrue(z.evaluate_word(rel) == 0)
                    for _ in range(3):
                        g1 = new([r.choice([-1, 1]) * r.randint(1, ng) for _ in range(3)])
                        g2 = new([r.choice([-1, 1]) * r.randint(1, ng) for _ in range(3)])
                        g12 = g1 * g2
                        self.assertFalse(g12.has_word_rep)
                        if H.space().invariants()[i] == 0:
                            self.assertEqual(z.evaluate(g12), z.evaluate(g1) + V.act(g1, z.evaluate(g2)), (lab, i))
                            count("cocycle identity by word problem")
            A = Abelianization(new)
            H = CohomologyGroup(new, TrivialModule())
            self.assertEqual(H.dimension(), sum(1 for x in A.abelian_invariants() if x == 0), lab)
            count("dim H^1 = rank of G^ab")


class Recording:
    """A composable module over ZZ that records the hook calls (correction C4); values are integers, the generators
    act by multiplication by 3 and ``reduce_work`` is reduction modulo 1000."""

    composable = True
    exact = False
    finite_free = False

    def __init__(self):
        self.calls = []

    def zero(self):
        return ZZ(0)

    def coerce(self, x):
        return ZZ(x)

    def is_zero(self, v):
        return v == 0

    def act(self, g, v):
        raise AssertionError("act is not used by the Horner kernel")

    def to_work(self, v):
        self.calls.append("to")
        return ZZ(v)

    def act_work(self, g, w):
        self.calls.append("act")
        return 3 * w

    def reduce_work(self, w):
        self.calls.append("reduce")
        return w % 1000

    def from_work(self, w):
        self.calls.append("from")
        return w


class TestHooks(unittest.TestCase):
    def test_horner_hooks_order_and_reduction(self):
        lab, p, old, new = level_pair((5, 6, 1))[0]
        V = Recording()
        ng = len(new.gens())
        H = CohomologyGroup(new, V)
        c = H([500 + 7 * i for i in range(ng)])
        word = [1, -2, 2]
        v = lambda i: 500 + 7 * i
        ans = v(1) % 1000
        ans = (-3 * v(1) + 3 * ans) % 1000
        ans = (v(0) + 3 * ans) % 1000
        self.assertEqual(c.evaluate_word(word), ans)
        self.assertEqual(V.calls.count("reduce"), 3)
        self.assertEqual(V.calls.count("from"), 1)
        V.calls = []
        # left_act_by: applied by act_work, with no further reduction, then from_work once
        self.assertEqual(c.evaluate_word(word, left_act_by=new.gen(0)), 3 * ans)
        self.assertEqual(V.calls[-3:], ["reduce", "act", "from"])

    def test_division_takes_the_first_dividing_pair(self):
        from darmonpoints.cohomology_abstract import CohomologyGroup as OldCG

        lab, p, old, new = level_pair((5, 6, 1))[0]
        ng = len(new.gens())
        self.assertGreaterEqual(ng, 3)
        V = ActionModule(ZZ, _trivial)
        H, H0 = CohomologyGroup(new, V), OldCG(old, ZZ)
        pad = lambda x: (x + [1] * ng)[:ng]
        for a, b in (([0, 6, 10], [0, 2, 5]), ([9, 9, 9], [0, 3, 1]), ([4, 5, 6], [2, 0, 3])):
            a, b = pad(a), pad(b)
            want = H0(a)._div_(H0(b))
            self.assertEqual(H(a) / H(b), want, (a, b))
            count("div on integer values")
        with self.assertRaises(RuntimeError):
            H([1] * ng) / H([0] * ng)


def _trivial(g, v):
    return v


class TestProtocol(unittest.TestCase):
    def setUp(self):
        self.lab, self.p, self.old, self.new = level_pair((5, 6, 1))[0]
        n, m = nontrivial_data(self.lab, self.new)
        self.V = MatrixModule(ZZ, n, m)
        self.H = CohomologyGroup(self.new, self.V)
        self.ng = len(self.new.gens())

    def test_coerce_never_reduces(self):
        for V in (TrivialModule(ZZ, 1), TrivialModule(ZZ, 3), self.V):
            for bad in ([QQ(1) / 2] * V.rank(), [1] * (V.rank() + 1), 5, "a"):
                with self.assertRaises((TypeError, ValueError)):
                    V.coerce(bad)
                count("coerce rejects")
        self.assertEqual(self.V.coerce(0), self.V.zero())
        with self.assertRaises(ValueError):
            Cocycle(self.H, [self.V.zero()])

    def test_homomorphism_check(self):
        with self.assertRaises(ValueError):
            CohomologyGroup(self.new, MatrixModule(ZZ, 2, Scalar(-1, 2)) if False else MatrixModule(ZZ, 2, Scalar(2, 2)))
        with self.assertRaises(ValueError):
            HomologyGroup(self.new, MatrixModule(ZZ, 2, Scalar(2, 2)))
        # -I is invertible but not trivial on relators of odd length
        if any(len(r) % 2 for r in self.new.get_relation_words()):
            with self.assertRaises(ValueError):
                CohomologyGroup(self.new, MatrixModule(ZZ, 2, Scalar(-1, 2)))

    def test_non_finite_free_raises(self):
        H = CohomologyGroup(self.new, ActionModule(ZZ**1, act_integer_matrix))
        for f in (H.space, H.dimension, lambda: H.gen(0), lambda: fox_gradient(H, [1])):
            with self.assertRaises(NotImplementedError):
                f()
        with self.assertRaises(NotImplementedError):
            HomologyGroup(self.new, ActionModule(ZZ**1, act_integer_matrix))

    def test_inexact_ring_has_no_space(self):
        from sage.all import Zp

        with self.assertRaises(NotImplementedError):
            CohomologyGroup(self.new, TrivialModule(Zp(5, 10), 1)).space()

    def test_length_one_value_is_a_copy(self):
        r = rng(1)
        c = self.H(rand_values(r, self.V, self.ng))
        before = vals(c)
        for word in ([1], [-1], [self.ng]):
            for x in (c.evaluate_word(word), c._terms_sum(tuple(word), None), c._horner(tuple(word), None)):
                x[0] += 7
                x += x
                self.assertEqual(vals(c), before, word)
        z = c.evaluate_word([], left_act_by=self.new.gen(0))
        z[0] = 100
        self.assertTrue(c.evaluate_word([]) == 0)
        out = c.values()
        out[0][0] += 1
        out[0] = None
        self.assertEqual(vals(c), before)
        t = TrivialModule(ZZ, 1)
        d = CohomologyGroup(self.new, t)(rand_values(r, t, self.ng))
        before = vals(d)
        x = d.evaluate_word([1])
        x[0] += 1
        y = t.act(None, d._val[0])
        y[0] += 1
        self.assertEqual(vals(d), before)

    def test_caller_data_not_mutated(self):
        data = [self.V.coerce([1, 2, 3]) for _ in range(self.ng)]
        keep = [tuple(v) for v in data]
        c = self.H(data)
        data[0][0] = 99
        self.assertEqual(vals(c), keep)
        lst = [[1, 2, 3]] * self.ng
        d = self.H(lst)
        d += d
        d2 = 2 * d
        self.assertEqual(lst, [[1, 2, 3]] * self.ng)
        w = [1, 2, -1]
        d2.evaluate_word(w)
        self.assertEqual(w, [1, 2, -1])

    def test_attributes(self):
        c = self.H.gen(0) if self.H.space().invariants() else self.H.zero()
        with self.assertRaises(KeyError):
            c["liftee"]
        c2 = self.H(c.values())
        c2["liftee"] = 5
        c2["sign_ap"] = -1
        self.assertEqual(c2["liftee"], 5)
        self.assertEqual(c2, c)
        self.assertEqual(hash(c2), hash(c))
        for d in (c2 + c2, c2 - c2, -c2, 3 * c2):
            with self.assertRaises(KeyError):
                d["liftee"]
        self.assertEqual(loads(dumps(c2))["sign_ap"], -1)

    def test_equality_and_hash(self):
        r = rng(3)
        c = self.H(rand_values(r, self.V, self.ng))
        self.assertEqual(2 * c, c + c)
        self.assertEqual(hash(2 * c), hash(c + c))
        self.assertTrue(c - c == 0)
        self.assertFalse(c == 0 and any(v != 0 for v in c.values()))
        other = CohomologyGroup(self.new, self.V)(c.values())
        self.assertEqual((c, hash(c)), (other, hash(other)))
        self.assertEqual(sum([c, c]), 2 * c)
        T = CohomologyGroup(self.new, TrivialModule())
        with self.assertRaises(TypeError):
            c + T.zero()
        with self.assertRaises(TypeError):
            QQ(1) / 2 * c

    def test_clear_cache_and_two_modules(self):
        n, m = nontrivial_data(self.lab, self.new)
        V1 = MatrixModule(ZZ, n, m)
        V2 = MatrixModule(ZZ, n, Scalar(1, n))
        r = rng(5)
        data = rand_values(r, V1, self.ng)
        words = [random_word(r, self.ng, 12) for _ in range(20)]
        a = [tuple(CohomologyGroup(self.new, V1)(data).evaluate_word(w)) for w in words]
        b = [tuple(CohomologyGroup(self.new, V2)(data).evaluate_word(w)) for w in words]
        expected_b = [tuple(CohomologyGroup(self.new, TrivialModule(ZZ, n))(data).evaluate_word(w)) for w in words]
        self.assertEqual(b, expected_b)
        self.assertNotEqual(a, b)
        x = self.new.gen(0)
        y = self.new.gen(1)
        c = CohomologyGroup(self.new, V1)(data)
        self.assertNotEqual([tuple(c.evaluate_word(w, left_act_by=x)) for w in words], [tuple(c.evaluate_word(w, left_act_by=y)) for w in words])
        for w in words:
            self.assertEqual(c.evaluate_word(w, left_act_by=y), V1.act(y, c.evaluate_word(w)))
        H = CohomologyGroup(self.new, V1)
        inv = H.space().invariants()
        g = [vals(H.gen(i)) for i in range(len(inv))]
        S = H.space()
        self.assertIs(H.space(), S)
        g0 = H.gen(0) if inv else None
        H.clear_cache()
        self.assertEqual((V1._cache, H._cache), ({}, {}))
        if inv:
            self.assertIsNot(H.gen(0), g0)
        self.assertEqual(H.space().invariants(), inv)
        self.assertEqual([vals(H.gen(i)) for i in range(len(inv))], g)
        self.assertEqual([tuple(H(data).evaluate_word(w)) for w in words], a)

    def test_presentation_is_snapshotted(self):
        from darmonpoints.groups.store import import_arithgroup
        from ..groups._helpers import stored_fuchsian

        name, data, _ = stored_fuchsian()[0]
        G = import_arithgroup(data, group_class="new")
        H, A = CohomologyGroup(G, TrivialModule()), Abelianization(G)
        inv, ainv = H.space().invariants(), A.abelian_invariants()
        rels = G.get_relation_words()
        G._relation_words = []
        H.clear_cache()
        A.clear_cache()
        self.assertEqual(H.space().invariants(), inv)
        self.assertEqual(A.abelian_invariants(), ainv)
        self.assertEqual(H.relator_words(), rels)
        self.assertNotEqual(CohomologyGroup(G, TrivialModule()).space().invariants(), inv)


def _pickle_objects(level):
    lab, p, old, new = level_pair(level)[0]
    n, m = nontrivial_data(lab, new)
    V = MatrixModule(ZZ, n, m)
    H = CohomologyGroup(new, V)
    r = rng(11)
    ng = len(new.gens())
    c = H(rand_values(r, V, ng))
    c["sign_ap"] = 1
    A = Abelianization(new)
    h = HomologyGroup(new, V)((new([1, 2]), [1, 0, 2]))
    words = [random_word(r, ng, 10) for _ in range(10)]
    H.space()
    c.evaluate_word(words[0])
    return dict(H=H, c=c, A=A, a=A(new([1, -2, 1])), h=h, words=words)


def _summary(o):
    H, c, A, a, h, words = (o[k] for k in "H c A a h words".split())
    return (
        list(H.space().invariants()),
        [vals(H.gen(i)) for i in range(len(H.space().invariants()))],
        vals(c),
        [tuple(c.evaluate_word(w)) for w in words],
        list(A.abelian_invariants()),
        vals(a),
        list(a.vector()),
        vals(h),
        c["sign_ap"],
    )


FRESH = """
import sys, pickle
import sage.all
with open(sys.argv[1], "rb") as f:
    o = pickle.load(f)
from darmonpoints.tests.coh.test_properties import _summary
with open(sys.argv[2], "wb") as f:
    pickle.dump(_summary(o), f)
"""


class TestPickle(unittest.TestCase):
    def test_same_process(self):
        for level in ((3, 10, 1), (5, 6, 1), (7, 6, 5)):
            o = _pickle_objects(level)
            o2 = loads(dumps(o))
            self.assertEqual(_summary(o), _summary(o2))
            for k in ("c", "a", "h"):
                self.assertEqual(o[k], o2[k], k)
                self.assertEqual(hash(o[k]), hash(o2[k]), k)
            self.assertEqual(o2["H"].module._cache == {}, False)  # refilled by the summary above
            self.assertEqual(loads(dumps(o["H"])).module._cache, {})
            self.assertNotIn("space", loads(dumps(o["H"]))._cache)
            count("pickle same process")

    def test_fresh_process(self):
        o = _pickle_objects((5, 6, 1))
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "o.pkl"), os.path.join(d, "s.pkl")
            with open(a, "wb") as f:
                pickle.dump(o, f)
            r = subprocess.run([sys.executable, "-c", FRESH, a, b], capture_output=True, text=True, timeout=900)
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            with open(b, "rb") as f:
                got = pickle.load(f)
        self.assertEqual(got, _summary(o))
        count("pickle fresh process")

    def test_divisor_cocycle_and_unpicklable_action(self):
        lab, p, old, new = d1_pair(5)[0]
        K = _padic.field(p)
        D, data = _padic.divisor_values(lab, K, len(new.gens()))
        c = CohomologyGroup(new, ActionModule(D, act_integer_matrix))(data)
        c2 = loads(dumps(c))
        self.assertEqual(c2, c)
        self.assertEqual(hash(c2), hash(c))
        from ._helpers import rec

        self.assertEqual([rec(v) for v in c2.values()], [rec(v) for v in c.values()])
        self.assertEqual(rec(c2.evaluate_word([1, 2, -1])), rec(c.evaluate_word([1, 2, -1])))
        bad = CohomologyGroup(new, ActionModule(D, lambda g, v: v))(data)
        with self.assertRaises((pickle.PicklingError, AttributeError, TypeError)):
            pickle.dumps(bad)


class TestPrimesAndPrecision(unittest.TestCase):
    """p = 2, 3, 5, 7 by name: divisor valued cocycles (``coh`` itself has no prime)."""

    def run_prime(self, p):
        from darmonpoints.divisors import Divisors

        # Gamma0(11) acts on P^1(Q_{p^2}) by its integer matrices
        lab, _, old, new = d1_pair(3)[0]
        K = Qq(ZZ(p) ** 2, 12, names="a")
        D = Divisors(K)
        r = rng(100 + p)
        ng = len(new.gens())
        a = K.gen()

        N0 = r.randint(5, 10)  # one working precision for all points (director note 2026-12-29)

        def point():
            return (K(r.randint(0, 50)) + a * r.randint(1, 50)).add_bigoh(N0)

        data = [D([(r.choice([1, -1]), point()) for _ in range(2)]) for _ in range(ng)]
        lifted = [D([(n, K(P.lift_to_precision(12)) + K(p) ** P.precision_absolute() * (r.randint(0, 9) + a * r.randint(0, 9))) for P, n in v])
                  for v in data]
        c = CohomologyGroup(new, ActionModule(D, act_integer_matrix))(data)
        cl = CohomologyGroup(new, ActionModule(D, act_integer_matrix))(lifted)
        oc = _padic.old_cohomology(old, D, lambda g, v: g.quaternion_rep.change_ring(K) * v)(data)
        checked = 0
        for _ in range(15):
            w = random_word(r, ng, 5)
            x, y = c.evaluate_word(w), cl.evaluate_word(w)
            z = oc.evaluate(old(w))
            self.assertEqual(sorted((str(P), n) for P, n in x), sorted((str(P), n) for P, n in z), (p, w))
            count("p=%d evaluate = old" % p)
            exact = list(y)
            for P, n in x:
                N = P.precision_absolute()
                self.assertTrue(any((P - Q).add_bigoh(N) == 0 and n == m for Q, m in exact), (p, w, P, exact))
                checked += 1
                count("p=%d lift checks" % p)
        self.assertGreater(checked, 10)

    def test_p2(self):
        self.run_prime(2)

    def test_p3(self):
        self.run_prime(3)

    def test_p5(self):
        self.run_prime(5)

    def test_p7(self):
        self.run_prime(7)

    def test_inexact_zero_value_is_not_zero_point(self):
        from darmonpoints.divisors import Divisors

        lab, _, old, new = d1_pair(3)[0]
        K = Qq(ZZ(9), 12, names="a")
        D = Divisors(K)
        ng = len(new.gens())
        c = CohomologyGroup(new, ActionModule(D, act_integer_matrix))([D([(1, K(0).add_bigoh(3))])] + [D(0)] * (ng - 1))
        P, n = next(iter(c.evaluate_word([1])))
        self.assertEqual(P.precision_absolute(), 3)


class ListModule:
    """A composable duck module with mutable values and no ``copy`` method."""

    composable = True
    exact = False
    finite_free = False

    def zero(self):
        return [[0]]

    def coerce(self, x):
        return x

    def is_zero(self, v):
        return v == [[0]]

    def act(self, g, v):
        return v

    def to_work(self, v):
        return v

    def act_work(self, g, w):
        return w

    def reduce_work(self, w):
        return w

    def from_work(self, w):
        return w


class NoClearCache:
    """A finite free exact duck module (trivial action on ZZ) without ``clear_cache``."""

    composable = False
    exact = True
    finite_free = True

    def __init__(self):
        self.F = ZZ**1

    def base_ring(self):
        return ZZ

    def rank(self):
        return 1

    def zero(self):
        return self.F(0)

    def coerce(self, x):
        return self.F(x)

    def is_zero(self, v):
        return v == 0

    def act(self, g, v):
        return v

    def to_vector(self, v):
        return v

    def from_vector(self, x):
        return self.F(x)

    def basis(self):
        return list(self.F.gens())

    def action_matrix(self, g):
        return identity_matrix(ZZ, 1)


class BorrowingModule(TrivialModule):
    """``coerce`` hands back the caller's vector itself (allowed by the protocol), so ``coh`` must copy."""

    def coerce(self, x):
        return x if getattr(x, "parent", None) is not None and x.parent() is self._F else TrivialModule.coerce(self, x)


def _dual(V):
    return MatrixModule(V.base_ring(), V.rank(), lambda g: V.action_matrix(g**-1).transpose())


class TestVerifyFix(unittest.TestCase):
    """Findings of the verification of the review fixes."""

    def test_homology_class_values_are_copies(self):
        lab, p, old, new = level_pair((5, 6, 1))[0]
        V = BorrowingModule(ZZ, 2)
        data = [V.zero().__copy__() for _ in new.gens()]
        h = HomologyGroup(new, V)(data)
        data[0][0] = 7
        self.assertEqual(h.values()[0], V.zero(), "constructor")
        x = h.values()[1]
        x[0] = 9
        self.assertEqual(h.values()[1], V.zero(), "values()")

    def _field_groups(self):
        fu = {l: new for l, p, old, new in fuchsian_groups()}
        out = [(l, fu[l]) for l in ("fuchsian EO_10_1", "fuchsian EO_6_1", "fuchsian EO_10_3", "fuchsian EO_6_5", "fuchsian EO_6_7") if l in fu]
        return out + [(l, new) for l, p, old, new in level_pair((3, 10, 1))]

    def run_field(self, R):
        p = R.characteristic()
        for lab, G in self._field_groups():
            inv = Abelianization(G).abelian_invariants()
            n, m = nontrivial_data(lab, G)
            for name, V in (("triv", TrivialModule(R, 1)), ("adjoint", MatrixModule(R, n, m))):
                H = CohomologyGroup(G, V)
                d = H.dimension()
                if name == "triv":  # Hom(G^ab, R)
                    self.assertEqual(d, len([o for o in inv if o == 0 or (p and o % p == 0)]), (lab, R))
                self.assertEqual(d, HomologyGroup(G, _dual(V)).rank(), (lab, R, name))
                gens = H.gens()
                self.assertEqual(len(gens), d)
                for i, c in enumerate(gens):
                    self.assertTrue(c.check_cocycle_property(), (lab, R, name, i))
                    self.assertEqual(c.vector(), H.space().gen(i), (lab, R, name, i))
                    self.assertFalse(c.is_zero())
                A = HomologyGroup(G, V)
                for i, h in enumerate(A.gens()):
                    self.assertEqual(h.vector(), A.space().gen(i), (lab, R, name, i))
                count("field %s" % R, d)

    def test_field_p2(self):
        self.run_field(GF(2))

    def test_field_p3(self):
        self.run_field(GF(3))

    def test_field_QQ(self):
        self.run_field(QQ)

    def test_non_field_ring_raises(self):
        lab, p, old, new = level_pair((3, 10, 1))[1]
        r = rng(331)
        ng = len(new.gens())
        for N in (4, 9):
            V = TrivialModule(Zmod(N), 2)
            data = [[r.randint(-50, 50), r.randint(-50, 50)] for _ in range(ng)]
            c = CohomologyGroup(new, V)(data)
            z = CohomologyGroup(new, TrivialModule(ZZ, 2))(data)
            for _ in range(30):  # evaluation needs no space()
                w = random_word(r, ng, 8)
                self.assertEqual(list(c.evaluate_word(w)), [V.base_ring()(x) for x in z.evaluate_word(w)], (N, w))
            for f in (CohomologyGroup(new, V).space, HomologyGroup(new, V).space, c.is_zero, lambda: CohomologyGroup(new, V).gen(0)):
                with self.assertRaisesRegex(NotImplementedError, "ZZ or a field"):
                    f()

    def run_padic(self, p):
        """Random lift oracle: the exact values of any lifts of the inputs agree to the claimed precision."""
        r = rng(970 + p)
        for lab, G in self._field_groups():
            n, m = nontrivial_data(lab, G)
            ng = len(G.gens())
            for K in (Zp(p, 12), Qp(p, 12)):
                V = MatrixModule(K, n, m)
                precs = [[r.randint(2, 9) for _ in range(n)] for _ in range(ng)]
                exact = [[ZZ(r.randint(-10**6, 10**6)) * p ** r.randint(0, 3) for _ in range(n)] for _ in range(ng)]
                data = [[K(x).add_bigoh(k) for x, k in zip(a, b)] for a, b in zip(exact, precs)]
                lifts = [[x + p**k * r.randint(-50, 50) for x, k in zip(a, b)] for a, b in zip(exact, precs)]
                c = CohomologyGroup(G, V)(data)
                e = CohomologyGroup(G, MatrixModule(ZZ, n, m))(lifts)
                for t in range(12):
                    w = random_word(r, ng, 8)
                    g = G.gen(r.randrange(ng)) if t % 2 else None
                    if not w:
                        continue
                    for a, b in zip(c.evaluate_word(w, left_act_by=g), e.evaluate_word(w, left_act_by=g)):
                        self.assertGreaterEqual((a - K(b)).valuation(), a.precision_absolute(), (lab, p, w))
                        count("p=%d module lift checks" % p)
                s = c + c - c
                for u, v in zip(s.values(), data):
                    self.assertEqual([a.precision_absolute() for a in u], [a.precision_absolute() for a in v])

    def test_padic_module_p2(self):
        self.run_padic(2)

    def test_padic_module_p3(self):
        self.run_padic(3)

    def test_is_zero_of_zero_values_as_old(self):
        """Pre-existing: ``is_zero`` of zero ``OCVn`` / meromorphic values is False (they define only ``__nonzero__``)."""
        from darmonpoints.meromorphic import MeromorphicFunctions
        from darmonpoints.ocmodule import OCVn

        K = _padic.field(3)
        Mer = MeromorphicFunctions(K, ZZ(3), 8)
        for V, v in ((OCVn(3, 6), OCVn(3, 6)(list(range(1, 7)))), (Mer, _padic.mer_values("x", K, 3, 1)[1][0])):
            A = ActionModule(V, _trivial)
            for z in (v - v, A.zero()):
                self.assertEqual(A.is_zero(z), z.is_zero())
                self.assertFalse(A.is_zero(z))


class TestReviewFix(unittest.TestCase):
    """Findings of the review of part i."""

    def test_divisor_values_share_no_data(self):
        from ._helpers import rec

        lab, p, old, new = level_pair((5, 6, 1))[0]
        K = _padic.field(5)
        D, data = _padic.divisor_values(lab, K, len(new.gens()))
        c = CohomologyGroup(new, ActionModule(D, _padic.act_matrix_flt))(data)
        before = [rec(v) for v in c.values()]

        def spoil(x):
            x._ptdict[next(iter(x._ptdict))] = K(1234)
            x._data.clear()

        spoil(c.evaluate_word([1]))
        self.assertEqual([rec(v) for v in c.values()], before, "evaluate")
        spoil(c.values()[0])
        self.assertEqual([rec(v) for v in c.values()], before, "values")
        spoil(data[0])
        self.assertEqual([rec(v) for v in c.values()], before, "constructor")
        x = c.values()[1]
        self.assertIs(x.parent(), D)
        for P, n in x:
            self.assertIs(P.parent(), K)

    def test_meromorphic_values_share_no_data(self):
        from ._helpers import rec

        lab, p, old, new = level_pair((5, 6, 1))[0]
        K = _padic.field(5)
        Mer, data = _padic.mer_values(lab, K, 5, len(new.gens()))
        c = CohomologyGroup(new, ActionModule(Mer, _padic.act_matrix_flt))(data)
        before = [rec(v) for v in c.values()]
        for spoil_me in (lambda: c.evaluate_word([1]), lambda: c.values()[0], lambda: data[0]):
            x = spoil_me()
            x._value[0] += 1
            self.assertEqual([rec(v) for v in c.values()], before)
        self.assertIs(c.values()[0].parent(), Mer)

    def test_duck_module_without_copy(self):
        lab, p, old, new = level_pair((5, 6, 1))[0]
        ng = len(new.gens())
        c = CohomologyGroup(new, ListModule())([[[i]] for i in range(ng)])
        x = c.evaluate_word([1])
        x[0][0] = 99
        self.assertEqual(c.values(), [[[i]] for i in range(ng)])
        c.values()[0][0][0] = 99
        self.assertEqual(c.values()[0], [[0]])

    def test_matrix_module_composable_only_if_exact(self):
        from sage.all import Zp

        one = Scalar(1, 2)
        self.assertTrue(MatrixModule(ZZ, 2, one).composable)
        self.assertFalse(MatrixModule(Zp(5, 10), 2, one).composable)
        self.assertTrue(TrivialModule(Zp(5, 10), 1).composable)

    def test_ab_to_G_across_instances(self):
        lab, p, old, new = level_pair((5, 6, 1))[0]
        A1, A2 = Abelianization(new), Abelianization(new)
        g = new([1, 2, 2])
        a = A1(g)
        want = A1.ab_to_G(a).quaternion_rep
        for x in (A2.ab_to_G(a), A1.ab_to_G(loads(dumps(a))), A1.ab_to_G(A2(g))):
            self.assertIs(x.parent(), new)
            self.assertEqual(x.quaternion_rep, want)
        self.assertEqual(vals(a + A2(g)), vals(2 * a))
        self.assertEqual(vals(a - A2(g)), vals(0 * a))
        T1, T2 = CohomologyGroup(new, TrivialModule()), CohomologyGroup(new, TrivialModule())
        self.assertTrue(T1.zero() + T2.zero() == 0)
        other = level_pair((3, 10, 1))[0][3]
        with self.assertRaises(TypeError):
            A1.ab_to_G(Abelianization(other).zero())
        with self.assertRaises(TypeError):
            A1.ab_to_G(HomologyGroup(new, TrivialModule(ZZ, 3)).zero())

    def test_clear_cache_is_optional(self):
        lab, p, old, new = level_pair((5, 6, 1))[0]
        for H in (CohomologyGroup(new, NoClearCache()), HomologyGroup(new, NoClearCache())):
            inv = H.space().invariants()
            H.clear_cache()
            self.assertEqual(H.space().invariants(), inv)

    def test_is_zero_of_coboundaries(self):
        from darmonpoints.cohomology_abstract import CohomologyGroup as OldCG

        from ._helpers import exact_modules

        for level in ((3, 10, 1), (5, 6, 1), (7, 6, 5)):
            lab, p, old, new = level_pair(level)[0]
            name, V_old, V_new = exact_modules(lab, old, new)[-1]
            v = V_new.coerce([1, 2, 3])
            data = [V_new.act(g, v) - v for g in new.gens()]
            self.assertTrue(any(x != 0 for x in data), lab)
            c = CohomologyGroup(new, V_new)(data)
            self.assertTrue(c.is_zero(), lab)
            self.assertFalse(c == 0)
            self.assertTrue(OldCG(old, V_old)([V_old(list(x)) for x in data]).is_zero(), lab)
            count("is_zero coboundary")

    def test_action_module_is_zero(self):
        lab, p, old, new = level_pair((5, 6, 1))[0]
        K = _padic.field(5)
        D, data = _padic.divisor_values(lab, K, len(new.gens()))
        V = ActionModule(D, _padic.act_matrix_flt)
        self.assertFalse(V.is_zero(data[0]))
        self.assertTrue(V.is_zero(V.zero()))
        H = CohomologyGroup(new, V)
        self.assertFalse(H(data) == 0)
        self.assertFalse(H(data).is_zero())
        self.assertTrue(H.zero().is_zero())

    def test_valuation(self):
        from darmonpoints.cohomology_abstract import CohomologyGroup as OldCG
        from darmonpoints.ocmodule import OCVn

        from ..groups._helpers import outcome

        for level in ((3, 10, 1), (5, 6, 1), (7, 6, 5)):
            lab, p, old, new = level_pair(level)[1]
            ng = len(new.gens())
            values = [ZZ(p) ** 2 * (i + 2) for i in range(ng)]
            a = OldCG(old, ZZ)(values)
            b = CohomologyGroup(new, ActionModule(ZZ, _trivial))(values)
            self.assertEqual(b.valuation(p), 2)
            for q in (p, 2, 11, None):
                self.assertEqual(outcome(lambda: a.valuation(q))[0], outcome(lambda: b.valuation(q))[0], (lab, q))
                if q is not None:
                    self.assertEqual(a.valuation(q), b.valuation(q), (lab, q))
            V = OCVn(p, 6)
            values = [V([ZZ(p) ** 3 * (i + j + 1) for j in range(6)]) for i in range(ng)]
            a = _padic.old_cohomology(old, V, lambda g, v: V.Sigma0()(g.matrix()) * v)(values)
            b = CohomologyGroup(new, _padic.OCAdapter(V))(values)
            for q in (p, None):
                self.assertEqual(outcome(lambda: a.valuation(q)), outcome(lambda: b.valuation(q)), (lab, q))
            count("valuation")


if __name__ == "__main__":
    unittest.main()
