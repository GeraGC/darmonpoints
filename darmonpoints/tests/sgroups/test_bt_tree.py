"""WP 2c part i: ``sgroups.bt_tree`` against Sage's ``BruhatTitsTree`` (oracle, imported here only) on seeded random
matrices over ZZ and Qp (precision 10..40, non-trivial determinant valuation), p = 2, 3, 5, 7, 11 by name, plus the
``Edge`` class (the old ``BTEdge``) and a random-LIFT soundness test of the claimed precision.
"""
import time
import unittest

import sage.all  # noqa: F401
from sage.all import ZZ, Qp, matrix
from sage.modular.btquotients.btquotient import BruhatTitsTree as SageTree

from darmonpoints.sgroups.bt_tree import BruhatTitsTree, Edge

from ._helpers import count, dump_counts, rng, seed_of

N = 400  # matrices per prime and kind


def tearDownModule():
    dump_counts("test_bt_tree")


def random_int_matrix(r, p):
    """A random invertible integer matrix whose entries and determinant have random p-adic valuations."""
    while True:
        k = [r.randint(0, 4) for _ in range(4)]
        ent = [p ** k[i] * r.randint(-p ** r.randint(1, 5), p ** r.randint(1, 5)) for i in range(4)]
        if r.random() < 0.3:
            ent[r.randint(0, 3)] = 0
        if r.random() < 0.3:  # force a non-trivial determinant valuation: rows proportional modulo a power of p
            e = r.randint(1, 5)
            ent[2], ent[3] = ent[0] * r.randint(1, 20) + p**e * r.randint(0, 9), ent[1] * r.randint(1, 20) + p**e * r.randint(0, 9)
        M = matrix(ZZ, 2, 2, ent)
        if M.determinant() != 0:
            return M


def random_padic_matrix(r, p, prec):
    R = Qp(p, prec)
    while True:
        ent = []
        for _ in range(4):
            v = r.randint(0, 3)
            ent.append(R(r.randint(1, p**prec)) * R(p) ** v if r.random() > 0.15 else R(0, r.randint(1, prec)))
        M = matrix(R, 2, 2, ent)
        d = M.determinant()
        if d != 0 and d.valuation() < prec - 2:
            return M


def mat_data(m):
    return tuple(int(x) for x in m.list())


class TreeVsSage:
    p = None

    def setUp(self):
        self.T, self.S = BruhatTitsTree(self.p), SageTree(self.p)

    def compare(self, M, tag):
        T, S = self.T, self.S
        e_new, e_old = T.edge(M), S.edge(M)
        self.assertEqual(e_new, e_old, (tag, M))
        self.assertEqual(type(e_new), type(e_old))
        self.assertTrue(e_new.is_immutable())
        v_new, v_old = T.vertex(M), S.vertex(M)
        self.assertEqual(v_new, v_old, (tag, M))
        self.assertTrue(v_new.is_immutable())
        self.assertEqual(T.opposite(M), S.opposite(M), (tag, M))
        self.assertEqual(T.opposite(e_new), S.opposite(e_old))
        self.assertEqual(T.origin(M), S.origin(M), (tag, M))
        self.assertEqual(T.target(M), S.target(M), (tag, M))
        self.assertEqual(T.origin(e_new, normalized=True), S.origin(e_old, normalized=True))
        self.assertEqual(T.target(e_new, normalized=True), S.target(e_old, normalized=True))
        for k in ("edge", "vertex", "opposite", "opposite_e", "origin", "target", "origin_n", "target_n"):
            count("bt_tree.%s.p%d" % (k, self.p))

    def test_random_integer_matrices(self):
        r = rng(seed_of("bt-int-%d" % self.p))
        for _ in range(N):
            self.compare(random_int_matrix(r, self.p), "int")

    def test_random_padic_matrices(self):
        r = rng(seed_of("bt-padic-%d" % self.p))
        for i in range(N):
            self.compare(random_padic_matrix(r, self.p, r.randint(10, 40)), "padic")

    def test_leaving_entering_edges(self):
        r = rng(seed_of("bt-leave-%d" % self.p))
        T, S = self.T, self.S
        self.assertEqual(T.edges_leaving_origin(), S.edges_leaving_origin())
        for _ in range(60):
            v = S.vertex(random_int_matrix(r, self.p))
            self.assertEqual(T.leaving_edges(v), S.leaving_edges(v))
            self.assertEqual(T.entering_edges(v), S.entering_edges(v))
            self.assertEqual(len(set(T.leaving_edges(v))), self.p + 1)
            M = random_padic_matrix(r, self.p, 20)
            self.assertEqual(T.leaving_edges(M), S.leaving_edges(M))
            self.assertEqual(T.entering_edges(M), S.entering_edges(M))
            count("bt_tree.leaving_entering.p%d" % self.p, 2)

    def test_structure(self):
        # independent of Sage: opposite is an involution on normal forms, origin/target swap, p+1 edges leave a vertex
        r = rng(seed_of("bt-struct-%d" % self.p))
        T = self.T
        for _ in range(100):
            e = T.edge(random_int_matrix(r, self.p))
            self.assertEqual(T.opposite(T.opposite(e)), e)
            self.assertEqual(T.origin(T.opposite(e)), T.target(e))
            self.assertEqual(T.target(T.opposite(e)), T.origin(e))
            self.assertIn(e, T.leaving_edges(T.origin(e)))
            self.assertIn(e, T.entering_edges(T.target(e)))
            self.assertNotEqual(e, T.opposite(e))
            count("bt_tree.structure.p%d" % self.p)

    def test_lift_soundness(self):
        # a p-adic matrix whose entries are known modulo p^P stands for every integer matrix congruent to it: when
        # v(det) - v0 + 1 <= P (v0 the least valuation of an entry: the scaled matrix is known modulo p^(P - v0) and the
        # edge depends on it modulo p^(1 + v(det) - 2 v0)) the edge, vertex, opposite and origin are the same for all lifts
        r = rng(seed_of("bt-lift-%d" % self.p))
        T = self.T
        done = 0
        while done < 60:
            P = r.randint(4, 14)
            R = Qp(self.p, P + 6)
            ent = [R(r.randint(1, self.p ** (P + 3))) * R(self.p) ** r.randint(0, 2) for _ in range(4)]
            if r.random() < 0.5:  # make the determinant divisible by a power of p (a unit pivot keeps the entries integral)
                ent[0] = R(r.randint(1, self.p ** (P + 3)) * self.p + 1)
                ent[3] = ent[1] * ent[2] / ent[0] + R(self.p) ** r.randint(1, P)
            ent = [x.add_bigoh(x.valuation() + P) for x in ent]
            M = matrix(R, 2, 2, ent)
            base = [int(ZZ(x.lift())) for x in M.list()]
            vals = [x.valuation() for x in M.list()]
            v0 = min(vals)
            det = base[0] * base[3] - base[1] * base[2]
            if det == 0:
                continue
            vdet = ZZ(det).valuation(self.p)
            if vdet - v0 + 1 > P or vdet < 2 * v0:
                continue
            done += 1
            for _ in range(12):
                lifted = matrix(ZZ, 2, 2, [b + self.p ** x.precision_absolute() * r.randint(-9, 9) for b, x in zip(base, M.list())])
                self.assertEqual(T.edge(lifted), T.edge(M), (M, lifted))
                self.assertEqual(T.vertex(lifted), T.vertex(M))
                self.assertEqual(T.opposite(lifted), T.opposite(M))
                self.assertEqual(T.origin(lifted), T.origin(M))
                count("bt_tree.lifts.p%d" % self.p, 4)


class TestP2(TreeVsSage, unittest.TestCase):
    p = 2


class TestP3(TreeVsSage, unittest.TestCase):
    p = 3


class TestP5(TreeVsSage, unittest.TestCase):
    p = 5


class TestP7(TreeVsSage, unittest.TestCase):
    p = 7


class TestP11(TreeVsSage, unittest.TestCase):
    p = 11


class TestTreeMisc(unittest.TestCase):
    def test_not_prime(self):
        for bad in (1, 4, 9, 15):
            with self.assertRaises(ValueError) as cm:
                BruhatTitsTree(bad)
            self.assertEqual(str(cm.exception), "input (%d) must be prime" % bad)
            with self.assertRaises(ValueError):
                SageTree(bad)

    def test_singular_matrices(self):
        T = BruhatTitsTree(3)
        for ent in ([0, 0, 0, 0], [1, 2, 2, 4], [3, 0, 0, 0], [9, 3, 3, 1]):
            with self.assertRaises(NotImplementedError):
                T.edge(matrix(ZZ, 2, 2, ent))
            with self.assertRaises(NotImplementedError):
                T.vertex(matrix(ZZ, 2, 2, ent))

    def test_documented_examples_equal_sage(self):
        # the doctest of Sage's class, p = 5
        p = 5
        T, S = BruhatTitsTree(p), SageTree(p)
        m = matrix(ZZ, 2, 2, [p**5, p**2, p**3, 1 + p + p * 3])
        self.assertEqual(T.edge(m), S.edge(m))
        self.assertEqual(list(T.origin(T.edge(m)).list()), [25, 0, 21, 125])
        self.assertEqual(list(T.target(T.edge(m)).list()), [25, 0, 21, 625])

    def test_inexact_zero_entry_is_zero_at_its_lift(self):
        # an inexact zero O(p^10) is lifted to 0 (as Sage's tree does): [[1, O(p^10)], [0, 1]] is the identity edge
        R = Qp(5, 20)
        M = matrix(R, 2, 2, [1, R(0, 10), 0, 1])
        T, S = BruhatTitsTree(5), SageTree(5)
        self.assertEqual(T.edge(M), S.edge(M))
        self.assertEqual(T.vertex(M), S.vertex(M))
        count("bt_tree.inexact_zero")

    def test_tree_equality_and_hash(self):
        self.assertEqual(BruhatTitsTree(7), BruhatTitsTree(7))
        self.assertNotEqual(BruhatTitsTree(7), BruhatTitsTree(5))
        self.assertEqual(hash(BruhatTitsTree(7)), hash(BruhatTitsTree(7)))
        self.assertEqual(BruhatTitsTree(7)._p, 7)
        self.assertEqual(BruhatTitsTree(7).p, 7)
        self.assertEqual(type(BruhatTitsTree(7).p), type(ZZ(7)))

    def test_edge_class(self):
        e = Edge(True, ZZ(5))
        rev, gamma = e
        self.assertEqual((rev, gamma), (True, 5))
        self.assertEqual(list(e), [True, 5])
        self.assertEqual(repr(e), "(5)^-")
        self.assertEqual(repr(Edge(False, ZZ(5))), "(5)^+")
        self.assertEqual(e, Edge(True, ZZ(5)))
        self.assertNotEqual(e, Edge(False, ZZ(5)))
        self.assertNotEqual(e, Edge(True, ZZ(6)))
        self.assertEqual(hash(e), hash(Edge(True, ZZ(5))))
        self.assertEqual({e: 1}[Edge(True, ZZ(5))], 1)
        with self.assertRaises(AttributeError):
            e.reverse = False
        with self.assertRaises(AttributeError):
            e.gamma = 3
        with self.assertRaises(AttributeError):
            e.other = 3
        with self.assertRaises(AttributeError):
            del e._gamma
        # gamma is made immutable when it can be
        m = matrix(ZZ, 2, 2, [1, 0, 0, 1])
        Edge(False, m)
        self.assertTrue(m.is_immutable())

    def test_speed_ratio_reported(self):
        # report-only: the own port against Sage's tree on 10^4 edges of p-adic matrices at precision 20 (open decision 2)
        r = rng(seed_of("bt-speed"))
        T, S = BruhatTitsTree(7), SageTree(7)
        mats = [random_padic_matrix(r, 7, 20) for _ in range(2000)]
        t0 = time.time()
        a = [T.opposite(T.edge(M)) for M in mats]
        t1 = time.time()
        b = [S.opposite(S.edge(M)) for M in mats]
        t2 = time.time()
        self.assertEqual(a, b)
        from ._helpers import COUNTS

        COUNTS["bt_tree.speed_new_over_sage_x1000"] = int(1000 * (t1 - t0) / (t2 - t1))


if __name__ == "__main__":
    unittest.main()
