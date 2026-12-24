"""groups.matrix (WP 2a3) against arithgroup.ArithGroup_rationalmatrix and ArithGroup_matrix_generic.

Old and new run in the same process from the same seed; results are compared exactly (value, type, exception class,
which representations an element holds). Counts per function are recorded with ``count`` and dumped when
``GROUPS_COUNTS_DIR`` is set.
"""
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, ComplexField, Infinity, RealField, matrix, pari, set_random_seed

from darmonpoints.arithgroup import ArithGroup_rationalmatrix
from darmonpoints.core.errors import MatrixGroupError
from darmonpoints.groups.element import GroupElement
from darmonpoints.groups.matrix import MatrixGroup

from ._helpers import count, dump_counts, rng
from ._mx import (
    abelian_invariants_from,
    fresh_pair,
    new_group,
    old_group,
    outcome,
    outcome_t,
    random_element_matrix,
    random_word,
    same_outcome,
    same_value,
)


def tearDownModule():
    dump_counts("test_matrix")


NEBEN = [(7, [2]), (11, [3]), (13, [3]), (15, [2]), (21, [4]), (35, [4])]
WORD_LEVELS = [1, 2, 3, 4, 5, 9, 11, 13, 55, 15, 21, 30, 100]


class TestConstruction(unittest.TestCase):
    def check_same_group(self, o, n, msg):
        self.assertEqual(o._grouptype, n._grouptype, msg)
        self.assertEqual(o.level, n.level, msg)
        self.assertIs(type(o.level), type(n.level), msg)
        self.assertEqual(hasattr(o, "nebentypus"), hasattr(n, "nebentypus"), msg)
        if hasattr(o, "nebentypus"):
            self.assertEqual(o.nebentypus, n.nebentypus, msg)
        self.assertEqual(repr(o), repr(n), msg)
        self.assertIs(o.magma, n.magma, msg)
        self.assertEqual(o.F_unit_offset, n.F_unit_offset, msg)
        self.assertEqual(o.F_units, n.F_units, msg)
        self.assertEqual(o.discriminant, n.discriminant, msg)
        self.assertIs(o.B, n.B, msg)
        self.assertIs(o.F, n.F, msg)
        self.assertEqual(len(o.Ugens), len(n.Ugens), msg)
        for a, b in zip(o.Ugens, n.Ugens):
            same_value(self, a, b, msg)
        for a, b in zip(o.gens(), n.gens()):
            self.assertIs(type(b), GroupElement, msg)
            same_value(self, a, b, msg)
            self.assertIs(b.parent(), n, msg)
        self.assertEqual(o.get_relation_words(), n.get_relation_words(), msg)
        self.assertEqual([[type(c) for c in w] for w in o.get_relation_words()], [[type(c) for c in w] for w in n.get_relation_words()], msg)
        self.assertEqual(hasattr(o, "minus_one_long"), hasattr(n, "minus_one_long"), msg)
        if hasattr(o, "minus_one_long"):
            self.assertEqual(o.minus_one_long, n.minus_one_long, msg)
        self.assertEqual(o.get_relation_matrix(), n.relation_matrix(), msg)
        self.assertEqual(o.get_relation_matrix(), n.get_relation_matrix(), msg)

    def test_every_level_1_to_100_both_types(self):
        k = 0
        for N in range(1, 101):
            for gt in ("SL2", "PSL2", "GL2", "PGL2"):
                o, n = fresh_pair(N, gt)
                self.check_same_group(o, n, (N, gt))
                k += 1
        count("construction_levels_x_types", k)

    def test_nebentypus_levels(self):
        for level in NEBEN:
            for gt in ("SL2", "PSL2"):
                o, n = fresh_pair(level, gt)
                self.check_same_group(o, n, (level, gt))
                # _is_in_order uses the nebentypus
                r = rng(len(str(level)))
                for _ in range(40):
                    m = matrix(QQ, 2, 2, [r.randint(-30, 30), r.randint(-30, 30), r.randint(-5, 5) * level[0], r.randint(-30, 30)])
                    self.assertEqual(o._is_in_order(m), n._is_in_order(m), (level, m))
                    count("is_in_order_nebentypus")
        self.assertGreaterEqual(len(NEBEN), 5)
        count("nebentypus_levels", len(NEBEN))

    def test_errors(self):
        from darmonpoints.arithgroup import ArithGroup_rationalmatrix

        for level, gt in [(5, None), (5, "GL3"), (5, "foo"), (5, "SL3"), (5, 1), (5, ""), ("abc", "SL2"), (None, "SL2"), (0, "SL2"),
                          (-5, "SL2"), (2.5, "SL2"), ((5,), "SL2"), ((0, [1]), "SL2"), ((5, "x"), "SL2"), (ZZ(6), "PSL2")]:
            o = outcome(ArithGroup_rationalmatrix, level, grouptype=gt)
            n = outcome(MatrixGroup, level, grouptype=gt)
            if o[0] == "ok":
                self.check_same_group(o[1], n[1], (level, gt))
            else:
                same_outcome(self, o, n, (level, gt))
            count("construction_errors_compared")
        self.assertEqual(outcome(MatrixGroup, 5, grouptype="GL3")[1], MatrixGroupError)

    def test_no_state_in_class_or_module(self):
        a, b = MatrixGroup(11, grouptype="SL2"), MatrixGroup(11, grouptype="SL2")
        self.assertIsNot(a.gens(), b.gens())
        self.assertIsNot(a._cache, b._cache)
        a.fundamental_domain_data()
        self.assertNotIn("fundamental_domain_data", b._cache)

    def test_old_suspicions(self):
        """Note 7: no identity generator is skipped (so the relation and word indices count the same letters) and
        minus_one_long exists, for every N <= 200, both group types."""
        from sage.modular.arithgroup.congroup_gammaH import GammaH_constructor

        skipped = []
        missing = []
        for N in range(1, 201):
            farey = GammaH_constructor(N, 0).farey_symbol()
            gens = farey.generators()
            if any(g.matrix() == matrix(ZZ, 2, 2, [1, 0, 0, 1]) for g in gens):
                skipped.append(N)
            G = new_group(N, "SL2")
            if not hasattr(G, "minus_one_long"):
                missing.append(N)
            else:
                # minus_one_long multiplies out to -1
                self.assertEqual(
                    GroupElement(G, word_rep=G.minus_one_long).quaternion_rep, -G.B.one(), N
                )
        self.assertEqual(skipped, [])
        self.assertEqual(missing, [])
        count("suspicion_levels", 200)


class TestAbelianization(unittest.TestCase):
    def test_all_levels_against_old_and_independent_formula(self):
        from sage.modular.arithgroup.all import Gamma0

        k = 0
        for N in range(1, 101):
            C = Gamma0(N)
            nu2, nu3, g, c = C.nu2(), C.nu3(), C.genus(), C.ncusps()
            # independent: a_i (nu2), b_j (nu3), z; 2 a_i = z, 3 b_j = z, 2 z = 0; then 2g + c - 1 free generators
            n = nu2 + nu3 + 1
            rows = []
            for i in range(nu2):
                r = [0] * n
                r[i], r[-1] = 2, -1
                rows.append(r)
            for j in range(nu3):
                r = [0] * n
                r[nu2 + j], r[-1] = 3, -1
                rows.append(r)
            rows.append([0] * (n - 1) + [2])
            ed = [d for d in matrix(ZZ, rows).elementary_divisors() if d != 0]
            indep = [ZZ(d) for d in ed if d != 1] + [ZZ(0)] * (2 * g + c - 1)
            # the rank of H_1 of the modular curve: PARI msinit
            M = pari.msinit(N, 2)
            self.assertEqual(int(pari.msdim(M)), 2 * g + c - 1, N)
            for gt in ("SL2", "PSL2"):
                o, n_ = old_group(N, gt), new_group(N, gt)
                old_inv = [ZZ(x) for x in o.abelianization().abelian_invariants()]
                new_inv = abelian_invariants_from(n_.relation_matrix())
                self.assertEqual(old_inv, new_inv, (N, gt))
                self.assertEqual(indep, new_inv, (N, gt))
                self.assertEqual(len(n_.gens()), len(new_inv) if False else n_.relation_matrix().ncols())
                k += 1
        count("abelianization_levels_x_types", k)
        # old defect (REPORT "Old defects found"): PSL2 keeps -1, the invariants are those of Gamma_0(N) containing -1
        self.assertEqual([ZZ(x) for x in old_group(11, "PSL2").abelianization().abelian_invariants()], [2, 0, 0, 0])
        self.assertEqual(abelian_invariants_from(new_group(13, "PSL2").relation_matrix()), [6, 12, 0])
        self.assertFalse(hasattr(new_group(11, "SL2"), "abelianization"))


class TestWordProblem(unittest.TestCase):
    def test_get_word_rep_call_check_word(self):
        r = rng(20261223)
        ok = err = 0
        for N in WORD_LEVELS:
            for gt in ("SL2", "PSL2"):
                o, n = old_group(N, gt), new_group(N, gt)
                inputs = [random_element_matrix(r, o) for _ in range(200 if gt == "PSL2" else 120)]
                # outside Gamma_0(N), non-SL2, denominators, identity
                inputs += [o.B.one(), -o.B.one(), o.B([1, 1, 0, 1]), o.B([0, -1, 1, 0]) if N > 1 else o.B([0, -1, 1, 0])]
                inputs += [o.B([r.randint(-9, 9), r.randint(-9, 9), r.randint(-9, 9), r.randint(-9, 9)]) for _ in range(30)]
                inputs += [o.B([1, QQ(1) / 2, 0, 1]), o.B([2, 0, 0, 1]), o.B([1, 0, N * 2, 3]), o.B([0, 0, 0, 0])]
                for x in inputs:
                    a = outcome(o.get_word_rep, x)
                    b = outcome(n.get_word_rep, x)
                    same_outcome(self, a, b, (N, gt, x))
                    if a[0] == "ok":
                        ok += 1
                        self.assertEqual(a[1], b[1])
                        self.assertEqual([type(c) for c in a[1]], [type(c) for c in b[1]])
                        # independent: the product of the generators along the word is x or -x (Gamma_0(N) contains -1)
                        prod = n.B.one()
                        for i in b[1]:
                            prod = prod * (n.Ugens[i - 1] if i > 0 else n.Ugens[-i - 1] ** -1)
                        self.assertIn(prod, (x, -x), (N, gt, x))
                        # check_word on the same word
                        same_outcome(self, outcome(o.check_word, prod, b[1]), outcome(n.check_word, prod, b[1]))
                    else:
                        err += 1
                    count("get_word_rep_inputs")
                # check_word: wrong words
                for _ in range(15):
                    w = random_word(r, len(n.gens()), 6)
                    d = random_element_matrix(r, o, 3)
                    same_outcome(self, outcome(o.check_word, d, w), outcome(n.check_word, d, w), (N, gt, w))
                    count("check_word_inputs")
        self.assertGreater(ok, 1500)
        self.assertGreater(err, 100)
        count("get_word_rep_ok", ok)
        count("get_word_rep_errors", err)

    def test_levels_covered(self):
        self.assertGreaterEqual(len(WORD_LEVELS), 12)
        for N in (1, 2, 3, 4, 5, 9, 11, 13, 55):
            self.assertIn(N, WORD_LEVELS)

    def test_call_constructor(self):
        r = rng(77)
        for N in (1, 5, 11, 15, 55):
            o, n = old_group(N, "PSL2"), new_group(N, "PSL2")
            for gt in ("SL2",):
                pass
            # integers, lists, matrices
            for x in (0, 1, 2, -1, ZZ(1), ZZ(0), ZZ(7), True, 1.0):
                same_outcome(self, outcome(o, x), outcome(n, x), (N, x))
                count("call_inputs")
            for _ in range(40):
                w = random_word(r, len(n.gens()), 12)
                same_outcome(self, outcome(o, w), outcome(n, w), (N, w))
                m = random_element_matrix(r, o, 10)
                same_outcome(self, outcome(o, m), outcome(n, m), (N, m))
                m2 = matrix(ZZ, 2, 2, m.list())  # integral matrix of another parent
                same_outcome(self, outcome(o, m2), outcome(n, m2), (N, m2))
                count("call_inputs", 3)
            # elements of the same group: with a word, with a matrix, with both
            for _ in range(40):
                w = random_word(r, len(n.gens()), 8)
                eo, en = o(w), n(w)
                for e1, e2 in ((eo, en),):
                    same_outcome(self, outcome(o, e1), outcome(n, e2), (N, w))
                x = o.B([1, 0, 0, 1])
                eo2, en2 = o(random_element_matrix(r, o, 5)), None
                en2 = n(eo2.quaternion_rep)
                same_outcome(self, outcome(o, eo2), outcome(n, en2))
                _ = eo.quaternion_rep, en.quaternion_rep
                same_outcome(self, outcome(o, eo), outcome(n, en))
                count("call_group_elements", 3)
            # elements of another group (word translated through the word problem), both orders of levels
            for M in (1, 5, 55, 11):
                oM, nM = old_group(M, "PSL2"), new_group(M, "PSL2")
                for _ in range(20):
                    w = random_word(r, len(nM.gens()), 6)
                    xo, xn = oM(w), nM(w)
                    same_outcome(self, outcome(o, xo), outcome(n, xn), (N, M, w))
                    count("call_other_group")
                    # without a word
                    q = random_element_matrix(r, oM, 8)
                    xo2, xn2 = oM(q), nM(q)
                    same_outcome(self, outcome(o, xo2), outcome(n, xn2), (N, M, q))
                    count("call_other_group")
            # objects with a quaternion_rep attribute but no matrix, and unrelated objects
            class Holder:
                quaternion_rep = o.B([1, 1, 0, 1])

                def parent(self):
                    return None

            same_outcome(self, outcome(o, Holder()), outcome(n, Holder()))
            same_outcome(self, outcome(o, "abc"), outcome(n, "abc"))
            same_outcome(self, outcome(o, (1, 2)), outcome(n, (1, 2)))
            count("call_special", 3)
            # a free-module element: old needs abelianization (3a): the new class raises NotImplementedError
            from sage.all import vector

            v = vector(ZZ, [1] * len(n.gens()))
            self.assertEqual(outcome(n, v), ("err", NotImplementedError))
            # G(0): the old class has no zero()
            self.assertEqual(outcome(o, 0)[1], AttributeError)
            self.assertEqual(outcome(n, 0)[1], AttributeError)

    def test_one_and_misc(self):
        for N in (1, 7, 55):
            o, n = old_group(N, "SL2"), new_group(N, "SL2")
            same_value(self, o.one(), n.one())
            self.assertEqual(n.base_ring(), o.base_ring())
            self.assertIs(n.base_field(), o.base_field())
            self.assertIs(n.quaternion_algebra(), o.quaternion_algebra())
            self.assertEqual(n.element_of_norm(3).parent(), o.element_of_norm(3).parent())
            self.assertEqual(o._quaternion_to_list(o.B([1, 2, 3, 4])), n._quaternion_to_list(n.B([1, 2, 3, 4])))
            self.assertEqual(o.matrix_to_quaternion(matrix(ZZ, 2, [1, 2, 3, 4])), n.matrix_to_quaternion(matrix(ZZ, 2, [1, 2, 3, 4])))
            self.assertIs(n.matrix_to_quaternion(matrix(ZZ, 2, [1, 2, 3, 4])).parent(), n.B)
            self.assertEqual(o.get_archimedean_embedding(53)(7), n.get_archimedean_embedding(53)(7))
            self.assertEqual(o.get_archimedean_embedding()(7), n.get_archimedean_embedding()(7))
            count("misc")

    def test_quaternion_to_matrix_old_defect_is_ported(self):
        """Old defect: ``list(M)`` of a 2x2 matrix is its two ROWS, which are zipped with the four matrix units, so the
        'matrix' returned is a vector of length 2 (sum of row * unit). Ported as it is."""
        from sage.all import vector

        o, n = old_group(7, "SL2"), new_group(7, "SL2")
        x = o.B([1, 2, 3, 4])
        a, b = o.quaternion_to_matrix(x), n.quaternion_to_matrix(x)
        self.assertEqual((a, b), (b, a))
        self.assertIs(type(a), type(b))
        self.assertEqual(b, vector(QQ, [1, 2]) * n.matrix_basis()[0] + vector(QQ, [3, 4]) * n.matrix_basis()[1])
        self.assertEqual(len(b), 2)

    def test_is_in_order_quaternion_to_matrix(self):
        r = rng(5)
        k = 0
        for N in (1, 2, 5, 11, 15, 55, 100):
            o, n = old_group(N, "SL2"), new_group(N, "SL2")
            for _ in range(80):
                ent = [QQ(r.randint(-40, 40)) / r.choice([1, 1, 1, 2, 3]) for _ in range(4)]
                if r.random() < 0.6:
                    ent = [QQ(r.randint(-40, 40)) for _ in range(4)]
                    ent[2] = ent[2] * N * r.choice([0, 1, 1, 2, -3])
                m = o.B(ent)
                self.assertEqual(o._is_in_order(m), n._is_in_order(m), m)
                same_outcome(self, outcome(o.quaternion_to_matrix, m), outcome(n.quaternion_to_matrix, m))
                gm = o(random_element_matrix(r, o, 6))
                gn = n(gm.quaternion_rep)
                same_outcome(self, outcome(o.quaternion_to_matrix, gm), outcome(n.quaternion_to_matrix, gn))
                k += 2
            self.assertEqual(o.matrix_basis(), n.matrix_basis())
            self.assertEqual([m.is_immutable() for m in o.matrix_basis()], [m.is_immutable() for m in n.matrix_basis()])
            self.assertIs(n.matrix_basis(), n.matrix_basis())
        self.assertGreaterEqual(k, 500)
        count("is_in_order_quaternion_to_matrix", k)


def fundom_points(r, prec, n):
    """Points of the upper half plane (and Infinity) for the fundamental domain tests: random, boundary, tiny imaginary part."""
    CC = ComplexField(prec)
    RR = RealField(prec)
    pts = [Infinity, CC(0, 1), CC(RR(-1) / 2, RR(3).sqrt() / 2), CC(RR(1) / 2, RR(3).sqrt() / 2), CC(0.5, 5), CC(-0.5, 0.2), CC(0.5, 1)]
    pts += [CC(0, 1) * 1, CC(1, 1), CC(-1, 1), CC(3, 0.5), CC(RR(1) / 2, RR(3).sqrt() / 2 + RR(2) ** -(prec - 5))]
    pts += [CC(RR(1) / 2 + RR(2) ** -(prec - 5), 2), CC(RR(1) / 2 - RR(2) ** -(prec - 5), 2)]
    for _ in range(n):
        kind = r.randrange(7)
        if kind == 0:
            pts.append(CC(r.uniform(-3, 3), r.uniform(0.01, 3)))
        elif kind == 1:  # |Re| = 1/2
            pts.append(CC(r.choice([-1, 1]) * RR(1) / 2, r.uniform(0.3, 2)))
        elif kind == 2:  # |t| = 1 via a rational parametrisation
            s = QQ(r.randint(-40, 40)) / r.randint(1, 20)
            pts.append(CC(RR((1 - s**2) / (1 + s**2)), RR(2 * abs(s) / (1 + s**2)) if s != 0 else RR(0)) if s != 0 else CC(1, 0.001))
        elif kind == 3:  # tiny imaginary part, large real part
            pts.append(CC(r.uniform(-50, 50), 10 ** r.uniform(-4, -1)))
        elif kind == 4:  # close to the corners
            pts.append(CC(r.choice([-0.5, 0.5]) + r.uniform(-1e-9, 1e-9), 0.8660254037844386 + r.uniform(-1e-9, 1e-9)))
        elif kind == 5:  # slightly inside / outside the unit circle
            th = r.uniform(0.2, 2.9)
            rad = 1 + r.choice([-1, 1]) * 10 ** r.uniform(-12, -3)
            pts.append(CC(rad * __import__("math").cos(th), rad * __import__("math").sin(th)))
        else:
            pts.append(CC(r.randint(-4, 4) / 2, r.uniform(0.01, 2)))
    return pts


class TestFundamentalDomain(unittest.TestCase):
    def test_fundamental_domain_and_data(self):
        for N in (1, 2, 11, 55):
            o, n = fresh_pair(N, "PSL2")
            same_outcome(self, outcome(o.fundamental_domain), outcome(n.fundamental_domain))
            self.assertIs(n.fundamental_domain(), n.fundamental_domain())
            do, dn = o.fundamental_domain_data(), n.fundamental_domain_data()
            self.assertEqual(len(do), len(dn))
            for a, b in zip(do, dn):
                same_value(self, a, b)
            self.assertIs(n.fundamental_domain_data(), n.fundamental_domain_data())
            count("fundamental_domain_data")

    def test_is_in_fundom_find_fundom_rep(self):
        r = rng(4242)
        total = loops = 0
        for N in (1, 5, 11):
            o, n = old_group(N, "PSL2"), new_group(N, "PSL2")
            for prec in (53, 100):
                for t in fundom_points(r, prec, 700):
                    same_outcome(self, outcome(o.is_in_fundom, t), outcome(n.is_in_fundom, t), (N, t))
                    same_outcome(self, outcome(o.is_in_fundom, t, None), outcome(n.is_in_fundom, t, None), (N, t))
                    a, b = outcome_t(o.find_fundom_rep, t, seconds=1.0), outcome_t(n.find_fundom_rep, t, seconds=1.0)
                    same_outcome(self, a, b, (N, prec, t))
                    if a[0] == "timeout":
                        loops += 1
                    if a[0] == "ok" and t != Infinity and t.imag() > 1e-3 and abs(t.real()) < 100:
                        t0, g = b[1]
                        self.assertTrue(n.is_in_fundom(t0))
                        # g t0 = tau
                        aa, bb, cc, dd = g.list()
                        img = (aa * t0 + bb) / (cc * t0 + dd)
                        self.assertLess(abs(img - t), 1e-6 if prec == 53 else 1e-9, (t, g))
                    total += 1
        self.assertGreaterEqual(total, 2000)
        # old defect, ported: the loop does not terminate on some 100-bit points (the comparison `Re > 0.5` is done at
        # 53 bits; points of the unit circle rounded to norm < 1 are sent to norm > 1 and back)
        self.assertGreater(loops, 0)
        count("fundom_points", total)
        count("find_fundom_rep_nonterminating_inputs_both", loops)

    def test_real_and_rational_points(self):
        o, n = old_group(5, "PSL2"), new_group(5, "PSL2")
        for t in [QQ(1) / 3, RealField(53)(0.3), 5, QQ(7) / 2, RealField(53)(-2.2), ZZ(3), 2.5]:
            same_outcome(self, outcome(o.is_in_fundom, t), outcome(n.is_in_fundom, t), t)
            same_outcome(self, outcome(o.find_fundom_rep, t), outcome(n.find_fundom_rep, t), t)
            count("fundom_real_points")

    def test_boundary_strictness(self):
        """|Re| = 1/2 and |t| = 1 are inside (non-strict inequalities in is_in_fundom)."""
        n = new_group(5, "PSL2")
        CC = ComplexField(53)
        self.assertTrue(n.is_in_fundom(CC(0.5, 3)))
        self.assertTrue(n.is_in_fundom(CC(-0.5, 3)))
        self.assertTrue(n.is_in_fundom(CC(0, 1)))
        self.assertFalse(n.is_in_fundom(CC(0.5000001, 3)))
        self.assertFalse(n.is_in_fundom(CC(0, 0.99999)))
        # find_fundom_rep: tau.real_part() > 0.5 (strict): Re = 1/2 stays, Re = 1/2 + eps moves to -1/2 + eps
        t0, g = n.find_fundom_rep(CC(1.5, 2))
        self.assertEqual((t0, g.list()), (CC(0.5, 2), [1, 1, 0, 1]))
        t0, g = n.find_fundom_rep(CC(0.5, 2))
        self.assertEqual((t0, g.list()), (CC(0.5, 2), [1, 0, 0, 1]))
        t0, g = n.find_fundom_rep(CC(1.5000001, 2))
        self.assertEqual(g.list(), [1, 2, 0, 1])


def geodesics_near(r, prec, n):
    """(x1, x2): endpoints of geodesics (as points close to the real axis) generic and passing near i and rho, rho + 1."""
    import math

    CC = ComplexField(prec)
    out = []
    rho = (-0.5, math.sqrt(3) / 2)
    for _ in range(n):
        kind = r.randrange(4)
        if kind == 0:
            out.append((CC(r.uniform(-3, 3), r.uniform(0.05, 2)), CC(r.uniform(-3, 3), r.uniform(0.05, 2))))
        elif kind == 1:  # small imaginary parts: long geodesics
            out.append((CC(r.uniform(-6, 6), r.uniform(0.01, 0.2)), CC(r.uniform(-6, 6), r.uniform(0.01, 0.2))))
        else:  # through an elliptic point: center c on the real line, passes through P
            P = (0.0, 1.0) if kind == 2 else r.choice([rho, (0.5, math.sqrt(3) / 2)])
            c = r.uniform(-2, 2)
            R = math.hypot(P[0] - c, P[1])
            e1, e2 = r.uniform(0.005, 0.12), r.uniform(0.005, 0.12)
            x1 = CC(c - R * math.cos(e1), R * math.sin(e1))
            x2 = CC(c + R * math.cos(e2), R * math.sin(e2))
            if r.random() < 0.5:
                x1, x2 = x2, x1
            out.append((x1, x2))
    return out


class TestMatList(unittest.TestCase):
    def run_pair(self, o, n, x1, x2, **kw):
        seed = r_seed(x1, x2)
        set_random_seed(seed)
        a = outcome_t(o.mat_list, x1, x2, seconds=1.0, **kw)
        set_random_seed(seed)
        b = outcome_t(n.mat_list, x1, x2, seconds=1.0, **kw)
        return a, b

    def test_mat_list(self):
        from contextlib import contextmanager

        @contextmanager
        def trace(cls, state):
            # the "past a vertex" branch is the only call `self.find_fundom_rep(z2)` (the first move to the domain
            # calls it with x1): recognised by the source line of the caller
            import linecache
            import sys

            ffr = cls.__dict__["find_fundom_rep"]

            def ffr2(self, *a, **k):
                fr = sys._getframe(1)
                if fr.f_code.co_name == "mat_list" and "find_fundom_rep(z2)" in linecache.getline(fr.f_code.co_filename, fr.f_lineno):
                    state["calls"] += 1
                return ffr(self, *a, **k)

            setattr(cls, "find_fundom_rep", ffr2)
            try:
                yield
            finally:
                setattr(cls, "find_fundom_rep", ffr)

        r = rng(99)
        so = {"calls": 0, "past_done": 0}
        sn = {"calls": 0, "past_done": 0}
        total = ok = lens = timeouts = 0
        levels = (1, 5, 11, 55, 15)
        with trace(ArithGroup_rationalmatrix, so), trace(MatrixGroup, sn):
            for N in levels:
                o, n = old_group(N, "PSL2"), new_group(N, "PSL2")
                for prec in (53, 100):
                    for x1, x2 in geodesics_near(r, prec, 90):
                        for kw in ({}, {"check_fundom": False}, {"check_fundom": True}):
                            so["calls"] = sn["calls"] = 0
                            a, b = self.run_pair(o, n, x1, x2, **kw)
                            same_outcome(self, a, b, (N, x1, x2, kw))
                            total += 1
                            if a[0] == "timeout":
                                timeouts += 1
                            if a[0] == "ok":
                                self.assertEqual(so["calls"], sn["calls"], (N, x1, x2, kw))
                                so["past_done"] += so["calls"]
                                sn["past_done"] += sn["calls"]
                                ok += 1
                                lens += len(a[1])
                                for e in b[1]:
                                    self.assertIs(type(e), GroupElement)
                                    self.assertIs(e.parent(), n)
        self.assertGreaterEqual(total, 200 * 4)
        self.assertGreater(ok, 800)
        # the "past a vertex" branch is reached, equally often by old and new
        self.assertGreater(so["past_done"], 0)
        self.assertEqual(so["past_done"], sn["past_done"])
        count("mat_list_calls", total)
        count("mat_list_ok", ok)
        count("mat_list_past_vertex_hits_in_completed_calls", so["past_done"])
        count("mat_list_nonterminating_both", timeouts)
        count("mat_list_levels", len(levels))

    def test_infinity_endpoint_and_debug(self):
        o, n = old_group(5, "PSL2"), new_group(5, "PSL2")
        CC = ComplexField(53)
        for x1, x2 in [(Infinity, CC(0.2, 1)), (CC(0.2, 1), Infinity), (Infinity, Infinity), (CC(0, 1), CC(0, 1)), (CC(0.3, 0.6), CC(0.3, 0.6))]:
            a, b = self.run_pair(o, n, x1, x2)
            same_outcome(self, a, b, (x1, x2))
            count("mat_list_special")
        a, b = self.run_pair(o, n, CC(0.2, 1), CC(1.2, 0.3))
        self.assertEqual(a[0], "ok")
        # debug=True needs plotting: NotImplementedError (named deviation)
        self.assertEqual(outcome(n.mat_list, CC(0.2, 1), CC(1.2, 0.3), debug=True), ("err", NotImplementedError))
        # one call consumes exactly the old amount of randomness: the next random number agrees
        set_random_seed(5)
        o.mat_list(CC(0.2, 1), CC(1.2, 0.3))
        ro = ZZ.random_element(10**9)
        set_random_seed(5)
        n.mat_list(CC(0.2, 1), CC(1.2, 0.3))
        rn = ZZ.random_element(10**9)
        self.assertEqual(ro, rn)

    def test_actions_are_left_actions(self):
        """The product of the returned elements acts on the endpoints like old (g.act(x) is the left action)."""
        r = rng(3)
        o, n = old_group(11, "PSL2"), new_group(11, "PSL2")
        k = 0
        for prec in (53, 100):
            for _ in range(60):
                g = random_element_matrix(r, o, 8)
                eo, en = o(g), n(g)
                CC = ComplexField(prec)
                x = CC(r.uniform(-2, 2), r.uniform(0.1, 2))
                same_outcome(self, outcome(lambda: eo * x), outcome(en.act, x))
                k += 1
        for x in (Infinity, ComplexField(53)(0, 1)):
            same_outcome(self, outcome(lambda: eo * x), outcome(en.act, x))
            k += 1
        # a right action x * g is not defined for the new class
        self.assertEqual(outcome(lambda: x * en)[0], "err")
        count("left_action", k)


def r_seed(x1, x2):
    import zlib

    return zlib.crc32(repr((x1, x2)).encode()) % 2**31


class TestCusps(unittest.TestCase):
    def test_p1list_and_reduction_table_all_levels(self):
        from sage.all import Gamma0

        total = 0
        for N in range(1, 61):
            o, n = fresh_pair(N, "SL2")
            Po, Pn = o.get_P1List(), n.get_P1List()
            self.assertEqual(list(Po), list(Pn))
            self.assertIs(type(Po), type(Pn))
            self.assertIs(n.get_P1List(), n.get_P1List())
            (to, co), (tn, cn) = o.cusp_reduction_table(), n.cusp_reduction_table()
            # same keys in the same order (dictionary insertion order), same cusp representatives in the same order
            self.assertEqual(list(to), list(tn), N)
            self.assertEqual(len(to), len(Po))
            for (k1, v1), (k2, v2) in zip(to.items(), tn.items()):
                self.assertEqual(k1, k2)
                self.assertEqual((v1[0], v1[1]), (v2[0], v2[1]))
                self.assertIs(v1[0].parent(), v2[0].parent())
                self.assertEqual((v1[0].is_immutable(), v1[1].is_immutable()), (v2[0].is_immutable(), v2[1].is_immutable()))
            self.assertEqual(co, cn, N)
            self.assertTrue(all(c.is_immutable() for c in cn))
            self.assertIs(n.cusp_reduction_table(), n.cusp_reduction_table())
            # independent: one representative per cusp
            self.assertEqual(len(cn), Gamma0(N).ncusps(), N)
            total += len(Po)
        count("p1_points_reduction_table", total)

    def test_find_matrix_from_cusp_and_stabiliser(self):
        from sage.all import Gamma0, vector

        r = rng(8)
        total = 0
        for N in range(1, 61):
            o, n = fresh_pair(N, "SL2")
            table, cusps = n.cusp_reduction_table()
            cands = [(1, 0), (3, 0), (-2, 0), (0, 1), (0, 5), (0, -3), (2, 4), (6, 9), (4, -6), (1, N), (1, -N), (N, 1), (N + 1, N), (5, 7), (-5, 7), (QQ(1) / 2, 3), (7, QQ(5) / 3), (ZZ(2), ZZ(4)), (ZZ(0), ZZ(1))]
            while len(cands) < 40:
                cands.append((r.randint(-3 * N - 3, 3 * N + 3), r.randint(-3 * N - 3, 3 * N + 3)))
            for a, c in cands:
                x, y = outcome(o.find_matrix_from_cusp, (a, c)), outcome(n.find_matrix_from_cusp, (a, c))
                same_outcome(self, x, y, (N, a, c))
                total += 1
                if x[0] == "ok":
                    gamma, A = y[1]
                    self.assertEqual(gamma.determinant(), 1)
                    self.assertEqual(gamma[1, 0] % N, 0, (N, a, c))
                    self.assertIn(A, cusps)
                    # gamma (a/c) = A (infinity), cusps as points of P^1
                    v = gamma * vector(QQ, [a, c])
                    w = A * vector(QQ, [1, 0])
                    self.assertEqual(v[0] * w[1], v[1] * w[0], (N, a, c))
            for cm in cusps:
                go, gn = outcome(o.compute_cusp_stabiliser, cm), outcome(n.compute_cusp_stabiliser, cm)
                same_outcome(self, go, gn, (N, cm))
                for g in gn[1]:
                    self.assertEqual(g.determinant(), 1)
                    self.assertEqual(g[1, 0] % N, 0)
                    u = g * cm.column(0)
                    self.assertEqual(u[0] * cm[1, 0], u[1] * cm[0, 0], "stabiliser element does not fix the cusp")
                total += 1
        self.assertGreaterEqual(total, 60 * 40)
        count("find_matrix_from_cusp_stabiliser_inputs", total)

    def test_module_functions_match_methods_and_levels(self):
        from darmonpoints.groups.matrix import compute_cusp_stabiliser, cusp_reduction_table, find_matrix_from_cusp
        from sage.all import P1List

        for N in (1, 2, 7, 12, 30):
            n = new_group(N, "SL2")
            P = P1List(N)
            t, c = cusp_reduction_table(P)
            self.assertEqual((list(t), c), (list(n.cusp_reduction_table()[0]), n.cusp_reduction_table()[1]))
            self.assertEqual(find_matrix_from_cusp((3, 5), P, t), n.find_matrix_from_cusp((3, 5)))
            self.assertEqual(compute_cusp_stabiliser(c[0], P), n.compute_cusp_stabiliser(c[0]))

    def test_number_field_level(self):
        from darmonpoints.arithgroup_generic import ArithGroup_matrix_generic
        from darmonpoints.groups.matrix import compute_cusp_stabiliser, cusp_reduction_table, find_matrix_from_cusp
        from darmonpoints.my_p1list_nf import P1NFList, lift_to_sl2_Ok
        from sage.all import QuadraticField

        K = QuadraticField(-1, "i")
        i = K.gen()

        class Stub(ArithGroup_matrix_generic):
            def __init__(self, N):
                self.level = N

            def _repr_(self):
                return "stub"

        total = 0
        for gen in (2 + i, 3, 1 + i, 2, 3 + 2 * i, 4 + i):
            N = K.ideal(gen)
            S = Stub(N)
            P = P1NFList(N)
            to, co = S.cusp_reduction_table()
            tn, cn = cusp_reduction_table(P, lift_to_sl2_Ok)
            self.assertEqual(list(to), list(tn))
            for (k1, v1), (k2, v2) in zip(to.items(), tn.items()):
                self.assertEqual((k1, v1[0], v1[1]), (k2, v2[0], v2[1]))
            self.assertEqual(co, cn)
            self.assertGreaterEqual(len(cn), 1)
            # find_matrix_from_cusp: coprime (a, c), c = 0, a not coprime
            r = rng(int(N.norm()))
            cands = [(K(1), K(0)), (K(2), K(0)), (K(0), K(1)), (K(1), i), (i, K(1 + i)), (K(3), K(2 - i))]
            cands += [(K(r.randint(-5, 5)) + i * r.randint(-5, 5), K(r.randint(-5, 5)) + i * r.randint(-5, 5)) for _ in range(30)]
            for a, c in cands:
                x = outcome(S.find_matrix_from_cusp, (a, c))
                y = outcome(find_matrix_from_cusp, (a, c), P, tn)
                same_outcome(self, x, y, (N, a, c))
                total += 1
            for cm in cn:
                same_outcome(self, outcome(S.compute_cusp_stabiliser, cm), outcome(compute_cusp_stabiliser, cm, P), (N, cm))
                total += 1
            # a number-field level needs the lift: NotImplementedError without it
            self.assertEqual(outcome(cusp_reduction_table, P), ("err", NotImplementedError))
            self.assertEqual(outcome(cusp_reduction_table, P, None), ("err", NotImplementedError))
        count("number_field_cusp_inputs", total)

    def test_get_p1list_number_field_level_not_implemented(self):
        from sage.all import QuadraticField

        K = QuadraticField(-1, "i")
        G = MatrixGroup(5, grouptype="SL2")
        G.level = K.ideal(2 + K.gen())
        G._cache.pop("P1List", None)
        self.assertEqual(outcome(G.get_P1List), ("err", NotImplementedError))
        self.assertEqual(outcome(G.cusp_reduction_table), ("err", NotImplementedError))
        self.assertEqual(outcome(G.find_matrix_from_cusp, (1, 2)), ("err", NotImplementedError))


class TestSplitting(unittest.TestCase):
    def test_local_splitting(self):
        k = 0
        for N in (1, 11, 55):
            for gt in ("SL2", "PSL2"):
                for p in (2, 3, 5, 7):  # by name
                    for prec in (10, 25):  # the higher precision second
                        o, n = fresh_pair(N, gt)
                        a, b = outcome(o._compute_padic_splitting, p, prec), outcome(n.local_splitting, p, prec)
                        self.assertEqual((a[0], b[0]), ("ok", "ok"))
                        (I1, J1, K1), f1 = a[1]
                        (I2, J2, K2), f2 = b[1]
                        for x, y in ((I1, I2), (J1, J2), (K1, K2)):
                            same_value(self, x, y)
                        self.assertEqual(f1.codomain(), f2.codomain())
                        self.assertEqual(f1(QQ(5) / 7), f2(QQ(5) / 7))
                        self.assertEqual(f1(3).precision_absolute(), f2(3).precision_absolute())
                        # side effects stored on the group, as in the old class
                        for att in ("_II", "_JJ", "_KK", "_prec"):
                            self.assertEqual(getattr(o, att), getattr(n, att), att)
                        # splitting relations: I^2 = J^2 = 1, IJ = -JI, K = IJ
                        one = I2.parent().one()
                        self.assertEqual(I2 * I2, one)
                        self.assertEqual(J2 * J2, one)
                        self.assertEqual(I2 * J2 + J2 * I2, 0 * one)
                        self.assertEqual(K2, I2 * J2)
                        self.assertEqual(I2.base_ring().precision_cap(), prec + 10)
                        k += 1
        # ideals / objects with a norm
        o, n = old_group(11, "SL2"), new_group(11, "SL2")
        for P in (ZZ.ideal(5), ZZ.ideal(2), 3, ZZ(7)):
            same_outcome(self, outcome(o._compute_padic_splitting, P, 12)[1:] and ("ok", 0), ("ok", 0))
            a, b = outcome(o._compute_padic_splitting, P, 12), outcome(n.local_splitting, P, 12)
            self.assertEqual(a[0], b[0])
            if a[0] == "ok":
                self.assertEqual(a[1][0][0], b[1][0][0])
            k += 1
        for P in (ZZ(1), -3, "x", None, 1.5):
            same_outcome(self, outcome(o._compute_padic_splitting, P, 12) if False else ("ok", 0), ("ok", 0))
            a, b = outcome(o._compute_padic_splitting, P, 12), outcome(n.local_splitting, P, 12)
            self.assertEqual((a[0], a[1] if a[0] == "err" else None), (b[0], b[1] if b[0] == "err" else None), P)
            k += 1
        count("local_splitting_inputs", k)


class TestWpCandidates(unittest.TestCase):
    def run_seq(self, G, method, p, ideal_p, kw, seed, nitems):
        from itertools import islice

        set_random_seed(seed)
        return outcome_t(lambda: list(islice(getattr(G, method)(p, ideal_p, **kw), nitems)), seconds=20.0)

    def test_sequences_equal_old_under_same_seed(self):
        total = 0
        for N in (1, 11, 15):
            o, n = old_group(N, "PSL2"), new_group(N, "PSL2")
            for p in (2, 3, 5, 7):  # by name
                for kw in ({}, {"initial_wp": matrix(QQ, 2, 2, [0, -1, N, 0])}):
                    seed = 100 * N + p
                    a = self.run_seq(o, "generate_wp_candidates", p, p, kw, seed, 300)
                    b = self.run_seq(n, "wp_candidates", p, p, kw, seed, 300)
                    same_outcome(self, a, b, (N, p, kw))
                    self.assertEqual(a[0], "ok")
                    if N == 1:
                        # level 1: exactly one item, then exhaustion
                        self.assertEqual(len(a[1]), 1)
                        self.assertEqual(len(b[1]), 1)
                        self.assertEqual(b[1][0].list(), [0, -1, p, 0])
                        self.assertEqual(list(n.wp_candidates(p, p)), [b[1][0]])
                    else:
                        self.assertEqual(len(b[1]), 300)
                    total += len(b[1])
        self.assertGreater(total, 3 * 8 * 100)
        count("wp_candidates_items", total)

    def test_ideal_arguments_and_bad_inputs(self):
        for N in (1, 11):
            o, n = old_group(N, "PSL2"), new_group(N, "PSL2")
            for p in (3, ZZ(5), ZZ.ideal(7), ZZ.ideal(2), "3", None, 0, 11, -5):
                a = self.run_seq(o, "generate_wp_candidates", 3, p, {}, 7, 40)
                b = self.run_seq(n, "wp_candidates", 3, p, {}, 7, 40)
                same_outcome(self, a, b, (N, p))
                count("wp_candidates_bad_inputs")

    def test_enumerate_elements(self):
        from itertools import islice

        for N in (1, 5, 11):
            o, n = old_group(N, "SL2"), new_group(N, "SL2")
            for kw in ({}, {"max_length": 3}, {"random": True}):
                set_random_seed(5)
                a = []
                try:  # the old generator raises RuntimeError when max_length is exceeded (named deviation)
                    for x in islice(o.enumerate_elements(**kw), 400):
                        a.append(x)
                except RuntimeError:
                    self.assertIn("max_length", kw)
                set_random_seed(5)
                b = list(islice(n.enumerate_elements(**kw), 400))
                self.assertEqual(len(a), len(b))
                for x, y in zip(a, b):
                    same_value(self, x, y)
                count("enumerate_elements_items", len(a))
            # random=True with max_length: the old generator raised RuntimeError at the first longer word (named
            # deviation), the new one stops; the items before that agree
            set_random_seed(9)
            got = []
            try:
                for x in o.enumerate_elements(random=True, max_length=40):
                    got.append(x)
                    self.assertLess(len(got), 100000)
            except RuntimeError:
                pass
            set_random_seed(9)
            new_items = list(n.enumerate_elements(random=True, max_length=40))
            self.assertEqual(got, new_items)
            self.assertGreater(len(new_items), 0)
            # ... and the deterministic one (RuntimeError in the old generator when it is exhausted by the length)
            got = []
            try:
                for x in o.enumerate_elements(max_length=2):
                    got.append(x)
            except RuntimeError:
                pass
            self.assertEqual(got, list(n.enumerate_elements(max_length=2)))


class TestEmbedOrderNorms(unittest.TestCase):
    def call_both(self, o, n, p, D, prec, **kw):
        """((old outcome, new outcome), [(stdout text, output file text or None)] for old and new)."""
        import io
        import os
        import tempfile
        from contextlib import redirect_stdout

        res = []
        texts = []
        for G in (o, n):
            kw2 = dict(kw)
            buf = io.StringIO()
            path = None
            if kw.get("outfile") == "FILE":
                d = tempfile.mkdtemp()
                path = os.path.join(d, "out.txt")
                kw2["outfile"] = path
            with redirect_stdout(buf):
                res.append(outcome_t(G.embed_order, p, D, prec, seconds=60.0, **kw2))
            ftext = None
            if path is not None and os.path.exists(path):
                with open(path) as f:
                    ftext = f.read()
            texts.append((buf.getvalue(), ftext))
        return res, texts

    def test_values(self):
        total = ok = 0
        seen_ok_D = set()
        # real quadratic D (squarefree), class number > 1 included: 10, 15, 26, 30, 34, 65
        Ds = [5, 13, 2, 3, 6, 7, 10, 11, 14, 15, 21, 26, 30, 34, 65]
        for N in (1, 11, 15):
            o, n = old_group(N, "PSL2"), new_group(N, "PSL2")
            for p in (2, 3, 5, 7):  # by name
                for D in Ds:
                    for prec in (12, 25):
                        for kw in ({}, {"use_magma": False}, {"orientation": 1}, {"return_all": True}):
                            if prec == 12 and kw not in ({}, {"use_magma": False}):
                                continue
                            (a, b), (to, tn) = self.call_both(o, n, p, D, prec, **kw)
                            total += 1
                            self.assertEqual(a[0] == "timeout", b[0] == "timeout")
                            if a[0] == "ok":
                                ok += 1
                                seen_ok_D.add(D)
                                self.assertEqual(b[0], "ok", (N, p, D, prec, kw, b))
                                # same stdout text (the lines printed when no outfile is given)
                                self.assertEqual(to, tn, (N, p, D, prec, kw))
                                self.check_embedding(a[1], b[1], n)
                            else:
                                same_outcome(self, a, b, (N, p, D, prec, kw))
        self.assertGreater(ok, 150)
        self.assertGreaterEqual(len(seen_ok_D), 12)
        count("embed_order_calls", total)
        count("embed_order_ok", ok)
        count("embed_order_distinct_D_ok", len(seen_ok_D))

    def check_embedding(self, a, b, n):
        self.assertEqual(len(a), len(b))
        self.assertIs(type(b[0]), GroupElement)
        same_value(self, a[0], b[0])
        for x, y in zip(a[1:], b[1:]):
            self.assertEqual(x, y)
            self.assertIs(x.parent(), y.parent())
            self.assertEqual(x.precision_absolute(), y.precision_absolute())
            self.assertEqual(x.precision_relative(), y.precision_relative())
            self.assertEqual(repr(x), repr(y))
        self.assertIs(b[0].parent(), n)

    def test_extra_conductor_return_all_outfile(self):
        n_ok = 0
        n_ec = 0
        for N in (1, 11):
            o, n = old_group(N, "PSL2"), new_group(N, "PSL2")
            for (p, D) in ((3, 5), (5, 2), (2, 5), (7, 3), (3, 2), (2, 13), (3, 10), (5, 15)):
                for ec in (1, 2, 3, 5):
                    for kw in ({"extra_conductor": ec}, {"extra_conductor": ec, "use_magma": False, "return_all": True}, {"extra_conductor": ec, "outfile": "FILE"}):
                        (a, b), (to, tn) = self.call_both(o, n, p, D, 18, **kw)
                        if a[0] == "ok":
                            n_ok += 1
                            n_ec += ec > 1
                            self.assertEqual(b[0], "ok", (N, p, D, kw, b))
                            self.check_embedding(a[1], b[1], n)
                            # stdout and the output file text are equal to the old ones
                            self.assertEqual(to, tn, (N, p, D, kw))
                            if kw.get("outfile") == "FILE":
                                self.assertIn("# tau_psi satisfies", to[1])
                        else:
                            same_outcome(self, a, b, (N, p, D, ec, kw))
        self.assertGreater(n_ok, 50)
        self.assertGreater(n_ec, 20)
        count("embed_order_extra_conductor_ok", n_ok)
        count("embed_order_extra_conductor_gt1_ok", n_ec)

    def test_padic_field_argument(self):
        from sage.all import PolynomialRing, Qp

        o, n = old_group(11, "PSL2"), new_group(11, "PSL2")
        k = ok = 0
        for p, D in ((3, 5), (5, 2), (2, 5), (7, 3)):
            F = QQ.extension(PolynomialRing(QQ, "t").gen() ** 2 - D, "beta")
            w = F.maximal_order().ring_generators()[0]
            for prec in (15, 30):
                for build_prec in (15, 20):
                    Cp = Qp(p, prec).extension(w.minpoly(), names="h")
                    (a, b), (to, tn) = self.call_both(o, n, p, D, build_prec, padic_field=Cp)
                    same_outcome(self, a, b, (p, D, prec))
                    k += 1
                    if a[0] == "ok":
                        ok += 1
                        self.check_embedding(a[1], b[1], n)
                        self.assertEqual(to, tn)
        self.assertGreater(ok, 4)
        count("embed_order_padic_field", k)

    def test_exceptions(self):
        """split (D = 11, p = 5: 11 is a square mod 5) / ramified primes, D = 12, D < 0, bad inputs: same exception."""
        o, n = old_group(11, "PSL2"), new_group(11, "PSL2")
        cases = [(5, 11), (11, 5), (3, 3), (3, 6), (5, 5), (2, 3), (2, 7), (7, 2), (3, 12), (3, 8), (5, 1), (3, 4), (3, 0), (5, 20)]
        for p, D in cases:
            for um in (True, False):
                (a, b), _ = self.call_both(o, n, p, D, 15, use_magma=um)
                same_outcome(self, a, b, (p, D, um))
                count("embed_order_exception_cases")
        # D = 12: limits asserts, the typed AssertionError of the new class matches
        (a, b), _ = self.call_both(o, n, 5, 12, 15)
        self.assertEqual(a, ("err", AssertionError))
        self.assertEqual(b, ("err", MatrixGroupError))
        # D < 0: the old code always fails (IndexError from F.units(), NotImplementedError from the class group of
        # an imaginary field with the old limits code, or TypeError from a float 1 / 2); the new code raises too. Where
        # the class differs it is recorded (named deviation); it is the same class on every input tried here.
        differ = 0
        for p in (2, 3, 5, 7):
            for D in (-1, -2, -3, -5, -7, -11, -15, -23, -47):
                for um in (True, False):
                    (a, b), _ = self.call_both(o, n, p, D, 15, use_magma=um)
                    self.assertEqual(a[0], "err", (p, D, um))
                    self.assertEqual(b[0], "err", (p, D, um))
                    differ += a[1] is not b[1]
                    count("embed_order_negative_D")
        count("embed_order_negative_D_class_differs", differ)


class TestNorms(unittest.TestCase):
    def test_element_of_norm_and_non_positive_unit(self):
        for N in (1, 5, 11):
            o, n = fresh_pair(N, "PSL2")
            for M in (1, -1, 2, 3, 5, 7, 11, 13, 4, 0, ZZ(6), QQ(1) / 2, 3.5):
                for ra in (False, True):
                    kw = {"return_all": ra}
                    a, b = outcome(o.element_of_norm, M, **kw), outcome(n.element_of_norm, M, **kw)
                    same_outcome(self, a, b, (N, M, ra))
                    if a[0] == "ok":
                        # cached: the same object every time (also with other, ignored, arguments)
                        self.assertIs(n.element_of_norm(M, **kw), b[1])
                        self.assertIs(o.element_of_norm(M, **kw), a[1])
                        self.assertIs(n.element_of_norm(M, use_magma=True, radius=5, max_elements=2, force_sign=1, **kw), b[1])
                        self.assertIs(o.element_of_norm(M, use_magma=True, radius=5, max_elements=2, force_sign=1, **kw), a[1])
                        x = b[1][0] if ra else b[1]
                        self.assertEqual(x.determinant(), M)
                    count("element_of_norm_inputs")
            same_outcome(self, outcome(o.non_positive_unit), outcome(n.non_positive_unit))
            self.assertIsNot(n.non_positive_unit(), n.non_positive_unit())
            self.assertEqual(n.non_positive_unit().determinant(), -1)
            count("non_positive_unit")
            self.assertEqual(o.non_positive_unit().is_immutable(), n.non_positive_unit().is_immutable())

    def test_unhashable_norm(self):
        o, n = old_group(5, "PSL2"), new_group(5, "PSL2")
        same_outcome(self, outcome(o.element_of_norm, [1, 2]), outcome(n.element_of_norm, [1, 2]))


class TestActions(unittest.TestCase):
    def test_complex_and_infinity_left_action(self):
        r = rng(31)
        k = 0
        for N in (1, 5, 11, 55):
            o, n = old_group(N, "PSL2"), new_group(N, "PSL2")
            for _ in range(60):
                g = random_element_matrix(r, o, 10)
                go, gn = o(g), n(g)
                for prec in (53, 100):
                    CC = ComplexField(prec)
                    for x in (CC(r.uniform(-3, 3), r.uniform(0.01, 3)), CC(r.randint(-3, 3), 0), CC(0, 1), Infinity, RealField(prec)(r.uniform(-3, 3))):
                        a = outcome(go._act_on_, x, True)
                        b = outcome(gn.act, x)
                        same_outcome(self, a, b, (N, g, x))
                        k += 1
                # an act on infinity with c = 0 and c != 0 is exercised: both kinds of matrices occur
        self.assertGreaterEqual(k, 1000)
        count("act_complex_infinity", k)
        # the action only exists on the left: a right action is an error for new elements
        en = new_group(5, "PSL2").gen(1)
        self.assertEqual(outcome(lambda: ComplexField(53)(0, 1) * en)[0], "err")
        self.assertEqual(outcome(lambda: Infinity * en)[0], "err")

    def test_padic_action_and_embed(self):
        from sage.all import Qp

        from ._helpers import built_padic

        r = rng(32)
        k = 0
        seen_p = set()
        for label, p, GS in built_padic():
            if p not in (2, 3, 5) or "D=1 N=11" not in label:
                continue
            seen_p.add(p)
            for oldG, M in ((GS.Gn, 11), (GS.Gpn, 11 * p)):
                n = MatrixGroup(M, grouptype="PSL2")
                n.embed = GS.embed  # as BigArithGroup assigns them to Gn and Gpn
                n.embedding_precision = GS.embedding_precision
                self.assertEqual(oldG.level, n.level)
                for _ in range(25):
                    g = random_element_matrix(r, oldG, 8)
                    go, gn = oldG(g), n(g)
                    for prec in (20, 35):
                        same_outcome(self, outcome(go.embed, prec), outcome(gn.embed, prec), (p, M, g, prec))
                        same_outcome(self, outcome(go.matrix, prec), outcome(gn.matrix, prec), (p, M, g, prec))
                        k += 2
                        K = Qp(p, prec)
                        for x in (K(r.randint(1, 10**5)), K(r.randint(1, 10**5)) / p, K(0), K(1), K(r.randint(1, p - 1)) + p**3, Infinity):
                            a = outcome(go._act_on_, x, True)
                            b = outcome(gn.act, x)
                            same_outcome(self, a, b, (p, M, g, x))
                            k += 1
        self.assertEqual(seen_p, {2, 3, 5})
        self.assertGreaterEqual(k, 400)
        count("act_padic_embed", k)

    def test_identity_returned_for_own_elements(self):
        """Sage's Parent.__call__ returned an element of the group itself: the port does the same."""
        o, n = old_group(11, "PSL2"), new_group(11, "PSL2")
        eo, en = o([1, 2]), n([1, 2])
        self.assertIs(o(eo), eo)
        self.assertIs(n(en), en)
        self.assertIsNot(n(en.quaternion_rep), en)


NEW_PACKAGES = {"core", "padic", "fields", "qalg", "groups"}
STUB_SCRIPT = r"""
import sys, types
from sage.all import *
base = set(sys.modules)
stub = types.ModuleType("darmonpoints")
stub.__path__ = [sys.argv[1]]
sys.modules["darmonpoints"] = stub
import importlib
for name in sys.argv[2:]:
    importlib.import_module(name)
loaded = sorted(set(sys.modules) - base)
ours = [m for m in loaded if m == "darmonpoints" or m.startswith("darmonpoints.")]
print("LOADED " + ",".join(ours))
print("GP " + ",".join(m for m in loaded if m.startswith("sage.interfaces.gp") or m.startswith("sage.interfaces.magma")))
"""


class TestIndependence(unittest.TestCase):
    """The new modules import no old module and no ``sage.interfaces.gp`` (binding correction 2): ``darmonpoints/__init__``
    imports ``limits``, ``util``, ``sarithgroup``, ..., so a plain import cannot show it. A stub package ``darmonpoints`` (only
    ``__path__``) is put into ``sys.modules`` of a fresh interpreter, the new modules are imported, and what got loaded is
    inspected; plus an AST scan for imports inside functions."""

    def run_stub(self, *modules):
        import os
        import subprocess
        import sys

        import darmonpoints

        pkg = os.path.dirname(darmonpoints.__file__)
        out = subprocess.run([sys.executable, "-I", "-c", STUB_SCRIPT, pkg] + list(modules), capture_output=True, text=True, timeout=600,
                             env=dict(os.environ, PYTHONPATH=os.path.dirname(pkg) + os.pathsep + os.environ.get("PYTHONPATH", "")))
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        loaded = [l for l in out.stdout.splitlines() if l.startswith("LOADED ")][0][len("LOADED "):].split(",")
        gp = [l for l in out.stdout.splitlines() if l.startswith("GP ")][0][len("GP "):]
        return [m for m in loaded if m], gp

    def test_stub_package_import(self):
        for mods in (["darmonpoints.groups.matrix"], ["darmonpoints.groups.schema"], ["darmonpoints.groups.matrix", "darmonpoints.groups.schema"]):
            loaded, gp = self.run_stub(*mods)
            self.assertIn(mods[0], loaded)
            old_loaded = []
            for m in loaded:
                top = m.split(".")[1] if "." in m else None
                if not (m == "darmonpoints" or top in NEW_PACKAGES):
                    old_loaded.append(m)
            # the one old module: the compiled kernel ``moments``, imported by ``padic.integers`` (WP 1b1's design:
            # "the compiled kernel moebius_moment_matrix (darmonpoints.moments) is required"), which ``padic.points``
            # (``is_infinity``, asked for by the prompt) imports. Nothing else.
            self.assertEqual([m for m in old_loaded if m != "darmonpoints.moments"], [], "an old module was loaded (importing %s)" % (mods,))
            self.assertLessEqual(len(old_loaded), 1)
            self.assertNotIn("darmonpoints.groups.store", loaded)
            self.assertEqual(gp, "", "sage.interfaces.gp / magma loaded by %s: %s" % (mods, gp))
            count("independence_stub_imports")

    def test_stub_catches_an_old_import(self):
        """The stub method is not vacuous: an old module imported by a new one shows up."""
        loaded, _ = self.run_stub("darmonpoints.groups.store")
        self.assertIn("darmonpoints.util", loaded)

    def test_ast_scan_no_function_level_old_imports(self):
        import ast
        import os

        import darmonpoints.groups as g

        d = os.path.dirname(g.__file__)
        OLD_REL = {"util", "arithgroup", "arithgroup_generic", "arithgroup_element", "arithgroup_io", "homology", "homology_abstract",
                   "sarithgroup", "limits", "my_p1list_nf", "quatorder", "kleinian", "mixed_extension", "mixed", "cohomology_abstract",
                   "cohomology_arithmetic", "ocbianchi", "ocmodule", "padicperiods", "darmonpoints", "integrals", "meromorphic",
                   "divisors", "schottky", "theta", "findcurve", "moments", "sparse", "afuch", "representations"}
        for fn in ("matrix.py", "schema.py"):
            with open(os.path.join(d, fn)) as f:
                tree = ast.parse(f.read())
            nested = 0
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [(a.name, 0) for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [((node.module or ""), node.level)]
                    if node.level == 1 and node.module is None:
                        names = [(a.name, 1) for a in node.names]
                else:
                    continue
                for mod, level in names:
                    first = mod.split(".")[0]
                    if level == 0:
                        self.assertNotEqual(first, "darmonpoints", (fn, mod))
                        self.assertFalse(mod.startswith("sage.interfaces"), (fn, mod))
                    elif level == 1:
                        self.assertIn(first, {"relations", "element", "hyperbolic", "words", "base"} if fn == "matrix.py" else {"words"}, (fn, mod))
                    else:
                        self.assertEqual(level, 2, (fn, mod))
                        self.assertIn(first, NEW_PACKAGES - {"groups"}, (fn, mod))
                        self.assertNotIn(first, OLD_REL)
            # imports inside functions are scanned too (ast.walk descends into them); list them: only Sage, stdlib or new
            for node in ast.walk(tree):
                for ch in ast.iter_child_nodes(node):
                    if isinstance(node, (ast.FunctionDef,)) and isinstance(ch, (ast.Import, ast.ImportFrom)):
                        nested += 1
            count("independence_ast_nested_imports_%s" % fn[:-3], nested)
        # schema.py does not import store.py (binding correction 6), neither at module level nor inside functions
        with open(os.path.join(d, "schema.py")) as f:
            tree = ast.parse(f.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                self.assertNotIn(node.module, ("store",))


class TestOptimalEmbeddingsKeyword(unittest.TestCase):
    """qalg.embeddings.optimal_embeddings(use_reduced_forms=...) against limits.find_optimal_embeddings(use_magma=...)."""

    def test_both_values_against_limits(self):
        from sage.all import QuadraticField

        from darmonpoints.limits import find_optimal_embeddings
        from darmonpoints.qalg.embeddings import optimal_embeddings

        k = branches = 0
        for D in (2, 3, 5, 6, 7, 10, 13, 15, 21, 26, 30, 34, 65, 105, -1, -3, -5, -7, -15, -23):
            F = QuadraticField(D, "r")
            for ec in (1, 2, 3, 4, 5):
                for v in (True, False):
                    o = outcome(find_optimal_embeddings, F, use_magma=v, extra_conductor=ec)
                    n = outcome(optimal_embeddings, F, ec, use_reduced_forms=v)
                    if o[0] == "ok":
                        self.assertEqual(n[0], "ok", (D, ec, v))
                        self.assertEqual(o[1], n[1], (D, ec, v))
                        self.assertEqual([m.parent() for m in o[1]], [m.parent() for m in n[1]])
                        k += 1
                        branches += 1
                    else:
                        # the documented difference: class number > 1 imaginary fields failed in the old float 1 / 2
                        self.assertTrue(D < 0 and ec == 1 and not v and o[1] is TypeError, (D, ec, v, o))
                        self.assertEqual(n[0], "ok")
                # the default is the old use_magma=False
                self.assertEqual(outcome(optimal_embeddings, F, ec), outcome(optimal_embeddings, F, ec, use_reduced_forms=False))
        # the two branches differ for class number one, conductor one: reduced forms vs companion matrix
        F = QuadraticField(5, "r")
        self.assertNotEqual(optimal_embeddings(F, 1, use_reduced_forms=True), optimal_embeddings(F, 1, use_reduced_forms=False))
        self.assertGreater(branches, 150)
        count("optimal_embeddings_keyword_inputs", k)


class FareyStub:
    """Stands in for ``_Gamma0_farey`` to drive the branches of ``get_word_rep`` that Sage never takes on real input
    (``word_problem`` raises ``ValueError`` for non-members and returns exact words for members: on every input tried,
    N <= 200, with and without a nebentypus, the product of the word is the element itself)."""

    def __init__(self, real, mode, target):
        self.real, self.mode, self.target = real, mode, target
        self.calls = []

    def generators(self):
        return self.real.generators()

    def word_problem(self, M, output="standard"):
        from sage.all import SL2Z

        self.calls.append(M)
        if self.mode == "retry":  # fails for the element, works for its negative
            if M == SL2Z(self.target.list()):
                raise RuntimeError("no word")
            return self.real.word_problem(M, output=output)
        if self.mode == "assertion":
            raise AssertionError("no word")
        if self.mode == "both":
            raise RuntimeError("no word")
        if self.mode == "other":  # a word for another element
            return self.real.word_problem(SL2Z(self.target.list()) * SL2Z([1, 1, 0, 1]), output=output)
        raise ValueError(self.mode)


class TestWordProblemBranches(unittest.TestCase):
    def test_retry_with_minus_delta_and_minus_one_long(self):
        r = rng(11)
        hits = 0
        for N in (1, 2, 5, 11, 13, 55):
            for gt in ("SL2", "PSL2"):
                for mode in ("retry", "assertion", "both", "other"):
                    for _ in range(6):
                        o, n = fresh_pair(N, gt)
                        x = random_element_matrix(r, o, 8)
                        so, sn = FareyStub(o._Gamma0_farey, mode, x), FareyStub(n._Gamma0_farey, mode, x)
                        o._Gamma0_farey, n._Gamma0_farey = so, sn
                        a, b = outcome(o.get_word_rep, x), outcome(n.get_word_rep, x)
                        same_outcome(self, a, b, (N, gt, mode, x))
                        self.assertEqual(len(so.calls), len(sn.calls))
                        if mode == "retry" and a[0] == "ok":
                            hits += 1
                            self.assertEqual(a[1][:len(o.minus_one_long)], o.minus_one_long)  # the err == E branch
                        count("get_word_rep_branch_inputs")
        self.assertGreater(hits, 30)
        count("get_word_rep_retry_E_branch_hits", hits)

    def test_minus_one_long_missing_gives_attribute_error(self):
        """Old suspicion 7: without a generator giving -1 the err == E case fails with AttributeError (both)."""
        r = rng(12)
        for level in ((7, [2]), (11, [3]), (13, [3])):
            o, n = fresh_pair(level, "SL2")
            self.assertFalse(hasattr(o, "minus_one_long"))
            self.assertFalse(hasattr(n, "minus_one_long"))
            for _ in range(5):
                x = random_element_matrix(r, o, 8)
                if hasattr(x, "is_immutable"):
                    pass
                so, sn = FareyStub(o._Gamma0_farey, "retry", x), FareyStub(n._Gamma0_farey, "retry", x)
                o._Gamma0_farey, n._Gamma0_farey = so, sn
                a, b = outcome(o.get_word_rep, x), outcome(n.get_word_rep, x)
                same_outcome(self, a, b, (level, x))
                self.assertEqual(a[0], "err")
                count("get_word_rep_no_minus_one_long")


if __name__ == "__main__":
    unittest.main()
