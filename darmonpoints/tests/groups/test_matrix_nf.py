"""WP 2a4 part ii: ``groups.matrix_nf.group.BianchiMatrixGroup`` against the old ``ArithGroup_nf_matrix`` (built without Magma,
same seed: the groups are identical bit for bit).

Cases (``_mnf.CASES``): Q(i), Q(sqrt -2), Q(sqrt -3), Q(sqrt -7) (Z[w] = O_F), level 1, a prime above 2, above 3, above 5,
composite levels (norm 10, 12, 4), an inert prime, the groups SL2 / GL2, and Q(sqrt -5) (class number 2: a principal composite
level whose build fails with the same ``IndexError`` in both, and a non-principal prime). Every test is in a forked child
(``isolated``), reports how many inputs it compared per function, and compares values, types and exceptions (class and
message). Independent checks (not "new agrees with old"): the word multiplies out to the element up to the centre, norms and
traces of the elements found, membership in the order, the cusp matrices lie in SL_2(O_F) and Gamma_0(N) and map the cusp to the
representative, the p-adic splitting satisfies the quaternion relations.

Old defects met (ported, not fixed; see the report): the old ``find_matrix_from_cusp`` of a number field cannot run (its
symbol class is not iterable: ``TypeError``), compared here with the unpacking shimmed in the test only; the new symbol class
can be unpacked, so the new method runs.
"""
import contextlib
import itertools
import os
import random
import unittest

import gmpy2
import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Matrix, NumberField, Qp, polygen, set_random_seed

from darmonpoints.core.errors import EmbeddingError, MatrixGroupError, NoSuchElementError
from darmonpoints.groups.base import ArithGroup, NFArithGroup
from darmonpoints.groups.kleinian.group import KleinianGroup
from darmonpoints.groups.matrix_nf.group import BianchiMatrixGroup
from darmonpoints.groups.words import multiply_out

from . import _mnf as M
from ._kleinian_helpers import SEED, TIMEOUT, isolated
from ._mnf import CASES, count, dump_counts, outcome, pair, prime

SEEDR = 20261225
# p = 2 is outside the core scope: ``embed_order`` raises NotImplementedError, either the named one of ``our_sqrt`` or Sage's
# generic one for an extension of Q_2 by a general polynomial (README, embed_order error table of part i)
P2_MESSAGES = (
    "square roots for p = 2 are implemented in Q_2 only",
    "Extensions by general polynomials not yet supported.  Please use an unramified or Eisenstein polynomial.",
)


def setUpModule():
    prime()


def tearDownModule():
    dump_counts("test_matrix_nf")


def good():
    return [c for c in M.active_cases() if pair(c)[2][0] == "ok"]


def rng_of(label):
    import zlib

    return random.Random(zlib.crc32(label.encode()) ^ SEEDR)


def is_scalar(q):
    return q == q.conjugate()


def eq_out(tc, o, n, msg=""):
    """Outcomes equal: same status, equal values (compared with ==), same exception class (a subclass named by ``tc.sub``
    allowed only where listed) and message."""
    tc.assertEqual(o[0], n[0], (msg, o, n))
    if o[0] == "ok":
        tc.assertEqual(o[1], n[1], msg)
    else:
        # the same class, or the named subclass that replaces an old bare ``assert`` (then the old message is empty)
        tc.assertTrue(issubclass(n[1], o[1]), (msg, o, n))
        if n[1] is o[1]:
            tc.assertEqual(o[2], n[2], (msg, o, n))


def relt(F, r, b=6):
    return F([r.randint(-b, b) for _ in range(F.degree())])


@isolated
class TestBuild(unittest.TestCase):
    def test_groups_equal_old(self):
        for c in M.active_cases():
            F, w, old, new, _ = pair(c)
            if old[0] == "err":
                # same failure on both sides (the class may be the named one: Timeout is a RuntimeError)
                self.assertEqual(new[0], "err", c)
                self.assertTrue(issubclass(new[1], old[1]), (c, old, new))
                self.assertEqual(new[2], old[2], c)
                count("mnf.build_error_cases")
                continue
            self.assertEqual(new[0], "ok", (c, new))
            o, n = old[1], new[1]
            self.assertEqual(n.Ugens, o.Ugens, c)
            self.assertEqual([list(r) for r in n.get_relation_words()], [list(r) for r in o.get_relation_words()], c)
            self.assertEqual(n._get_O_basis(), o._get_O_basis(), c)
            self.assertEqual(n.order_discriminant(), o.order_discriminant(), c)
            self.assertEqual(n.level, o.level)
            self.assertEqual(n._grouptype, o._grouptype)
            self.assertEqual(n.algorithm, o.algorithm)
            self.assertEqual(n.relation_matrix(), o.get_relation_matrix(), c)
            self.assertEqual(repr(n), repr(o))
            self.assertEqual(n.F_unit_offset, o.F_unit_offset)
            self.assertEqual(repr(n._fundom_data), repr(o._fundom_data), c)
            self.assertEqual(n._simplification_iso, o._simplification_iso, c)
            self.assertIs(n.B, o.B)
            self.assertEqual(len(n.gens()), len(o.gens()))
            count("mnf.build")
        if not os.environ.get("MNF_CASES"):  # (mutation runs restrict the cases)
            self.assertGreaterEqual(count_of("mnf.build"), 8)
            self.assertGreaterEqual(len(set(CASES[c][0] for c in good())), 5, "all five fields")

    def test_the_case_matrix_covers_the_prompt(self):
        """>= 8 (field, level) pairs with level 1, a prime above 2, above 3, a composite and a non-prime-ideal-power level;
        one field of class number > 1."""
        gs = good()
        self.assertGreaterEqual(len(gs), 8)
        F_of = lambda c: pair(c)[0]
        lev = lambda c: M.level_of(c)
        self.assertTrue(any(lev(c).is_one() for c in gs))
        self.assertTrue(any(lev(c).absolute_norm() in (2, 4) and CASES[c][0] != "q5" and F_of(c).ideal(2).divides(lev(c)) for c in gs))
        self.assertTrue(any(3 in [q for q in (lev(c).absolute_norm(),) if q % 3 == 0] for c in gs))
        self.assertTrue(any(len(lev(c).factor()) > 1 for c in gs))
        self.assertTrue(any(F_of(c).class_number() > 1 for c in gs))
        count("mnf.cases_matrix")

    def test_class_structure(self):
        for c in good():
            F, w, old, new, _ = pair(c)
            n = new[1]
            self.assertIsInstance(n, KleinianGroup)
            self.assertIsInstance(n, NFArithGroup)
            self.assertIsInstance(n, ArithGroup)
            self.assertIsNone(n.QA)
            self.assertIsNone(n._QA)
            self.assertIsNone(n._order)
            self.assertIsNone(n._O_mat)
            self.assertEqual(n.B.invariants(), (1, 1))
            self.assertEqual(n.order_discriminant(), n.level)
            for g in n.gens():
                self.assertEqual(type(g).__name__, "GroupElement")
            count("mnf.class")

    def test_constructor_variants(self):
        F, w = M.field_of("qi_1")
        lev = F.ideal(1 + w)
        a = pair("qi_p2")[3][1]
        for level in (1 + w, F(1 + w), F.ideal(1 + w)):
            with M.fixed_seed(SEED):
                g = BianchiMatrixGroup(F, level, seed=SEED, timeout=TIMEOUT)
            gmpy2.get_context().precision = 53
            self.assertEqual(g.level, lev)
            self.assertEqual(g.Ugens, a.Ugens)
            count("mnf.ctor_level")
        for kw, exc in (({"magma": 1}, ValueError), ({"grouptype": "PSU2"}, ValueError)):
            with self.assertRaises(exc):
                BianchiMatrixGroup(F, 1, **kw)
        # the checks come before anything is computed from the level
        with self.assertRaises(ValueError):
            BianchiMatrixGroup(F, "not a level", magma=1)
        # other keywords of the constructor are accepted
        with M.fixed_seed(SEED):
            t = BianchiMatrixGroup(F, 1 + w, simplify_method="tietze", seed=SEED, precision=40, periodenum=50, timeout=TIMEOUT)
        gmpy2.get_context().precision = 53
        self.assertEqual(t.level, lev)
        self.assertGreaterEqual(len(t.gens()), 1)
        count("mnf.ctor_variants")

    def test_not_exportable(self):
        from darmonpoints.groups import store

        F, w, old, new, _ = pair("qi_p2")
        with self.assertRaises(NotImplementedError):
            store.export_arithgroup(new[1])
        count("mnf.export_refused")


def count_of(name):
    return M.COUNTS.get(name, 0)


@isolated
class TestWordProblem(unittest.TestCase):
    def test_word_problem_equals_old_and_is_right(self):
        n_total = 0
        for c in good():
            F, w, old, new, _ = pair(c)
            o, n = old[1], new[1]
            r = rng_of("wp" + c)
            U = o.Ugens
            gm = len(U)
            words = []
            while len(words) < 100:
                L = r.randint(1, 6)
                words.append([(r.randrange(gm), r.choice([1, -1, 1, 2])) for _ in range(L)])
            for syl in words:
                q = o.B.one()
                for i, e in syl:
                    q = q * U[i] ** e
                if "GL" in o._grouptype:
                    q = q * r.choice([1, -1])
                a = outcome(o.get_word_rep, q)
                b = outcome(n.get_word_rep, q)
                eq_out(self, a, b, (c, syl))
                if a[0] == "ok":
                    prod = multiply_out(b[1], n.Ugens, n.B.one())
                    self.assertTrue(is_scalar(prod * q ** -1), (c, syl))
                n_total += 1
            for g in range(gm):
                self.assertEqual(o.get_word_rep(U[g]), n.get_word_rep(U[g]))
            count("mnf.word_problem", 100)
        self.assertGreaterEqual(n_total, 800)

    def test_word_problem_errors_equal_old(self):
        # elements outside the group: the old and the new loop fail or answer alike
        for c in good()[:6]:
            F, w, old, new, _ = pair(c)
            o, n = old[1], new[1]
            r = rng_of("wpe" + c)
            for _ in range(6):
                q = o.B([relt(F, r), relt(F, r), relt(F, r), relt(F, r)])
                if q.reduced_norm() == 0:
                    continue
                eq_out(self, outcome(o.get_word_rep, q), outcome(n.get_word_rep, q), (c, q))
                count("mnf.word_problem_outside")


@isolated
class TestMatrixQuaternion(unittest.TestCase):
    def test_matrix_basis_and_conversions_equal_old(self):
        total = 0
        for c in good():
            F, w, old, new, _ = pair(c)
            o, n = old[1], new[1]
            self.assertEqual(n.matrix_basis(), o.matrix_basis())
            self.assertIs(n.matrix_basis(), n.matrix_basis())
            self.assertEqual([repr(m.parent()) for m in n.matrix_basis()], [repr(m.parent()) for m in o.matrix_basis()])
            r = rng_of("conv" + c)
            for _ in range(25):
                m = Matrix(F, 2, 2, [relt(F, r) for _ in range(4)])
                q1, q2 = o.matrix_to_quaternion(m), n.matrix_to_quaternion(m)
                self.assertEqual(q1, q2)
                self.assertIs(q2.parent(), n.B)
                # independent: the quaternion is (a + d)/2 + ... and back
                m1, m2 = o.quaternion_to_matrix(q1), n.quaternion_to_matrix(q2)
                self.assertEqual(m1, m2)
                self.assertEqual(m2, m)
                self.assertTrue(m2.is_immutable())
                self.assertEqual(q2.reduced_norm(), m.det())
                self.assertEqual(q2.reduced_trace(), m.trace())
                total += 1
            for g_old, g_new in zip(o.gens(), n.gens()):
                self.assertEqual(o.quaternion_to_matrix(g_old), n.quaternion_to_matrix(g_new))
                self.assertEqual(o.quaternion_to_matrix(g_old.quaternion_rep), n.quaternion_to_matrix(g_new.quaternion_rep))
                m = n.quaternion_to_matrix(g_new)
                self.assertTrue(m.det() in (1, -1) or "P" in n._grouptype or "GL" in n._grouptype)
                self.assertTrue(m[1, 0] in n.level)
                self.assertEqual(n.matrix_to_quaternion(m), g_new.quaternion_rep)
                total += 1
            count("mnf.conversions", 25 + len(o.gens()))
        if not os.environ.get("MNF_CASES"):
            self.assertGreater(total, 200)

    def test_plus_and_minus_quaternions_give_their_own_matrices(self):
        """The old matrices are cached by the element; ``g`` and ``-g`` are equal in PSL2, their matrices differ by a sign."""
        F, w, old, new, _ = pair("qi_p5")
        n = new[1]
        g = n.gen(0)
        m = n.quaternion_to_matrix(g)
        mm = n.quaternion_to_matrix(-g.quaternion_rep)
        self.assertEqual(mm, -m)
        self.assertEqual(n.quaternion_to_matrix(g), m)
        count("mnf.sign")


@isolated
class TestOrder(unittest.TestCase):
    def test_membership_equals_old(self):
        for c in good():
            F, w, old, new, _ = pair(c)
            o, n = old[1], new[1]
            r = rng_of("ord" + c)
            B = n.B
            els = [B.one(), B.gen(0), B.gen(1) / 2, (1 + B.gen(0)) / 3, B(F.gen()) / 2] + list(n._get_O_basis())
            els += [g * h for g in n.Ugens[:3] for h in n.Ugens[:3]]
            els += [e / r.choice([2, 3, 5, 7]) for e in n._get_O_basis()]
            els += [B([relt(F, r), relt(F, r), relt(F, r), relt(F, r)]) for _ in range(20)]
            yes = 0
            for e in els:
                a, b = o._is_in_order(e), n._is_in_order(e)
                self.assertEqual(a, b, (c, e))
                self.assertEqual(o._quaternion_to_list(e), n._quaternion_to_list(e))
                yes += bool(b)
                count("mnf.is_in_order")
            self.assertTrue(0 < yes < len(els), c)
            # independent: the matrices of the order have lower left entry in the level (Eichler order of level N)
            for e in n._get_O_basis():
                self.assertTrue(n._is_in_order(e))
                m = n.quaternion_to_matrix(e)
                self.assertTrue(m[1, 0] in n.level, (c, e))
                self.assertTrue(all(F(t).is_integral() for t in m.list()))
            # non-members: a basis element divided by 2 at a prime that matters
            bad = n.matrix_to_quaternion(Matrix(F, 2, 2, [1, 0, 1, 1]))
            if not n.level.is_one():
                self.assertFalse(n._is_in_order(bad), c)  # [[1,0],[1,1]] has lower-left 1, not in the level
                count("mnf.order_nonmember")


@isolated
class TestArithmetic(unittest.TestCase):
    def test_element_of_norm_equals_old(self):
        for c in good():
            F, w, old, new, _ = pair(c)
            o, n = old[1], new[1]
            Ns = [F(1), F(2), F(5), F(-3), F(7), F(25), w, 1 + w, 2 + 3 * w]
            Ns += [P.gens_reduced()[0] for q in (2, 3, 5, 7, 11) for P in F.primes_above(q) if P.is_principal()]
            Ns += [F.ideal(2), F.ideal(3, 3 * w), 5, ZZ(7)]
            if CASES[c][0] == "q5":
                Ns += [F.ideal(2, 1 + w), F.ideal(3, 1 + w)]
            ok = 0
            for N in Ns:
                for ra in (False, True):
                    a = outcome(o.element_of_norm, N, return_all=ra)
                    b = outcome(n.element_of_norm, N, return_all=ra)
                    eq_out(self, a, b, (c, N, ra))
                    if a[0] == "ok":
                        ok += 1
                        x = b[1][0] if ra else b[1]
                        self.assertEqual(x.reduced_norm(), N)
                        self.assertTrue(n._is_in_order(x))
                        self.assertEqual(n.element_of_norm(N, return_all=ra), b[1])
                        self.assertIs(n.element_of_norm(N, return_all=ra), n.element_of_norm(N, return_all=ra))  # cached
                    else:
                        self.assertIn(b[1], (AssertionError, MatrixGroupError, TypeError, ValueError, AttributeError), (c, N, b))
                    count("mnf.element_of_norm")
            self.assertGreater(ok, 8, c)

    def test_element_of_norm_failure_is_the_typed_assertion(self):
        F, w, old, new, _ = pair("q5_np")
        o, n = old[1], new[1]
        N = F.ideal(2, 1 + w)
        a = outcome(o.element_of_norm, N)
        b = outcome(n.element_of_norm, N)
        self.assertEqual(a[0], "err")
        self.assertEqual(a[1], AssertionError)
        self.assertIs(b[1], MatrixGroupError)
        self.assertTrue(issubclass(MatrixGroupError, AssertionError))
        count("mnf.element_of_norm_assert")

    def test_signature_ignores_what_old_ignored(self):
        F, w, old, new, _ = pair("qi_p5")
        o, n = old[1], new[1]
        r = o.element_of_norm(F(3))
        for kw in ({"use_magma": True}, {"radius": 5}, {"max_elements": 3}, {"force_sign": True}, {"use_magma": False, "radius": None}):
            self.assertEqual(n.element_of_norm(F(3), **kw), r)
            self.assertEqual(o.element_of_norm(F(3), **kw), r)
            count("mnf.element_of_norm_ignored")

    def test_non_positive_unit_equals_old(self):
        for c in good():
            F, w, old, new, _ = pair(c)
            o, n = old[1], new[1]
            a, b = o.non_positive_unit(), n.non_positive_unit()
            self.assertEqual(a, b)
            self.assertEqual(b.reduced_norm(), -1)
            self.assertTrue(n._is_in_order(b))
            self.assertEqual(n.non_positive_unit(radius=3), b)
            self.assertEqual(n.quaternion_to_matrix(b), Matrix(F, 2, 2, [-1, 0, 0, 1]))
            count("mnf.non_positive_unit")

    def test_wp_candidates_equal_old(self):
        total = 0
        for c in good():
            F, w, old, new, _ = pair(c)
            o, n = old[1], new[1]
            primes = [(p, P) for p in (2, 3, 5) for P in F.primes_above(p)]
            primes += [(p, F.ideal(g)) for p, g in ((2, F(2)), (3, F(3)))]  # a non-prime ideal as ideal_p (not rejected by old)
            r = rng_of("wpc" + c)
            for p, P in primes:
                for kind in ("plain", "initial"):
                    kw = {}
                    if kind == "initial":
                        kw["initial_wp"] = Matrix(F, 2, 2, [P.gens_reduced()[0], 1, 0, 1])
                    k = 200

                    def run(G, kw=kw, P=P, p=p, k=k):
                        set_random_seed(SEED)
                        return list(itertools.islice(G.generate_wp_candidates(p, P, **kw), k))

                    def runn(G, kw=kw, P=P, p=p, k=k):
                        set_random_seed(SEED)
                        return list(itertools.islice(G.wp_candidates(p, P, **kw), k))

                    a, b = outcome(run, o), outcome(runn, n)
                    eq_out(self, a, b, (c, p, P, kind))
                    if a[0] == "ok":
                        want = 1 if n.level.is_one() else 200  # (level 1: the single matrix, initial_wp is not used)
                        self.assertEqual(len(b[1]), want, (c, p, P, kind))
                        total += len(b[1])
                        # independent: every candidate is a quaternion of the algebra with the reduced norm of the starting
                        # element, up to the units of the group (the norm generates the ideal)
                        g = P.gens_reduced()[0] if hasattr(P, "gens_reduced") else P
                        for x in b[1][:5]:
                            self.assertEqual(F.ideal(x.reduced_norm()), F.ideal(g), (c, p, P, kind))
                    count("mnf.wp_candidates")
        self.assertGreater(total, 5000)

    def test_wp_candidates_level_one_is_the_matrix(self):
        F, w, old, new, _ = pair("qi_1")
        n = new[1]
        P = F.primes_above(5)[0]
        (x,) = list(n.wp_candidates(5, P))
        self.assertEqual(n.quaternion_to_matrix(x), Matrix(F, 2, 2, [0, -1, P.gens_reduced()[0], 0]))
        # ideal_p without gens_reduced: used as it is
        (y,) = list(n.wp_candidates(5, F(5)))
        self.assertEqual(n.quaternion_to_matrix(y), Matrix(F, 2, 2, [0, -1, 5, 0]))
        o = old[1]
        (z,) = list(o.generate_wp_candidates(5, F(5)))
        self.assertEqual(y, z)
        count("mnf.wp_level1")

    def test_wp_starting_matrix_determinant(self):
        """The starting matrix of Atkin and Li has determinant g; the typed error replaces the old assert."""
        F, w, old, new, _ = pair("qi_p5")
        n = new[1]
        P = F.primes_above(3)[0] if F.primes_above(3) else F.ideal(3)
        x = next(n.wp_candidates(3, P))
        self.assertEqual(F.ideal(x.reduced_norm()), F.ideal(P.gens_reduced()[0]))
        count("mnf.wp_start")


@isolated
class TestSplitting(unittest.TestCase):
    def test_local_splitting_equals_old_at_2_3_5(self):
        ok = errs = 0
        for c in ("qi_1", "q2_1", "q7_1", "q3_1", "qi_p5", "q2_p3", "q7_p2"):
            F, w, old, new, _ = pair(c)
            o, n = old[1], new[1]
            for p in (2, 3, 5, 7):
                for prec in (5, 20):
                    for P in (p, F.primes_above(p)[0]):
                        a = outcome(o._compute_padic_splitting, P, prec)
                        b = outcome(n.local_splitting, P, prec)
                        self.assertEqual(a[0], b[0], (c, p, prec, P, a, b))
                        if a[0] == "ok":
                            (I1, J1, K1), v1 = a[1]
                            (I2, J2, K2), v2 = b[1]
                            self.assertEqual((I1, J1, K1), (I2, J2, K2))
                            self.assertEqual(I1.base_ring(), I2.base_ring())
                            self.assertEqual(v1(w), v2(w))
                            self.assertEqual(v1(w).precision_absolute(), v2(w).precision_absolute())
                            self.assertEqual((o._II, o._JJ, o._KK, o._prec), (n._II, n._JJ, n._KK, n._prec))
                            # independent: the quaternion relations of B = (1, 1) and the root of the minimal polynomial
                            R = I2.base_ring()
                            self.assertEqual(I2 * I2, 1)
                            self.assertEqual(J2 * J2, 1)
                            self.assertEqual(K2, I2 * J2)
                            self.assertEqual(I2 * J2, -J2 * I2)
                            f = F.gen().minpoly()
                            self.assertEqual(f(v2(w)).valuation() >= prec, True, (c, p, prec))
                            ok += 1
                        else:
                            self.assertEqual(a[1], b[1], (c, p, prec, a, b))
                            self.assertEqual(a[2], b[2])
                            errs += 1
                        count("mnf.local_splitting")
        # p = 2, 3, 5 each have successes and failures in these fields
        self.assertGreater(ok, 10)
        self.assertGreater(errs, 10)

    def test_splitting_is_sound_for_every_lift(self):
        """Random LIFT test (p = 2, 3, 5, 7 by name, not drawn from a list): the root ``v(w)`` of the defining polynomial that
        ``local_splitting`` returns is known to the absolute precision ``n`` it claims; every integer completion
        ``a + p^n t`` of it is a root of the polynomial modulo ``p^n`` (so the claim is sound), and ``n`` is at least the
        requested ``prec``. The matrices satisfy the quaternion relations of B = (1, 1) exactly."""
        r = random.Random(SEEDR)
        for c, p in (("q7_1", 2), ("q2_1", 3), ("qi_1", 5), ("q3_1", 7), ("q7_1", 11), ("qi_p5", 13)):
            F, w, old, new, _ = pair(c)
            n_ = new[1]
            f = F.gen().minpoly()
            for prec in (3, 10, 25):
                (I, J, K), v = n_.local_splitting(p, prec)
                root = v(w)
                n = root.precision_absolute()
                self.assertGreaterEqual(n, prec, (c, p, prec))
                a = ZZ(root)
                for _ in range(8):
                    xx = a + ZZ(p) ** n * ZZ(r.randint(-50, 50))
                    self.assertEqual(f(xx) % ZZ(p) ** n, 0, (c, p, prec))
                self.assertEqual(I * I, 1)
                self.assertEqual(J * J, 1)
                self.assertEqual(K * K, -1)
                self.assertEqual(I * J, K)
                self.assertEqual(J * I, -K)
                count("mnf.splitting_lift_p%d" % p)

    def test_local_splitting_at_high_precision(self):
        """Precisions 40 and 60 (above the 20-25 of the other tests): the field, the precision of the root and of the
        matrices are those of the old code and reach the request (``==`` alone holds across p-adic precisions)."""
        for c, p in (("q7_1", 2), ("q2_1", 3), ("qi_1", 5), ("q3_1", 7)):
            F, w, old, new, _ = pair(c)
            for prec in (40, 60):
                (I1, J1, K1), v1 = old[1]._compute_padic_splitting(p, prec)
                (I2, J2, K2), v2 = new[1].local_splitting(p, prec)
                self.assertGreaterEqual(v2(w).precision_absolute(), prec, (c, p, prec))
                self.assertGreaterEqual(I2.base_ring().precision_cap(), prec, (c, p, prec))
                self.assertEqual(v1(w).precision_absolute(), v2(w).precision_absolute(), (c, p, prec))
                self.assertEqual(I1.base_ring().precision_cap(), I2.base_ring().precision_cap(), (c, p, prec))
                self.assertEqual((I1, J1, K1), (I2, J2, K2))
                for m1, m2 in zip((I1, J1, K1), (I2, J2, K2)):
                    self.assertEqual(
                        [a.precision_absolute() for a in m1.list()], [a.precision_absolute() for a in m2.list()], (c, p, prec)
                    )
                self.assertEqual(v1(w), v2(w))
                self.assertGreaterEqual(F.gen().minpoly()(v2(w)).valuation(), prec, (c, p, prec))
                count("mnf.splitting_high_precision")

    def test_named_primes(self):
        """p = 2, 3, 5 by name: Q(i) at 5 splits, Q(sqrt -2) at 3 splits, Q(sqrt -7) at 2 splits; the others fail alike."""
        for c, p, splits in (("qi_1", 5, True), ("q2_1", 3, True), ("q7_1", 2, True), ("qi_1", 3, False), ("qi_1", 2, False), ("q2_1", 5, False)):
            F, w, old, new, _ = pair(c)
            a = outcome(old[1]._compute_padic_splitting, p, 12)
            b = outcome(new[1].local_splitting, p, 12)
            self.assertEqual((a[0], b[0]), (("ok", "ok") if splits else ("err", "err")), (c, p, a, b))
            count("mnf.named_primes")


@isolated
class TestEmbedding(unittest.TestCase):
    def test_compute_quadratic_embedding_equals_old(self):
        ok = herr = 0
        for c in good():
            F, w, old, new, _ = pair(c)
            o, n = old[1], new[1]
            for D in (-1, -3, -4, -7, -8, 2, 3, 5, 6, 7, 10, 13, 15, 21, 29, 37, 1, 4):
                for rg in (False, True):
                    a = outcome(o.compute_quadratic_embedding, D, return_generator=rg)
                    b = outcome(n.compute_quadratic_embedding, D, return_generator=rg)
                    self.assertEqual(a[0], b[0], (c, D, a, b))
                    if a[0] == "ok":
                        self.assertEqual(a[1], b[1], (c, D))
                        x = b[1][0] if rg else b[1]
                        # independent: x^2 = D (it is the image of sqrt(D)), and the element is in the field's algebra
                        self.assertEqual(x * x, D)
                        ok += 1
                    else:
                        # the Heegner failure is the named error, still a ValueError with the old message
                        self.assertTrue(issubclass(b[1], a[1]), (c, D, a, b))
                        self.assertEqual(a[2], b[2], (c, D))
                        herr += issubclass(b[1], NoSuchElementError)
                    count("mnf.compute_quadratic_embedding")
        self.assertGreater(ok, 20)
        self.assertGreater(herr, 20)

    def test_nonprincipal_level_error(self):
        F, w, old, new, _ = pair("q5_np")
        a = outcome(old[1].compute_quadratic_embedding, 3)
        b = outcome(new[1].compute_quadratic_embedding, 3)
        self.assertEqual((a[0], b[0], a[1], b[1], a[2], b[2]), ("err", "err", NotImplementedError, NotImplementedError, "The level must be principal", "The level must be principal"))
        count("mnf.nonprincipal_embedding")

    def test_matrix_embedding_equals_old(self):
        for c in good():
            F, w, old, new, _ = pair(c)
            o, n = old[1], new[1]
            r = rng_of("me" + c)
            for _ in range(12):
                t, nn = relt(F, r, 4), relt(F, r, 4)
                a = outcome(o._matrix_embedding, t, nn)
                b = outcome(n._matrix_embedding, t, nn)
                self.assertEqual(a[0], b[0], (c, t, nn, a, b))
                if a[0] == "ok":
                    self.assertEqual(a[1], b[1])
                    self.assertEqual(b[1].reduced_trace(), t)
                    self.assertEqual(b[1].reduced_norm(), nn)
                    self.assertTrue(n._is_in_order(b[1]))
                else:
                    self.assertTrue(issubclass(b[1], a[1]))
                    self.assertEqual(a[2], b[2])
                count("mnf.matrix_embedding")

    def test_embed_order_equals_old_at_split_primes(self):
        done = 0
        for c, p in (("qi_1", 5), ("qi_p2", 5), ("qi_p13", 5), ("q2_1", 3), ("q2_p2", 3), ("q7_1", 2), ("q7_p2", 3), ("q3_1", 7), ("q7_1", 11)):
            F, w, old, new, _ = pair(c)
            if old[0] != "ok":
                continue
            o, n = old[1], new[1]
            facs = [P for P, e in F.ideal(p).factor() if P.residue_class_degree() == 1 and not P.divides(o.level)]
            if not facs:
                continue
            P = facs[0]
            (I, J, K), v = o._compute_padic_splitting(P, 40)
            (I2, J2, K2), v2 = n.local_splitting(P, 40)
            self.assertEqual((I, J, K), (I2, J2, K2))
            iota = lambda q, I=I, J=J, K=K, v=v: sum(v(cf) * m for cf, m in zip(q.coefficient_tuple(), (1, I, J, K)))
            o.get_embedding = n.get_embedding = lambda prec, iota=iota: iota
            for D in (2, 3, 5, 6, 7, 10, 13, 21, -1, -2, 15):
                a = outcome(o.embed_order, p, D, 20, outfile="/dev/null", F_to_Qp=v)
                b = outcome(n.embed_order, p, D, 20, outfile="/dev/null", F_to_Qp=v)
                if p == 2 and b[0] == "err" and b[1] is NotImplementedError:
                    # p = 2 is outside the core scope (PLAN D2): the named error of ``our_sqrt`` where the old code works or
                    # fails with a bare AssertionError (the embed_order error table of README part i)
                    self.assertIn(b[2], P2_MESSAGES)
                    count("mnf.embed_order_p2_named_error" if b[2] == P2_MESSAGES[0] else "mnf.embed_order_p2_sage_error")
                    continue
                self.assertEqual(a[0], b[0], (c, p, D, a, b))
                if a[0] == "ok":
                    (g1, t1), (g2, t2) = a[1], b[1]
                    self.assertEqual(g1.quaternion_rep, g2.quaternion_rep, (c, p, D))
                    self.assertEqual(repr(t1), repr(t2), (c, p, D))
                    # independent: gamma is in the order and its characteristic polynomial is that of a unit of F(sqrt D)
                    self.assertTrue(n._is_in_order(g2.quaternion_rep))
                    self.assertEqual(g2.quaternion_rep.reduced_norm().is_unit(), True)
                    done += 1
                else:
                    self.assertTrue(issubclass(b[1], a[1]) or b[1] is a[1] or issubclass(a[1], b[1]), (c, p, D, a, b))
                count("mnf.embed_order_p%d" % p)
        self.assertGreaterEqual(done, 3)

    def test_embed_order_p2_by_name(self):
        """p = 2 over Q(sqrt -7) (2 splits there): old and new give the same outcome for every D."""
        F, w, old, new, _ = pair("q7_1")
        o, n = old[1], new[1]
        P = [P for P, e in F.ideal(2).factor() if P.residue_class_degree() == 1][0]
        (I, J, K), v = o._compute_padic_splitting(P, 30)
        o.get_embedding = n.get_embedding = lambda prec: (lambda q: sum(v(cf) * m for cf, m in zip(q.coefficient_tuple(), (1, I, J, K))))
        named = deviation = same = 0
        for D in (3, 5, 7, 13, -3, 2):
            a = outcome(o.embed_order, 2, D, 15, outfile="/dev/null", F_to_Qp=v)
            b = outcome(n.embed_order, 2, D, 15, outfile="/dev/null", F_to_Qp=v)
            if b[0] == "err" and b[1] is NotImplementedError:
                self.assertIn(b[2], P2_MESSAGES)
                named += 1
                deviation += a[0] == "ok"
            else:
                self.assertEqual(a[0], b[0], (D, a, b))
                if a[0] == "ok":
                    self.assertEqual(a[1][0].quaternion_rep, b[1][0].quaternion_rep)
                    same += 1
                else:
                    self.assertTrue(issubclass(b[1], a[1]) or issubclass(a[1], b[1]), (D, a, b))
            count("mnf.embed_order_p2")
        self.assertGreater(named, 0)
        self.assertGreater(deviation, 0, "pinned: the old code succeeds at p = 2 where the new raises the named error")


class Shim:
    """Test-local patch: the old symbol class ``MyMSymbol`` made iterable, so that the old ``find_matrix_from_cusp`` can
    run (it unpacks the pair returned by ``normalize``; it cannot in the old module)."""

    def __enter__(self):
        from darmonpoints import my_p1list_nf as m

        self.cls = m.MyMSymbol
        self.cls.__iter__ = lambda s: iter(s.tuple())
        return self

    def __exit__(self, *e):
        del self.cls.__iter__
        return False


@isolated
class TestCusps(unittest.TestCase):
    def test_p1list_and_reduction_table_equal_old(self):
        for c in good():
            F, w, old, new, _ = pair(c)
            o, n = old[1], new[1]
            a = outcome(o.get_P1List)
            b = outcome(n.get_P1List)
            if a[0] == "err":
                self.assertEqual(b[0], "err")
                self.assertEqual(a[1:], b[1:])
                continue
            self.assertEqual([s.tuple() for s in o.get_P1List().list()], [s.tuple() for s in n.get_P1List().list()], c)
            self.assertIs(n.get_P1List(), n.get_P1List())
            ta, ca = o.cusp_reduction_table()
            tb, cb = n.cusp_reduction_table()
            self.assertEqual(ca, cb, c)  # same cusp set, in the same order
            self.assertEqual(list(ta.keys()), list(tb.keys()), c)  # same keys in the same order
            self.assertEqual(ta, tb, c)
            self.assertEqual(len(tb), len(n.get_P1List()))
            self.assertIs(n.cusp_reduction_table()[0], tb)
            for m in cb:
                self.assertTrue(m.is_immutable())
                self.assertEqual(m.det(), 1)
                self.assertTrue(all(F(t).is_integral() for t in m.list()))
            count("mnf.cusp_table")
        if not os.environ.get("MNF_CASES"):
            self.assertGreaterEqual(count_of("mnf.cusp_table"), 8)

    def test_find_matrix_from_cusp_equals_old(self):
        # old defect: the old method cannot run for a number field (its symbol class cannot be unpacked)
        F, w, old, new, _ = pair("qi_p5")
        a = outcome(old[1].find_matrix_from_cusp, (F(1), F(0)))
        self.assertEqual(a[:2], ("err", TypeError))
        self.assertIn("MyMSymbol", a[2])
        total = 0
        for c in good():
            F, w, old, new, _ = pair(c)
            o, n = old[1], new[1]
            r = rng_of("cusp" + c)
            cusps = [(F(1), F(0)), (F(0), F(1))]
            while len(cusps) < 40:
                a_, c_ = relt(F, r, 9), relt(F, r, 9)
                if (F.ideal(a_, c_)).is_one() or (a_ == 1 and c_ == 0):
                    cusps.append((a_, c_))
            # non-coprime cusps and cusps from another field: the error paths
            cusps += [(F(2), F(4)), (F(3), F(6)), (F(0), F(0))]
            for cu in cusps:
                with Shim():
                    a = outcome(o.find_matrix_from_cusp, cu)
                b = outcome(n.find_matrix_from_cusp, cu)
                if a[0] == "err" and b[0] == "err":
                    self.assertTrue(issubclass(b[1], a[1]) or b[1] is a[1] or (b[1] is MatrixGroupError), (c, cu, a, b))
                    count("mnf.find_matrix_from_cusp_errors")
                    continue
                self.assertEqual(a[0], b[0], (c, cu, a, b))
                self.assertEqual(a[1], b[1], (c, cu))
                gamma, A = b[1]
                # independent: gamma in SL2(O_F), A in the cusp set, gamma sends the cusp to the representative A(oo)
                self.assertEqual(gamma.det(), 1)
                self.assertTrue(all(F(t).is_integral() for t in gamma.list()))
                self.assertIn(A, n.cusp_reduction_table()[1])
                v = gamma * Matrix(F, 2, 1, [cu[0], cu[1]])
                self.assertEqual(v[0, 0] * A[1, 0] - v[1, 0] * A[0, 0], 0, (c, cu))
                total += 1
                count("mnf.find_matrix_from_cusp")
        if not os.environ.get("MNF_CASES"):
            self.assertGreater(total, 300)

    def test_cusp_stabiliser_equals_old(self):
        for c in good():
            F, w, old, new, _ = pair(c)
            o, n = old[1], new[1]
            ca = o.cusp_reduction_table()[1]
            cb = n.cusp_reduction_table()[1]
            for m1, m2 in zip(ca, cb):
                a = o.compute_cusp_stabiliser(m1)
                b = n.compute_cusp_stabiliser(m2)
                self.assertEqual(a, b, c)
                # independent: parabolic elements of Gamma_0(N) fixing the cusp m(oo)
                for g in b:
                    self.assertEqual(g.det(), 1)
                    self.assertTrue(g[1, 0] in n.level)
                    self.assertEqual(g.trace(), 2)
                    cusp = Matrix(F, 2, 1, [m2[0, 0], m2[1, 0]])
                    v = g * cusp
                    self.assertEqual(v[0, 0] * cusp[1, 0] - v[1, 0] * cusp[0, 0], 0)
                count("mnf.cusp_stabiliser")
        # the matrix of a cusp that is not in the set: still computed as old
        F, w, old, new, _ = pair("qi_p5")
        m = Matrix(F, 2, 2, [1, w, 0, 1])
        self.assertEqual(old[1].compute_cusp_stabiliser(m), new[1].compute_cusp_stabiliser(m))

    def test_cusp_stabiliser_equals_old_on_random_cusps(self):
        """At least 30 cusp matrices of SL2(O_F) per group (random products of elementary matrices, mostly not in the cusp
        set): the generators are those of the old code, and are parabolic elements of Gamma_0(N) fixing the cusp."""
        for c in good():
            F, w, old, new, _ = pair(c)
            o, n = old[1], new[1]
            if outcome(o.get_P1List)[0] != "ok":
                continue
            r = rng_of("stab" + c)
            seen = []
            done = 0
            while done < 30:
                m = Matrix(F, 2, 2, [1, 0, 0, 1])
                for _ in range(r.randint(1, 3)):
                    m = m * Matrix(F, 2, 2, [1, relt(F, r, 3), 0, 1]) * Matrix(F, 2, 2, [1, 0, relt(F, r, 3), 1])
                if m in seen:
                    continue
                seen.append(m)
                a = outcome(o.compute_cusp_stabiliser, m)
                b = outcome(n.compute_cusp_stabiliser, m)
                self.assertEqual(a[0], b[0], (c, m, a, b))
                self.assertEqual(a[1:], b[1:], (c, m))
                self.assertEqual(b[0], "ok", (c, m, b))
                for g in b[1]:
                    self.assertEqual(g.det(), 1)
                    self.assertIn(g[1, 0], n.level)
                    self.assertEqual(g.trace(), 2)
                    self.assertEqual((g * m.column(0))[0] * m[1, 0], (g * m.column(0))[1] * m[0, 0])
                done += 1
                count("mnf.cusp_stabiliser_random")
            self.assertEqual(done, 30, c)

    def test_mutable_input_is_not_mutated(self):
        F, w, old, new, _ = pair("qi_p5")
        n = new[1]
        m = n.cusp_reduction_table()[1][0]
        before = (m.list(), m.is_immutable())
        n.compute_cusp_stabiliser(m)
        self.assertEqual((m.list(), m.is_immutable()), before)
        count("mnf.cusp_inputs")


@isolated
class TestInterface(unittest.TestCase):
    def test_modules_signatures(self):
        import inspect

        sig = inspect.signature(BianchiMatrixGroup.__init__)
        self.assertEqual(
            list(sig.parameters),
            ["self", "F", "level", "grouptype", "center", "precision", "periodenum", "seed", "timeout", "magma", "log", "simplify_method"],
        )
        d = {k: v.default for k, v in sig.parameters.items() if v.default is not inspect.Parameter.empty}
        self.assertEqual(d, {"grouptype": "PSL2", "center": None, "precision": 60, "periodenum": 100, "seed": None, "timeout": 0, "magma": None, "log": None, "simplify_method": "gap"})
        self.assertEqual(list(inspect.signature(BianchiMatrixGroup.element_of_norm).parameters), list(inspect.signature(NFArithGroup.element_of_norm).parameters))
        count("mnf.signature")

    def test_fix_sign_and_members_inherited(self):
        F, w, old, new, _ = pair("qi_p5")
        n = new[1]
        self.assertEqual(n.fix_sign(5, 3), 5)
        self.assertEqual(n.ngens(), len(n.gens()))
        self.assertIs(n.gen(0), n.gens()[0])
        self.assertEqual(n.one().quaternion_rep, n.B.one())
        for name in ("_get_basis_invmat", "_quaternion_to_list", "enumerate_elements", "get_relation_words"):
            self.assertIs(getattr(BianchiMatrixGroup, name), getattr(KleinianGroup, name) if hasattr(KleinianGroup, name) else getattr(NFArithGroup, name))
        count("mnf.inherited")

    def test_enumerate_elements_equals_old(self):
        F, w, old, new, _ = pair("qi_p5")
        for rnd in (False, True):
            set_random_seed(SEED)
            a = list(itertools.islice(old[1].enumerate_elements(random=rnd), 60))
            set_random_seed(SEED)
            b = list(itertools.islice(new[1].enumerate_elements(random=rnd), 60))
            self.assertEqual(a, b)
            count("mnf.enumerate_elements", 60)


@isolated
class TestSegfaultGuard(unittest.TestCase):
    """C12 applies to part ii too: the Bianchi constructions meet only exactly definite forms (no forked child, expected 0)."""

    def test_no_child_in_bianchi_constructions(self):
        from darmonpoints.groups.kleinian import basis as NB

        forms, children = [], []
        real_short, real_child = NB.short_vectors, NB._qfminim_isolated

        def rec(G, bound, maxcount):
            forms.append([[str(x) for x in row] for row in G])
            return real_short(G, bound, maxcount)

        def child(*a, **k):
            children.append(a)
            return real_child(*a, **k)

        NB.short_vectors, NB._qfminim_isolated = rec, child
        try:
            for c in ("qi_p5", "q3_1", "q7_p2", "q2_p3"):
                F, w = M.field_of(c)
                with M.fixed_seed(SEED):
                    BianchiMatrixGroup(F, M.level_of(c), grouptype=CASES[c][2], seed=SEED, timeout=TIMEOUT)
                gmpy2.get_context().precision = 53
        finally:
            NB.short_vectors, NB._qfminim_isolated = real_short, real_child
        self.assertGreater(len(forms), 4)
        self.assertEqual(len(children), 0)
        for rows in forms:
            self.assertTrue(NB._positive_definite_exact(rows))
        count("mnf.guard_forms", len(forms))
        count("mnf.guard_child_path", len(children))


if __name__ == "__main__":
    unittest.main()
