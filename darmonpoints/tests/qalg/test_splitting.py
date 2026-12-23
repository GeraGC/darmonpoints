"""``qalg.splitting`` against ``quatorder.local_splitting`` and ``util.lift_padic_splitting``, with precision tests
at p = 2 and p = 3 explicit and random lift (completion) tests of the claimed precision."""
import random
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, NumberField, PolynomialRing, Qp, QuaternionAlgebra, matrix

from darmonpoints import util
from darmonpoints.core.errors import OrderMismatchError, PrecisionError
from darmonpoints.groups.store import decode_rational
from darmonpoints.qalg.algebra import QuaternionAlgebra as NewQA
from darmonpoints.qalg.orders import eichler_order, order_from_basis
from darmonpoints.qalg import splitting as sp
from darmonpoints.quatorder import QuaternionAlgebraPari
from darmonpoints.tests.qalg._helpers import pair, count, dump_counts, stored_sarith

x = PolynomialRing(QQ, "x").gen()


LIFT_STORED = {}


def tearDownModule():
    from darmonpoints.tests.qalg._helpers import TIMINGS

    TIMINGS["lift_stored_congruence"] = {"%s@%s" % k: v for k, v in LIFT_STORED.items()}
    dump_counts("test_splitting")


def digits(m):
    """Bit-for-bit fingerprint of a p-adic matrix: (lift, absolute precision) of each entry."""
    return [(c.lift() if not c.is_zero() else 0, c.precision_absolute()) for c in m.list()]


def algebras_split_at(p, n, seed):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        a, b = rng.randint(-30, 30), rng.randint(-30, 30)
        if a == 0 or b == 0 or ZZ(a).is_square():
            continue
        D = QuaternionAlgebra(QQ, a, b).discriminant()
        if D % p != 0 and (a, b) not in out:
            out.append((QQ(a), QQ(b)))
    return out


def completion_check(test, algebra, IJK, phi, order, e, prec, rng, n=5):
    """Random lift test: replace each entry c (known to absolute precision N) by c.lift() + p^N * r (r random);
    for every such completion the relations hold modulo p^prec, the order maps into M_2(Z_p) and is upper
    triangular modulo p^e."""
    I, J, K = IJK
    p = I.base_ring().prime()
    a, b = algebra.invariants()  # over QQ: phi is the identity on the invariants

    def complete(m):
        return matrix(QQ, 2, 2, [QQ(c.lift() if not c.is_zero() else 0) + p ** min(c.precision_absolute(), prec + 5) * rng.randint(-p**3, p**3) for c in m.list()])

    for _ in range(n):
        Ic, Jc = complete(I), complete(J)
        Kc = Ic * Jc
        for err in (Ic * Ic - a, Jc * Jc - b, Ic * Jc + Jc * Ic):
            for c in err.list():
                test.assertTrue(c == 0 or c.valuation(p) >= prec, (p, c.valuation(p), prec))
        for o in order.basis():
            cc = o.coefficient_tuple()
            m = cc[0] + cc[1] * Ic + cc[2] * Jc + cc[3] * Kc
            for c in m.list():
                test.assertTrue(c == 0 or c.valuation(p) >= 0)
            test.assertTrue(m[1, 0] == 0 or m[1, 0].valuation(p) >= e)
        count("completions_checked")


class TestLocalSplitting(unittest.TestCase):
    def _compare(self, QA, QO, O, M, P, e, prec):
        new = sp.local_splitting(O, P, e, prec)
        old = QO.local_splitting(M, P, e, prec)
        for m_new, m_old in zip(new[0], old[0]):
            self.assertEqual(digits(m_new), digits(m_old))
        self.assertEqual(new[1](QA.F.gen()), old[1](QA.F.gen()))
        return new

    def test_stored_equal_old(self):
        rng = random.Random(1)
        for s in stored_sarith():
            QA, QO = pair(QQ, s["a"], s["b"])
            for key in ("Gn", "Gpn"):
                O = order_from_basis(QA, [QA.B(v) for v in s[key]])
                M = QO.order_matrix_from_basis([QO.B(v) for v in s[key]])
                e = 1 if key == "Gpn" else 0
                for prec in (20, 100):
                    IJK, phi = self._compare(QA, QO, O, M, s["p"], e, prec)
                    self.assertGreaterEqual(sp.splitting_defect(QA, IJK, phi), prec)
                    completion_check(self, QA, IJK, phi, O, e, prec, rng, n=3)
                    count("local_splitting_stored")

    def test_p2_p3_explicit(self):
        rng = random.Random(2)
        for p in (2, 3):
            for a, b in algebras_split_at(p, 6, 10 + p):
                QA, QO = pair(QQ, a, b)
                for e in (0, 1, 2, 3):
                    N = p**e * (5 if QA.discriminant() % 5 else 7) if e else 1
                    if ZZ(N).gcd(QA.discriminant()) != 1:
                        continue
                    O = eichler_order(QA, N, seed=3)
                    for prec in (10, 40):
                        IJK, phi = self._compare(QA, QO, O, O.matrix, p, e, prec)
                        self.assertGreaterEqual(sp.splitting_defect(QA, IJK, phi), prec)
                        completion_check(self, QA, IJK, phi, O, e, prec, rng)
                        count("local_splitting_p%s" % p)

    def test_nf_equal_old(self):
        F = NumberField(x**2 - x - 9, "w")
        w = F.gen()
        QA, QO = pair(F, -1, -4 * w + 9)
        for P in [F.primes_above(7)[0], F.primes_above(11)[0], F.primes_above(3)[0]]:
            if P.residue_class_degree() != 1:
                continue
            for e in (0, 1):
                O = eichler_order(QA, P**e if e else 1, seed=2)
                self._compare(QA, QO, O, O.matrix, P, e, 30)
                count("local_splitting_nf")

    def test_not_split(self):
        QA = NewQA(QQ, 6, 5)
        O = eichler_order(QA, 1)
        with self.assertRaises(ValueError):
            sp.local_splitting(O, 3, 0, 10)


class TestStableLine(unittest.TestCase):
    def test_inexact_zero_determinant(self):
        R = Qp(5, 10)
        m = matrix(R, 2, 2, [R(0).add_bigoh(1), 0, 0, R(0).add_bigoh(1)])
        with self.assertRaises(PrecisionError):
            sp.stable_line_matrix([m], 5, 3, R)

    def test_equal_old_random(self):
        rng = random.Random(3)
        for p in (2, 3, 5):
            R = Qp(p, 20)
            for _ in range(30):
                # matrices with a unique stable line modulo p^e: conjugates of upper triangular unipotent ones
                e = rng.randint(1, 3)
                g = matrix(ZZ, 2, 2, [1, 0, rng.randint(0, p**e - 1), 1])
                u = matrix(ZZ, 2, 2, [1 + p * rng.randint(0, 5), 1, p**e * rng.randint(0, 5), 1 + p * rng.randint(0, 5)])
                mats = [(g * u * g.inverse()).change_ring(R)]
                try:
                    old = QuaternionAlgebraPari._stable_line_matrix(mats, p, e, R)
                except RuntimeError:
                    with self.assertRaises(RuntimeError):
                        sp.stable_line_matrix(mats, p, e, R)
                    continue
                self.assertEqual(digits(sp.stable_line_matrix(mats, p, e, R)), digits(old))
                count("stable_line")


class TestLiftSplitting(unittest.TestCase):
    def test_stored_equal_old(self):
        for s in stored_sarith():
            p = s["p"]
            spl = s["splitting"]
            for prec in (250, 400):
                R = Qp(p, prec)
                II = matrix(R, 2, 2, [R(decode_rational(c)) for c in spl["I"]])
                JJ = matrix(R, 2, 2, [R(decode_rational(c)) for c in spl["J"]])
                old = util.lift_padic_splitting(R(s["a"]), R(s["b"]), II, JJ, p, prec)
                new = sp.lift_splitting(R(s["a"]), R(s["b"]), II, JJ, p, prec)
                self.assertEqual(digits(new[0]), digits(old[0]))
                self.assertEqual(digits(new[1]), digits(old[1]))
                self.assertGreaterEqual(sp._relations_valuation(R(s["a"]), R(s["b"]), *new), prec)
                moved = min(c.valuation() for c in (new[0] - II).list() + (new[1] - JJ).list())
                LIFT_STORED[s["label"], prec] = int(moved)
                if moved < int(spl["prec"]):
                    with self.assertRaises(PrecisionError):
                        sp.lift_splitting(R(s["a"]), R(s["b"]), II, JJ, p, prec, strict=True)
                count("lift_stored")
            # truncated to 20 digits, lifted to 120
            R = Qp(p, 120)
            II = matrix(R, 2, 2, [R(decode_rational(c)).add_bigoh(20) for c in spl["I"]])
            JJ = matrix(R, 2, 2, [R(decode_rational(c)).add_bigoh(20) for c in spl["J"]])
            old = util.lift_padic_splitting(R(s["a"]), R(s["b"]), II, JJ, p, 120)
            new = sp.lift_splitting(R(s["a"]), R(s["b"]), II, JJ, p, 120)
            self.assertEqual(digits(new[0]), digits(old[0]))
            count("lift_stored_truncated")

    def _lift_case(self, a, b, p, k, prec, rng, old_too=True):
        """Approximate splitting known mod p^k, random completions; every output is checked exactly."""
        Rk = Qp(p, k + 10)
        I0, J0 = sp.initial_padic_splitting(Rk(a), Rk(b))
        R = Qp(p, prec)
        outcomes = []
        for trial in range(4):
            def complete(m):
                return matrix(R, 2, 2, [R(c.lift() + (p**k * rng.randint(0, p**4) if trial else 0)).add_bigoh(k) for c in m.list()])

            II, JJ = complete(I0), complete(J0)
            try:
                new = sp.lift_splitting(R(a), R(b), II, JJ, p, prec, strict=True)
            except PrecisionError:
                outcomes.append("precision_error")
                count("lift_precision_error_p%s" % p)
                # the old function: a non-lift (or a RuntimeError), never a lift the new one rejected
                try:
                    old = util.lift_padic_splitting(R(a), R(b), II, JJ, p, prec)
                except RuntimeError:
                    continue
                bad = sp._relations_valuation(R(a), R(b), old[0], old[1]) < prec
                try:
                    dflt = sp.lift_splitting(R(a), R(b), II, JJ, p, prec)
                except PrecisionError:
                    # the old function over-claims: its relations do not hold to prec digits
                    self.assertTrue(bad, (p, k, prec))
                    count("lift_old_overclaims_p%s" % p)
                    continue
                # default (non-strict) = the old digits; strict rejected it because it is not a lift
                self.assertFalse(bad)
                self.assertEqual((digits(dflt[0]), digits(dflt[1])), (digits(old[0]), digits(old[1])))
                n0 = sp._relations_valuation(R(a), R(b), II, JJ)
                I0, J0 = II.apply_map(lambda c: R(c.lift())), JJ.apply_map(lambda c: R(c.lift()))
                I0[1, 1], J0[1, 1] = -I0[0, 0], -J0[0, 0]
                moved = min(c.valuation() for c in (old[0] - I0).list() + (old[1] - J0).list())
                self.assertLess(moved, min(n0, prec) - ZZ(2).valuation(p), (p, k, prec, n0, moved))
                count("lift_old_nonlift_p%s" % p)
                continue
            outcomes.append("ok")
            NI, NJ = new
            # exact check of the relations from the digits, and congruence with the input
            Il = matrix(QQ, 2, 2, [c.lift() for c in NI.list()])
            Jl = matrix(QQ, 2, 2, [c.lift() for c in NJ.list()])
            for err in (Il * Il - a, Jl * Jl - b, Il * Jl + Jl * Il):
                for c in err.list():
                    self.assertTrue(c == 0 or c.valuation(p) >= prec, (p, k, prec))
            # a lift: congruent to the input as far as the input is an approximate splitting (n0: the valuation of
            # its residuals, below k when an entry has negative valuation); p = 2 may lose one digit in the solve
            n0 = sp._relations_valuation(R(a), R(b), II, JJ)
            v = min(c.valuation() for c in (NI - II).list() + (NJ - JJ).list())
            self.assertGreaterEqual(v, n0 - 1 if p == 2 else n0, (p, k, n0))
            count("lift_input_residual_below_k_p%s" % p, int(n0 < k))
            for c in NI.list() + NJ.list():
                self.assertTrue(c.is_zero() or c.precision_absolute() >= prec)
            if old_too:
                try:
                    old = util.lift_padic_splitting(R(a), R(b), II, JJ, p, prec)
                    self.assertEqual(digits(new[0]), digits(old[0]))
                    self.assertEqual(digits(new[1]), digits(old[1]))
                    count("lift_equal_old_p%s" % p)
                except RuntimeError:
                    count("lift_old_runtimeerror_p%s" % p)
            count("lift_random_p%s" % p)
        return outcomes

    def test_random_lifts_p2_p3_explicit(self):
        rng = random.Random(4)
        for p in (2, 3, 5, 7):
            for a, b in algebras_split_at(p, 6, 20 + p):
                for k, prec in ((5, 30), (12, 60)):
                    self._lift_case(a, b, p, k, prec, rng)


class TestPrecisionGuards(unittest.TestCase):
    """Review fix (3d): ``local_splitting`` must not return a splitting whose stored precision cannot certify the
    level-``p^e`` condition, and a failed search for a split algebra is a ``PrecisionError``, not "not split"."""

    def test_prec_below_level_raises(self):
        # the reviewer's case: p = 2, (5, -17), e = 2, prec = 1, extra_prec = 20 returned an order that is not upper
        # triangular modulo 4 for some completions of the digits
        QA = NewQA(QQ, 5, -17)
        O = eichler_order(QA, 4, seed=3)
        with self.assertRaises(PrecisionError):
            sp.local_splitting(O, 2, 2, 1, extra_prec=20)
        IJK, phi = sp.local_splitting(O, 2, 2, 12)
        completion_check(self, QA, IJK, phi, O, 2, 12, random.Random(4), n=20)

    def test_prec_below_level_message(self):
        # prec < e is rejected before any computation, with a message that says which precision is needed
        for (a, b), p, N, e in (((6, 5), 7, 7**3 * 5, 3), ((5, -17), 2, 4, 2)):
            O = eichler_order(NewQA(QQ, a, b), N, seed=3)
            for prec in range(1, e):
                with self.assertRaisesRegex(PrecisionError, "prec = %s digits cannot certify the order modulo %s\\^%s; use prec >= %s" % (prec, p, e, e)):
                    sp.local_splitting(O, p, e, prec)
                count("local_splitting_guard_prec_below_e")

    def test_random_completions_sound(self):
        """Random levels p^e (e <= 4), prec and extra_prec, 20 random completions each: either PrecisionError or a
        splitting that is sound for every completion; never ValueError for a split algebra."""
        rng = random.Random(31)
        cases = 0
        for p in (2, 3, 5, 7):
            for a, b in algebras_split_at(p, 3, 40 + p):
                QA = NewQA(QQ, a, b)
                for e in (0, 1, 2, 3, 4):
                    O = eichler_order(QA, p**e, seed=3) if e else eichler_order(QA, 1, seed=3)
                    for prec, extra in rng.sample([(pr, ex) for pr in (1, 2, 3, 5, 12) for ex in (0, 1, 3, 20)], 3):
                        try:
                            IJK, phi = sp.local_splitting(O, p, e, prec, extra_prec=extra)
                        except PrecisionError:
                            count("local_splitting_guard_precision_error_p%s" % p)
                            continue
                        self.assertGreaterEqual(prec, e)
                        completion_check(self, QA, IJK, phi, O, e, prec, rng, n=20)
                        count("local_splitting_guard_sound_p%s" % p)
                        cases += 1
        self.assertGreater(cases, 50)

    def test_initial_splitting_errors(self):
        # split at 3, but one digit is not enough for the search: PrecisionError (before: "not split")
        R = Qp(3, 1)
        with self.assertRaises(PrecisionError):
            sp.initial_padic_splitting(R(-15), R(6))
        rng = random.Random(5)
        for p in (2, 3, 5, 7):
            for a, b in random_pairs(rng, 25):
                split = QuaternionAlgebra(QQ, a, b).discriminant() % p != 0
                for k in (1, 2, 3, 4, 6):
                    R = Qp(p, k)
                    try:
                        I, J = sp.initial_padic_splitting(R(a), R(b))
                    except PrecisionError:
                        count("initial_splitting_precision_error_p%s" % p)
                        continue
                    except ValueError:
                        # "not split" only for an algebra that is not split at p
                        self.assertFalse(split, (p, a, b, k))
                        count("initial_splitting_not_split_p%s" % p)
                        continue
                    self.assertTrue(split, (p, a, b, k))
                    count("initial_splitting_ok_p%s" % p)


def random_pairs(rng, n):
    out = []
    while len(out) < n:
        a, b = rng.randint(-40, 40), rng.randint(-40, 40)
        if a != 0 and b != 0 and not ZZ(a).is_square():
            out.append((QQ(a), QQ(b)))
    return out


class TestLiftNegativeValuationInput(unittest.TestCase):
    """Review coverage gap (3e): inputs whose residuals are known only below k (n0 < k), the case the congruence
    bound n0 - v_p(2) of ``lift_splitting`` is about: (i) integral inputs perturbed at a digit j < k (an honest
    approximate splitting modulo p^j only), (ii) inputs with entries of negative valuation."""

    def _check_lift(self, a, b, p, prec, II, JJ, NI, NJ, n0, strict=True):
        Il = matrix(QQ, 2, 2, [c.lift() for c in NI.list()])
        Jl = matrix(QQ, 2, 2, [c.lift() for c in NJ.list()])
        for err in (Il * Il - a, Jl * Jl - b, Il * Jl + Jl * Il):
            for c in err.list():
                self.assertTrue(c == 0 or c.valuation(p) >= prec, (p, a, b, prec))
        if strict:  # the default keeps the old (non-lift) digits, see TestLiftSplitting
            v = min(c.valuation() for c in (NI - II).list() + (NJ - JJ).list())
            self.assertGreaterEqual(v, n0 - ZZ(2).valuation(p), (p, a, b, n0, v))

    def test_perturbed_integral_input(self):
        rng = random.Random(29)
        ok = {}
        for p in (2, 3, 5, 7):
            ok[p] = 0
            for a, b in algebras_split_at(p, 5, 70 + p):
                I0, J0 = sp.initial_padic_splitting(Qp(p, 80)(a), Qp(p, 80)(b))
                if min(c.valuation() for c in I0.list() + J0.list()) < 0:
                    continue
                for _ in range(3):
                    k, prec = rng.choice([8, 12]), rng.choice([20, 40])
                    j = rng.randint(1 if p != 2 else 3, k - 1)
                    R = Qp(p, prec)

                    def perturb(m):
                        e = [rng.randint(0, p - 1) for _ in range(3)]
                        E = matrix(QQ, 2, 2, [e[0], e[1], e[2], -e[0]])
                        return matrix(R, 2, 2, [R(c.lift() + p**j * t).add_bigoh(k) for c, t in zip(m.list(), E.list())])

                    II, JJ = perturb(I0), perturb(J0)
                    n0 = sp._relations_valuation(R(a), R(b), II, JJ)
                    if n0 >= k:
                        continue
                    count("lift_input_perturbed_residual_below_k_p%s" % p)
                    try:
                        NI, NJ = sp.lift_splitting(R(a), R(b), II, JJ, p, prec, strict=True)
                    except PrecisionError:
                        count("lift_input_perturbed_strict_rejected_p%s" % p)
                        continue
                    self._check_lift(a, b, p, prec, II, JJ, NI, NJ, n0)
                    count("lift_input_perturbed_ok_p%s" % p)
                    ok[p] += 1
        for p in (2, 3, 5, 7):
            self.assertGreater(ok[p], 0, p)

    def test_negative_valuation_input(self):
        """The relations of a result over Qp(p, prec) with an entry of valuation -m are known only modulo
        p^(prec - m): the new function raises PrecisionError, where the old one returns such a result (over-claim)."""
        rng = random.Random(23)
        for p in (2, 3, 5, 7):
            for a, b in algebras_split_at(p, 4, 60 + p):
                I0, J0 = sp.initial_padic_splitting(Qp(p, 80)(a), Qp(p, 80)(b))
                for m in (1, 2):
                    g = matrix(QQ, 2, 2, [1, 0, 0, p**m])
                    gi = g.inverse()
                    k, prec = rng.choice([8, 12]), rng.choice([20, 40])
                    R = Qp(p, prec)
                    II = (gi * I0 * g).apply_map(lambda c: R(c.lift()).add_bigoh(k))
                    JJ = (gi * J0 * g).apply_map(lambda c: R(c.lift()).add_bigoh(k))
                    n0 = sp._relations_valuation(R(a), R(b), II, JJ)
                    if n0 >= k:
                        continue
                    count("lift_input_negval_residual_below_k_p%s" % p)
                    for strict in (True, False):
                        try:
                            NI, NJ = sp.lift_splitting(R(a), R(b), II, JJ, p, prec, strict=strict)
                        except PrecisionError:
                            count("lift_input_negval_rejected_p%s" % p)
                            continue
                        self._check_lift(a, b, p, prec, II, JJ, NI, NJ, n0, strict)
                        count("lift_input_negval_ok_%s_p%s" % ("strict" if strict else "default", p))
                    try:
                        old = util.lift_padic_splitting(R(a), R(b), II, JJ, p, prec)
                    except Exception:
                        continue
                    if sp._relations_valuation(R(a), R(b), *old) < prec:
                        count("lift_input_negval_old_overclaims_p%s" % p)


def contained_at(QA, order, p):
    """Exact oracle: every basis element of ``order`` has p-integral coordinates in the stored maximal order basis."""
    return all(c == 0 or QQ(c).valuation(p) >= 0 for o in order.basis() for c in QA.to_basis(o))


class TestOrderMismatch(unittest.TestCase):
    """Verify-fix round (nit): an order that the certified images show not to be inside the stored maximal order is
    reported as ``core.errors.OrderMismatchError`` (a ``ValueError``), not as the builtin ``ArithmeticError``; the old
    ``QuaternionAlgebraPari.local_splitting`` returns its splitting unchecked there."""

    def _conjugate(self, QA, O, x):
        xi = x**-1
        return order_from_basis(QA, [x * o * xi for o in O.basis()])

    def test_conjugate_maximal_order(self):
        # O' = x Omax x^-1 with nrd(x) = p (p = 2, 3 explicit, and 7): O' is not inside Omax at p
        from darmonpoints.qalg.orders import maximal_order
        from darmonpoints.qalg.search import element_of_norm

        for p, (a, b) in ((7, (6, 5)), (2, algebras_split_at(2, 1, 12)[0]), (3, algebras_split_at(3, 1, 13)[0])):
            QA, QO = pair(QQ, a, b)
            Om = maximal_order(QA)
            Oc = self._conjugate(QA, Om, element_of_norm(Om, p))
            self.assertFalse(contained_at(QA, Oc, p))
            for e in (0, 1):
                with self.assertRaisesRegex(OrderMismatchError, "not contained in the stored maximal order at %s" % p):
                    sp.local_splitting(Oc, p, e, 20)
                try:
                    QO.local_splitting(Oc.matrix, p, e, 20)
                    count("order_mismatch_old_returns_unchecked_p%s" % p)
                except RuntimeError:
                    count("order_mismatch_old_runtime_error_p%s" % p)
                count("order_mismatch_conjugate_p%s" % p)

    def test_random_conjugates_oracle(self):
        """Random lift / oracle audit of the touched path: O' = x O x^-1 for O Eichler of level p^e and random x in
        the maximal order (p = 2, 3 explicit, 5, 7). A splitting is returned only if O' is inside the maximal order
        at p (exact oracle), is then sound for random completions and equals the old one bit for bit;
        OrderMismatchError only if O' is not inside it; a RuntimeError (no unique stable line) exactly when the old
        code raises it too."""
        rng = random.Random(77)
        seen = {}
        for p in (2, 3, 5, 7):
            for a, b in algebras_split_at(p, 3, 80 + p):
                QA, QO = pair(QQ, a, b)
                for e in (0, 1, 2):
                    O = eichler_order(QA, p**e if e else 1, seed=3)
                    for _ in range(6):
                        while True:
                            x = QA.from_basis([rng.randint(-3, 3) for _ in range(4)])
                            if x.reduced_norm() != 0:
                                break
                        Oc = self._conjugate(QA, O, x)
                        inside = contained_at(QA, Oc, p)
                        for prec in (5, 20):
                            try:
                                old = QO.local_splitting(Oc.matrix, p, e, prec)
                            except RuntimeError:
                                old = RuntimeError
                            try:
                                IJK, phi = sp.local_splitting(Oc, p, e, prec)
                            except OrderMismatchError:
                                self.assertFalse(inside, (p, a, b, e, x))
                                outcome = "mismatch"
                            except PrecisionError:
                                outcome = "precision"
                            except RuntimeError:
                                self.assertIs(old, RuntimeError, (p, a, b, e, x))
                                outcome = "runtime"
                            else:
                                self.assertTrue(inside, (p, a, b, e, x))
                                self.assertIsNot(old, RuntimeError)
                                for m_new, m_old in zip(IJK, old[0]):
                                    self.assertEqual(digits(m_new), digits(m_old))
                                completion_check(self, QA, IJK, phi, Oc, e, prec, rng, n=5)
                                outcome = "ok"
                            if old is RuntimeError:
                                self.assertEqual(outcome, "runtime", (p, a, b, e, x))
                            key = "random_conjugate_%s_%s_p%s" % ("inside" if inside else "outside", outcome, p)
                            count(key)
                            seen[key] = seen.get(key, 0) + 1
        for p in (2, 3):
            self.assertGreater(seen.get("random_conjugate_outside_mismatch_p%s" % p, 0), 0, p)
            self.assertGreater(seen.get("random_conjugate_inside_ok_p%s" % p, 0), 0, p)


if __name__ == "__main__":
    unittest.main()
