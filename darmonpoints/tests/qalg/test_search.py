"""``qalg.search`` against ``quatorder`` (elements of norm, searches, short vectors, traces, norm equations), the
ramified-prime route (WP 0h open question) and the norm certificates."""
import random
import time
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, NumberField, PolynomialRing, QuadraticField, matrix, pari

from darmonpoints import util
from darmonpoints.core.errors import NoSuchElementError, SearchExhaustedError
from darmonpoints.qalg.algebra import QuaternionAlgebra as NewQA
from darmonpoints.qalg.orders import eichler_order, maximal_order, order_from_basis
from darmonpoints.qalg import search as se
from darmonpoints.quatorder import QuaternionAlgebraPari
from darmonpoints.tests.qalg._helpers import pair, TIMINGS, count, dump_counts, stored_levels, stored_orders, stored_sarith, timed

x = PolynomialRing(QQ, "x").gen()


def tearDownModule():
    dump_counts("test_search")


def check_element(test, O, x, N, exact=False):
    test.assertTrue(O.contains(x))
    nx = x.reduced_norm()
    if exact:
        test.assertEqual(nx, N)
    elif O.algebra.F is QQ:
        test.assertEqual(ZZ(nx).abs(), ZZ(N).abs())
    else:
        test.assertEqual(O.algebra.F.ideal(nx), O.algebra.F.ideal(N))


class TestElementOfNorm(unittest.TestCase):
    def test_stored_levels_norms_2_to_100(self):
        """Every stored level (stored basis and our Eichler order) finds elements of every norm 2..100; the lattice
        strategy gives the old element; the auto strategy differs only at primes dividing D (ramified route)."""
        for lv in stored_levels():
            QA, QO, O, M = stored_orders(lv)
            ours = eichler_order(QA, lv["N"])
            for order, mat in ((O, M), (ours, ours.matrix)):
                for N in range(2, 101):
                    new = se.element_of_norm(order, N, strategy="lattice")
                    old = QO.element_of_norm(mat, N)
                    self.assertEqual(new, QA.B(list(old)), (lv["label"], N))
                    check_element(self, order, new, N)
                    self.assertEqual(se.element_of_norm(order, N), new)  # auto: the old search first
                    count("element_of_norm_equal_old")

    def test_ramified_route_every_stored_level(self):
        """Ramified l | D, no Magma: norm l, in the order, normalizes the (Eichler) order; < 60 s each."""
        orders = []
        for lv in stored_levels():
            QA, QO, O, M = stored_orders(lv)
            orders.append((lv["label"], lv["D"], O))
        for s in stored_sarith():
            QA = NewQA(QQ, s["a"], s["b"])
            for key in ("Gn", "Gpn"):
                orders.append((s["label"] + ":" + key, s["D"], order_from_basis(QA, [QA.B(v) for v in s[key]])))
        for label, D, O in orders:
            for l in ZZ(D).prime_divisors():
                with timed("ramified_%s_l%s" % (label, l)) as t:
                    y = se.element_of_norm(O, l, strategy="ramified")
                self.assertLess(t.elapsed, 60)
                check_element(self, O, y, l)
                self.assertTrue(O.normalizes(y), (label, l))
                with timed("auto_%s_l%s" % (label, l)) as t:
                    z = se.element_of_norm(O, l)  # auto: the old search (fast on all stored levels)
                self.assertLess(t.elapsed, 60)
                check_element(self, O, z, l)
                self.assertTrue(O.normalizes(z), (label, l))
                P = se.ramified_prime_ideal(O, l)
                self.assertEqual(abs(matrix(QQ, [O.coordinates(z) for z in P]).det()), l**2)
                count("ramified_route")

    def test_3_10_1_l5(self):
        lv = [lv for lv in stored_levels() if lv["label"] == "EO_10_1"][0]
        QA, QO, O, M = stored_orders(lv)
        t0 = time.time()
        y = se.element_of_norm(O, 5)
        TIMINGS["3_10_1_l5_auto"] = time.time() - t0
        self.assertLess(time.time() - t0, 60)
        check_element(self, O, y, 5)
        self.assertTrue(O.normalizes(y))

    def test_auto_falls_back_to_ramified(self):
        """auto: when the old search gives up on a prime l | D, the ramified route answers (the old search is replaced
        by one that always gives up); for other norms the give-up propagates."""
        from unittest import mock

        lv = [lv for lv in stored_levels() if lv["label"] == "EO_10_7"][0]
        QA, QO, O, M = stored_orders(lv)

        def gives_up(*args, **kwargs):
            raise SearchExhaustedError("forced")

        with mock.patch.object(se, "elements_of_norm", gives_up):
            for l in (2, 5):
                y = se.element_of_norm(O, l)
                check_element(self, O, y, l)
                self.assertTrue(O.normalizes(y))
                count("auto_fallback")
            with self.assertRaises(SearchExhaustedError):
                se.element_of_norm(O, 11)

    def test_ramified_ideal_rejects(self):
        O = eichler_order(NewQA(QQ, 6, 5), 5)
        with self.assertRaises(ValueError):
            se.ramified_prime_ideal(O, 5)  # 5 does not divide D
        with self.assertRaises(ValueError):
            se.element_of_norm(O, 7, strategy="ramified")

    def test_exact_and_max_elements_equal_old(self):
        for lv in stored_levels()[:4]:
            QA, QO, O, M = stored_orders(lv)
            for N in (-7, 7, -11, 13, 6, -10):
                new = se.elements_of_norm(O, N, max_elements=3, exact=True)
                old = QO.elements_of_norm(M, N, max_elements=3, exact=True)
                self.assertEqual(new, [QA.B(list(o)) for o in old])
                for y in new:
                    check_element(self, O, y, N, exact=True)
                count("elements_of_norm_exact")

    def test_nf_equal_old(self):
        F = NumberField(x**2 - x - 9, "w")
        w = F.gen()
        QA, QO = pair(F, -1, -4 * w + 9)
        O = maximal_order(QA)
        for N in [2, 3, w, w + 1, 7, 5 * w - 1]:
            try:
                old = QO.element_of_norm(O.matrix, N)
            except RuntimeError:
                with self.assertRaises(SearchExhaustedError):
                    se.element_of_norm(O, N)
                continue
            new = se.element_of_norm(O, N)
            self.assertEqual(new, QA.B(list(old)))
            check_element(self, O, new, N)
            count("element_of_norm_nf")

    def test_search_with_test_equal_old(self):
        for lv in stored_levels()[:5]:
            QA, QO, O, M = stored_orders(lv)
            sub = eichler_order(QA, 7 if lv["D"] % 7 else 11)
            tests = [lambda y: y.coefficient_tuple()[0] > 0, lambda y: not sub.contains(y)]
            for N in (5, 11, 13, 17):
                for k, f in enumerate(tests):
                    new = se.search_elements_of_norm(O, N, f)
                    old = QO.search_elements_of_norm(M, N, f)
                    self.assertEqual(new, None if old is None else QA.B(list(old)), (lv["label"], N, k))
                    count("search_elements_of_norm")


class TestCertificates(unittest.TestCase):
    def test_definite_sign(self):
        for a, b in [(-1, -1), (-1, -3), (-2, -5), (-3, -7)]:
            QA = NewQA(QQ, a, b)
            O = maximal_order(QA)
            for N in (-1, -2, -7, -15):
                with self.assertRaises(NoSuchElementError) as ctx:
                    se.element_of_norm(O, N, exact=True)
                cert = ctx.exception.certificate
                self.assertEqual(cert["kind"], "ramified_real_place_sign")
                self.assertTrue(se.check_norm_certificate(O, N, cert, exact=True))
                # not exact: |N| is a positive generator, never an obstruction
                self.assertIsNone(se.norm_obstruction(O, N))
                count("definite_sign_certificates")
            with self.assertRaises(NoSuchElementError):
                se.element_of_norm(O, 0)
            with self.assertRaises(NoSuchElementError):
                se.element_of_norm(O, QQ(3) / 2)

    def test_nf_unit_signs(self):
        # Q(sqrt 3): the units have sign vectors (+,+) and (-,-), so sqrt(3) (signs (+,-)) has no totally positive
        # associate; Q(sqrt 5): (1+sqrt5)/2 has signs (+,-), so every sign vector is reached
        K = NumberField(x**2 - 3, "s")
        s = K.gen()
        QA = NewQA(K, -1, -1)
        O = maximal_order(QA)
        cert = se.norm_obstruction(O, s)
        self.assertEqual(cert["kind"], "ramified_real_place_sign")
        self.assertTrue(se.check_norm_certificate(O, s, cert))
        self.assertIsNone(se.norm_obstruction(O, -3))
        y = se.element_of_norm(O, -3)
        check_element(self, O, y, -3)
        L = NumberField(x**2 - x - 1, "t")
        OL = maximal_order(NewQA(L, -1, -1))
        self.assertIsNone(se.norm_obstruction(OL, 2 * L.gen() - 1))
        count("nf_sign_certificates", 3)

    def test_never_reject_valid_norms(self):
        """Every norm of an element of the order passes norm_obstruction (exact and not), on definite and indefinite
        algebras over QQ and over number fields."""
        F = NumberField(x**2 - x - 9, "w")
        K = NumberField(x**2 - 3, "s")
        cases = [maximal_order(NewQA(QQ, a, b)) for a, b in [(-1, -1), (-1, -3), (6, 5), (10, 13), (-2, 5)]]
        cases += [eichler_order(NewQA(QQ, 6, 5), 35), eichler_order(NewQA(QQ, -1, -1), 9)]
        cases += [maximal_order(NewQA(F, -1, -4 * F.gen() + 9)), maximal_order(NewQA(K, -1, -1)), maximal_order(NewQA(K, -1, K.gen()))]
        rng = random.Random(5)
        for O in cases:
            basis = O.basis()
            for _ in range(150):
                y = sum((rng.randint(-4, 4) * o for o in basis), O.algebra.B(0))
                n = y.reduced_norm()
                if n == 0:
                    continue
                self.assertIsNone(se.norm_obstruction(O, n, exact=True), (O, y))
                self.assertIsNone(se.norm_obstruction(O, n), (O, y))
                count("valid_norms_not_rejected")


class TestOthers(unittest.TestCase):
    def test_short_vectors_trace_slice_equal_old(self):
        rng = random.Random(6)
        for lv in stored_levels():
            QA, QO, O, M = stored_orders(lv)
            basis = O.basis()
            for C in (10, 40):
                self.assertEqual(se.short_vectors(QA, basis, C), QO.short_vectors(QO.order_basis(M), C))
            self.assertEqual(se.nrd_forms(QA, basis), QO._nrd_forms(QO.order_basis(M)))
            for t in (0, 1, -3, 7):
                L0, x0 = se.trace_slice(O, t)
                L0o, x0o = QO._trace_slice(M, t)
                self.assertEqual(L0, [QA.B(list(o)) for o in L0o])
                self.assertEqual(x0, QA.B(list(x0o)))
                count("trace_slice")

    def test_norm_equation_and_positive_associate_equal_old(self):
        F = NumberField(x**2 - x - 9, "w")
        w = F.gen()
        QA, QO = pair(F, -1, -4 * w + 9)
        rng = random.Random(7)
        for _ in range(15):
            e = F([rng.randint(-9, 9), rng.randint(-5, 5)])
            m = F([rng.randint(-9, 9), rng.randint(-5, 5)])
            if e == 0 or m == 0:
                continue
            self.assertEqual(se.solve_norm_equation(QA, e, m), QO._solve_norm_equation(e, m))
            self.assertEqual(se.totally_positive_associate(QA, m), QO._totally_positive_associate(m))
            count("norm_equations")

    def test_enumerate_products_equal_old(self):
        from itertools import islice

        B = NewQA(QQ, 6, 5).B
        i, j, k = B.gens()
        gens = [1 + i, j, (1 + i + j) / 2]
        Ugens = gens + [g**-1 for g in gens if g != 1]
        old = [prod_old(Ugens, v, B.one()) for v in islice(util.enumerate_words(range(len(Ugens))), 300)]
        new = list(islice(se.enumerate_products(gens, B.one()), 300))
        self.assertEqual(new, old)
        self.assertEqual(len(list(se.enumerate_products(gens, B.one(), max_length=2))), 1 + 6 + 36)
        r1 = list(islice(se.enumerate_products(gens, B.one(), random=True, seed=3), 20))
        r2 = list(islice(se.enumerate_products(gens, B.one(), random=True, seed=3), 20))
        self.assertEqual(r1, r2)
        count("enumerate_products", 300)

    def test_normalizer_element(self):
        lv = [lv for lv in stored_levels() if lv["label"] == "EO_6_5"][0]
        QA, QO, O, M = stored_orders(lv)
        y = se.normalizer_element_of_norm(O, 5, timeout=30, seed=4)
        self.assertIsNotNone(y)
        self.assertEqual(y.reduced_norm(), 5)
        self.assertTrue(O.contains(y) and O.normalizes(y))
        self.assertEqual(y, se.normalizer_element_of_norm(O, 5, timeout=30, seed=4))
        pari.setrand(4)  # afuchfindoneelt is random
        old = QO.normalizer_element_of_norm(M, 5, timeout=30)
        self.assertEqual(y, QA.B(list(old)))
        self.assertIsNone(se.normalizer_element_of_norm(maximal_order(NewQA(QQ, -1, -1)), 2))
        count("normalizer_elements")


class TestNormalizerIsolation(unittest.TestCase):
    """WP 2c (director note, interrupt damage): ``normalizer_element_of_norm`` runs its search in a forked child by default; a timeout
    interrupts only the child and the calling process stays usable (``qfminim`` and ``afuch`` afterwards)."""

    def test_isolated_equals_in_process_and_old(self):
        QA = NewQA(QQ, 6, 5)
        for N in (5, 7, 11):  # Atkin-Lehner elements of the Eichler order of level N
            O = eichler_order(QA, N)
            a = se.normalizer_element_of_norm(O, N, timeout=30, seed=4)
            b = se.normalizer_element_of_norm(O, N, timeout=30, seed=4, isolate=False)
            self.assertIsNotNone(a)
            self.assertEqual(a, b)
            self.assertTrue(O.contains(a) and O.normalizes(a) and a.reduced_norm() == N)
            self.assertEqual(a, se.normalizer_element_of_norm(O, N, timeout=30, seed=4))  # default isolate=True, repeatable
            count("normalizer.isolated_equals")
        # the same seed gives the same element as the old code (tests the child starts from the same generator state)
        lv = [lv for lv in stored_levels() if lv["label"] == "EO_6_5"][0]
        QA, QO, O, M = stored_orders(lv)
        y = se.normalizer_element_of_norm(O, 5, timeout=30, seed=4)
        pari.setrand(4)
        old = QO.normalizer_element_of_norm(M, 5, timeout=30)
        self.assertEqual(y, QA.B(list(old)))

    def test_timeout_in_the_child_leaves_this_process_usable(self):
        QA = NewQA(QQ, 6, 5)
        O = maximal_order(QA)
        t0 = time.time()
        # no element of reduced norm 7 normalises the maximal order of the algebra of discriminant 6 (the normaliser has norms 2, 3, 6 mod squares): afuch loops
        self.assertIsNone(se.normalizer_element_of_norm(O, 7, timeout=2, seed=1))
        self.assertLess(time.time() - t0, 60)
        # an interrupted PARI call in this process would now crash a qfminim / afuch call, as seen in WP 2a4-i; here both succeed
        for _ in range(3):
            vecs = se.short_vectors(QA, O.basis(), 10)
            self.assertIsNotNone(vecs)
            x = se.element_of_norm(O, 11)
            self.assertEqual(ZZ(x.reduced_norm()).abs(), 11)
            w = se.normalizer_element_of_norm(eichler_order(QA, 5), 5, timeout=30, seed=2)
            self.assertEqual(w.reduced_norm(), 5)
        count("normalizer.timeout_then_usable")

    def test_the_search_runs_in_another_process_by_default(self):
        import os
        import tempfile

        from darmonpoints import afuch

        QA = NewQA(QQ, 6, 5)
        O = eichler_order(QA, 5)
        orig = afuch.afuchfindoneelt
        fd, path = tempfile.mkstemp()
        os.close(fd)

        def spy(X, nm):
            with open(path, "a") as f:
                f.write("%d\n" % os.getpid())
            return orig(X, nm)

        afuch.afuchfindoneelt = spy
        try:
            a = se.normalizer_element_of_norm(O, 5, timeout=30, seed=4)
            b = se.normalizer_element_of_norm(O, 5, timeout=30, seed=4, isolate=False)
        finally:
            afuch.afuchfindoneelt = orig
        pids = [int(x) for x in open(path).read().split()]
        os.remove(path)
        self.assertEqual(len(pids), 2)
        self.assertNotEqual(pids[0], os.getpid())  # isolate=True (default): a child
        self.assertEqual(pids[1], os.getpid())  # isolate=False: this process
        self.assertEqual(a, b)
        count("normalizer.runs_in_child")

    def test_child_errors_are_not_swallowed(self):
        with self.assertRaises(RuntimeError):
            se._in_child(lambda: 1 // 0, 5)
        self.assertEqual(se._in_child(lambda: "ok", 5), "ok")
        self.assertIsNone(se._in_child(lambda: __import__("time").sleep(30) or "late", 1, grace=1))  # killed after timeout + grace


class TestNaiveEnumeration(unittest.TestCase):
    def test_long_enumeration_equal_group(self):
        """The use_magma=False path of ArithGroup_rationalquaternion.element_of_norm (lc calls it with
        return_all=True, radius=)."""
        from darmonpoints.qalg.orders import Order
        from darmonpoints.sarithgroup import BigArithGroup

        G = BigArithGroup(5, 6, 1, outfile="/dev/null", use_shapiro=False).Gn
        QA = NewQA(QQ, *G.B.invariants())
        basis = list(G._get_O_basis())
        O = Order(QA, matrix(QQ, [QA.to_basis(b) for b in basis]).transpose())
        self.assertEqual(O.basis(), basis)
        for N in (5, 7, 11, -7, 13):
            old = G.element_of_norm(N, use_magma=False, return_all=True, radius=2)
            new = se.enumerate_elements_of_norm(O, N, radius=2, return_all=True)
            self.assertEqual(new, old)
            old1 = G.element_of_norm(N, use_magma=False, return_all=True, radius=3, max_elements=2)
            self.assertEqual(se.enumerate_elements_of_norm(O, N, radius=3, max_elements=2, return_all=True), old1)
            count("long_enumeration_equal_group")
        self.assertEqual(se.enumerate_elements_of_norm(O, 7), G.element_of_norm(7, use_magma=False))
        with self.assertRaises(SearchExhaustedError):
            se.enumerate_elements_of_norm(O, 10**6 + 3, radius=2)

    def test_prime_norm_generator(self):
        from itertools import islice

        L = NumberField(x**2 - x - 1, "t")
        O = maximal_order(NewQA(L, -1, -1))
        for y in islice(se.elements_of_prime_norm(O, 200, radius=3), 30):
            n = L(y.reduced_norm())
            self.assertTrue(L.ideal(n).is_prime() and n.norm().abs() < 200 and O.contains(y))
            count("prime_norm_elements")


def prod_old(Ugens, v, one):
    from sage.all import prod

    return prod([Ugens[i] for i in v], one)


if __name__ == "__main__":
    unittest.main()
