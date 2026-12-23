"""``qalg.embeddings`` against ``quatorder``, ``limits`` and ``ArithGroup_rationalquaternion``; the embedding
certificates (D15) on the WP 0f inputs, checked by brute force modulo l^k; soundness in both directions on random
inputs (no certificate for an existing element; a certificate is confirmed by enumeration)."""
import os
import random
import time
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, NumberField, PolynomialRing, QuadraticField, Qp, matrix

from darmonpoints import limits
from darmonpoints.core.config import Settings
from darmonpoints.core.errors import NoSuchElementError, SearchExhaustedError
from darmonpoints.qalg.algebra import QuaternionAlgebra as NewQA
from darmonpoints.qalg.orders import Order, eichler_order, maximal_order
from darmonpoints.qalg import embeddings as em
from darmonpoints.quatorder import QuaternionAlgebraPari
from darmonpoints.tests.qalg._helpers import pair, TIMINGS, count, dump_counts, stored_levels, stored_orders, timed

x = PolynomialRing(QQ, "x").gen()

# WP 0f: (store label, D of Q(sqrt D), old behaviour)
NONEXIST = [("EO_6_5", 2, "82-473 s / crash"), ("EO_6_5", 3, "82-473 s / crash"), ("EO_14_3", 5, "82-473 s / crash"),
            ("EO_6_1", 13, "fast ValueError"), ("EO_6_1", 17, "fast ValueError"), ("EO_10_1", 11, "fast ValueError")]
EMBEDDABLE = [("EO_6_1", D) for D in (8, 53, 77, 93, 12)] + [("EO_6_5", D) for D in (24, 29, 11)]


def tearDownModule():
    dump_counts("test_embeddings")


def level(label):
    return [lv for lv in stored_levels() if lv["label"] == label][0]


def wtn(D):
    K = QuadraticField(D, "c")
    w = K.maximal_order().ring_generators()[0]
    return w.trace(), w.norm()


class TestCertificates(unittest.TestCase):
    def test_0f_inputs(self):
        for label, D, old in NONEXIST:
            QA, QO, O, M = stored_orders(level(label))
            for order in (O, eichler_order(QA, level(label)["N"])):
                t, n = wtn(D)
                with timed("certificate_%s_D%s" % (label, D)) as tm:
                    with self.assertRaises(NoSuchElementError) as ctx:
                        em.compute_quadratic_embedding(order, D)
                self.assertLess(tm.elapsed, 5)
                cert = ctx.exception.certificate
                self.assertEqual(cert["kind"], "local_embedding")
                self.assertTrue(em.check_embedding_certificate(order, t, n, cert), (label, D, cert))
                count("certificates_0f")

    def test_0f_reasons(self):
        reasons = {}
        for label, D, old in NONEXIST:
            QA, QO, O, M = stored_orders(level(label))
            cert = em.embedding_obstruction(O, *wtn(D))
            reasons[(label, D)] = sorted((str(o["place"]), o["reason"]) for o in cert["obstructions"])
        self.assertEqual(reasons[("EO_6_5", 2)], [("5", "level_inert")])
        self.assertEqual(reasons[("EO_6_5", 3)], [("5", "level_inert")])
        self.assertEqual(reasons[("EO_14_3", 5)], [("3", "level_inert")])
        self.assertIn(("3", "ramified_prime_splits"), reasons[("EO_6_1", 13)])
        self.assertIn(("2", "ramified_prime_splits"), reasons[("EO_6_1", 17)])
        self.assertIn(("5", "ramified_prime_splits"), reasons[("EO_10_1", 11)])

    def test_f68515a_regression_enumeration_path(self):
        """The old float-ceil crash input (7_6_5, D = 2) on the enumeration path: the bound grows by a Python float;
        the search must give up with SearchExhaustedError, not AttributeError."""
        QA, QO, O, M = stored_orders(level("EO_6_5"))
        t, n = wtn(2)
        with self.assertRaises(SearchExhaustedError):
            em._minpoly_search(O, t, n, 200, 1.5, 4, Settings())
        count("f68515a_regression")

    def test_never_reject_existing_elements(self):
        """For random x in the order (also x = a + l^j z, of large conductor at the level primes), the local
        conditions hold: no certificate for (trd x, nrd x)."""
        rng = random.Random(1)
        orders = [stored_orders(lv)[2] for lv in stored_levels()]
        for a, b, N in [(6, 5, 25), (6, 5, 125), (10, 13, 27), (10, 13, 9 * 7), (6, 5, 49), (-1, -1, 9), (-1, -1, 25), (-1, -3, 5)]:
            orders.append(eichler_order(NewQA(QQ, a, b), N))
        orders.append(maximal_order(NewQA(QQ, -2, -5)))
        for O in orders:
            basis = O.basis()
            lev = O.eichler_level() or 1
            primes = [l for l in ZZ(lev).prime_divisors()] + [2, 3]
            for _ in range(120):
                z = sum((rng.randint(-5, 5) * o for o in basis), O.algebra.B(0))
                if rng.random() < 0.5:
                    l = rng.choice(primes)
                    z = rng.randint(-3, 3) + l ** rng.randint(1, 3) * z
                t, n = z.reduced_trace(), z.reduced_norm()
                self.assertIsNone(em.embedding_obstruction(O, t, n), (O, z))
                count("existing_elements_not_rejected")

    def test_certificates_confirmed_by_enumeration(self):
        """Random (t, n): every certificate is confirmed by enumerating O / l^k O (or inconclusive within the point
        budget, counted); without a certificate an element is found (indefinite Eichler orders over QQ)."""
        rng = random.Random(2)
        orders = [stored_orders(lv)[2] for lv in stored_levels()]
        orders += [eichler_order(NewQA(QQ, 6, 5), N) for N in (25, 49)] + [eichler_order(NewQA(QQ, 10, 13), 27)]
        definite = [eichler_order(NewQA(QQ, -1, -1), 9), maximal_order(NewQA(QQ, -1, -3))]
        confirmed = inconclusive = found = 0
        for O in orders + definite:
            for _ in range(40):
                t, n = rng.randint(-6, 6), rng.randint(-40, 40)
                cert = em.embedding_obstruction(O, t, n)
                if cert is not None:
                    ok = em.check_embedding_certificate(O, t, n, cert)
                    self.assertIsNot(ok, False, (O, t, n, cert))
                    if ok:
                        confirmed += 1
                    else:
                        inconclusive += 1
                    continue
                if O.algebra.is_definite() or O not in orders[: len(stored_levels())]:
                    continue  # searches at the non-squarefree levels take ~17 s each (old code alike)
                y = em.element_with_minpoly(O, t, n)
                self.assertTrue(O.contains(y) and y.reduced_trace() == t and y.reduced_norm() == n)
                found += 1
        count("random_certificates_confirmed", confirmed)
        count("random_certificates_inconclusive", inconclusive)
        count("random_pairs_found", found)
        self.assertGreater(confirmed, 50)
        self.assertLess(inconclusive, max(3, confirmed // 10))

    def test_local_type_independent(self):
        """kind and conductor exponent against d = f^2 d_K (f the index of Z[x] in O_K) and the Kronecker symbol,
        primes 2, 3, 5, 7 explicit."""
        from sage.all import fundamental_discriminant, kronecker_symbol

        rng = random.Random(7)
        for _ in range(400):
            d = rng.randint(-3000, 3000)
            if d % 4 not in (0, 1) or ZZ(d).is_square():
                continue
            dK = ZZ(fundamental_discriminant(d))
            f = ZZ(d // dK).sqrt()
            for l in (2, 3, 5, 7):
                kind = {1: "split", -1: "inert", 0: "ramified"}[kronecker_symbol(dK, l)]
                new = em.local_embedding_type(QQ, d, l)
                self.assertEqual(new, (kind, f.valuation(l)), (d, l))
                # the general path (primes above l in Q(sqrt d), discriminant of the field): an independent method
                self.assertEqual(new, em._local_embedding_type_field(QQ, d, l), (d, l))
                count("local_type_checked")
        # d that is not a discriminant (d = 2, 3 mod 4): a discriminant locally at every odd prime, not at 2; both
        # paths agree (equal value, or both raise ArithmeticError)
        for _ in range(300):
            d = rng.randint(-3000, 3000)
            if d == 0 or ZZ(d).is_square():
                continue
            for l in (2, 3, 5, 7):
                try:
                    new = em.local_embedding_type(QQ, d, l)
                except ArithmeticError:
                    new = "raise"
                try:
                    ref = em._local_embedding_type_field(QQ, d, l)
                except ArithmeticError:
                    ref = "raise"
                self.assertEqual(new, ref, (d, l))
                if d % 4 in (2, 3):
                    self.assertEqual(new == "raise", l == 2, (d, l))
                count("local_type_nondisc_checked")

    def test_count_mod_direct(self):
        """The enumeration of O / qO used by check_embedding_certificate against quaternion arithmetic."""
        from itertools import product

        for O in [stored_orders(level("EO_6_5"))[2], eichler_order(NewQA(QQ, 10, 13), 9)]:
            basis = O.basis()
            for q in (2, 3, 4):
                counts = {}
                for v in product(range(q), repeat=4):
                    x = sum((c * b for c, b in zip(v, basis)), O.algebra.B(0))
                    key = (ZZ(x.reduced_trace()) % q, ZZ(x.reduced_norm()) % q)
                    counts[key] = counts.get(key, 0) + 1
                for t in range(q):
                    for n in range(q):
                        self.assertEqual(em._count_mod(O, t, n, q), counts.get((t, n), 0), (q, t, n))
                        count("count_mod_checked")

    def test_d_zero_and_non_integral(self):
        O = eichler_order(NewQA(QQ, 6, 5), 5)
        self.assertEqual(em.element_with_minpoly(O, 4, 4), O.algebra.B(2))
        with self.assertRaises(NoSuchElementError) as ctx:
            em.element_with_minpoly(O, QQ(1) / 2, 3)
        self.assertEqual(ctx.exception.certificate["kind"], "non_integral")
        self.assertTrue(em.check_embedding_certificate(O, QQ(1) / 2, 3, ctx.exception.certificate))
        Od = maximal_order(NewQA(QQ, -1, -1))
        with self.assertRaises(NoSuchElementError) as ctx:
            em.element_with_minpoly(Od, 0, -2)  # sqrt(2): real place ramified, d > 0
        self.assertIn("ramified_real_place_splits", [o["reason"] for o in ctx.exception.certificate["obstructions"]])

    def test_nf(self):
        F = NumberField(x**2 - x - 9, "w")
        w = F.gen()
        QA, QO = pair(F, -1, -4 * w + 9)
        O = maximal_order(QA)
        y = em.element_with_minpoly(O, 0, 20 * w - 29)
        self.assertEqual(y, QA.B(list(QO.element_with_minpoly(O.matrix, 0, 20 * w - 29))))
        QA2 = NewQA(F, -1, -8 * w + 9)
        with self.assertRaises(NoSuchElementError) as ctx:
            em.element_with_minpoly(maximal_order(QA2), 0, -3 * w - 5)
        self.assertEqual(ctx.exception.certificate["obstructions"][0]["reason"], "ramified_prime_splits")
        count("nf_minpoly", 2)


class TestEquivalence(unittest.TestCase):
    def test_embeddable_equal_old(self):
        for label, D in EMBEDDABLE:
            QA, QO, O, M = stored_orders(level(label))
            t, n = wtn(D)
            new = em.element_with_minpoly(O, t, n)
            old = QO.element_with_minpoly(M, t, n)
            self.assertEqual(new, QA.B(list(old)), (label, D))
            mu = em.compute_quadratic_embedding(O, D)
            self.assertEqual(mu**2, D)
            K = QuadraticField(D, "c")
            r0, r1 = K.maximal_order().ring_generators()[0].coordinates_in_terms_of_powers()(K.gen())
            self.assertTrue(O.contains((mu - r0) / r1))  # the image of the generator w of O_K
            count("embeddable_equal_old")

    def test_random_existing_equal_old(self):
        rng = random.Random(3)
        for lv in stored_levels():
            QA, QO, O, M = stored_orders(lv)
            basis = O.basis()
            for _ in range(8):
                z = sum((rng.randint(-3, 3) * o for o in basis), QA.B(0))
                t, n = z.reduced_trace(), z.reduced_norm()
                if t * t == 4 * n:
                    continue
                new = em.element_with_minpoly(O, t, n)
                old = QO.element_with_minpoly(M, t, n)
                self.assertEqual(new, QA.B(list(old)))
                count("random_minpoly_equal_old")

    def test_embeds_quadratic_field_equal_old(self):
        for a, b in [(-1, 3), (-1, -1), (6, 5), (10, 13), (-2, -5), (14, 5)]:
            QA, QO = pair(QQ, a, b)
            for d in range(-40, 41):
                if d == 0:
                    continue
                self.assertEqual(em.embeds_quadratic_field(QA, d), QO.embeds_quadratic_field(d))
                count("embeds_quadratic_field")

    def test_optimal_embeddings_equal_limits(self):
        # the limits functions assume F = Q(sqrt d), d squarefree (the generator of F is sqrt d)
        for D in [5, 13, 21, 2, 3, 6, 7, 10, 15, 17, 29, 65, 79, 82, 85, 130, 229, -1, -2, -3, -5, -6, -7, -15, -23, -21]:
            F = QuadraticField(D, "r")
            w = F.maximal_order().ring_generators()[0]
            for c in (1, 2, 3, 5):
                new = em.optimal_embeddings(F, extra_conductor=c)
                try:
                    old = limits.find_optimal_embeddings(F, extra_conductor=c)
                except TypeError:  # old: float 1 / 2 (imaginary, class number > 1)
                    old = None
                    count("optimal_embeddings_old_typeerror")
                if old is not None:
                    self.assertEqual(new, old, (D, c))
                    count("optimal_embeddings")
                # one per narrow class of the order of conductor c, integral, image of c-multiples of w
                from darmonpoints.fields.qforms import narrow_class_number

                # c = 1: one per (wide) ideal class; c > 1: one per reduced form (narrow classes)
                self.assertEqual(len(new), narrow_class_number(F.discriminant() * c**2) if c > 1 else F.class_number())
                delta = c * F.gen() if F.discriminant() % 4 == 1 else 2 * c * F.gen()
                r, s = delta.coordinates_in_terms_of_powers()(w)
                for Mx in new:
                    self.assertEqual(Mx.charpoly(), w.minpoly())
                    # the image of sqrt(disc) of the order of conductor c is integral: [[-B, -2C], [2A, B]]
                    self.assertTrue(all(e in ZZ for e in ((Mx - r) / s).list()))

    def test_limits_helpers_equal_old(self):
        rng = random.Random(4)
        for _ in range(200):
            p = rng.choice([2, 3, 5, 7, 11])
            a = rng.choice([1, -1]) * rng.randint(2, 300)
            c = rng.randint(1, 300)
            if ZZ(a).gcd(c) != 1:
                continue
            self.assertEqual(em.is_represented_by_unit(a, c, p), limits.is_represented_by_unit(a, c, p))
            count("is_represented_by_unit")
        with self.assertRaises(ValueError):
            em.is_represented_by_unit(0, 3, 5)  # the old function loops forever
        for _ in range(100):
            p = ZZ(rng.choice([3, 5, 7]))
            Mx = matrix(QQ, 2, 2, [rng.randint(-50, 50) * p ** rng.randint(0, 2), rng.randint(-9, 9), rng.randint(1, 50) * p ** rng.randint(0, 2), rng.randint(-9, 9)])
            a, c = ZZ(Mx[0, 0]), ZZ(Mx[1, 0])
            ap, cp = a.prime_to_m_part(p) * a.sign() if a else 0, c.prime_to_m_part(p)
            if a == 0 or ap % cp == 0:
                # the old find_lambda loops forever (is_represented_by_unit(0, ...)); the new one skips that lambda
                if a != 0:
                    try:
                        em.find_lambda(Mx, p, n_results=2)  # terminates
                    except (RuntimeError, ArithmeticError):
                        pass
                count("find_lambda_old_hangs")
                continue
            try:
                old = limits.find_lambda(Mx, p, n_results=2)
            except Exception as err:
                with self.assertRaises(type(err)):
                    em.find_lambda(Mx, p, n_results=2)
                continue
            self.assertEqual(em.find_lambda(Mx, p, n_results=2), old)
            count("find_lambda")
        for D in [5, 13, 2, 3, 21, 29]:
            F = QuadraticField(D, "r")
            for c in (1, 2, 3, 6):
                O1, u1 = em.order_and_unit(F, c)
                O2, u2 = limits.order_and_unit(F, c)
                self.assertEqual((O1.discriminant(), u1), (O2.discriminant(), u2))
                count("order_and_unit")
        for M in (ZZ(3), ZZ(5), ZZ(7)):
            for _ in range(10):
                # small random matrices of Gamma_1(M) with det 1 (the recursion is expensive on large entries)
                g = matrix(ZZ, 2, 2, [1, 0, M * rng.randint(-2, 2), 1]) * matrix(ZZ, 2, 2, [1, rng.randint(-3, 3), 0, 1])
                g = g.change_ring(QQ)
                self.assertEqual(em.factorize_matrix(g, M), limits.factorize_matrix(g, M))
                count("factorize_matrix")

    def test_tau0_and_gtau_equal_old(self):
        for D, p, M in [(13, 5, 1), (5, 3, 1), (17, 3, 1), (13, 7, 1), (5, 2, 1)]:  # p inert in Q(sqrt D)
            F = QuadraticField(D, "r")
            W = limits.find_optimal_embeddings(F)[0]
            R = Qp(p, 30)
            w = F.maximal_order().ring_generators()[0]
            Cp = R.extension(w.minpoly().change_ring(R), names="g")  # p inert in F: unramified
            r0, r1 = w.coordinates_in_terms_of_powers()(F.gen())
            v0 = F.hom([Cp(r0) + Cp(r1) * Cp.gen()])
            wD = F.maximal_order().ring_generators()[0]
            self.assertEqual(em.compute_tau0(v0, W, wD), limits.compute_tau0(v0, W, wD))
            self.assertEqual(em.compute_tau0(v0, W, wD, return_exact=True), limits.compute_tau0(v0, W, wD, return_exact=True))
            OD, u = em.order_and_unit(F, 1)
            new = em.initial_embedding_list(v0, M, W, None, OD, u)
            old = limits._find_initial_embedding_list(v0, M, W, None, OD, u)
            self.assertEqual(new, old)
            if any(g[0, 0] == 0 for _, g in old):
                count("explode_old_hangs")  # the old _explode_embedding_list loops forever on gtau[0, 0] = 0
                em.explode_embedding_list(v0, M, new)
            else:
                self.assertEqual(em.explode_embedding_list(v0, M, new), limits._explode_embedding_list(v0, M, old))
            for alg in ("darmon_pollack",):
                n = em.tau0_and_gtau(v0, M, W, limits.find_limits, limits.num_evals, algorithm=alg)
                o = limits.find_tau0_and_gtau(v0, M, W, algorithm=alg)
                self.assertEqual(n[1], o[1])
                self.assertEqual(n[0], o[0])
                self.assertEqual(n[3], o[3])
            count("tau0_and_gtau")


class TestEmbedOrder(unittest.TestCase):
    def test_embed_order_equal_group(self):
        from darmonpoints.sarithgroup import BigArithGroup

        for p, D_alg, D_list in [(23, 6, [5, 21, 53]), (5, 6, [3])]:  # p inert in Q(sqrt D), D embeds in B_6
            GS = BigArithGroup(p, D_alg, 1, outfile="/dev/null", use_shapiro=False)
            G = GS.large_group() if p == 5 else GS.Gn
            QA = NewQA(QQ, *G.B.invariants())
            self.assertEqual(QA.Omax_basis, G._QA.Omax_basis)
            O = Order(QA, G._O_mat)
            for D in D_list:
                mu_old = G.compute_quadratic_embedding(D)
                mu_new = em.compute_quadratic_embedding(O, D)
                self.assertEqual(mu_new, mu_old)
                for orientation in (1, -1):
                    for extra in (1, 2):
                        old = G.embed_order(p, D, 20, outfile="/dev/null", return_all=True, quadratic_embedding=mu_old,
                                            orientation=orientation, extra_conductor=extra)
                        new = em.embed_order(O, p, D, 20, G.get_embedding(20), quadratic_embedding=mu_old,
                                             orientation=orientation, extra_conductor=extra)
                        self.assertEqual(new[0], old[0].quaternion_rep)
                        self.assertEqual(new[1], old[1])
                        self.assertEqual(new[2], old[2])
                        self.assertEqual(str(new[1]), str(old[1]))
                        count("embed_order_equal_group")
            if p == 23:
                # p split in Q(sqrt 8): the field is given (padic_field), tau from our_sqrt
                mu = G.compute_quadratic_embedding(8)
                Cp = Qp(23, 20)
                old = G.embed_order(23, 8, 20, outfile="/dev/null", return_all=True, quadratic_embedding=mu, padic_field=Cp)
                new = em.embed_order(O, 23, 8, 20, G.get_embedding(20), quadratic_embedding=mu, padic_field=Cp)
                self.assertEqual(new[0], old[0].quaternion_rep)
                self.assertEqual((str(new[1]), str(new[2])), (str(old[1]), str(old[2])))
                count("embed_order_equal_group")
            if p == 5:
                # the doctest example: optimal embedding of the order of conductor 7 of Q(sqrt 3), discriminant 588
                s = G.compute_quadratic_embedding(3)
                xx = next(a * 14 * s * a**-1 for a in G.get_hecke_reps(7) if not G._is_in_order(a * s * a**-1))
                old = G.embed_order(5, 588, 20, quadratic_embedding=xx, outfile="/dev/null", return_all=True)
                new = em.embed_order(O, 5, 588, 20, G.get_embedding(20), quadratic_embedding=xx)
                self.assertEqual(new[0], old[0].quaternion_rep)
                self.assertEqual(new[0].reduced_trace(), 194)
                self.assertEqual((new[1], new[2]), (old[1], old[2]))
                count("embed_order_equal_group")


if __name__ == "__main__":
    unittest.main()
