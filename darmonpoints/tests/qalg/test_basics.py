"""``qalg._pari_alg``, ``algebra``, ``orders``, ``arch``, ``invariants`` against the old implementations (oracle):
``afuch`` alg* helpers, ``quatorder`` (QuaternionAlgebraPari and its GP ``dp_*`` code), ``util``."""
import random
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, NumberField, PolynomialRing, QuadraticField, QuaternionAlgebra, matrix, pari, Qp

from darmonpoints import afuch, util
from darmonpoints.qalg import _pari_alg as pa
from darmonpoints.qalg.algebra import QuaternionAlgebra as NewQA
from darmonpoints.qalg.algebra import conjugate_over_base
from darmonpoints.qalg import arch, invariants
from darmonpoints.qalg.orders import Order, eichler_order, maximal_order, order_from_basis
from darmonpoints.quatorder import QuaternionAlgebraPari, _load_gp_code
from darmonpoints.tests.qalg._helpers import pair, COMPOSITE, count, dump_counts, stored_levels, stored_orders, stored_sarith

x = PolynomialRing(QQ, "x").gen()


def random_qq_algebras(n, seed):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        a, b = rng.randint(-40, 40), rng.randint(-40, 40)
        if a == 0 or b == 0 or ZZ(a).is_square():
            continue
        out.append((QQ(a), QQ(b)))
    return out


def nf_algebras():
    F1 = NumberField(x**2 - x - 9, "w")
    w = F1.gen()
    F2 = NumberField(x**2 - 5, "r")
    r = F2.gen()
    F3 = NumberField(x**2 - x - 24, "s")
    s = F3.gen()
    return [(F1, -1, -4 * w + 9), (F1, -1, -8 * w + 9), (F2, -1, -1), (F2, r, 3), (F3, -1, s + 1)]


def tearDownModule():
    dump_counts("test_basics")


class TestPariAlg(unittest.TestCase):
    def _algebras(self):
        out = [pari.alginit(pari.nfinit("y"), [a, b]) for a, b in random_qq_algebras(25, 1)]
        for F, a, b in nf_algebras():
            out.append(NewQA(F, a, b).A)
        return out

    def test_helpers_equal_afuch(self):
        rng = random.Random(2)
        for A in self._algebras():
            self.assertEqual(pa.algab(A), afuch.algab(A))
            self.assertEqual(pa.algsplitoo(A), afuch.algsplitoo(A))
            self.assertEqual(pa.algramifiedplacesf(A), afuch.algramifiedplacesf(A))
            self.assertEqual(pa.algreduceddisc(A), afuch.algreduceddisc(A))
            n = int(pari.algdim(A, 1))
            for _ in range(10):
                v = pari([rng.randint(-9, 9) for _ in range(n)]).Col()
                q = pa.algbasisto1ijk(A, v)
                self.assertEqual(q, afuch.algbasisto1ijk(A, v))
                self.assertEqual(pa.alg1ijktobasis(A, q), afuch.alg1ijktobasis(A, q))
                self.assertEqual(pa.alg1ijktobasis(A, q), v)
                xa = pari.algbasistoalg(A, v)
                self.assertEqual(pa.algalgto1ijk(A, xa), afuch.algalgto1ijk(A, xa))
                self.assertEqual(pa.alg1ijktoalg(A, q), afuch.alg1ijktoalg(A, q))
                count("pari_alg_elements")
            count("pari_alg_algebras")

    def test_order_helpers_equal_afuch(self):
        for a, b in random_qq_algebras(8, 3):
            QA = NewQA(QQ, a, b)
            D = QA.discriminant()
            for N in [1, 5, 7, 11, 35, 25]:
                if ZZ(N).gcd(D) != 1:
                    continue
                M = pari(eichler_order(QA, N, seed=4).matrix)
                self.assertEqual(pa.algisorder(QA.A, M), afuch.algisorder(QA.A, M))
                self.assertEqual(pa.algorderlevel(QA.A, M), afuch.algorderlevel(QA.A, M))
                self.assertEqual(pa.algorderlevel(QA.A, M, 1), afuch.algorderlevel(QA.A, M, 1))
                # not an order: an index-p sublattice that is not closed
                Mbad = pari(matrix(ZZ, 4, 4, [1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]) * eichler_order(QA, N, seed=4).matrix)
                self.assertEqual(pa.algisorder(QA.A, Mbad), afuch.algisorder(QA.A, Mbad))
                count("pari_alg_orders")
        for F, a, b in nf_algebras()[:2]:
            QA = NewQA(F, a, b)
            M = pari(maximal_order(QA).matrix)
            self.assertEqual(pa.algorderlevel(QA.A, M), afuch.algorderlevel(QA.A, M))

    def test_eichler_prime_power_equal_gp(self):
        _load_gp_code()
        cases = [(6, 5, [5, 7, 11, 25, 49, 125]), (10, 13, [3, 7, 21, 9, 27]), (14, 5, [3, 5, 15, 9, 25])]
        cases += [(a, b, [2, 3, 5, 7, 13, 4, 9]) for a, b in random_qq_algebras(6, 5)]
        for a, b, levels in cases:
            QA = NewQA(QQ, a, b)
            D = QA.discriminant()
            for N in levels:
                if ZZ(N).gcd(D) != 1:
                    continue
                for pr, e in zip(*pari.idealfactor(QA.nf, N)):
                    for seed in (1, 2, 7):
                        pari.setrand(seed)
                        old = pari("dp_eichlerprimepower")(QA.A, pr, e)
                        new = pa.eichler_prime_power(QA.A, pr, e, seed=seed)
                        self.assertEqual(new, old, (a, b, N, seed))
                        count("eichler_prime_power")
        for F, a, b in nf_algebras():
            QA = NewQA(F, a, b)
            for p in (3, 7, 11):
                for pr in pari.idealprimedec(QA.nf, p):
                    if pari.idealval(QA.nf, pa.algreduceddisc(QA.A), pr) > 0:
                        continue
                    pari.setrand(3)
                    old = pari("dp_eichlerprimepower")(QA.A, pr, 1)
                    self.assertEqual(pa.eichler_prime_power(QA.A, pr, 1, seed=3), old)
                    count("eichler_prime_power_nf")

    def test_seed_restores_state(self):
        pari.setrand(12345)
        before = pari.getrand()
        pa.eichler_prime_power(NewQA(QQ, 6, 5).A, pari.idealprimedec(pari.nfinit("y"), 5)[0], 1, seed=9)
        self.assertEqual(pari.getrand(), before)

    def test_nrd_closure_equal_gp(self):
        _load_gp_code()
        rng = random.Random(6)
        f = pa.nrd_filter_closure()
        for _ in range(40):
            k = rng.choice([2, 3, 4])
            d = rng.choice([1, 2])
            V = pari(matrix(ZZ, k, 30, [rng.randint(-2, 2) for _ in range(30 * k)]))
            pol = pari("y") if d == 1 else pari("y^2 - 5")
            aff = rng.choice([0, 1])
            Qs1 = pari([matrix(ZZ, k + aff, k + aff, [rng.randint(-2, 2) for _ in range((k + aff) ** 2)]) for _ in range(d)])
            for mode, tgt in [(0, pari([rng.randint(0, 6) for _ in range(d)])), (1, pari(rng.randint(0, 20)))]:
                self.assertEqual(f(Qs1, V, aff, pol, mode, tgt), pari("dp_nrdfilter")(Qs1, V, aff, pol, mode, tgt))
                count("nrd_filter")
        self.assertEqual(f(Qs1, pari.matrix(k, 0), 0, pol, 1, 1), pari("dp_nrdfilter")(Qs1, pari.matrix(k, 0), 0, pol, 1, 1))

    @unittest.skipIf(pa.has_algeichlerbasis(), "PARI has algeichlerbasis")
    def test_native_unavailable(self):
        with self.assertRaises(NotImplementedError):
            eichler_order(NewQA(QQ, 6, 5), 5, method="native")

    @unittest.skipUnless(pa.has_algeichlerbasis(), "PARI < 2.19 has no algeichlerbasis (Sage's PARI is 2.17.2)")
    def test_native_eichler(self):
        for a, b, N in [(6, 5, 5), (6, 5, 385), (10, 13, 231)]:
            O = eichler_order(NewQA(QQ, a, b), N, method="native")
            self.assertEqual(O.eichler_level(), N)


class TestAlgebra(unittest.TestCase):
    def test_conversions_equal_old(self):
        rng = random.Random(7)
        cases = [(QQ, a, b) for a, b in random_qq_algebras(15, 8)] + nf_algebras()
        for F, a, b in cases:
            QA, QO = pair(F, a, b)
            self.assertEqual(QA.Omax_basis, QO.Omax_basis)
            for _ in range(8):
                if F is QQ:
                    c = [QQ(rng.randint(-9, 9)) / rng.randint(1, 4) for _ in range(4)]
                else:
                    c = [F([QQ(rng.randint(-9, 9)) / rng.randint(1, 3) for _ in range(F.degree())]) for _ in range(4)]
                q = QA.B(c)
                self.assertEqual(QA.to_basis(q), QO.to_basis(QO.B(c)))
                self.assertEqual(QA.to_pari(q), QO.to_pari(QO.B(c)))
                self.assertEqual(QA.from_basis(QA.to_basis(q)), q)
                self.assertEqual(QA.from_pari(QA.to_pari(q)), q)
                self.assertEqual(QA.pari_to_F(QA.F_to_pari(c[0])), c[0])
                count("algebra_conversions")

    def test_conjugate_over_base_equal_util(self):
        F, a, b = nf_algebras()[2]
        B = QuaternionAlgebra(F, a, b)
        rng = random.Random(9)
        for _ in range(20):
            q = B([F([rng.randint(-5, 5), rng.randint(-5, 5)]) for _ in range(4)])
            self.assertEqual(conjugate_over_base(q), util.conjugate_quaternion_over_base(q))
            count("conjugate_over_base")
        q = QuaternionAlgebra(QQ, -1, -1)([1, 2, 3, 4])
        self.assertEqual(conjugate_over_base(q), util.conjugate_quaternion_over_base(q))


class TestOrders(unittest.TestCase):
    def _levels(self):
        levels = sorted({(lv["D"], lv["N"], lv["a"], lv["b"]) for lv in stored_levels()})
        return levels + [(ZZ(D), ZZ(N), QQ(a), QQ(b)) for D, N, a, b in COMPOSITE] + [(ZZ(6), ZZ(25), QQ(6), QQ(5)), (ZZ(10), ZZ(27), QQ(10), QQ(13))]

    def test_eichler_equal_old(self):
        for D, N, a, b in self._levels():
            QA, QO = pair(QQ, a, b)
            for seed in (1, 2, 3):
                pari.setrand(seed)
                M_old = QO.eichler_order_matrix(N)
                O = eichler_order(QA, N, seed=seed)
                self.assertEqual(O.matrix, M_old, (D, N, seed))
                self.assertEqual((O.level, O.seed), (N, seed))
                count("eichler_orders_equal_old")
        for F, a, b in nf_algebras()[:2]:
            QA, QO = pair(F, a, b)
            N = F.ideal(3)  # split in F; the two algebras ramify above 11 and 7
            # the old code computes the PARI ideal after the generator was set, and Sage may consume it there:
            # replay that step and hand the resulting state to the new code as its seed
            from darmonpoints.qalg.orders import _pari_ideal

            pari.setrand(5)
            M_old = QO.eichler_order_matrix(N)
            pari.setrand(5)
            _pari_ideal(QA, N)
            state = pari.getrand()
            self.assertEqual(eichler_order(QA, N, seed=state).matrix, M_old)
            count("eichler_orders_equal_old_nf")

    def test_eichler_structure(self):
        # every order built has the right reduced discriminant and is closed; squarefree levels: hereditary => Eichler
        for D, N, a, b in self._levels():
            QA = NewQA(QQ, a, b)
            O = eichler_order(QA, N)
            self.assertTrue(O.is_order())
            self.assertEqual(O.reduced_discriminant(), D * N)
            O.level = None
            if ZZ(N).is_squarefree():
                self.assertEqual(O.eichler_level(), N)
            else:
                self.assertIsNone(O.eichler_level())
            self.assertTrue(O <= maximal_order(QA))
            count("eichler_structure")

    def test_stored_orders_conjugate(self):
        # the stored (Magma) orders and ours are both Eichler of level N in the same algebra (squarefree D*N,
        # closed, containing 1): conjugate by strong approximation (the WP 0f argument); equal invariants
        for lv in stored_levels():
            QA, QO, O, M = stored_orders(lv)
            self.assertEqual(O.matrix, M)  # the same echelon matrix as the old order_matrix_from_basis
            self.assertTrue(O.is_order(), lv["label"])
            self.assertEqual(O.reduced_discriminant(), lv["D"] * lv["N"])
            self.assertEqual(O.eichler_level(), lv["N"])
            ours = eichler_order(QA, lv["N"])
            self.assertEqual(ours.reduced_discriminant(), O.reduced_discriminant())
            count("stored_orders_checked")
        for s in stored_sarith():
            QA = NewQA(QQ, s["a"], s["b"])
            Gn = order_from_basis(QA, [QA.B(v) for v in s["Gn"]])
            Gpn = order_from_basis(QA, [QA.B(v) for v in s["Gpn"]])
            self.assertTrue(Gpn <= Gn)
            self.assertEqual(Gpn.eichler_level(), s["p"] * s["N"])
            self.assertEqual(Gn.eichler_level(), s["N"])
            count("stored_sarith_orders")

    def test_membership_equal_old(self):
        rng = random.Random(10)
        for lv in stored_levels():
            QA, QO, O, M = stored_orders(lv)
            basis = O.basis()
            rows = [QA.flat_coordinates(o) for o in basis]
            invmat = matrix(QQ, 4, 4, rows).transpose().inverse()  # ArithGroup_generic._get_basis_invmat
            self.assertEqual(O.basis_invmat(), invmat)
            for _ in range(30):
                q = sum((QQ(rng.randint(-6, 6)) / rng.choice([1, 1, 2, 3, 5, 10]) * o for o in basis), QA.B(0))
                old_list = (invmat * matrix(QQ, 4, 1, q.coefficient_tuple())).list()  # _quaternion_to_list
                self.assertEqual(list(O.coordinates(q)), old_list)
                self.assertEqual(O.contains(q), QO.is_in_order(M, QO.B(list(q))))
                from sage.all import lcm
                self.assertEqual(O.denominator(q), lcm([ZZ(c.denominator()) for c in old_list]))
                for l in (2, 3, 5):
                    self.assertEqual(O.denominator_valuation(q, l), max(c.denominator().valuation(l) for c in old_list))
                count("membership")
            O2 = eichler_order(QA, 7 if lv["D"] % 7 else 11)
            self.assertEqual(O.intersect(O2).matrix, QO.intersect_orders(M, O2.matrix))
            count("intersections")


class TestArch(unittest.TestCase):
    def test_splitting_and_majorant_equal_old(self):
        rng = random.Random(11)
        cases = [(QQ, a, b) for a, b in random_qq_algebras(12, 12)] + nf_algebras()
        for F, a, b in cases:
            QA, QO = pair(F, a, b)
            self.assertEqual(arch.split_real_place_index(QA), QO.split_real_place_index())
            for prec in (53, 200):
                self.assertEqual([str(s) for s in arch.real_places(QA, prec)], [str(s) for s in QO.real_places(prec)])
                if QO.split_real_place_index() is not None:
                    phi, mats = arch.splitting_at_infinity(QA, prec)
                    phi0, mats0 = QO.splitting_at_infinity(prec)
                    self.assertEqual(mats, mats0)
                    self.assertEqual(phi(F.gen()), phi0(F.gen()))
                else:
                    with self.assertRaises(ValueError):
                        arch.splitting_at_infinity(QA, prec)
                if QA.is_definite() or QO.split_real_place_index() is not None:
                    basis = QA.Omax_basis
                    self.assertEqual(arch.majorant_gram(QA, basis, prec), QO._majorant_gram(QO.Omax_basis, prec))
                    if QO.split_real_place_index() is not None:
                        from sage.all import RealField

                        RR = RealField(prec)
                        conj = matrix(RR, 2, 2, [1, RR(rng.random()), 0, 1 + RR(rng.random())])
                        self.assertEqual(arch.majorant_gram(QA, basis, prec, conj), QO._majorant_gram(QO.Omax_basis, prec, conj))
                count("arch_cases")


class TestInvariants(unittest.TestCase):
    def test_from_ramification_equal_util(self):
        F = NumberField(x**2 - x - 24, "r")
        r = F.gen()
        cases = [(F, F.ideal(106 * r + 469), [F.real_places()[0]]), (F, F.ideal(r + 1), []), (F, F.ideal(11), [])]
        K = QuadraticField(5, "t")
        cases += [(K, K.ideal(11), []), (K, K.ideal(6), []), (K, K.ideal(2), [0])]
        for F, I, S in cases:
            new = invariants.from_ramification(F, I, S, seed=3)
            pari.setrand(3)  # alginit is random (see _helpers.pair)
            old = util.quaternion_algebra_invariants_from_ramification(F, I, S)
            self.assertEqual(new, old, (F, I))
            count("from_ramification")
        with self.assertRaises(ValueError):
            invariants.from_ramification(K, K.ideal(11), [0])  # two primes and one real place

    def test_embeds_and_hyperbolic_equal_util(self):
        rng = random.Random(13)
        for D in (6, 10, 14, 15, 21, 35):
            B = QuaternionAlgebra(D)
            for d in [d for d in range(-60, 61) if d not in (0, 1) and not ZZ(d).is_square()]:
                K = QuadraticField(d, "c")
                self.assertEqual(invariants.quadratic_field_embeds(K, B), util.quadratic_field_embeds_in_quaternion_algebra(K, B))
                count("quadratic_field_embeds")
        R = Qp(5, 10)
        for _ in range(50):
            g = matrix(R, 2, 2, [R(rng.randint(1, 600)) * R(5) ** rng.randint(0, 3) for _ in range(4)])
            if g.determinant() == 0:
                continue
            self.assertEqual(invariants.matrix_is_hyperbolic(g), util.matrix_is_hyperbolic(g))
            count("matrix_is_hyperbolic")

    def test_covolume_equal_util(self):
        for D, M in [(6, 1), (6, 5), (10, 21), (14, 15)]:
            self.assertEqual(invariants.covolume(QQ, ZZ(D), M), util.covolume(QQ, ZZ(D), M))
            count("covolume")
        F = QuadraticField(5, "t")
        self.assertEqual(invariants.covolume(F, F.ideal(11), 1), util.covolume(F, F.ideal(11), 1))


class TestArchComplexPlaces(unittest.TestCase):
    """Review fix (3b): the complex-place branch of ``arch.majorant_gram`` against ``quatorder._majorant_gram``
    (imaginary quadratic and mixed-signature base fields), with a complex "centre" where no real place splits."""

    def test_majorant_complex_places_equal_old(self):
        from sage.all import ComplexField

        Fi = NumberField(x**2 + 1, "i")
        Fz = NumberField(x**2 + x + 1, "z")
        Fc = NumberField(x**3 - 2, "c")
        i, c = Fi.gen(), Fc.gen()
        cases = [(Fi, i + 2, 5), (Fz, -1, 2), (Fc, -1, -1), (Fc, c, 3), (Fc, -1, c + 1)]
        rng = random.Random(17)
        for F, a, b in cases:
            self.assertGreater(F.signature()[1], 0)
            QA, QO = pair(F, a, b)
            for prec in (53, 200):
                G = arch.majorant_gram(QA, QA.Omax_basis, prec)
                self.assertEqual(G, QO._majorant_gram(QO.Omax_basis, prec))
                self.assertTrue(G.is_positive_definite())
                if arch.split_real_place_index(QA) is None:
                    CC = ComplexField(prec)
                    conj = matrix(CC, 2, 2, [1, CC(rng.random(), rng.random()), 0, CC(1 + rng.random(), -rng.random())])
                    self.assertEqual(arch.majorant_gram(QA, QA.Omax_basis, prec, conj), QO._majorant_gram(QO.Omax_basis, prec, conj))
                count("arch_complex_cases")


if __name__ == "__main__":
    unittest.main()
