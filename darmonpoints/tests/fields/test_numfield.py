"""``fields.numfield`` against the old implementations in ``darmonpoints.util`` and level-computations."""
import random
import time
import unittest
from itertools import product
from unittest import mock

import sage.all  # noqa: F401
from sage.all import CC, QQ, ZZ, Infinity, NumberField, PolynomialRing, Qp, Qq, QuadraticField, pari, polygen, unsigned_infinity

import darmonpoints.util as util
from darmonpoints.fields import numfield as nf

from .common import lc_module, outcome


def _relative_extensions():
    """Seeded quadratic extensions of quadratic and cubic fields (monogenic or not), and the doctest ones."""
    rng = random.Random(7)
    x = polygen(QQ, "x")
    bases = [NumberField(x**2 - d, "r") for d in (2, 5, -1, -3, 10, 13)]
    bases += [NumberField(x**3 - x**2 - x + 2, "r"), NumberField(x**3 - x - 1, "r")]
    out = []
    for F in bases:
        t = polygen(F, "t")
        r = F.gen()
        n = 0
        while n < 6:
            f = t**2 + (rng.randint(-2, 2) + rng.randint(-1, 1) * r) * t + (rng.randint(-5, 5) + rng.randint(-3, 3) * r)
            if not f.is_irreducible():
                continue
            K = F.extension(f, "b")
            # over a cubic field the fallback search of a non-monogenic extension takes hours (old and new alike)
            if F.degree() > 2 and outcome(util._module_generators_rnf, K)[0] == "ok" \
                    and not util._generates_relative_integers(K, util._module_generators_rnf(K)[1]):
                continue
            out.append((F, K))
            n += 1
    F = NumberField(x**3 - x**2 - x + 2, "r")
    r = F.gen()
    out.append((F, F.extension(polygen(F) ** 2 - (-3 * r**2 + 9 * r - 6), "b")))
    return out


class ModuleGeneratorTests(unittest.TestCase):
    def test_module_generators_and_units(self):
        extensions = _relative_extensions()
        n_ok = 0
        for F, K in extensions:
            old, new = outcome(util.module_generators, K), outcome(nf.module_generators, K)
            self.assertEqual(new, old, K)
            n_ok += old[0] == "ok"
            for w in ([K.gen(), 2 * K.gen(), K.gen() / 2, K(1), K.gen() + F.gen()]):
                self.assertEqual(nf.generates_relative_integers(K, w), util._generates_relative_integers(K, w), (K, w))
            old, new = outcome(util.find_the_unit_of, F, K), outcome(nf.find_the_unit_of, F, K)
            self.assertEqual(new[0], old[0], (K, old, new))
            if old[0] == "ok":
                self.assertEqual(new[1], old[1], K)
        self.assertGreater(n_ok, 30)

    def test_rnf_candidate_equals_old(self):
        for F, K in _relative_extensions():
            old = outcome(util._module_generators_rnf, K)
            new = outcome(nf._module_generators_rnf, K)
            self.assertEqual(new, old, K)

    def test_fallback_beyond_bound_one(self):
        """An extension with no generator among the combinations with coefficients in {-1, 0, 1} of the integral
        basis, with the PARI candidate switched off."""
        x = polygen(QQ, "x")
        F = NumberField(x**2 - 2, "r")
        r = F.gen()
        t = polygen(F, "t")
        K = F.extension(t**2 + (-3 - r) * t + (-9 - r), "b")

        def no_candidate(K):
            raise ValueError("switched off")

        with mock.patch.object(nf, "_module_generators_rnf", no_candidate), \
                mock.patch.object(util, "_module_generators_rnf", no_candidate):
            new = nf.module_generators(K)
            self.assertEqual(new, util.module_generators(K))
        self.assertTrue(nf.generates_relative_integers(K, new[1]))
        basis = K.maximal_order().basis()
        small = (sum((c * o for c, o in zip(cs, basis)), K(0)) for cs in product(range(-1, 2), repeat=len(basis)))
        self.assertNotIn(new[1], list(small))

    def test_base_qq(self):
        for d in (2, 3, 5, -1, -23, 140):
            K = QuadraticField(d, "a")
            self.assertEqual(nf.module_generators(K), util.module_generators(K))


class SmallHelperTests(unittest.TestCase):
    def test_is_smooth(self):
        rng = random.Random(3)
        inputs = [0, 1, -1, 2, -8, QQ(9) / 4, 30, QQ(1) / 7]
        inputs += [QQ(rng.randint(-10**6, 10**6)) / rng.randint(1, 1000) for _ in range(500)]
        inputs += [ZZ(2) ** rng.randint(0, 8) * ZZ(3) ** rng.randint(0, 5) * rng.choice([1, -1]) for _ in range(200)]
        for x in inputs:
            for B in ([2, 3], [2], [], [2, 3, 5, 7]):
                self.assertEqual(outcome(nf.is_smooth, x, B), outcome(util.is_smooth, x, B), (x, B))

    def test_parts(self):
        for a in [CC(1, 2), CC(-3, 0), CC(0, 5), Infinity, unsigned_infinity, QQ(3), 5, QuadraticField(-1).gen()]:
            self.assertEqual(outcome(nf.real_part, a), outcome(util.real_part, a), a)
            self.assertEqual(outcome(nf.imag_part, a), outcome(util.imag_part, a), a)


class FieldTestTests(unittest.TestCase):
    PAIRS = [("x^2 - 5", "x^4 - 6*x^2 + 4"), ("x^2 - 7", "x^4 - 6*x^2 + 4"), ("x^2 - 5", "x^2 - x - 1"),
             ("x^4 - 6*x^2 + 4", "x^4 - 14*x^2 + 9"),
             ("x^8 - 6*x^6 + 32*x^4 - 24*x^2 + 16", "x^4 - 6*x^2 + 4"), ("x^2 - 2", "x^3 - 2"), ("x", "x^2 + 1")]

    def test_equal_old(self):
        dvkw = lc_module("dvk_wrappers")
        # lc calls alarm(0) for timeout=0, which cysignals rejects: the oracle needs a positive timeout
        inc = list(dvkw.nf_is_included([(a, b, 600) for a, b in self.PAIRS]))
        iso = list(dvkw.nf_is_isomorphic([(a, b, 600) for a, b in self.PAIRS]))
        for results, f in ((inc, nf.is_included), (iso, nf.is_isomorphic)):
            self.assertEqual(len(results), len(self.PAIRS))
            for ((a, b, _), _), old in results:
                self.assertEqual(f(a, b), old, (a, b))
                self.assertEqual(f(a, b, timeout=60), old, (a, b))

    def test_degenerate_inputs_equal_old(self):
        dvkw = lc_module("dvk_wrappers")
        pairs = [("x^2 - 4", "x^2 - 4"), ("x^2 - 4", "x^2 - 5"), ("x", "x")]
        for new, old_f in ((nf.is_included, dvkw.nf_is_included), (nf.is_isomorphic, dvkw.nf_is_isomorphic)):
            for (p, q) in pairs:
                (_, old), = list(old_f([(p, q, 600)]))
                got = outcome(new, p, q)
                # old raises ValueError in the forked worker (reported as a non-boolean), new raises it directly
                if isinstance(old, bool):
                    self.assertEqual(got, ("ok", old), (p, q))
                else:
                    self.assertEqual(got, ("error", "ValueError"), (p, q, old))

    def test_pari_error(self):
        with self.assertRaises(ValueError):
            nf.is_included("x^2 - 4", "x^2 - 5")

    def test_timeout_returns_none(self):
        forever = lambda name, f, g: pari("while(1, )")
        with mock.patch.object(nf, "_run_pari_test", forever):
            t = time.time()
            self.assertIsNone(nf.is_isomorphic("x", "x", timeout=2))
            self.assertLess(time.time() - t, 30)
        # PARI in this process is untouched afterwards
        self.assertTrue(nf.is_included("x^2 - 5", "x^2 - x - 1", timeout=30))
        self.assertTrue(nf.is_included("x^2 - 5", "x^2 - x - 1"))
        with self.assertRaises(ValueError):
            nf.is_included("x^2 - 4", "x^2 - 5", timeout=30)

    def test_crashed_child_is_not_a_timeout(self):
        def crash(name, f, g):
            raise KeyError("boom")

        with mock.patch.object(nf, "_run_pari_test", crash):
            with self.assertRaises(RuntimeError):
                nf.is_included("x", "x", timeout=30)


class FieldIsomorphismTests(unittest.TestCase):
    def test_equal_old(self):
        lf = lc_module("level_computations.lift_free")
        n = 0
        for p, prec in ((3, 20), (5, 15), (7, 41)):
            x = polygen(QQ, "x")
            K = Qq(ZZ(p) ** 2, prec, names="g")
            d = next(d for d in (-1, -2, -3, -5, -6, -7, 2, 3) if ZZ(d).kronecker(p) == -1)
            L = Qp(p, prec).extension(x**2 - d, names="h")
            for K_from, K_to in ((K, L), (L, K), (K, K), (L, L)):
                for D in (5, 8, 12, 13, 24, 53, 77, 92, -23, d):
                    old = outcome(lf.field_isomorphism, K_from, K_to, D)
                    new = outcome(nf.field_isomorphism, K_from, K_to, D, lf.embed_sqrt)
                    self.assertEqual(new[0], old[0], (p, D, old, new))
                    if old[0] != "ok":
                        self.assertEqual(new[1], old[1])
                        continue
                    for z in (K_from.gen(), K_from(2) + 3 * K_from.gen(), lf.embed_sqrt(K_from, D)):
                        self.assertEqual(new[1](z), old[1](z), (p, D))
                        self.assertEqual(new[1](z).precision_absolute(), old[1](z).precision_absolute())
                    n += 1
        self.assertGreater(n, 60)

    def test_half_precision_boundary(self):
        """The agreement demanded is ``precision_cap // 2`` digits: exactly that many is accepted, one less is not."""
        K = Qq(ZZ(25), 20, names="g")
        s = K(2).sqrt()

        def convention(error):
            count = []

            def embed_sqrt(F, D):
                count.append(1)
                # the first call is the target root, the second the source root
                return s * (1 + F(5) ** error) if len(count) == 1 else s

            return embed_sqrt

        for error, ok in ((9, False), (10, True), (11, True)):
            got = outcome(nf.field_isomorphism, K, K, 2, convention(error))
            self.assertEqual(got[0] == "ok", ok, (error, got))
            if not ok:
                self.assertEqual(got[1], "ArithmeticError")

    def test_agreement_is_relative(self):
        """``sqrt D`` of positive valuation (p^2 divides D): the agreement is that of the ratio, so the common power
        of p does not count."""
        K = Qq(ZZ(25), 20, names="g")
        s = 5 * K(2).sqrt()

        def convention(error):
            count = []

            def embed_sqrt(F, D):
                count.append(1)
                return s * (1 + F(5) ** error) if len(count) == 1 else s

            return embed_sqrt

        for error, ok in ((9, False), (10, True)):
            got = outcome(nf.field_isomorphism, K, K, 50, convention(error))
            self.assertEqual(got[0] == "ok", ok, (error, got))

    def test_not_isomorphic(self):
        K = Qq(ZZ(25), 10, names="g")
        x = polygen(QQ, "x")
        L = Qp(5, 10).extension(x**2 - 5, names="h")
        with self.assertRaises(ValueError):
            nf.field_isomorphism(K, L, 2, lambda F, D: F(D).sqrt())


if __name__ == "__main__":
    unittest.main()
