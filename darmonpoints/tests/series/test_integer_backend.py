"""WP 3b part ii, oracle 3: ``mer.IntegerBackend`` against the old ``meromorphic.MeromorphicIntegerArithmetic``, bit for
bit on the integer coordinates (from/to series, mul, inverse, normalize, valuation, action_matrix, act), agreement modulo
p^n with the p-adic series arithmetic of the new kind, the raise cases (typed), and the Newton iteration at the lengths
n = 2^j + 1 (mutant M13). Old objects in a forked child (the old MeromorphicFunctions monkey-patches Sage)."""
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Matrix, Qp

from darmonpoints.core.errors import PrecisionError
from darmonpoints.series import mer as MER
from darmonpoints.series.mer import IntegerBackend, IntegerBackendPrecisionError
from darmonpoints.series.module import SeriesModule

from ._helpers import count, dump_counts, isolated, scaled, seeded
from ._lift import field, fields_for, rand_int_elt, rand_unit_elt
from .test_mer import _old_mer


def _rand_coeffs(rng, K, p, n, unit_const=True):
    out = [K(1) if unit_const else rand_unit_elt(rng, K, p)]
    for m in range(1, n):
        out.append(K(p) ** rng.randint(0, 3) * rand_int_elt(rng, K, p))
    return out


class _IB:
    p = None

    def test_vs_old(self):
        from darmonpoints.meromorphic import MeromorphicIntegerArithmetic

        p = self.p
        rng = seeded("ib_vs_old_p%s" % p)
        n_cmp = 0
        for _ in range(scaled(80)):
            kind = rng.choice(fields_for(p))
            n = rng.choice([1, 2, 3, 5, 8, 9])
            K = field(kind, p, n + rng.randint(0, 6))
            M = SeriesModule(K, p, n, "mer")
            Mo = _old_mer(K, p, n)
            I, Io = IntegerBackend(M), MeromorphicIntegerArithmetic(Mo)
            cf, ch = _rand_coeffs(rng, K, p, n), _rand_coeffs(rng, K, p, n, unit_const=rng.random() < 0.5)
            f, fo = M(cf, exact_poly=True), Mo(cf, check=False)
            F, Fo = I.from_series(f), Io.from_element(fo)
            self.assertEqual(F, Fo)
            H = I.from_series(ch)
            Ho = [Io._R(x) for x in H]
            self.assertEqual(I.mul(F, H), Io.mul(Fo, Ho))
            self.assertEqual(I.inverse(H), Io.inverse(Ho))
            self.assertEqual(I.normalize(H), Io.normalize(Ho))
            self.assertEqual(I.valuation(F), Io.valuation(Fo))
            self.assertEqual(I.constant_term(H), Io.constant_term(Ho))
            g = Matrix(K, 2, 2, [rand_unit_elt(rng, K, p), rand_int_elt(rng, K, p), p * rand_int_elt(rng, K, p),
                                 rand_unit_elt(rng, K, p)])
            A = MER.action_data(M, g)
            Ao = Mo.compute_action_data(g, Matrix(K, 2, 2, 1), Matrix(K, 2, 2, 1))
            try:
                B = I.action_matrix(A)
            except IntegerBackendPrecisionError:
                with self.assertRaises(ValueError):
                    Io.action_matrix(Ao)
                count("ib.action_matrix.same_raise")
                continue
            Bo = Io.action_matrix(Ao)
            self.assertEqual(B, Bo)
            self.assertEqual(I.act(F, B), Io.act(Fo, Bo))
            # to_series agrees modulo p^n with the p-adic computation of the new kind (exact-polynomial mode)
            prod = I.to_series(I.mul(F, I.from_series(M(ch, exact_poly=True))))
            ref = f + M(ch, exact_poly=True)
            self.assertIsNotNone(prod.equal_to_precision(ref))
            try:
                acted = I.to_series(I.normalize(I.act(F, B)))
            except ValueError:
                # the constant term of the acted series is not a unit (random coefficients): both raise
                with self.assertRaises(ValueError):
                    Io.normalize(Io.act(Fo, Bo))
                count("ib.normalize.same_raise_not_unit")
                n_cmp += 1
                continue
            self.assertEqual(I.normalize(I.act(F, B)), Io.normalize(Io.act(Fo, Bo)))
            self.assertIsNotNone(acted.equal_to_precision(f.act(g)))
            n_cmp += 1
        count("ib.vs_old.inputs", n_cmp)

    def test_raises(self):
        from darmonpoints.meromorphic import MeromorphicIntegerArithmetic

        p = self.p
        K = Qp(p, 10)
        M, Mo = SeriesModule(K, p, 4, "mer"), _old_mer(K, p, 4)
        I, Io = IntegerBackend(M), MeromorphicIntegerArithmetic(Mo)
        bad = [K(1), K(1) / p, K(0), K(0)]
        with self.assertRaises(ValueError):
            Io.from_element(Mo(bad, check=False))
        with self.assertRaisesRegex(ValueError, "Not integral"):
            I.from_series(bad)
        low = [K(1), K(1).add_bigoh(2), K(0), K(0)]
        with self.assertRaisesRegex(ValueError, "Not enough precision"):
            Io.from_element(Mo(low, check=False))
        with self.assertRaises(IntegerBackendPrecisionError):
            I.from_series(low)
        with self.assertRaises(PrecisionError):  # typed: also a core PrecisionError
            I.from_series(low)
        with self.assertRaisesRegex(ValueError, "Not a unit"):
            I.scalar_inverse([p])
        with self.assertRaisesRegex(ValueError, "Not a unit"):
            Io.scalar_inverse([p])
        R = K["x"]
        E = K.extension(R([-p, 0, 1]), names="pi")
        with self.assertRaises(NotImplementedError):
            IntegerBackend(SeriesModule(E, p, 3, "mer"))
        with self.assertRaises(NotImplementedError):
            MeromorphicIntegerArithmetic(_old_mer(E, p, 3))
        count("ib.raises", 7)

    def test_newton_lengths(self):
        """M13: inverse at n = 2^j + 1 (one Newton step short leaves the last coefficient wrong)."""
        p = self.p
        rng = seeded("ib_newton_p%s" % p)
        for n in (2, 3, 5, 9, 17):
            K = Qp(p, n + 4)
            M = SeriesModule(K, p, n, "mer")
            I = IntegerBackend(M)
            for _ in range(scaled(5)):
                F = I.from_series(_rand_coeffs(rng, K, p, n, unit_const=False))
                one = I.mul(F, I.inverse(F))
                self.assertEqual(one, list(I.one), (n, one))
                count("ib.newton.n%s" % n)


@isolated
class IntegerBackendP2(_IB, unittest.TestCase):
    p = 2


@isolated
class IntegerBackendP3(_IB, unittest.TestCase):
    p = 3


@isolated
class IntegerBackendP5(_IB, unittest.TestCase):
    p = 5


@isolated
class IntegerBackendP7(_IB, unittest.TestCase):
    p = 7


def tearDownModule():
    dump_counts("test_integer_backend")


if __name__ == "__main__":
    unittest.main()
