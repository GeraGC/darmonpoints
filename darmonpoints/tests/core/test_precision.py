import random
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, PolynomialRing, Qp, Qq, Zmod

from darmonpoints.cohomology_arithmetic import lift_guard_digits
from darmonpoints.core.errors import PrecisionError
from darmonpoints.core.precision import Certified, cocycle_loss, guard_digits, integration_loss


def fields():
    cap = 60
    for p in (2, 3, 5, 7):
        K = Qp(p, cap)
        yield K
        R = PolynomialRing(QQ, "x")
        x = R.gen()
        yield K.extension(x ** 2 - p, names="pi")
        yield Qq(ZZ(p) ** 2, cap, names="g")
    yield Qp(3, cap).extension(PolynomialRing(QQ, "x").gen() ** 4 - 3, names="pi")


class TestGuard(unittest.TestCase):
    def test_guard_digits(self):
        rng = random.Random(5)
        inputs = [(p, n) for p in (2, 3, 5, 7, 11, 13) for n in range(0, 800)]
        inputs += [(ZZ(rng.choice([2, 3, 101])), rng.randrange(10 ** 6)) for _ in range(500)]
        for p, n in inputs:
            self.assertEqual(guard_digits(p, n), lift_guard_digits(p, n))
        print("\nguard_digits: %d inputs, equal to lift_guard_digits" % len(inputs))

    def test_losses(self):
        for p in (2, 3, 5):
            for n in range(1, 400):
                lo, hi = integration_loss(p, n), cocycle_loss(p, n)
                self.assertTrue(p ** lo <= n < p ** (lo + 1))
                self.assertTrue(n <= p ** hi and (hi == 0 or p ** (hi - 1) < n))


class TestCertified(unittest.TestCase):
    """The claim v(truth - computed) >= prec, with the truth computed at much higher precision."""

    def sample(self, K, rng, vmin=-3, vmax=4):
        pi = K.uniformizer()
        g = K.gen()
        deg = K.absolute_degree()
        while True:
            u = sum((K(rng.randrange(-10 ** 12, 10 ** 12)) * g ** i for i in range(deg)), K(0))
            if not u.is_zero() and u.valuation() == 0:
                break
        return u * pi ** rng.randrange(vmin, vmax)

    def check(self, K, c, truth):
        self.assertIs(c.parent(), K)
        d = c.element() - truth
        # truth is itself only known to its own precision, which must exceed the claim for the test to be valid
        self.assertGreaterEqual(truth.precision_absolute(), c.prec, (K, c))
        self.assertGreaterEqual(d.precision_absolute(), c.prec, (K, c))
        self.assertTrue(d.add_bigoh(c.prec).is_zero(), (K, c, truth))

    def perturbed(self, K, rng, x):
        A = x.valuation() + rng.randrange(1, 15)
        err = self.sample(K, rng, 0, 1) * K.uniformizer() ** A
        return Certified((x + err).add_bigoh(A), A)

    def test_arithmetic(self):
        rng = random.Random(6)
        count = dict.fromkeys(["add", "sub", "mul", "div", "inverse", "log", "exp"], 0)
        for K in fields():
            p, e = int(K.prime()), int(K.absolute_e())
            for _ in range(25):
                x, y = self.sample(K, rng), self.sample(K, rng)
                a, b = self.perturbed(K, rng, x), self.perturbed(K, rng, y)
                self.check(K, a + b, x + y); count["add"] += 1
                self.check(K, a - b, x - y); count["sub"] += 1
                self.check(K, a * b, x * y); count["mul"] += 1
                self.check(K, a / b, x / y); count["div"] += 1
                self.check(K, a.inverse(), ~x); count["inverse"] += 1
                self.check(K, a * 7 + 3, x * 7 + 3)
                self.check(K, 2 - a, 2 - x)
                self.check(K, a.log(), x.log(p_branch=0)); count["log"] += 1
                z = self.sample(K, rng, e // (p - 1) + 1, e // (p - 1) + 5)
                c = self.perturbed(K, rng, z)
                if c.prec * (p - 1) > e:
                    self.check(K, c.exp(), z.exp()); count["exp"] += 1
        print("\nCertified: claims verified on random inputs:", count)

    def test_zero_and_errors(self):
        K = Qp(5, 20)
        z = Certified(K(0).add_bigoh(4))
        self.assertEqual((z.prec, z.valuation()), (4, 4))
        self.assertEqual((z * Certified(K(5), 9)).prec, 5)
        self.assertEqual(Certified(K(0)).prec, 20)
        self.assertEqual(Certified(K(0), 500).prec, 20)
        self.assertEqual((z + 0).prec, 4)
        self.assertEqual((z * 0).prec, 20)
        self.assertRaises(PrecisionError, z.inverse)
        self.assertRaises(PrecisionError, z.log)
        self.assertRaises(PrecisionError, Certified(K(1), 5).exp)
        self.assertRaises(PrecisionError, Certified, K(1).add_bigoh(3), 4)
        self.assertRaises(ZeroDivisionError, lambda: z / 0)
        self.assertRaises(TypeError, lambda: z + Certified(Qp(7, 20)(1)))

    def test_raw_inexact_operands(self):
        K = Qp(5, 20)
        x = Certified(K(1), 20)
        z = K(0).add_bigoh(3)
        for c in (x + z, z + x, x - z, z - x, x * z, z * x):
            self.assertEqual(c.prec, 3)
        self.assertRaises(PrecisionError, lambda: x / z)
        self.assertRaises(PrecisionError, lambda: z / Certified(z))
        self.assertEqual((x + (2 + z)).prec, 3)
        self.assertEqual((x + Zmod(5 ** 3)(0)).prec, 3)
        for exact in (0, ZZ(0), QQ(0), K(0)):
            self.assertEqual(((x + exact).prec, (x * exact).prec), (20, 20))
            self.assertRaises(ZeroDivisionError, lambda: x / exact)
