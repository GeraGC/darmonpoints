"""Equivalence tests of darmonpoints.padic.extensions: QuadExt against mixed_extension.QuadExt (bit for bit on the
coordinates) and against Sage's ramified extensions (the embedding a + b pi -> a + b pi of QuadExt(K0, P) into
K0[y]/(y^2 - P) is a ring homomorphism preserving valuations); Frobenius against util._frobenius (bit for bit)
and Sage's frobenius. Also times old and new QuadExt arithmetic (Python vs Cython-compiled Python class).
"""
import time
import unittest

import sage.all  # noqa: F401
from sage.all import ZZ, PolynomialRing, Qp, Qq

from darmonpoints import util as old_util
from darmonpoints.core.errors import PrecisionError
from darmonpoints.mixed_extension import QuadExt as OldQuadExt
from darmonpoints.padic.extensions import Frobenius, QuadExt, frobenius
from darmonpoints.tests.padic._helpers import PRIMES, X, count, dump_counts, field, fingerprint, random_integral, run, seeded


def tearDownModule():
    dump_counts("test_extensions")


def _bases(p, prec):
    return [Qq(ZZ(p) ** 2, prec, names="z"), Qp(p, prec)]


def _polys(p):
    return [p, 3 * p if p != 3 else 2 * p, X ** 2 + p * X + p, X ** 2 - p * X - 2 * p]


def _random_base(B, rng):
    j = rng.randrange(-2, 3)
    return B(B.prime()) ** j * random_integral(B, rng, unit=rng.random() < 0.8)


def _sage_model(K0, f):
    """K0[y]/(f) as a Sage p-adic field, and the map QuadExt -> it."""
    y = PolynomialRing(K0, "y").gen()
    f = (y ** 2 - f) if f in ZZ else PolynomialRing(K0, "y")(f.list())
    T = K0.extension(f, names="pi")
    return T, (lambda u: T(u.list()[0]) + T(u.list()[1]) * T.gen())


class TestQuadExtOld(unittest.TestCase):
    def test_arithmetic_bit_for_bit(self):
        rng = seeded(5001)
        bad = []
        for _ in range(250):
            p = rng.choice(PRIMES)
            B = rng.choice(_bases(p, rng.choice((10, 20))))
            f = rng.choice(_polys(p))
            Kn, Ko = QuadExt(B, f), OldQuadExt(B, f)
            for _ in range(4):
                a, b, c, d = (_random_base(B, rng) for _ in range(4))
                un, vn, uo, vo = Kn(a, b), Kn(c, d), Ko(a, b), Ko(c, d)
                s = _random_base(B, rng)
                pairs = [
                    ("add", un + vn, uo + vo),
                    ("sub", un - vn, uo - vo),
                    ("mul", un * vn, uo * vo),
                    ("div", un / vn, uo / vo),
                    ("neg", -un, -uo),
                    ("lmul", s * un, s * uo),
                    ("rmul", un * s, uo * s),
                    ("int", 7 * un, 7 * uo),
                ]
                for name, n, o in pairs:
                    if fingerprint(n.list()) != fingerprint(o.list()):
                        bad.append((name, p, f, a, b, c, d))
                    count("quadext_" + name)
                scalars = [
                    ("norm", un.norm_relative(), uo.norm_relative()),
                    ("trace", un.trace_relative(), uo.trace_relative()),
                    ("valuation", un.valuation(), uo.valuation()),
                    ("ordp", un.ordp(), uo.ordp()),
                    ("eq", un == vn, uo == vo),
                    ("eq_self", un == Kn(a, b), uo == Ko(a, b)),
                    ("bool", bool(un), bool(uo)),
                ]
                for name, n, o in scalars:
                    if fingerprint(n) != fingerprint(o) if hasattr(n, "parent") and not isinstance(n, bool) else n != o:
                        bad.append((name, p, f, a, b))
                    count("quadext_" + name)
        self.assertEqual(bad[:5], [])

    def test_sqrt(self):
        rng = seeded(5002)
        bad = []
        for _ in range(300):
            p = rng.choice(PRIMES)
            B = rng.choice(_bases(p, 20))
            K, Ko = QuadExt(B, p), OldQuadExt(B, p)
            a = _random_base(B, rng)
            if rng.random() < 0.5:  # b = 0: the old function works
                u = K(a)
                o, oe = run(Ko(a).sqrt)
                w, we = run(u.sqrt)
                if oe != we or (oe is None and fingerprint(o.list()) != fingerprint(w.list())):
                    bad.append(("b=0", p, a, o, w, oe, we))
                count("quadext_sqrt_b0")
            else:
                r = K(_random_base(B, rng), _random_base(B, rng))
                u = r * r
                w, we = run(u.sqrt)
                o, oe = run(Ko(*u.list()).sqrt)
                count("quadext_sqrt_old_%s" % (oe.__name__ if oe else "ok"))
                if we is not None or w * w != u or (w != r and w != -r):
                    bad.append(("general", p, u, w, we))
                count("quadext_sqrt_general")
        self.assertEqual(bad[:5], [])
        K = QuadExt(Qp(5, 10), 5)
        with self.assertRaises(PrecisionError):
            K(1, Qp(5, 10)(0).add_bigoh(4)).sqrt()
        with self.assertRaises(ValueError):
            K(K.gen()).sqrt()  # odd valuation

    def test_validation(self):
        B = Qq(ZZ(49), 10, names="z")
        for bad_f in (49, 14 * 7, X ** 2 - X - 1, X ** 2 + 49, X ** 2 + X + 7, X ** 3 - 7):
            with self.assertRaises(ValueError):
                QuadExt(B, bad_f)
        with self.assertRaises(ValueError):
            QuadExt(field("eis", 7, 10), 7)
        count("quadext_validation", 7)


class TestQuadExtSage(unittest.TestCase):
    """The embedding of QuadExt(K0, f) into Sage's K0[y]/(f) is a ring homomorphism preserving valuations."""

    def test_embedding(self):
        rng = seeded(5003)
        bad = []
        for _ in range(200):
            p = rng.choice(PRIMES[:4])
            B = rng.choice(_bases(p, 15))
            f = rng.choice([p, X ** 2 + p * X + p] if B.absolute_degree() == 1 else [p, 2 * p])
            K = QuadExt(B, f)
            T, phi = _sage_model(B, f)
            u = K(_random_base(B, rng), _random_base(B, rng))
            v = K(_random_base(B, rng), _random_base(B, rng))
            checks = [
                ("mul", phi(u * v), phi(u) * phi(v)),
                ("div", phi(u / v), phi(u) / phi(v)),
                ("add", phi(u + v), phi(u) + phi(v)),
                ("gen", phi(K.gen()) ** 2, T(f) if f in ZZ else phi(K.gen() ** 2)),
            ]
            for name, l, r in checks:
                if l != r:
                    bad.append((name, p, f, u, v))
                count("sage_embedding_" + name)
            if u.valuation() != phi(u).valuation():
                bad.append(("valuation", u))
            count("sage_embedding_valuation")
            if f in ZZ:
                r = u * u
                if phi(r.sqrt()) ** 2 != phi(r):
                    bad.append(("sqrt", r))
                count("sage_embedding_sqrt")
        self.assertEqual(bad[:5], [])

    def test_timing(self):
        rng = seeded(5004)
        B = Qq(ZZ(49), 100, names="z")
        res = {}
        for name, cls in (("old", OldQuadExt), ("new", QuadExt)):
            K = cls(B, 7)
            elts = [K(_random_base(B, rng), _random_base(B, rng)) for _ in range(50)]
            t = time.perf_counter()
            for _ in range(40):
                for u, v in zip(elts, elts[1:]):
                    u * v + u / v
            res[name] = time.perf_counter() - t
        print("QUADEXT-TIMING old %.3f s new %.3f s (1960 mul+div+add at prec 100)" % (res["old"], res["new"]))
        self.assertLess(res["new"], 3 * res["old"] + 0.5)


class TestFrobenius(unittest.TestCase):
    def test_bit_for_bit(self):
        rng = seeded(5005)
        bad = []
        for _ in range(1000):
            p = rng.choice(PRIMES)
            K = field(rng.choice(("Qq", "B1", "leg")), p, rng.choice((10, 20, 50)))
            u = K(p) ** rng.randrange(-3, 4) * random_integral(K, rng)
            if rng.random() < 0.3:
                u = u.add_bigoh(rng.randrange(-2, 12))
            o, oe = run(old_util._frobenius, u)
            w, we = run(frobenius, u)
            F = Frobenius(K)
            w2, we2 = run(F, u)
            if oe != we or fingerprint(o) != fingerprint(w) or fingerprint(w) != fingerprint(w2):
                bad.append((u, o, w, oe, we))
            if we is None and w != u.frobenius():
                bad.append(("sage", u, w))
            if we is None and F(F(u)) != u:
                bad.append(("order 2", u))
            count("frobenius")
        self.assertEqual(bad[:5], [])

    def test_other_fields(self):
        F = field("eis", 5, 10)
        u = F.gen() + 3
        o, oe = run(old_util._frobenius, u)
        w, we = run(frobenius, u)
        self.assertEqual((oe, fingerprint(o) if oe is None else None), (we, fingerprint(w) if we is None else None))
        with self.assertRaises(ValueError):
            Frobenius(Qq(ZZ(25), 10, names="a"))(Qq(ZZ(25), 20, names="a").gen())
        count("frobenius_other", 2)


if __name__ == "__main__":
    unittest.main()
