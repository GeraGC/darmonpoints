"""Equivalence tests of darmonpoints.padic.extensions: QuadExt against mixed_extension.QuadExt (bit for bit on the
coordinates) and against Sage's ramified extensions (the embedding a + b pi -> a + b pi of QuadExt(K0, P) into
K0[y]/(y^2 - P) is a ring homomorphism preserving valuations); Frobenius against util._frobenius (bit for bit)
and Sage's frobenius. Also times old and new QuadExt arithmetic (Python vs Cython-compiled Python class).
"""
import time
import unittest

import sage.all  # noqa: F401
from sage.all import ZZ, Infinity, PolynomialRing, Qp, Qq

from darmonpoints import util as old_util
from darmonpoints.core.errors import PrecisionError
from darmonpoints.mixed_extension import QuadExt as OldQuadExt
from darmonpoints.padic.extensions import Frobenius, QuadExt, frobenius
from darmonpoints.tests.padic._helpers import (
    PRIMES,
    X,
    congruent,
    count,
    dump_counts,
    field,
    fingerprint,
    nth_roots_oracle,
    random_completion,
    random_integral,
    run,
    seeded,
    to_larger_cap,
)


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
        # (review fix: an inexact-zero pi-coordinate raises only when the digits do not determine the root)
        u = K(1, Qp(5, 10)(0).add_bigoh(4))
        self.assertEqual(u.sqrt() ** 2, u)
        with self.assertRaises(PrecisionError):
            K(5 ** 6, Qp(5, 10)(0).add_bigoh(2)).sqrt()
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


def _pm(w, r):
    """Whether w = r or w = -r (QuadExt equality: both coordinates equal to their common precision)."""
    return w == r or w == -r


class TestQuadExtSqrtReviewFix(unittest.TestCase):
    """QuadExtElement.sqrt (review fixes): squares whose pi-coordinate is small (one of (a +- sqrt(N))/2 is zero to
    its precision), and squares of base elements or of the generator (the pi-coordinate of a product is an
    inexact zero)."""

    def test_small_coordinates(self):
        """(x + y pi)^2 with y much smaller than x, or x much smaller than y: the root is found (the code before
        the fix tried only one of (a +- sqrt(N))/2 and raised when it was zero to its precision)."""
        K0 = Qq(ZZ(49), 20, names="z")
        K = QuadExt(K0, 7)
        for a in (4, -3, -1, 1, 3, -4):
            for k in range(8, 20):
                u = K(a, K0(7) ** k)
                r = u.sqrt()
                self.assertEqual(r * r, u, (a, k))
                count("quadext_sqrt_small_b")
        rng = seeded(5006)
        bad = []
        for _ in range(300):
            p = rng.choice(PRIMES)
            B = rng.choice(_bases(p, 20))
            K = QuadExt(B, rng.choice((p, 3 * p if p != 3 else 2 * p)))
            x, y = (random_integral(B, rng, unit=True) for _ in range(2))
            j = rng.randrange(6, 16)
            x, y = (x, B(p) ** j * y) if rng.random() < 0.5 else (B(p) ** j * x, y)
            r = K(x, y)
            u = r * r
            w, we = run(u.sqrt)
            if we is not None or w * w != u or not _pm(w, r):
                bad.append((p, x, y, w, we))
            count("quadext_sqrt_small_coordinate")
        self.assertEqual(bad[:5], [])
        # (verify fix round) p = 2 and p = 3 explicitly (p = 2: base Q_2, where our_sqrt works)
        rng = seeded(5011)
        for p in (2, 3):
            for _ in range(100):
                B = Qp(p, 20) if p == 2 else rng.choice(_bases(p, 20))
                K = QuadExt(B, rng.choice((p, -p, 3 * p) if p == 2 else (p, 2 * p)))
                x, y = (random_integral(B, rng, unit=True) for _ in range(2))
                j = rng.randrange(6, 16)
                x, y = (x, B(p) ** j * y) if rng.random() < 0.5 else (B(p) ** j * x, y)
                r = K(x, y)
                u = r * r
                w, we = run(u.sqrt)
                if we is not None or w * w != u or not _pm(w, r):
                    bad.append((p, x, y, w, we))
                count("quadext_sqrt_small_coordinate_p%s" % p)
        self.assertEqual(bad[:5], [])

    def test_squares_of_base_elements(self):
        """Squares of base elements, of their products with the generator, and of the generator: the
        pi-coordinate is an inexact zero; the root is +-the element, value-equal to the old function's (which
        returned an exact zero coordinate), with the pi-coordinate known to its honest precision."""
        rng = seeded(5007)
        bad = []
        for _ in range(300):
            p = rng.choice(PRIMES)
            B = rng.choice(_bases(p, 20))
            P = rng.choice((p, 3 * p if p != 3 else 2 * p))
            K, Ko = QuadExt(B, P), OldQuadExt(B, P)
            c = _random_base(B, rng)
            r = rng.choice((K(c), K(c) * K.gen(), K.gen()))
            u = r * r
            self.assertTrue(u.list()[1] == 0 and u.list()[1].precision_absolute() < 10 ** 9)
            w, we = run(u.sqrt)
            o, oe = run(Ko(*u.list()).sqrt)
            count("quadext_sqrt_base_square")
            if we is not None or not _pm(w, r) or w * w != u:
                bad.append(("root", p, P, r, w, we))
                continue
            if oe is None:
                if not all(a == b for a, b in zip(w.list(), o.list())):
                    bad.append(("old", p, P, r, w, o))
                count("quadext_sqrt_base_square_old_equal")
            if w.list()[0] == 0 and w.list()[1] == 0:
                bad.append(("zero", r, w))
        self.assertEqual(bad[:5], [])

    def test_inexact_zero_coordinate_lifts(self):
        """a + O(p^N) pi: the root returned is congruent, to its precision, to +-the root of every lift
        a + p^N t pi; PrecisionError exactly when 2N - v(a) + 1 <= v(a) (a not determined modulo the
        uncertainty)."""
        rng = seeded(5008)
        bad = []
        for _ in range(200):
            p = rng.choice(PRIMES)
            B = rng.choice(_bases(p, 20))
            K = QuadExt(B, p)
            c = random_integral(B, rng, unit=True)
            k = rng.randrange(0, 5)
            a = B(p) ** k * c * c if rng.random() < 0.5 else B(p) ** (k + 1) * c * c  # x^2 or P y^2
            N = rng.randrange(1, 12)
            u = K(a, B(0).add_bigoh(N))
            w, we = run(u.sqrt)
            count("quadext_sqrt_inexact_b")
            determined = 2 * N - a.valuation() + 1 > a.valuation()
            if not determined:
                if we is not PrecisionError:
                    bad.append(("undetermined", p, a, N, w, we))
                continue
            if we is not None:
                bad.append(("raised", p, a, N, we))
                continue
            for _ in range(3):
                t = random_integral(B, rng)
                ul = K(a, B(p) ** N * t)
                wl, wle = run(ul.sqrt)
                if wle is not None or not _pm(wl, w):
                    bad.append(("lift", p, a, N, t, w, wl, wle))
                count("quadext_sqrt_inexact_b_lift")
        self.assertEqual(bad[:5], [])
        # (verify fix round) p = 2 and p = 3 explicitly: a is known modulo p^(2N - v(a) + 1 - 2 v_p(2)); the
        # determined cases also need, for p = 2, a square root known to relative precision >= 3 (else PrecisionError)
        rng = seeded(5010)
        for p in (2, 3):
            for _ in range(150):
                B = Qp(p, 20) if p == 2 or rng.random() < 0.5 else Qq(ZZ(p) ** 2, 20, names="z")
                P = rng.choice((p, -p, 3 * p) if p == 2 else (p, -p, 2 * p))
                K = QuadExt(B, P)
                c = random_integral(B, rng, unit=True)
                k = rng.randrange(0, 3)
                a = B(p) ** (2 * k) * c * c * (1 if rng.random() < 0.5 else P)  # x^2 or P y^2
                N = rng.randrange(1, 12)
                u = K(a, B(0).add_bigoh(N))
                w, we = run(u.sqrt)
                count("quadext_sqrt_inexact_b_p%s" % p)
                M = 2 * N - a.valuation() + 1 - 2 * ZZ(2).valuation(p)
                if M - a.valuation() <= (2 if p == 2 else 0):
                    if we is not PrecisionError:
                        bad.append(("undetermined", p, a, N, w, we))
                    continue
                if we is not None:
                    bad.append(("raised", p, a, N, we))
                    continue
                v2 = ZZ(2).valuation(p)
                if a.valuation() % 2 == 0 and w.list()[0].precision_absolute() > M - a.valuation() // 2 - v2:
                    bad.append(("precision", p, a, N, w))
                for _ in range(3):
                    t = random_integral(B, rng)
                    ul = K(a, B(p) ** N * t)
                    wl, wle = run(ul.sqrt)
                    if wle is not None or not _pm(wl, w):
                        bad.append(("lift", p, a, N, t, w, wl, wle))
                    count("quadext_sqrt_inexact_b_lift_p%s" % p)
        self.assertEqual(bad[:5], [])


def _quadext_input(K, B, P, kind, rng):
    """Coordinates (a, b) of an input of QuadExtElement.sqrt of the given kind (every branch of sqrt)."""
    p = ZZ(B.prime())

    def rb():
        return B(p) ** rng.randrange(-1, 5) * random_integral(B, rng, unit=True)

    if kind == "square":  # the general branch, also with a small coordinate
        r = K(rb(), rb())
        if rng.random() < 0.4:
            d = B(p) ** rng.randrange(3, 10)
            r = K(rb(), d * rb()) if rng.random() < 0.5 else K(d * rb(), rb())
        return (r * r).list()
    if kind == "random":
        return rb(), rb()
    if kind == "b exact zero":
        return rb() ** 2 * rng.choice((1, P, 1, random_integral(B, rng, unit=True))), B(0)
    if kind == "b inexact zero":
        a = rb() ** 2 * rng.choice((1, P, 1, random_integral(B, rng, unit=True)))
        return a, B(0).add_bigoh(rng.randrange(0, 14))
    if kind == "zero":
        a = B(0).add_bigoh(rng.randrange(0, 14)) if rng.random() < 0.8 else B(0)
        return a, rng.choice((B(0), B(0).add_bigoh(rng.randrange(0, 14)), rb()))
    c = rb()  # products: Karatsuba makes the pi-coordinate an inexact zero
    r = rng.choice((K(c), K(c) * K.gen(), K.gen(), K(c) * K(c), K(c) + K.gen() * B(p) ** 8))
    return (r * r).list()


_KINDS = ("square", "square", "random", "b exact zero", "b inexact zero", "b inexact zero", "zero", "product")


class TestQuadExtSqrtLifts(unittest.TestCase):
    """QuadExtElement.sqrt (verify fix round), every branch, p = 2 and p = 3 explicitly (p = 5, 7 as controls): each
    input a + b pi (coordinates with independent precisions, often below the cap) is lifted to exact completions over
    a base with a larger cap; the root returned is congruent, coordinate by coordinate to its own precision, to +- a
    square root of every lift (computed in Sage's Eisenstein extension of that base and checked); ValueError only if
    no lift is a square; the root of a zero (both coordinates zero to their precisions) is a ball that contains the
    roots of every lift. The tests before this round drew p from PRIMES (no 2) and did not see finding 1."""

    def test_p2_inexact_zero_coordinate(self):
        """Finding 1: K(1, O(2^6)) in Q_2(sqrt 2). b = 2xy = O(2^6) only gives v(y) >= 5 - v(x), so a is known modulo
        2^11, not 2^13: the root was 1 + 2 + ... + 2^11 + O(2^12), wrong at 2^10 for the lift K(1, 2^6)."""
        B, Bb = Qp(2, 20), Qp(2, 60)
        K = QuadExt(B, 2)
        T = Bb.extension(PolynomialRing(Bb, "y")([-2, 0, 1]), names="pi")
        w = K(1, B(0).add_bigoh(6)).sqrt()
        x, y = w.list()
        self.assertEqual((x.precision_absolute(), y.precision_absolute()), (10, 5))
        rng = seeded(5012)
        for t in [1] + [random_integral(Bb, rng) for _ in range(30)]:
            roots = nth_roots_oracle(T(1) + T(Bb(2) ** 6 * t) * T.gen(), 2)
            self.assertEqual(len(roots), 2)
            self.assertTrue(any(_coordinates_congruent(w, s, Bb) for s in roots), t)
            count("quadext_sqrt_p2_example_lifts")

    def test_zero_coordinates(self):
        """Finding 2: the square root of a + b pi with both coordinates zero to their precisions is the ball
        O(pi^ceil(M/2)), M = min(2 N_a, 2 N_b + 1), with both coordinates inexact; the old one returned an exact zero
        pi-coordinate, but a lift with a of odd valuation has its root in the pi-coordinate."""
        B = Qp(7, 20)
        K = QuadExt(B, 7)
        w = K(B(0).add_bigoh(19), 0).sqrt()  # the verifier's example
        x, y = w.list()
        self.assertEqual((x.precision_absolute(), y.precision_absolute()), (10, 9))
        self.assertEqual(K(7 ** 19).sqrt().list()[1].valuation(), 9)  # a lift: its root is 7^9 pi
        # (N_a, N_b) -> precisions of (x, y); N_b None: b exactly zero
        cases = [((19, None), (10, 9)), ((19, 4), (3, 2)), ((3, 8), (2, 1)), ((0, 0), (0, 0)), ((5, 2), (2, 1))]
        for (Na, Nb), expected in cases:
            a = B(0).add_bigoh(Na)
            b = B(0) if Nb is None else B(0).add_bigoh(Nb)
            w = K(a, b).sqrt()
            self.assertEqual(tuple(c.precision_absolute() for c in w.list()), expected, (Na, Nb))
            self.assertTrue(all(c == 0 for c in w.list()))
            count("quadext_sqrt_zero")
        z = K(0).sqrt()
        self.assertTrue(all(c == 0 and c.precision_absolute() == Infinity for c in z.list()))  # the exact zero

    def test_lifts(self):
        rng = seeded(5013)
        bad = []
        plan = {2: 45, 3: 18, 5: 8, 7: 8}  # inputs per (base, P)
        for p, ncases in plan.items():
            Ps = {2: (2, -2, 6, 10), 3: (3, -3, 6)}.get(p, (p, 3 * p))
            bases = [(Qp(p, 12), Qp(p, 40))]
            if p == 2:
                with self.assertRaises(NotImplementedError):  # (our_sqrt: p = 2 outside Q_2)
                    QuadExt(Qq(ZZ(4), 12, names="z"), 2)(5, 1).sqrt()
            else:
                bases.append((Qq(ZZ(p) ** 2, 12, names="z"), Qq(ZZ(p) ** 2, 40, names="z")))
            for B, Bb in bases:
                for P in Ps:
                    K = QuadExt(B, P)
                    T = Bb.extension(PolynomialRing(Bb, "y")([-P, 0, 1]), names="pi")
                    for _ in range(ncases):
                        kind = rng.choice(_KINDS)
                        a, b = _quadext_input(K, B, P, kind, rng)
                        if rng.random() < 0.5 and a != 0:
                            a = a.add_bigoh(a.valuation() + rng.randrange(1, 14))
                        if rng.random() < 0.5 and b != 0:
                            b = b.add_bigoh(b.valuation() + rng.randrange(1, 14))
                        res = self._check(K(a, b), a, b, T, Bb, rng)
                        count("quadext_sqrt_lifts_p%s_%s" % (p, res))
                        if res.startswith("BAD"):
                            bad.append((res, p, P, kind, a, b))
        self.assertEqual(bad[:5], [])

    @staticmethod
    def _check(u, a, b, T, Bb, rng, nlifts=4):
        w, we = run(u.sqrt)
        if we in (PrecisionError, NotImplementedError):
            return "raised"
        lifts = [(random_completion(a, Bb, rng), random_completion(b, Bb, rng)) for _ in range(nlifts)]
        roots = [nth_roots_oracle(T(al) + T(bl) * T.gen(), 2) for al, bl in lifts]
        if we is ValueError:
            return "BAD ValueError, a lift is a square" if any(roots) else "not a square"
        if we is not None:
            return "BAD %s" % we.__name__
        zero = a == 0 and b == 0
        for S in roots:
            if not S and not zero:
                return "BAD root of a lift that is not a square"
            if S and not any(_coordinates_congruent(w, s, Bb) for s in S):
                return "BAD not congruent to a root of a lift"
        count("quadext_sqrt_lift_checks", nlifts)
        return "root"


def _coordinates_congruent(w, s, Bb):
    """Whether the root w = x + y pi of a QuadExt is congruent, coordinate by coordinate to its precision, to the
    element s of Sage's extension of Bb."""
    cs = list(s.polynomial().list()) + [Bb(0), Bb(0)]
    return all(congruent(to_larger_cap(c, Bb), Bb(o)) for c, o in zip(w.list(), cs))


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
