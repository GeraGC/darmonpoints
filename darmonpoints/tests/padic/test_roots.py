"""Equivalence tests of darmonpoints.padic.roots against util.our_sqrt / our_nroot / our_cuberoot /
solve_quadratic / polynomial_roots (the oracle), convention C1.

Classes of inputs (counts printed as PADIC-COUNT lines):
- C1 goldens of the compat freeze (B1 fields, p = 5, 7, 11): coordinates to 12 digits;
- bit-for-bit: fields with e = 1 (Q_p, Qq, B1, legacy models), precision caps 10, 20, 40, inputs known to the cap,
  p not dividing n: same roots, same order, same digits and precision, same exceptions (PADIC_C1_RANDOM inputs,
  default 10^4);
- p | n (inputs known to the cap): same roots in the same order; the new precision is the old one minus e v_p(n);
- inputs known to fewer digits than the cap: the new roots are the old ones truncated to the honest precision, which
  is checked by perturbing the input inside its precision (soundness); the old roots fail that check;
- Eisenstein extensions: identical where the old code is right, correct where it raised TypeError;
- zeros, negative n, p = 2, unsupported fields.
polynomial_roots is certified since WP 1b3 (the old behaviour is polynomial_roots_legacy, bit for bit): here the new
roots are compared with the old ones (a truncation of them); soundness is tested in test_polynomial_roots.py.
"""
import os
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, PolynomialRing, Qp, Qq

from darmonpoints import util as old
from darmonpoints.core.errors import PrecisionError
from darmonpoints.padic import roots as new
from darmonpoints.tests.padic._helpers import (
    E1_KINDS,
    PRIMES,
    RAMIFIED_KINDS,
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

N_C1 = int(os.environ.get("PADIC_C1_RANDOM", 10000))
HERE = os.path.dirname(os.path.abspath(__file__))


def tearDownModule():
    dump_counts("test_roots")


def _coords(s):
    return [str(c.add_bigoh(12)) for c in s.polynomial().list()]


def _b1(p, prec=30):
    return field("B1", p, prec)


def _call(kind, fn, x, n=None, return_all=False):
    """Call the old (kind='old') or new implementation of fn."""
    mod = old if kind == "old" else new
    if fn == "sqrt":
        return run(mod.our_sqrt, x, return_all=return_all)
    if fn == "cuberoot":
        return run(mod.our_cuberoot, x, return_all=return_all)
    if fn == "nroot":
        return run(mod.our_nroot, x, n, return_all=return_all)
    raise ValueError(fn)


def _as_list(r):
    return r if isinstance(r, list) else [r]


def _truncation_equal(o, n):
    """The new root ``n`` is the old root ``o`` with the (lower or equal) precision of ``n``."""
    return n.precision_absolute() <= o.precision_absolute() and fingerprint(
        o.add_bigoh(n.precision_absolute())
    ) == fingerprint(n)


def _sound(x, roots, nn, rng, trials=2):
    """Whether every root in ``roots`` is congruent, to its own precision, to an nn-th root of every perturbation
    x' = x + pi^A t of x (A its absolute precision)."""
    K = x.parent()
    A = x.precision_absolute()
    for _ in range(trials):
        t = random_integral(K, rng)
        xp = x.lift_to_precision() + K.uniformizer() ** A * t
        rp = new.our_nroot(xp, nn, return_all=True)
        for r in roots:
            if not any((r - s).valuation() >= r.precision_absolute() for s in rp):
                return False
    return True


class TestC1Goldens(unittest.TestCase):
    """The goldens of the compat freeze (tests/compat/goldens.json, C1), on the new functions."""

    def test_goldens(self):
        import json

        with open(os.path.join(HERE, "..", "compat", "goldens.json")) as f:
            gold = json.load(f)["C1"]
        n = 0
        for p_str, rec in gold.items():
            p = int(p_str)
            K = _b1(p)
            for D in (5, 8, 53, 77, 12, 21):
                r, exc = run(new.our_sqrt, K(4 * D), return_all=True)
                self.assertIsNone(exc)
                self.assertEqual([_coords(s) for s in r], rec[f"sqrt4D_{D}"], (p, D))
                n += 1
            delta = rec["delta"]
            self.assertEqual([_coords(s) for s in new.our_sqrt(K(delta), return_all=True)], rec["sqrt_delta"])
            self.assertEqual(_coords(new.our_sqrt(K(delta))), rec["first_sqrt_delta"])
            self.assertEqual([_coords(s) for s in new.our_nroot(K(1), 3, return_all=True)], rec["cuberoots_of_1"])
            n += 3
        count("goldens", n)


class TestC1BitForBit(unittest.TestCase):
    """Inputs known to the precision cap, e = 1, p not dividing n: identical results (convention C1)."""

    def _inputs(self, rng):
        fns = [("sqrt", 2), ("nroot", 2), ("nroot", 3), ("nroot", 4), ("nroot", 8), ("nroot", -2), ("nroot", 6),
               ("nroot", 12), ("nroot", -3), ("cuberoot", 3)]
        i = 0
        while i < N_C1:
            p = rng.choice(PRIMES)
            kind = rng.choice(E1_KINDS)
            prec = rng.choice((10, 20, 40))
            fn, n = rng.choice(fns)
            if n % p == 0:
                continue
            K = field(kind, p, prec)
            y = random_integral(K, rng, unit=True)
            k = rng.choice((-1, 0, 0, 1, 2))
            if rng.random() < 0.6:
                x = K.uniformizer() ** (abs(n) * k) * y ** abs(n)  # an n-th power
            else:
                x = K.uniformizer() ** rng.choice((-1, 0, 1, 2, 3)) * y  # often not one
            yield fn, n, x, rng.random() < 0.5
            i += 1

    def test_bit_for_bit(self):
        rng = seeded(1001)
        bad = []
        for fn, n, x, ra in self._inputs(rng):
            o, oe = _call("old", fn, x, n, ra)
            w, we = _call("new", fn, x, n, ra)
            name = "bitforbit_%s" % (fn if fn != "nroot" else "nroot")
            count(name)
            if oe is not None or we is not None:
                if oe != we:
                    bad.append((fn, n, x, ra, oe, we))
                else:
                    count(name + "_same_exception")
                continue
            if fingerprint(_as_list(o)) != fingerprint(_as_list(w)):
                bad.append((fn, n, x, ra, o, w))
        self.assertEqual(bad[:5], [])

    def test_solve_quadratic_and_polynomial_roots(self):
        rng = seeded(1002)
        bad = []
        for _ in range(600):
            p = rng.choice(PRIMES)
            K = field(rng.choice(E1_KINDS), p, rng.choice((10, 20, 40)))
            R = PolynomialRing(QQ, "x")
            f = R([rng.randrange(-60, 60) for _ in range(2)] + [rng.choice((1, 1, 2, 3, p))])
            ra = rng.random() < 0.5
            o, oe = run(old.solve_quadratic, f, K, return_all=ra)
            w, we = run(new.solve_quadratic, f, K, return_all=ra)
            count("solve_quadratic")
            if oe != we or (oe is None and fingerprint(_as_list(o)) != fingerprint(_as_list(w))):
                bad.append(("solve_quadratic", f, K, o, w, oe, we))
            g = R([rng.randrange(-30, 30) for _ in range(rng.choice((3, 4, 5)))] + [1])
            o, oe = run(old.polynomial_roots, g, K)
            lg, le = run(new.polynomial_roots_legacy, g, K)
            count("polynomial_roots_legacy")
            if oe != le or (oe is None and fingerprint(o) != fingerprint(lg)):
                bad.append(("polynomial_roots_legacy", g, K, o, lg, oe, le))
            # WP 1b3: polynomial_roots certifies its roots: the old roots truncated where Sage over-claimed, or
            # PrecisionError (tests/padic/test_polynomial_roots.py checks soundness and completeness)
            w, we = run(new.polynomial_roots, g, K)
            count("polynomial_roots")
            if we is not None:
                if we is not PrecisionError:
                    bad.append(("polynomial_roots", g, K, o, w, oe, we))
                count("polynomial_roots_raised")
            elif oe is None:
                sq = g.gcd(g.derivative()).degree() == 0
                if sq and len(o) != len(w):
                    bad.append(("polynomial_roots count", g, K, o, w))
                for a, b in zip(o, w) if sq else []:
                    N = b.precision_absolute()
                    if N > a.precision_absolute() or fingerprint(a.lift_to_precision().add_bigoh(N)) != fingerprint(b):
                        bad.append(("polynomial_roots truncation", g, K, a, b))
                    count("polynomial_roots_identical" if fingerprint(a) == fingerprint(b) else "polynomial_roots_truncated")
        self.assertEqual(bad[:5], [])


class TestLcCallSites(unittest.TestCase):
    """The calls of level-computations: our_nroot(K(1), lcm(12, p^2 - 1), return_all=True) (algdep.roots_of_unity),
    our_nroot(J, 2^d, return_all=True) (algdep candidates), our_sqrt(K(4D)) (field model), in B1 and Qq fields."""

    def test_call_sites(self):
        from sage.all import lcm

        rng = seeded(1007)
        n_checked = 0
        for p in PRIMES:
            for kind in ("B1", "Qq"):
                for prec in (20, 100):
                    K = field(kind, p, prec)
                    m = lcm(12, p * p - 1)
                    o, w = old.our_nroot(K(1), m, return_all=True), new.our_nroot(K(1), m, return_all=True)
                    self.assertEqual(len(o), len(w))
                    if m % p:
                        self.assertEqual(fingerprint(o), fingerprint(w), (p, kind, prec))
                    else:  # p = 3: m = 24, one digit less, same roots in the same order
                        self.assertTrue(all(_truncation_equal(a, b) for a, b in zip(o, w)))
                    for d in (1, 2, 3, 4):
                        J = random_integral(K, rng, unit=True) ** (2 ** rng.randrange(0, d + 1))
                        self.assertEqual(fingerprint(old.our_nroot(J, 2 ** d, return_all=True)),
                                         fingerprint(new.our_nroot(J, 2 ** d, return_all=True)))
                    for D in (5, 8, 12, 13, 21, 24, 53, 69, 77, 92):
                        o, oe = run(old.our_sqrt, K(4 * D))
                        w, we = run(new.our_sqrt, K(4 * D))
                        self.assertEqual((oe, fingerprint(o) if oe is None else None),
                                         (we, fingerprint(w) if we is None else None))
                    n_checked += 15
        count("lc_call_sites", n_checked)


class TestPDividesN(unittest.TestCase):
    """p | n, inputs known to the cap: same roots in the same order, precision lowered by e v_p(n)."""

    def test_p_divides_n(self):
        rng = seeded(1003)
        bad = []
        cases = 0
        while cases < 300:
            p = rng.choice(PRIMES)
            kind = rng.choice(E1_KINDS)
            if kind != "Qp" and p > 5:
                continue  # (the enumeration modulo p^2 in Q_{p^2} is slow for large p)
            n = rng.choice((p, 2 * p, 24 if p == 3 else p, -p))
            K = field(kind, p, rng.choice((10, 20)))
            y = random_integral(K, rng, unit=True)
            x = y ** abs(n) if rng.random() < 0.8 else y
            ra = rng.random() < 0.7
            o, oe = _call("old", "nroot", x, n, ra)
            w, we = _call("new", "nroot", x, n, ra)
            cases += 1
            count("p_divides_n")
            if oe is not None or we is not None:
                if oe != we:
                    bad.append((p, kind, n, x, oe, we))
                continue
            o, w = _as_list(o), _as_list(w)
            vn = ZZ(abs(n)).valuation(p)
            if len(o) != len(w):
                bad.append((p, kind, n, x, o, w))
                continue
            for a, b in zip(o, w):
                if not _truncation_equal(a, b) or b.precision_relative() > K.precision_cap() - vn:
                    bad.append((p, kind, n, x, a, b))
            if w and not _sound(x, w if n > 0 else [r ** -1 for r in w], abs(n), rng, 1):
                bad.append(("unsound", p, kind, n, x, w))
            count("p_divides_n_roots", len(w))
        self.assertEqual(bad[:5], [])

    def test_p_squared(self):
        """v_p(n) = 2: the old Newton iteration starts from residues modulo p^2, which is not enough for Hensel's
        lemma; the new function returns only checked roots (or raises PrecisionError)."""
        rng = seeded(1008)
        old_wrong = 0
        for _ in range(60):
            p = rng.choice((3, 5))
            K = Qp(p, 20)
            n = p * p * rng.choice((1, 2))
            y = random_integral(K, rng, unit=True)
            x = y ** n
            w, we = run(new.our_nroot, x, n, return_all=True)
            self.assertIn(we, (None, PrecisionError))
            if we is None:
                self.assertTrue(w)
                for r in w:
                    self.assertEqual(r ** n, x)
            o, oe = run(old.our_nroot, x, n, return_all=True)
            if oe is None and any(r ** n != x for r in o):
                old_wrong += 1
            count("p_squared")
        count("p_squared_old_returned_non_roots", old_wrong)

    def test_low_precision_raises(self):
        K = Qq(ZZ(9), 10, names="a")
        with self.assertRaises(PrecisionError):
            new.our_nroot(K(8).add_bigoh(1), 3)
        self.assertEqual(old.our_nroot(K(8).add_bigoh(1), 3, return_all=True), [])  # old: wrong "no root"
        K = Qp(3, 10)
        with self.assertRaises(PrecisionError):
            new.our_nroot(K(1).add_bigoh(2), 9)  # rho = 0
        count("p_divides_n_low_precision", 2)


class TestReducedPrecision(unittest.TestCase):
    """Inputs known to fewer digits than the cap: honest precision, sound; the old roots over-claim."""

    def test_reduced_precision(self):
        rng = seeded(1004)
        bad = []
        old_unsound = 0
        cases = 0
        while cases < 400:
            p = rng.choice(PRIMES)
            kind = rng.choice(E1_KINDS + RAMIFIED_KINDS)
            n = rng.choice((2, 3, 4, -2))
            if n % p == 0:
                continue
            K = field(kind, p, 20)
            y = random_integral(K, rng, unit=True)
            k = rng.choice((0, 1))
            x = K.uniformizer() ** (abs(n) * k) * y ** abs(n)
            r = rng.randrange(1, K.precision_cap() - 2)
            x = x.add_bigoh(x.valuation() + r)
            o, oe = _call("old", "nroot", x, n, True)
            w, we = _call("new", "nroot", x, n, True)
            cases += 1
            count("reduced_precision")
            if we is not None:
                bad.append((kind, p, n, x, we))
                continue
            if oe is None:
                if len(o) != len(w) or not all(_truncation_equal(a, b) for a, b in zip(o, w)):
                    bad.append((kind, p, n, x, o, w))
                if not _sound(x, [b if n > 0 else b ** -1 for b in o], abs(n), rng):
                    old_unsound += 1
            else:
                count("reduced_precision_old_raised_%s" % oe.__name__)
            if not all(b.precision_relative() <= r for b in w):
                bad.append(("precision", kind, p, n, x, w))
            if not _sound(x, [b if n > 0 else b ** -1 for b in w], abs(n), rng):
                bad.append(("unsound", kind, p, n, x, w))
        count("reduced_precision_old_unsound", old_unsound)
        self.assertEqual(bad[:5], [])
        self.assertGreater(old_unsound, 0)  # the old functions over-claim: the test can see it

    def test_sqrt_example(self):
        x = Qp(5, 20)(100).add_bigoh(3)
        self.assertEqual(new.our_sqrt(x).precision_absolute(), 2)
        self.assertEqual(old.our_sqrt(x).precision_absolute(), 21)


class TestRamified(unittest.TestCase):
    """Eisenstein extensions of Q_p: identical where the old code is right; correct where it raised TypeError."""

    def test_eisenstein(self):
        rng = seeded(1005)
        bad = []
        for _ in range(500):
            p = rng.choice(PRIMES)
            K = field(rng.choice(RAMIFIED_KINDS), p, rng.choice((10, 20)))
            n = rng.choice((2, 2, 3, 4, -2))
            if n % p == 0:
                continue
            y = random_integral(K, rng, unit=True)
            j = rng.randrange(-2, 6)
            x = K.uniformizer() ** j * (y ** abs(n) if rng.random() < 0.7 else y)
            ra = rng.random() < 0.5
            fn = "sqrt" if n == 2 and rng.random() < 0.5 else "nroot"
            o, oe = _call("old", fn, x, n, ra)
            w, we = _call("new", fn, x, n, ra)
            count("eisenstein")
            if oe is None and we is None:
                if fingerprint(_as_list(o)) != fingerprint(_as_list(w)):
                    bad.append((fn, n, x, o, w))
                else:
                    count("eisenstein_identical")
            elif oe is TypeError:
                # the old code took v(x) * e for the valuation: wrong; check the new answer directly
                count("eisenstein_old_typeerror")
                if j % abs(n) != 0:
                    if not ((we is None and ra and w == []) or (we is ValueError and not ra)):
                        bad.append(("odd", fn, n, x, w, we))
                elif we is not None or not all(r ** n == x for r in _as_list(w)):
                    bad.append(("root", fn, n, x, w, we))
            elif oe != we:
                bad.append((fn, n, x, oe, we))
        self.assertEqual(bad[:5], [])

    def test_cuberoot_ramified_valuation(self):
        F = field("eis", 5, 10)
        x = F.uniformizer() ** 3 * 8
        r = new.our_cuberoot(x)
        self.assertEqual(r ** 3, x)
        self.assertEqual(r.valuation(), 1)
        self.assertEqual(old.our_cuberoot(x).valuation(), 2)  # old: e * v(x) / 3, wrong
        count("cuberoot_ramified", 1)


class TestZerosAndEdges(unittest.TestCase):
    def test_zeros(self):
        for p in PRIMES:
            for kind in E1_KINDS + RAMIFIED_KINDS:
                K = field(kind, p, 20)
                z = K(0)
                self.assertEqual(fingerprint(new.our_sqrt(z)), fingerprint(old.our_sqrt(z)))
                self.assertEqual(fingerprint(new.our_nroot(z, 5, return_all=True)), fingerprint([z]))
                for N in (1, 3, 6, 7):
                    zN = z.add_bigoh(N)
                    for n, f in ((2, new.our_sqrt), (3, new.our_cuberoot)):
                        r = f(zN)
                        self.assertTrue(r.is_zero())
                        self.assertEqual(r.precision_absolute(), -((-N) // n), (kind, p, N, n))
                    for n in (2, 3, 4, 5):
                        r = new.our_nroot(zN, n, return_all=True)
                        self.assertEqual([o.precision_absolute() for o in r], [-((-N) // n)])
                    with self.assertRaises(ZeroDivisionError):
                        new.our_nroot(zN, -2)
                    # the old functions return the zero with its own precision, and a "root" of 1/0
                    self.assertEqual(old.our_sqrt(zN).precision_absolute(), N)
                    self.assertTrue(old.our_nroot(zN, -2).is_zero())
                    count("zeros", 5)
                with self.assertRaises(ZeroDivisionError):
                    new.our_nroot(z, -1)
        with self.assertRaises(ValueError):
            new.our_nroot(Qp(5, 10)(4), 0)

    def test_p2(self):
        """Q_2: the new roots are the old ones with one digit less (the old ones over-claim it). When the first
        residue candidate is 0, the old Newton loop (started from y = 0) stops at once and the old function fails
        its own check (AssertionError); the new one is checked directly."""
        K = Qp(2, 30)
        rng = seeded(1006)
        for _ in range(100):
            y = random_integral(K, rng, unit=True)
            x = y * y * 4 ** rng.randrange(0, 3)
            o, oe = run(old.our_sqrt, x, return_all=True)
            w = new.our_sqrt(x, return_all=True)
            self.assertEqual(len(w), 2)
            for b in w:
                self.assertEqual(b * b, x)
                self.assertEqual(b.precision_relative(), K.precision_cap() - 1)
            if oe is None:
                for a, b in zip(o, w):
                    self.assertTrue(_truncation_equal(a, b))
                count("p2_sqrt_old_ok")
            else:
                self.assertIs(oe, AssertionError)
                count("p2_sqrt_old_assertion_error")
            self.assertEqual(new.our_sqrt(K(5), return_all=True), [])
            count("p2_sqrt")
        with self.assertRaises(PrecisionError):
            new.our_sqrt(K(1).add_bigoh(2))
        Q4 = Qq(ZZ(4), 10, names="a")
        a = Q4.gen()
        with self.assertRaises(NotImplementedError):
            new.our_sqrt(a * a)
        self.assertEqual(old.our_sqrt(a * a, return_all=True), [])  # old: a square declared a non-square

    def test_unsupported_fields(self):
        Q = Qq(ZZ(25), 10, names="a")
        y = PolynomialRing(Q, "y").gen()
        T = Q.extension(y ** 2 - 5, names="pi")  # ramified over an unramified field: e = f = 2
        with self.assertRaises(NotImplementedError):
            new.our_sqrt(T(4))
        with self.assertRaises(TypeError):
            new.our_sqrt(QQ(4))
        count("unsupported", 2)


def _eisenstein(p, poly, prec):
    """Q_p[pi]/(poly) (poly an Eisenstein polynomial given as a string)."""
    Q = Qp(p, prec)
    return Q.extension(PolynomialRing(QQ, "x")(poly).change_ring(Q), names="pi")


def _digits(r, k):
    """The first k digits (a_0, ..., a_{k-1}) of the unit r of an Eisenstein extension of Q_p, 0 <= a_i < p."""
    d = [ZZ(c) for c in r.expansion()][:k]
    return tuple(d + [ZZ(0)] * (k - len(d)))


# (p, Eisenstein polynomial, n values with p | n, number of n-th roots of unity in the field for each n)
_WILD = [
    (3, "x^2 - 3", {3: 1, 6: 2, 9: 1}),
    (3, "x^2 + 3", {3: 3, 6: 6, 9: 3}),  # contains zeta_3 = (-1 + pi)/2
    (3, "x^2 - 6", {3: 3, 6: 6}),  # = Q_3(sqrt(-3)) (-3/6 = -1/2 is a square in Q_3)
    (5, "x^2 - 5", {5: 1, 10: 2}),
    (2, "x^2 - 2", {2: 2, 4: 2, 8: 2}),
    (2, "x^2 + 2", {2: 2, 4: 2}),
    (2, "x^2 - 10", {2: 2, 4: 2, 6: 2}),
]


class TestRamifiedPDividesN(unittest.TestCase):
    """p | n in Eisenstein extensions (review fix): the old functions enumerate integer residues and miss the roots
    that are not congruent to an integer; the new ones find every root by Hensel's lemma, list all of them in the
    lexicographic order of their pi-adic digits, and give them the honest precision r - e v_p(n)."""

    def test_roots_found(self):
        """Every n-th power y^n has the root y among the roots found, and the first root is a root (the review's
        18 cubes (c0 + c1 pi)^3 in Q_3(sqrt(3)), cap pi^24, and seeded random units)."""
        F = _eisenstein(3, "x^2 - 3", 12)
        pi = F.gen()
        old_wrong = 0
        for c0 in (1, 2):
            for c1 in range(9):
                y = F(c0) + c1 * pi
                x = y ** 3
                r = new.our_nroot(x, 3)
                self.assertEqual(r ** 3, x)
                self.assertEqual(r, y)  # (no cube roots of unity in Q_3(sqrt(3)): the root is unique)
                self.assertEqual(new.our_cuberoot(x), y)
                o, oe = run(old.our_nroot, x, 3)
                if oe is not None or o != y:
                    old_wrong += 1
                count("wild_review_cubes")
        self.assertGreater(old_wrong, 0)  # (the old function fails on some of them: the test can see it)
        count("wild_review_cubes_old_wrong", old_wrong)
        rng = seeded(1010)
        for p, poly, ns in _WILD:
            F = _eisenstein(p, poly, 10)
            for _ in range(15):
                y = random_integral(F, rng, unit=True)
                for n in ns:
                    for m in (n, -n):
                        x = y ** n if m > 0 else y ** -n
                        R = new.our_nroot(x, m, return_all=True)
                        self.assertTrue(any(r == y for r in R), (poly, m, y))
                        self.assertTrue(all(r ** m == x for r in R), (poly, m, y))
                        self.assertEqual(new.our_nroot(x, m), R[0])
                        count("wild_random")

    def test_complete_and_ordered(self):
        """return_all lists as many roots as there are n-th roots of unity in the field, the roots of 1 are
        exactly the powers of zeta_3 (for Q_3(sqrt(-3))), and the order is lexicographic in the digits."""
        rng = seeded(1011)
        for p, poly, ns in _WILD:
            F = _eisenstein(p, poly, 10)
            e = 2
            for n, m in ns.items():
                w = e * ZZ(n).valuation(p)
                for y in [F(1)] + [random_integral(F, rng, unit=True) for _ in range(4)]:
                    R = new.our_nroot(y ** n, n, return_all=True)
                    self.assertEqual(len(R), m, (poly, n, y))
                    keys = [_digits(r, w + 1) for r in R]
                    self.assertEqual(keys, sorted(keys), (poly, n, y))
                    self.assertEqual(len(set(keys)), len(keys))
                    count("wild_complete")
        G = _eisenstein(3, "x^2 + 3", 12)
        zeta = (-1 + G.gen()) / 2
        self.assertEqual((zeta ** 3, zeta == 1), (1, False))
        for n, powers in ((3, [zeta ** k for k in range(3)]), (6, [(-zeta) ** k for k in range(6)])):
            R = new.our_nroot(G(1), n, return_all=True)
            self.assertEqual(len(R), n)
            for z in powers:
                self.assertEqual(sum(1 for r in R if r == z), 1, (n, z))
        C = new.our_cuberoot(G(1), return_all=True)
        self.assertEqual(len(C), 3)
        self.assertTrue(all(any(c == r for r in new.our_nroot(G(1), 3, return_all=True)) for c in C))
        self.assertEqual(old.our_nroot(G(1), 3, return_all=True), [G(1)])  # old: 1 of the 3 roots
        count("wild_zeta3", 3)

    def test_precision(self):
        """Inputs known to relative precision r: the roots have relative precision exactly r - e v_p(n), they are
        sound (perturbations of the input inside its precision have a root congruent to each), and the roots are
        not determined (PrecisionError) when r - e v_p(n) <= e/(p-1) or the cap is below 2 e v_p(n) + 1."""
        rng = seeded(1012)
        bad = []
        for p, poly, ns in _WILD:
            F = _eisenstein(p, poly, 10)
            e = 2
            for n in ns:
                w = e * ZZ(n).valuation(p)
                for _ in range(6):
                    y = random_integral(F, rng, unit=True)
                    k = rng.choice((0, 1))
                    x = F.uniformizer() ** (n * k) * y ** n
                    lo = w + e // (p - 1) + 1  # the least r with r - w > e/(p-1)
                    for r in range(lo - 1, F.precision_cap() + 1, 2):
                        xr = x.add_bigoh(x.valuation() + r)
                        for m in (n, -n):
                            W, we = run(new.our_nroot, xr, m, return_all=True)
                            count("wild_precision")
                            if r < lo:
                                if we is not PrecisionError:
                                    bad.append(("undetermined", poly, m, r, W, we))
                                continue
                            if we is not None or not W:
                                bad.append(("raised", poly, m, r, we))
                                continue
                            if any(o.precision_relative() != r - w for o in W):
                                bad.append(("precision", poly, m, r, [o.precision_relative() for o in W]))
                            if not _sound(xr, W if m > 0 else [o ** -1 for o in W], n, rng, 3):
                                bad.append(("unsound", poly, m, r, W))
        self.assertEqual(bad[:5], [])
        F = _eisenstein(3, "x^2 - 3", 12)
        x = (1 + F.gen()) ** 3
        with self.assertRaises(PrecisionError):
            new.our_nroot(x.add_bigoh(3), 3)  # rho = 1 = e/(p-1)
        self.assertEqual(new.our_nroot(x.add_bigoh(4), 3).precision_relative(), 2)
        small = _eisenstein(3, "x^2 - 3", 2)  # cap pi^4 < 2 e v_p(3) + 1 = 5
        with self.assertRaises(PrecisionError):
            new.our_nroot(small(8), 3)
        count("wild_precision_edges", 3)


class TestIncompleteGuard(unittest.TestCase):
    """e = 1, p | n: the old enumeration modulo p^2 is kept (C1); if its Newton iterations miss a root,
    return_all raises PrecisionError instead of returning an incomplete list (simulated: every iteration made to
    return the first root it found)."""

    def test_guard(self):
        K = Qp(3, 20)
        x = K(2) ** 6
        self.assertEqual(len(new.our_nroot(x, 6, return_all=True)), 2)
        orig = new._nroot_newton
        first = []

        def stuck(y0, n, x, prec):
            if not first:
                first.append(orig(y0, n, x, prec))
            return first[0]

        new._nroot_newton = stuck
        try:
            with self.assertRaises(PrecisionError):
                new.our_nroot(x, 6, return_all=True)
        finally:
            new._nroot_newton = orig
        count("incomplete_guard", 1)


class TestNewtonExceptionsTyped(unittest.TestCase):
    def test_newton_exceptions_typed(self):
        """New finding (verify fix round): when an iterate of the Newton iteration becomes zero to its precision
        (p | n, the start not close enough for Hensel's lemma), Sage's own PrecisionError escaped from our_nroot, as
        from the old function; it is now core.errors.PrecisionError (x = 2041 + O(2^11) is not an 8th power: 8th
        powers of units are 1 modulo 32)."""
        x = Qp(2, 20)(2041).add_bigoh(11)
        for ra in (False, True):
            with self.assertRaises(PrecisionError):
                new.our_nroot(x, 8, return_all=ra)
            o, oe = run(old.our_nroot, x, 8, return_all=ra)
            self.assertTrue(oe is not None and not issubclass(oe, PrecisionError))  # (Sage's PrecisionError)
        count("newton_exceptions_typed", 2)


def _lift_fields(p):
    """(name, field with cap 12, the same field with cap 40) for the lift tests: Q_p, Q_{p^2}, Eisenstein extensions
    of degree 2 and 3."""
    polys = {2: ("x^2 - 2", "x^2 + 2", "x^2 - 10", "x^3 - 2"), 3: ("x^2 - 3", "x^2 + 3", "x^2 - 6", "x^3 - 3")}
    out = [("Qp", Qp(p, 12), Qp(p, 40)), ("Qq", Qq(ZZ(p) ** 2, 12, names="a"), Qq(ZZ(p) ** 2, 40, names="a"))]
    for s in polys.get(p, ("x^2 - %s" % p,)):
        out.append((s, _eisenstein(p, s, 12), _eisenstein(p, s, 40)))
    return out


class TestRootsLifts(unittest.TestCase):
    """Random lift test (verify fix round), p = 2 and p = 3 explicitly (p = 5, 7 as controls; PRIMES has no 2): an
    input known to its precision (often below the cap, or at the cap) is lifted to exact completions in the same field
    with a larger cap. A root returned is congruent, to its own precision, to an n-th root of every lift (found and
    checked independently: Sage's nth_root or polynomial roots, or our_nroot at the larger cap, checked to high
    precision); return_all lists one root per root of every lift; ValueError or [] only if no lift has a root; the
    root of an inexact zero is a ball that contains the roots of every lift. PrecisionError and NotImplementedError
    (domain) are allowed and counted."""

    def test_roots(self):
        rng = seeded(1013)
        bad = []
        plan = {2: 28, 3: 28, 5: 10, 7: 10}  # inputs per field
        for p, ncases in plan.items():
            for name, K, Kb in _lift_fields(p):
                pi = K.uniformizer()
                for _ in range(ncases):
                    fn = rng.choice(("sqrt", "sqrt", "cuberoot", "nroot", "nroot", "nroot"))
                    n = {"sqrt": 2, "cuberoot": 3}.get(fn) or rng.choice((2, 3, 4, 6, 8, 9, -2, -3, -4, 5, 12))
                    ra = rng.random() < 0.5
                    y = random_integral(K, rng, unit=True)
                    m = abs(n)
                    k = rng.choice((0, 0, 1))
                    kind = rng.random()
                    if kind < 0.6:
                        x = pi ** (m * k) * y ** m
                    elif kind < 0.75:
                        x = pi ** (m * k) * y ** m * (1 + pi ** rng.randrange(1, 8) * random_integral(K, rng))
                    elif kind < 0.95:
                        x = pi ** rng.randrange(0, 4) * y
                    else:
                        x = K(0)
                    if x != 0 and rng.random() < 0.7:
                        x = x.add_bigoh(x.valuation() + rng.randrange(1, K.precision_cap() + 1))
                    elif x == 0 and rng.random() < 0.8:
                        x = x.add_bigoh(rng.randrange(1, 20))
                    f = {"sqrt": new.our_sqrt, "cuberoot": new.our_cuberoot}.get(fn)
                    args = (x,) if f else (x, n)
                    res = self._check(f or new.our_nroot, args, x, n, ra, Kb, rng)
                    count("lift_roots_p%s_%s" % (p, res))
                    if res.startswith("BAD"):
                        bad.append((res, p, name, fn, n, ra, x))
        self.assertEqual(bad[:5], [])

    @staticmethod
    def _check(f, args, x, n, ra, Kb, rng, nlifts=4):
        w, we = run(f, *args, return_all=ra)
        if we in (PrecisionError, NotImplementedError):
            return "raised"
        if we is ZeroDivisionError:
            return "zero_division" if x == 0 and n < 0 else "BAD ZeroDivisionError"
        lifts = [random_completion(x, Kb, rng) for _ in range(nlifts)]
        roots = [nth_roots_oracle(xl, n) for xl in lifts]
        count("lift_roots_checks", nlifts)
        if we is ValueError or (ra and we is None and w == []):
            return "BAD no root claimed, a lift has one" if any(roots) else "no_root"
        if we is not None:
            return "BAD %s" % we.__name__
        W = [to_larger_cap(r, Kb) for r in (w if ra else [w])]
        if x == 0:
            ok = all(any(s.valuation() >= r.precision_absolute() for r in W) for S in roots for s in S)
            return "zero" if ok else "BAD zero ball misses a root of a lift"
        for S in roots:
            if not S:
                return "BAD root of a lift that has none"
            if not all(any(congruent(r, s) for s in S) for r in W):
                return "BAD not congruent to a root of a lift"
            if ra and (len(W) != len(S) or not all(any(congruent(r, s) for r in W) for s in S)):
                return "BAD return_all incomplete"
        return "root"

    def test_solve_quadratic(self):
        """solve_quadratic with p-adic coefficients known to their precision: every root is congruent to a root of
        every lift (when the discriminant is a zero to its precision, the roots are the ball of the double root:
        lifts without roots are allowed, as for our_sqrt of an inexact zero)."""
        rng = seeded(1014)
        bad = []
        for p in (2, 3, 5, 7):
            for name, K, Kb in _lift_fields(p)[:3]:
                T = PolynomialRing(K, "t")
                pi = K.uniformizer()
                for _ in range(12 if p < 5 else 5):
                    if rng.random() < 0.7:
                        r1, r2 = (pi ** rng.randrange(-1, 4) * random_integral(K, rng, unit=True) for _ in range(2))
                        lead = pi ** rng.randrange(0, 2) * random_integral(K, rng, unit=True)
                        cs = list(lead * (T.gen() - r1) * (T.gen() - r2))
                    else:
                        cs = [pi ** rng.randrange(0, 3) * random_integral(K, rng, unit=True) for _ in range(3)]
                    if rng.random() < 0.6:
                        cap = K.precision_cap()
                        cs = [c.add_bigoh(c.valuation() + rng.randrange(1, cap + 1)) if c != 0 else c for c in cs]
                    ra = rng.random() < 0.5
                    w, we = run(new.solve_quadratic, T(cs), K, return_all=ra)
                    count("lift_solve_quadratic_p%s" % p)
                    if we in (PrecisionError, NotImplementedError):
                        continue
                    zero = cs[1] * cs[1] - 4 * cs[2] * cs[0] == 0
                    for _ in range(4):
                        a0, a1, a2 = (random_completion(c, Kb, rng) for c in cs)
                        S = [(-a1 + d) / (2 * a2) for d in nth_roots_oracle(a1 * a1 - 4 * a2 * a0, 2)]
                        count("lift_solve_quadratic_checks")
                        if we is ValueError:
                            if S:
                                bad.append(("ValueError, a lift has a root", p, name, cs))
                            continue
                        if not S:
                            if not zero:
                                bad.append(("roots claimed, a lift has none", p, name, cs, w))
                            continue
                        if not all(any(congruent(to_larger_cap(r, Kb), s) for s in S) for r in (w if ra else [w])):
                            bad.append(("not congruent", p, name, cs, w))
        self.assertEqual(bad[:5], [])


if __name__ == "__main__":
    unittest.main()
