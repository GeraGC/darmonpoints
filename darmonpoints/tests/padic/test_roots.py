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
    count,
    dump_counts,
    field,
    fingerprint,
    random_integral,
    run,
    seeded,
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
            w, we = run(new.polynomial_roots, g, K)
            count("polynomial_roots")
            if oe != we or (oe is None and fingerprint(o) != fingerprint(w)):
                bad.append(("polynomial_roots", g, K, o, w, oe, we))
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


if __name__ == "__main__":
    unittest.main()
