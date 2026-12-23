"""Tests of the certified darmonpoints.padic.roots.polynomial_roots (WP 1b3, author decision 2026-12-23 00:50).

- the example of WP 1b1 (N3): x^2 - 9 over Qp(2, 12); the same checks FAIL on the legacy (old) function;
- random exact polynomials with known roots (rational roots with multiplicities and clusters, times x^2 - D whose
  roots in K come from an independent oracle at a larger cap), p = 2 and p = 3 explicit plus the other PRIMES, Q_p,
  unramified and Eisenstein fields: every digit returned is a digit of a true root (0 unsound), the list is complete
  and without repetitions, well separated roots never raise; the new roots are the legacy roots truncated (counts of
  identical / truncated);
- p-adic coefficients: random LIFT test (each coefficient lifted to exact completions at a larger cap, whose roots are
  computed there): every root returned is congruent to a root of every lift and the number of roots of every lift in
  K is the number returned; the legacy function is unsound on the same inputs;
- repeated roots, unramified / Eisenstein examples, unsupported inputs.
"""
import os
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, PolynomialRing, Qp, Qq

from darmonpoints import util as old
from darmonpoints.core.errors import PrecisionError
from darmonpoints.padic import roots as new
from darmonpoints.tests.padic._helpers import (
    PRIMES,
    congruent,
    count,
    dump_counts,
    fingerprint,
    nth_roots_oracle,
    random_completion,
    run,
    seeded,
    to_larger_cap,
)
from darmonpoints.tests.padic.test_truncated import kinds, make_field

N_EXACT = int(os.environ.get("ROOTS_N_EXACT", 400))
N_INEXACT = int(os.environ.get("ROOTS_N_INEXACT", 200))
LIFTS = 4
Rx = PolynomialRing(QQ, "x")
x = Rx.gen()


def tearDownModule():
    from darmonpoints.tests.padic import _helpers

    for k in list(_helpers.COUNTS):  # Sage integers (valuations) are not JSON-serialisable
        _helpers.COUNTS[k] = int(_helpers.COUNTS[k])
    dump_counts("test_polynomial_roots")


def unsound_roots(roots, true_roots, Kb):
    """The roots that are not congruent, to their own precision, to any of ``true_roots`` (elements of Kb)."""
    out = []
    for r in roots:
        rb = to_larger_cap(r, Kb)
        if not any(congruent(rb, s) for s in true_roots):
            out.append(r)
    return out


def matched(roots, true_roots, Kb):
    """For each returned root the indices of the true roots it is congruent to."""
    return [[j for j, s in enumerate(true_roots) if congruent(to_larger_cap(r, Kb), s)] for r in roots]


class TestX2Minus9(unittest.TestCase):
    def test_example(self):
        for K in (Qp(2, 12), Qq(ZZ(4), 12, names="a")):
            Kb = K.change(prec=60)
            true = [Kb(3), Kb(-3)]
            f = x ** 2 - 9
            leg = new.polynomial_roots_legacy(f, K)
            self.assertEqual([fingerprint(r) for r in leg], [fingerprint(r) for r in old.polynomial_roots(f, K)])
            cert = new.polynomial_roots(f, K)
            self.assertEqual(unsound_roots(cert, true, Kb), [])
            self.assertEqual(sorted(len(m) for m in matched(cert, true, Kb)), [1, 1])
            self.assertEqual(sorted(set(j for m in matched(cert, true, Kb) for j in m)), [0, 1])
            self.assertTrue(all(r.precision_absolute() == 11 for r in cert))
            if K.absolute_degree() == 1:
                # the same check fails on the legacy (old) behaviour: both roots wrong at 2^11
                self.assertEqual(len(unsound_roots(leg, true, Kb)), 2)


class TestExactRandom(unittest.TestCase):
    def test_random(self):
        rng = seeded(41001)
        stats = dict(cases=0, answered=0, raised=0, raised_separated=0, roots=0, unsound=0, incomplete=0,
                     repeated=0, identical=0, truncated=0, legacy_unsound=0, legacy_cases=0, quadratic_roots=0)
        bad = []
        for i in range(N_EXACT):
            p = (2, 3)[i % 2] if i % 3 != 2 else rng.choice(PRIMES)
            kind = rng.choice(kinds(p))
            cap = rng.choice((10, 20, 40))
            K, Kb = make_field(kind, p, cap), make_field(kind, p, 4 * cap + 10)
            e = int(K.absolute_e())
            # rational roots, some clustered, some non-integral, with multiplicities
            rats = []
            for _ in range(rng.randint(1, 4)):
                if rats and rng.random() < 0.25:
                    a = rats[-1] + QQ(p) ** rng.randint(1, cap + 3) * rng.choice((1, -1, 2))
                else:
                    a = QQ(rng.randint(-60, 60)) / rng.choice((1, 1, 1, p, 3 if p != 3 else 5))
                if a not in rats:
                    rats.append(a)
            f = Rx(rng.choice((1, 1, 2, 3, p)))
            for a in rats:
                f *= (x - a) ** rng.choice((1, 1, 1, 2))
            true = [Kb(a) for a in rats]
            if rng.random() < 0.5:
                D = ZZ(rng.choice((-1, 1))) * rng.randint(2, 40) * rng.choice((1, 1, p))
                if D.is_square() or (D in [a ** 2 for a in rats]):
                    D += 1
                f *= x ** 2 - D
                q = nth_roots_oracle(Kb(D), 2)
                stats["quadratic_roots"] += len(q)
                true += q
            # distances between distinct true roots (in units of pi of K): separated if all < cap / 2
            dist = [(s - t).valuation() for j, s in enumerate(true) for t in true[:j]]
            separated = all(d < K.precision_cap() // 2 for d in dist)
            stats["cases"] += 1
            res, err = run(new.polynomial_roots, f, K)
            if err is not None:
                self.assertIs(err, PrecisionError, (f, K))
                stats["raised"] += 1
                if separated:
                    stats["raised_separated"] += 1
                    bad.append(("raised although separated", f, kind, p, cap))
                continue
            stats["answered"] += 1
            stats["roots"] += len(res)
            u = unsound_roots(res, true, Kb)
            if u:
                stats["unsound"] += len(u)
                bad.append(("unsound", f, kind, p, cap, u))
            m = matched(res, true, Kb)
            hit = [j for mm in m for j in mm]
            if len(set(hit)) < len(true):
                stats["incomplete"] += 1
                bad.append(("incomplete", f, kind, p, cap, res, true))
            if any(len(mm) == 1 for mm in m) and len(set(j for mm in m if len(mm) == 1 for j in mm)) < sum(
                    1 for mm in m if len(mm) == 1):
                stats["repeated"] += 1
                bad.append(("repeated", f, kind, p, cap, res))
            # legacy: the new roots are the legacy ones truncated (when f is squarefree the candidates are the same)
            g = f // f.gcd(f.derivative())
            leg, lerr = run(new.polynomial_roots_legacy, f, K)
            if lerr is None:
                stats["legacy_cases"] += 1
                stats["legacy_unsound"] += len(unsound_roots(leg, true, Kb))
                if g.degree() == f.degree():
                    if len(leg) != len(res):
                        bad.append(("legacy count", f, kind, p, cap, leg, res))
                    for o_, n_ in zip(leg, res):
                        N = n_.precision_absolute()
                        if N > o_.precision_absolute() or fingerprint(o_.lift_to_precision().add_bigoh(N)) != fingerprint(n_):
                            bad.append(("not a truncation", f, kind, p, cap, o_, n_))
                        elif fingerprint(o_) == fingerprint(n_):
                            stats["identical"] += 1
                        else:
                            stats["truncated"] += 1
        for k, v in stats.items():
            count("exact_" + k, v)
        self.assertEqual(bad[:3], [])
        self.assertGreater(stats["answered"], 0)
        self.assertGreater(stats["legacy_unsound"], 0)  # the checks detect the uncertified behaviour


class TestInexactLifts(unittest.TestCase):
    """p-adic coefficients: certified for every lift, or PrecisionError."""

    def test_lifts(self):
        rng = seeded(41002)
        st = dict(cases=0, answered=0, raised=0, checks=0, unsound=0, count_mismatch=0, legacy_unsound=0,
                  legacy_checks=0)
        bad = []
        for i in range(N_INEXACT):
            p = (2, 3)[i % 2] if i % 3 != 2 else rng.choice(PRIMES)
            kind = rng.choice(kinds(p))
            cap = rng.choice((10, 20))
            K, Kb = make_field(kind, p, cap), make_field(kind, p, 4 * cap + 10)
            capK = int(K.precision_cap())
            rats = []
            for _ in range(rng.randint(1, 3)):
                a = QQ(rng.randint(-40, 40)) / rng.choice((1, 1, p))
                if a not in rats:
                    rats.append(a)
            f = Rx(1)
            for a in rats:
                f *= x - a
            if rng.random() < 0.4:
                f *= x ** 2 - ZZ(rng.choice((-1, 1)) * rng.randint(2, 30)) * rng.choice((1, p))
            T = PolynomialRing(K, "t")
            coeffs = []
            for c in f.list():
                c = K(c)
                if rng.random() < 0.8:
                    N = rng.randint(max(1, capK // 3), capK)
                    c = c.add_bigoh(max(N, int(c.valuation()) + 1) if not c.is_zero() else N)
                coeffs.append(c)
            fK = T(coeffs)
            st["cases"] += 1
            res, err = run(new.polynomial_roots, fK, K)
            leg, lerr = run(new.polynomial_roots_legacy, fK, K)
            if err is not None:
                self.assertIs(err, PrecisionError, (fK, kind))
                st["raised"] += 1
            else:
                st["answered"] += 1
            TB = PolynomialRing(Kb, "t")
            for _ in range(LIFTS):
                fl = TB([random_completion(c, Kb, rng) for c in fK.list()])
                true = [r for r, _ in fl.roots()]
                if err is None:
                    st["checks"] += len(res)
                    u = unsound_roots(res, true, Kb)
                    if u:
                        st["unsound"] += len(u)
                        bad.append(("unsound", fK, kind, p, cap, u, true))
                    if len(true) != len(res):
                        st["count_mismatch"] += 1
                        bad.append(("count", fK, kind, p, cap, res, true))
                if lerr is None:
                    st["legacy_checks"] += len(leg)
                    st["legacy_unsound"] += len(unsound_roots(leg, true, Kb))
        for k, v in st.items():
            count("inexact_" + k, v)
        self.assertEqual(bad[:3], [])
        self.assertGreater(st["answered"], 0)
        self.assertGreater(st["legacy_unsound"], 0)  # the lift check detects the uncertified behaviour


class TestIsolate(unittest.TestCase):
    """The Newton-polygon test at its boundary: g(r + y) = y^2 + p y + p^2 has two roots of valuation 1 (p = 7: both in
    Q_7), so the disc v(y) >= 1 = v(b_0) - v(b_1) contains two roots and must not be certified; y^2 + p y + p^3 has one
    root of valuation 2 and one of valuation 1, the disc v(y) >= 2 is isolated."""

    def test_boundary(self):
        from sage.all import Infinity

        K = Qp(7, 20)
        E = [Infinity] * 3
        self.assertIsNone(new._isolate([K(49), K(7), K(1)], E))
        self.assertEqual(new._isolate([K(343), K(7), K(1)], E), (2, False))
        # p-adic coefficients: an error of b_2 that can lower v(b_2) to -1 reaches the boundary (b_2 = 1/7: the roots of
        # y^2/7 + 7 y + 343 both have valuation 2); down to 0 it cannot
        self.assertIsNone(new._isolate([K(343), K(7), K(7)], [Infinity, Infinity, -1]))
        self.assertEqual(new._isolate([K(343), K(7), K(7)], [Infinity, Infinity, 0]), (2, False))
        # v(b_1) not determined by the coefficients: no certificate
        self.assertIsNone(new._isolate([K(343), K(7), K(1)], [Infinity, 1, Infinity]))
        self.assertEqual(len(new.polynomial_roots(x ** 2 + 7 * x + 49, K)), 2)


class TestExamples(unittest.TestCase):
    def _check(self, f, K, true_exact, n_expected=None):
        Kb = K.change(prec=4 * K.precision_cap() + 10) if K.absolute_e() == 1 else None
        res = new.polynomial_roots(f, K)
        if Kb is None:
            # Eisenstein: compare in K itself to the precision of each root
            for r in res:
                self.assertTrue(any((r - K(s)).is_zero() for s in true_exact), (f, r))
        else:
            self.assertEqual(unsound_roots(res, [Kb(s) for s in true_exact], Kb), [])
        self.assertEqual(len(res), len(true_exact) if n_expected is None else n_expected)
        return res

    def test_repeated(self):
        for p in (2, 3, 5):
            K = Qp(p, 15)
            self._check((x - 3) ** 2 * (x + 1), K, [3, -1])
            self._check((x - 1) ** 3 * (x - 2) * (x - QQ(1) / p) ** 2, K, [1, 2, QQ(1) / p])

    def test_unramified_and_eisenstein(self):
        Q2 = Qp(2, 15)
        L = Q2.extension(x ** 2 - 2, names="pi")
        res = new.polynomial_roots(x ** 2 - 2, L)
        self.assertEqual(len(res), 2)
        for r in res:
            self.assertTrue((r ** 2 - 2).valuation() >= r.precision_absolute() + 1)  # v(f'(r)) = v(2 r) = 3
            self.assertTrue((r + L.uniformizer()).is_zero() or (r - L.uniformizer()).is_zero())
        Q3 = Qp(3, 15)
        L3 = Q3.extension(x ** 2 - 3, names="pi")
        self.assertEqual(len(new.polynomial_roots(x ** 2 - 3, L3)), 2)
        self.assertEqual(len(new.polynomial_roots(x ** 2 - 2, L3)), 0)  # 2 is not a square in Q_3(sqrt 3)
        K4 = Qq(ZZ(4), 15, names="a")
        res = new.polynomial_roots(x ** 2 + x + 1, K4)
        self.assertEqual(len(res), 2)
        for r in res:
            self.assertTrue((r ** 2 + r + 1).is_zero())
        self.assertEqual(len(new.polynomial_roots(x ** 2 + x + 1, Qp(2, 15))), 0)
        self.assertEqual(len(new.polynomial_roots(x ** 3 - 2, Qp(5, 15))), 1)
        self.assertEqual(len(new.polynomial_roots(x ** 3 - 2, Qp(7, 15))), 0)

    def test_clusters_beyond_cap_raise(self):
        K = Qp(3, 10)
        with self.assertRaises(PrecisionError):
            new.polynomial_roots((x - 1) * (x - 1 - 3 ** 12), K)
        # a cluster resolved by the cap
        res = new.polynomial_roots((x - 1) * (x - 1 - 3 ** 4), K)
        self.assertEqual(len(res), 2)

    def test_unsupported(self):
        K = Qp(5, 10)
        from sage.all import NumberField

        F = NumberField(x ** 2 + 1, "i")
        y = PolynomialRing(F, "y").gen()
        with self.assertRaises(TypeError):
            new.polynomial_roots(y ** 2 - F.gen(), K)
        with self.assertRaises(ValueError):
            new.polynomial_roots(Rx(3), K)
        with self.assertRaises(TypeError):
            new.polynomial_roots(PolynomialRing(Qp(3, 10), "t")([1, 1]), K)
        Kq = Qq(ZZ(25), 10, names="a")
        T2 = Kq.extension(x ** 2 - 5, names="pi")
        with self.assertRaises(NotImplementedError):
            new.polynomial_roots(x ** 2 - 5, T2)
        with self.assertRaises(PrecisionError):  # leading coefficient O(5^3)
            new.polynomial_roots(PolynomialRing(K, "t")([1, 1, K(0).add_bigoh(3)]), K)


if __name__ == "__main__":
    unittest.main()
