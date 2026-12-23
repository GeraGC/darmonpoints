"""Tests of darmonpoints.padic.truncated (WP 1b3).

Classes of tests (counts printed as PADIC-COUNT lines):
- bit for bit with the old helpers (theta_additive.log_principal / exp_small / principal_part_log,
  integrals.log_pseries, meromorphic.evalpoly, util.list_powers, util._series_revert) on inputs known to the
  precision cap, p = 2 and p = 3 explicit plus the other PRIMES, unramified and Eisenstein fields;
- inputs known to fewer digits than the cap: random LIFT tests (each inexact input is lifted to exact completions in
  the same field with a larger cap; every value returned must agree with the true value of every lift, computed
  independently by Sage at the larger cap, to its claimed precision), for the scalar functions and for every
  operation of TruncatedSeries; the old functions on the same inputs (their over-claims are counted);
- identities to the certified precision: log(exp), exp(log) (scalars and series), f(revert f) = revert f(f) = t;
- the precision rules of the bookkeeping against core.precision.Certified; flat integer buffers round trip;
- the old defects (examples) and the edge cases (inexact zeros, structural zeros, exceptions).
"""
import os
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Infinity, PolynomialRing, PowerSeriesRing, Qp, Zp

from darmonpoints import theta_additive as old_ta
from darmonpoints import util as old_util
from darmonpoints.core.errors import PrecisionError
from darmonpoints.core.precision import Certified
from darmonpoints.integrals import log_pseries as old_log_pseries
from darmonpoints.meromorphic import evalpoly as old_evalpoly
from darmonpoints.padic import truncated as new
from darmonpoints.padic.truncated import TruncatedSeries
from darmonpoints.tests.padic._helpers import (
    PRIMES,
    X,
    congruent,
    count,
    dump_counts,
    field,
    fingerprint,
    random_completion,
    random_integral,
    run,
    seeded,
    to_larger_cap,
)

N_EQ = int(os.environ.get("TRUNC_N_EQ", 1000))  # bit-for-bit inputs per function
N_LIFT = int(os.environ.get("TRUNC_N_LIFT", 300))  # inexact inputs per function in the lift tests
LIFTS = 4  # lifts per inexact input


def tearDownModule():
    from darmonpoints.tests.padic import _helpers

    for k in list(_helpers.COUNTS):  # Sage integers (valuations) are not JSON-serialisable
        _helpers.COUNTS[k] = int(_helpers.COUNTS[k])
    dump_counts("test_truncated")


# ----------------------------------------------------------------------------------------------------------------
# fields: p = 2 and p = 3 explicit (helpers.field has no B1/leg/eis2 for p = 2)


def kinds(p):
    if p == 2:
        return ("Qp", "Qq", "eis", "eis6", "eisx")
    if p == 3:
        return ("Qp", "Qq", "B1", "leg", "eis", "eis2", "eis6")
    return ("Qp", "Qq", "B1", "leg", "eis", "eis2")


def make_field(kind, p, prec):
    if kind == "eis6":  # x^2 - 6, Eisenstein at 2 and 3
        Q = Qp(p, prec)
        return Q.extension((X ** 2 - 6).change_ring(Q), names="pi")
    if kind == "eisx":  # x^2 + p x + p
        Q = Qp(p, prec)
        return Q.extension((X ** 2 + p * X + p).change_ring(Q), names="pi")
    return field(kind, p, prec)


def pick(rng, i, caps=(10, 20, 40)):
    """(p, kind, cap, K, Kb): p = 2, 3 for the first two thirds of the inputs (explicit), then the other primes; Kb
    the same field with a larger cap."""
    p = (2, 3)[i % 2] if i % 3 != 2 else rng.choice(PRIMES)
    kind = rng.choice(kinds(p))
    cap = rng.choice(caps)
    return p, kind, cap, make_field(kind, p, cap), make_field(kind, p, 4 * cap + 10)


def pe(K):
    return int(K.prime()), int(K.absolute_e())


def inexact(y, rng):
    """y known to a random absolute precision between v(y) + 1 and its own (sometimes an inexact zero)."""
    N = y.precision_absolute()
    if y.is_zero() or rng.random() < 0.1:
        lo = max(1, int(N) // 3) if N != Infinity else 1
        return y.parent()(0).add_bigoh(rng.randint(lo, max(lo, int(min(N, y.parent().precision_cap())))))
    v = int(y.valuation())
    return y.add_bigoh(rng.randint(v + 1, int(N)))


def kmin_exp(K):
    p, e = pe(K)
    return e // (p - 1) + 1


def agree(r, s):
    """r and s agree to the smaller of their precisions."""
    N = min(r.precision_absolute(), s.precision_absolute())
    return N == Infinity and r == s or (r - s).is_zero() or (r - s).valuation() >= N


# ----------------------------------------------------------------------------------------------------------------


class TestBitForBit(unittest.TestCase):
    """The new functions on inputs known to the precision cap: same digits, same precision, same exceptions."""

    def _cmp(self, name, fo, fn, *args):
        o, oe = run(fo, *args)
        w, we = run(fn, *args)
        count("bitforbit_" + name)
        if oe is not None or we is not None:
            return [] if oe == we else [(name, args, o, w, oe, we)]
        return [] if fingerprint(o) == fingerprint(w) else [(name, args, o, w)]

    def test_log_principal(self):
        rng = seeded(31001)
        bad = []
        for i in range(N_EQ):
            p, kind, cap, K, _ = pick(rng, i)
            u = 1 + K.uniformizer() ** rng.randint(1, 3) * random_integral(K, rng)
            prec = None if rng.random() < 0.7 else rng.randint(1, cap)
            bad += self._cmp("log_principal", old_ta.log_principal, new.log_principal, u, prec)
        self.assertEqual(bad[:3], [])

    def test_exp_small(self):
        rng = seeded(31002)
        bad = []
        for i in range(N_EQ):
            p, kind, cap, K, _ = pick(rng, i)
            s = K.uniformizer() ** (kmin_exp(K) + rng.randint(0, 2)) * random_integral(K, rng)
            prec = None if rng.random() < 0.7 else rng.randint(1, 2 * cap)
            bad += self._cmp("exp_small", old_ta.exp_small, new.exp_small, s, prec)
        self.assertEqual(bad[:3], [])

    def test_principal_part_log(self):
        rng = seeded(31003)
        bad = []
        for i in range(N_EQ):
            p, kind, cap, K, _ = pick(rng, i)
            w = random_integral(K, rng, unit=True)
            q = K.residue_field().cardinality()
            bad += self._cmp("principal_part_log", old_ta.principal_part_log, new.principal_part_log, w, q)
        self.assertEqual(bad[:3], [])

    def test_log_series(self):
        rng = seeded(31004)
        bad = []
        for i in range(N_EQ // 2):
            p, kind, cap, K, _ = pick(rng, i)
            x = K.uniformizer() ** rng.randint(1, 3) * random_integral(K, rng)
            prec = rng.randint(1, 12)
            o, oe = run(old_log_pseries, PolynomialRing(K, "r"), x, prec)
            w, we = run(new.log_series, x, prec)
            count("bitforbit_log_series")
            if oe is not None or we is not None:
                if oe != we:
                    bad.append((x, prec, oe, we))
                continue
            ol = o.list() + [K(0)] * (prec + 1 - len(o.list()))
            wl = w.coefficients()
            if w.prec() != prec + 1 or not (wl[0] == 0 and w.precisions()[0] == Infinity):
                bad.append(("constant/prec", x, prec, w))
            if [fingerprint(c) for c in ol[1:]] != [fingerprint(c) for c in wl[1:]]:
                bad.append((x, prec, ol, wl))
        self.assertEqual(bad[:3], [])

    def test_evalpoly(self):
        rng = seeded(31005)
        bad = []
        n_exc = 0
        for i in range(N_EQ):
            p, kind, cap, K, _ = pick(rng, i)
            poly = [random_integral(K, rng) * K.uniformizer() ** rng.randint(-2, 2) for _ in range(rng.randint(1, 8))]
            poly = [inexact(a, rng) if rng.random() < 0.3 else a for a in poly]
            x = K.uniformizer() ** rng.randint(-1, 3) * random_integral(K, rng)
            if rng.random() < 0.3:
                x = inexact(x, rng)
            prec = None if rng.random() < 0.6 else rng.randint(0, 9)
            o, oe = run(old_evalpoly, poly, x, prec)
            w, we = run(new.evalpoly, poly, x, prec)
            count("bitforbit_evalpoly")
            if oe is AssertionError and we is ValueError:  # documented: typed exception for v(x) < 0
                n_exc += 1
                continue
            if oe != we or (oe is None and fingerprint(o) != fingerprint(w)):
                bad.append((poly, x, prec, o, w, oe, we))
        count("evalpoly_assert_to_ValueError", n_exc)
        self.assertGreater(n_exc, 0)
        self.assertEqual(bad[:3], [])

    def test_list_powers(self):
        rng = seeded(31006)
        bad = []
        for i in range(N_EQ // 2):
            p, kind, cap, K, _ = pick(rng, i)
            x = K.uniformizer() ** rng.randint(-1, 3) * random_integral(K, rng)
            if rng.random() < 0.3:
                x = inexact(x, rng)
            bad += self._cmp("list_powers", old_util.list_powers, new.list_powers, x, rng.randint(0, 10))
        self.assertIsNone(new.list_powers(None, 3))
        self.assertEqual(bad[:3], [])

    def test_series_revert_sage(self):
        rng = seeded(31007)
        bad = []
        for i in range(N_EQ // 4):
            n = rng.randint(2, 12)
            R = PowerSeriesRing(QQ, "q")
            q = R.gen()
            f = (q * rng.choice((1, 2, -3, QQ(1) / 5))
                 + sum(QQ(rng.randint(-9, 9)) / rng.randint(1, 4) * q ** k for k in range(2, n))).add_bigoh(n)
            bad += self._cmp("series_revert_QQ", old_util._series_revert, new.series_revert, f)
            # (Sage's reverse is slow over unramified extensions: > 10 s for 12 terms at cap 40)
            p, kind, cap, K, _ = pick(rng, i, caps=(10, 20))
            m = min(n, 6)
            RK = PowerSeriesRing(K, "t")
            g = RK([0, random_integral(K, rng, unit=True)] + [random_integral(K, rng) for _ in range(m - 2)]).add_bigoh(m)
            bad += self._cmp("series_revert_padic", old_util._series_revert, new.series_revert, g)
        self.assertEqual(bad[:3], [])

    def test_zp_rings(self):
        """Zp: same as the old functions where they work (kmax < p); where they raised (1/p not in Zp), the new ones
        compute in Qp and return the value in Zp (checked against Qp)."""
        rng = seeded(31008)
        bad, n_old_raised = [], 0
        for i in range(N_EQ // 4):
            p = (2, 3, 5, 7)[i % 4]
            cap = rng.choice((5, 10, 20))
            Z, Q = Zp(p, cap), Qp(p, cap)
            u = 1 + p * Z(rng.randrange(p ** cap))
            o, oe = run(old_ta.log_principal, u)
            w, we = run(new.log_principal, u)
            count("zp_log_principal")
            if we is not None or w.parent() is not Z or fingerprint(Q(w)) != fingerprint(new.log_principal(Q(u))):
                bad.append((u, w, we))
            if oe is None:
                if fingerprint(o) != fingerprint(w):
                    bad.append((u, o, w))
            else:
                n_old_raised += 1
        count("zp_old_raised", n_old_raised)
        self.assertEqual(bad[:3], [])


# ----------------------------------------------------------------------------------------------------------------
# Lift tests


def _sage_log(z):
    return z.log()


def _sage_exp(z):
    return z.exp()


class _LiftCounter:
    def __init__(self, name):
        self.name, self.checks, self.unsound, self.unchecked, self.answered, self.raised = name, 0, 0, 0, 0, 0
        self.examples = []

    def check(self, r, s, Kb, info):
        """r: value returned (small cap), s: true value at the lift (large cap)."""
        rb = to_larger_cap(r, Kb)
        N = rb.precision_absolute()
        if N != Infinity and s.precision_absolute() < N:
            self.unchecked += 1
            return
        self.checks += 1
        if not congruent(rb, s):
            self.unsound += 1
            if len(self.examples) < 3:
                self.examples.append((info, r, s))

    def done(self, tc):
        count("lift_%s_inputs_answered" % self.name, self.answered)
        count("lift_%s_inputs_raised" % self.name, self.raised)
        count("lift_%s_checks" % self.name, self.checks)
        count("lift_%s_unsound" % self.name, self.unsound)
        count("lift_%s_unchecked" % self.name, self.unchecked)
        tc.assertEqual((self.unsound, self.examples), (0, []))
        tc.assertGreater(self.checks, 0)


class TestScalarLifts(unittest.TestCase):
    def test_log_principal(self):
        rng = seeded(32001)
        C = _LiftCounter("log_principal")
        old_bad = 0
        for i in range(N_LIFT):
            p, kind, cap, K, Kb = pick(rng, i)
            u = 1 + K.uniformizer() ** rng.randint(1, 3) * random_integral(K, rng)
            u = inexact(u - 1, rng) + 1 if rng.random() < 0.5 else inexact(u, rng)
            # explicit precisions too, some beyond the precision of u (boundary: the bound must still apply)
            prec = None if rng.random() < 0.5 else rng.randint(1, int(K.precision_cap()) + 5)
            w, we = run(new.log_principal, u, prec)
            o, oe = run(old_ta.log_principal, u, prec)
            if we is not None:
                self.assertIn(we, (PrecisionError, ValueError))
                C.raised += 1
                continue
            C.answered += 1
            for _ in range(LIFTS):
                ul = random_completion(u, Kb, rng)
                if (ul - 1).valuation() <= 0:
                    continue
                s = _sage_log(ul)
                C.check(w, s, Kb, (kind, p, cap, u))
                if oe is None and not congruent(to_larger_cap(o, Kb), s):
                    old_bad += 1
        count("lift_log_principal_old_unsound_checks", old_bad)
        C.done(self)

    def test_exp_small(self):
        rng = seeded(32002)
        C = _LiftCounter("exp_small")
        old_bad = 0
        for i in range(N_LIFT):
            p, kind, cap, K, Kb = pick(rng, i)
            # valuations around the boundary e/(p-1) (some inputs outside the domain)
            s = K.uniformizer() ** max(1, kmin_exp(K) + rng.randint(-1, 2)) * random_integral(K, rng)
            s = inexact(s, rng)
            prec = None if rng.random() < 0.5 else rng.randint(1, int(K.precision_cap()) + 5)
            w, we = run(new.exp_small, s, prec)
            o, oe = run(old_ta.exp_small, s, prec)
            if we is not None:
                self.assertIn(we, (PrecisionError, ValueError))
                C.raised += 1
                continue
            C.answered += 1
            for _ in range(LIFTS):
                sl = random_completion(s, Kb, rng)
                t = _sage_exp(sl)
                C.check(w, t, Kb, (kind, p, cap, s))
                if oe is None and not congruent(to_larger_cap(o, Kb), t):
                    old_bad += 1
        count("lift_exp_small_old_unsound_checks", old_bad)
        C.done(self)

    def test_principal_part_log(self):
        rng = seeded(32003)
        C = _LiftCounter("principal_part_log")
        for i in range(N_LIFT):
            p, kind, cap, K, Kb = pick(rng, i)
            w = inexact(random_integral(K, rng, unit=True), rng)
            q = K.residue_field().cardinality()
            r, re = run(new.principal_part_log, w, q)
            if re is not None:
                self.assertIn(re, (PrecisionError, ValueError))
                C.raised += 1
                continue
            C.answered += 1
            for _ in range(LIFTS):
                wl = random_completion(w, Kb, rng)
                C.check(r, _sage_log(wl ** (q - 1)) / (q - 1), Kb, (kind, p, cap, w))
        C.done(self)

    def test_log_series(self):
        rng = seeded(32004)
        C = _LiftCounter("log_series")
        for i in range(N_LIFT):
            p, kind, cap, K, Kb = pick(rng, i)
            x = inexact(K.uniformizer() ** rng.randint(1, 3) * random_integral(K, rng), rng)
            prec = rng.randint(1, 8)
            f, fe = run(new.log_series, x, prec)
            if fe is not None:
                self.assertIs(fe, ValueError)
                C.raised += 1
                continue
            C.answered += 1
            for _ in range(LIFTS):
                xl = random_completion(x, Kb, rng)
                for m in range(1, prec + 1):
                    C.check(f[m], -(xl ** m) / m, Kb, (kind, p, cap, x, m))
        C.done(self)


# ----------------------------------------------------------------------------------------------------------------
# TruncatedSeries


ORIG = {}  # id(series) -> the coefficients given to the constructor (the lift tests lift these, not the series' claims)


def random_series(K, rng, n, const="any", lin=None, inexact_rate=0.4, zero_rate=0.1, low=-1):
    """A random TruncatedSeries over K with n coefficients: some inexact, some structural zeros. ``const``: 'any',
    'unit', 'principal', 'zero' (structural), 'small' (in the domain of exp); ``lin``: 'unit' for a unit a_1."""
    p, e = pe(K)
    pi = K.uniformizer()
    coeffs = []
    for k in range(n):
        if k == 0 and const != "any":
            if const == "zero":
                coeffs.append(K(0))
                continue
            if const == "unit":
                a = random_integral(K, rng, unit=True)
            elif const == "principal":
                a = 1 + pi ** rng.randint(1, 3) * random_integral(K, rng)
            elif const == "principal_small":  # v(a - 1) > e/(p-1): log is injective there
                a = 1 + pi ** (kmin_exp(K) + rng.randint(0, 1)) * random_integral(K, rng)
            else:  # small
                a = pi ** (kmin_exp(K) + rng.randint(0, 2)) * random_integral(K, rng)
        elif k == 1 and lin == "unit":
            a = random_integral(K, rng, unit=True)
        elif rng.random() < zero_rate:
            coeffs.append(K(0))
            continue
        else:
            a = random_integral(K, rng) * pi ** rng.randint(low, 2)
        if rng.random() < inexact_rate:
            if const in ("principal", "principal_small") and k == 0:
                a = inexact(a - 1, rng) + 1
            else:
                a = inexact(a, rng)
        coeffs.append(a)
    f = TruncatedSeries(K, coeffs, n)
    ORIG[id(f)] = (f, coeffs)  # (keeps f alive: ids are not reused)
    return f


def lift_series(f, Kb, rng, R):
    """A Sage power series over Kb: an exact completion of each coefficient given to the constructor (exact zeros stay
    zero; an inexact zero O(pi^N) is lifted like any inexact element), + O(t^n). For a series not built by
    random_series, its own coefficients."""
    if id(f) in ORIG and ORIG[id(f)][0] is f:
        orig = ORIG[id(f)][1]
        cs = [Kb(0) if K_exact_zero(c) else random_completion(c, Kb, rng) for c in orig]
    else:
        cs = [Kb(0) if A == Infinity else random_completion(c, Kb, rng) for c, A in zip(f.coefficients(), f.precisions())]
    return R(cs).add_bigoh(f.prec())


def K_exact_zero(c):
    return c.is_zero() and c.precision_absolute() == Infinity


def newton_revert(f):
    """The compositional inverse of the Sage power series f (f(0) = 0), by Newton's iteration g <- g - (f(g) - t)/f'(g)
    on Sage power series (independent of TruncatedSeries.revert; Sage's own reverse is slow over unramified fields)."""
    R = f.parent()
    t, n = R.gen(), f.prec()
    g = (t / f[1]).add_bigoh(min(2, n))
    m = 2
    while m < n:
        m = min(2 * m, n)
        g = R(g.polynomial()).add_bigoh(m)
        g = g - (f(g) - t) / f.derivative()(g)
    return g


def check_series(C, res, oracle, Kb, info):
    """Every coefficient of the TruncatedSeries ``res`` against the Sage series ``oracle`` (a lift's true value)."""
    for k, (c, A) in enumerate(zip(res.coefficients(), res.precisions())):
        s = oracle[k]
        if A == Infinity:
            C.checks += 1
            if not s.is_zero():
                C.unsound += 1
                if len(C.examples) < 3:
                    C.examples.append((info, k, "structural zero", s))
            continue
        C.check(c, s, Kb, info + (k,))


class TestSeriesLifts(unittest.TestCase):
    """Each operation on random series (inexact coefficients, structural zeros, p = 2 and 3 explicit), against Sage's
    power series arithmetic on lifts of the coefficients at a larger cap."""

    def _run(self, name, make, op, oracle, seed):
        rng = seeded(seed)
        C = _LiftCounter("series_" + name)
        for i in range(N_LIFT):
            p, kind, cap, K, Kb = pick(rng, i, caps=(10, 20))
            args = make(K, rng)
            res, err = run(op, *args)
            if err is not None:
                self.assertIn(err, (PrecisionError, ValueError, ZeroDivisionError), (name, args))
                C.raised += 1
                continue
            C.answered += 1
            R = PowerSeriesRing(Kb, "t")
            for _ in range(LIFTS):
                lifted = [lift_series(a, Kb, rng, R) if isinstance(a, TruncatedSeries)
                          else random_completion(a, Kb, rng) for a in args]
                truth, terr = run(oracle, *lifted)
                if terr is not None:
                    C.unchecked += 1
                    continue
                if isinstance(res, TruncatedSeries):
                    check_series(C, res, truth, Kb, (kind, p, cap))
                else:
                    C.check(res, truth, Kb, (kind, p, cap))
        C.done(self)

    def test_mul(self):
        mk = lambda K, rng: (random_series(K, rng, rng.randint(1, 7)), random_series(K, rng, rng.randint(1, 7)))
        self._run("mul", mk, lambda f, g: f * g, lambda f, g: f * g, 33001)

    def test_add_scalar(self):
        def mk(K, rng):
            return (random_series(K, rng, rng.randint(1, 6)), random_series(K, rng, rng.randint(1, 6)),
                    inexact(random_integral(K, rng) * K.uniformizer() ** rng.randint(-1, 2), rng))
        self._run("add_scalar", mk, lambda f, g, c: f + g * c, lambda f, g, c: f + g * c, 33002)

    def test_inverse(self):
        mk = lambda K, rng: (random_series(K, rng, rng.randint(1, 7), const="unit" if rng.random() < 0.7 else "any"),)
        self._run("inverse", mk, lambda f: f.inverse(), lambda f: ~f, 33003)

    def test_derivative_integral(self):
        mk = lambda K, rng: (random_series(K, rng, rng.randint(1, 8)),)
        self._run("derivative", mk, lambda f: f.derivative(), lambda f: f.derivative(), 33004)
        self._run("integral", mk, lambda f: f.integral(), lambda f: f.integral(), 33005)

    def test_log(self):
        mk = lambda K, rng: (random_series(K, rng, rng.randint(1, 7), const="principal"),)

        def oracle(f):
            f0 = f[0]
            return (f / f0).log() + f0.log()

        self._run("log", mk, lambda f: f.log(), oracle, 33006)

    def test_dlog(self):
        mk = lambda K, rng: (random_series(K, rng, rng.randint(1, 7), const="unit"),)
        self._run("dlog", mk, lambda f: f.dlog(), lambda f: f.derivative() / f, 33007)

    def test_exp(self):
        mk = lambda K, rng: (random_series(K, rng, rng.randint(1, 7), const=rng.choice(("zero", "small"))),)

        def oracle(f):
            f0 = f[0]
            return (f - f0).exp() * (f0.exp() if f0 != 0 else 1)

        self._run("exp", mk, lambda f: f.exp(), oracle, 33008)

    def test_compose(self):
        mk = lambda K, rng: (random_series(K, rng, rng.randint(1, 6)), random_series(K, rng, rng.randint(1, 6), const="zero"))
        self._run("compose", mk, lambda f, g: f.compose(g), lambda f, g: f(g), 33009)

    def test_revert(self):
        mk = lambda K, rng: (random_series(K, rng, rng.randint(2, 7), const="zero",
                                           lin="unit" if rng.random() < 0.6 else None),)
        self._run("revert", mk, lambda f: f.revert(), newton_revert, 33010)

    def test_evaluate(self):
        def mk(K, rng):
            x = random_integral(K, rng) * K.uniformizer() ** rng.randint(0, 2)
            return (random_series(K, rng, rng.randint(1, 7)), inexact(x, rng) if rng.random() < 0.6 else x)

        def oracle(f, x):
            return f.polynomial()(x)

        self._run("evaluate", mk, lambda f, x: f(x), oracle, 33011)

    def test_evaluate_tail(self):
        """With tail=c the value of the whole series: the lifts get random tails with coefficients of valuation >= c."""
        rng = seeded(33012)
        C = _LiftCounter("series_evaluate_tail")
        for i in range(N_LIFT):
            p, kind, cap, K, Kb = pick(rng, i, caps=(10, 20))
            f = random_series(K, rng, rng.randint(1, 6))
            x = K.uniformizer() ** rng.randint(1, 2) * random_integral(K, rng)
            x = inexact(x, rng) if rng.random() < 0.5 else x
            c = rng.randint(-1, 2)
            r = f(x, tail=c)
            C.answered += 1
            R = PowerSeriesRing(Kb, "t")
            for _ in range(LIFTS):
                fl = lift_series(f, Kb, rng, R).polynomial()
                xl = random_completion(x, Kb, rng)
                # the tail: 60 more coefficients of valuation >= c (negligible beyond them at these precisions)
                tail = sum(Kb.uniformizer() ** c * random_integral(Kb, rng) * xl ** k for k in range(f.prec(), f.prec() + 60))
                C.check(r, fl(xl) + tail, Kb, (kind, p, cap, c))
        C.done(self)


# ----------------------------------------------------------------------------------------------------------------


class TestIdentities(unittest.TestCase):
    """Identities to the certified precision: the computed difference vanishes modulo its certified precision, and that
    precision is not vacuous (recorded; for inputs known to the cap it is at least cap - LOSS)."""

    def test_scalar(self):
        rng = seeded(34001)
        n = worst = 0
        for i in range(N_EQ):
            p, kind, cap, K, _ = pick(rng, i)
            pi = K.uniformizer()
            s = pi ** (kmin_exp(K) + rng.randint(0, 2)) * random_integral(K, rng)
            if rng.random() < 0.3:
                s = inexact(s, rng)
            L = new.log_principal(new.exp_small(s))
            d = L - s
            self.assertTrue(d.is_zero(), (kind, p, s, L))
            u = new.exp_small(s)  # u - 1 has valuation > e/(p-1): exp(log u) = u
            E = new.exp_small(new.log_principal(u))
            self.assertTrue((E - u).is_zero(), (kind, p, u, E))
            if s.precision_relative() >= K.precision_cap():
                worst = max(worst, K.precision_cap() - d.precision_absolute())
            n += 1
        count("identity_scalar_log_exp", n)
        count("identity_scalar_max_loss_full_precision", int(worst))

    def _series_identity(self, name, make, ident, seed, full=False):
        rng = seeded(seed)
        n = 0
        losses = []
        for i in range(N_LIFT):
            p, kind, cap, K, _ = pick(rng, i, caps=(10, 20))
            f = make(K, rng, full)
            res, err = run(ident, f)
            if err is not None:
                self.assertIn(err, (PrecisionError, ValueError), (name, f))
                continue
            for k, (c, A) in enumerate(zip(res.coefficients(), res.precisions())):
                self.assertTrue(c.is_zero(), (name, kind, p, k, f, res))
                if A != Infinity:
                    # expected loss of the divisions: e v_p(k!) in exp, e v_p(k) in log (k < n), twice, + 4
                    pp, ee = pe(K)
                    nn = f.prec()
                    vb = ee * (ZZ(nn - 1).factorial().valuation(pp) + (int(ZZ(nn - 1).exact_log(pp)) if nn > 1 else 0))
                    losses.append((int(K.precision_cap() - A), int(K.precision_cap()), 2 * vb + 4))
            n += 1
        count("identity_series_%s" % name, n)
        if losses:
            count("identity_series_%s_max_loss" % name, max(l for l, _, _ in losses))
            count("identity_series_%s_max_loss_minus_division_bound" % name, max(l - b for l, _, b in losses))
        return losses

    def _mk(self, const, lin=None):
        def mk(K, rng, full):
            # full: inputs known to the cap with integral coefficients (coefficients of negative valuation make the
            # intermediate terms of log/exp very negative, whose absolute precision is then far below the cap)
            return random_series(K, rng, rng.randint(2, 7), const=const, lin=lin, inexact_rate=0.0 if full else 0.4,
                                 zero_rate=0.1, low=0 if full else -1)
        return mk

    def test_exp_log(self):
        def ident(f):
            return f.log().exp() - f
        # exp(log u) = u needs v(u - 1) > e/(p-1) (otherwise exp(log u) = u zeta, e.g. zeta_3 in Q_3(sqrt 6))
        self._series_identity("exp_log", self._mk("principal_small"), ident, 34002)
        losses = self._series_identity("exp_log_full", self._mk("principal_small"), ident, 34003, full=True)
        self.assertLessEqual(max(l - b for l, _, b in losses), 0)  # the certified precision is not vacuous

    def test_log_exp(self):
        def ident(f):
            return f.exp().log() - f
        self._series_identity("log_exp", self._mk("zero"), ident, 34004)
        losses = self._series_identity("log_exp_full", self._mk("zero"), ident, 34005, full=True)
        self.assertLessEqual(max(l - b for l, _, b in losses), 0)  # the certified precision is not vacuous

    def test_revert(self):
        def t_series(f):
            K = f.base_ring()
            return TruncatedSeries(K, [0, 1], f.prec())

        def ident1(f):
            return f.compose(f.revert()) - t_series(f)

        def ident2(f):
            return f.revert().compose(f) - t_series(f)

        for nm, ident, seed in (("revert_left", ident1, 34006), ("revert_right", ident2, 34007)):
            self._series_identity(nm, self._mk("zero", lin="unit"), ident, seed)
            losses = self._series_identity(nm + "_full", self._mk("zero", lin="unit"), ident, seed + 10, full=True)
            self.assertLessEqual(max(l for l, _, _ in losses), 6)


class TestBookkeeping(unittest.TestCase):
    def test_rules_match_certified(self):
        """The product and sum rules of the series bookkeeping are those of core.precision.Certified (inexact zeros
        included)."""
        rng = seeded(35001)
        bad = 0
        for i in range(N_EQ):
            p, kind, cap, K, _ = pick(rng, i)
            a = inexact(random_integral(K, rng) * K.uniformizer() ** rng.randint(-1, 2), rng)
            b = inexact(random_integral(K, rng) * K.uniformizer() ** rng.randint(-1, 2), rng)
            A, B = a.precision_absolute(), b.precision_absolute()
            ar, Ar = new._fix(a, A)
            br, Br = new._fix(b, B)
            pr, P = new._dot(K, [(ar, Ar, new._val(ar, Ar), br, Br, new._val(br, Br))])
            cp = Certified(a) * Certified(b)
            sr, S = new._fix(ar + br, min(Ar, Br))
            cs = Certified(a) + Certified(b)
            count("bookkeeping_vs_certified")
            # Certified caps an exact-zero representative at the precision cap; the bookkeeping keeps the bound
            # (sound: every lift of a product of two inexact zeros O(pi^A), O(pi^B) is O(pi^(A+B)))
            beyond_cap = pr.is_zero() and cp.prec == K.precision_cap() and P > cp.prec
            if beyond_cap:
                count("bookkeeping_zero_product_beyond_cap")
                va = Ar if a.is_zero() else int(a.valuation())
                vb = Br if b.is_zero() else int(b.valuation())
                self.assertEqual(P, min(va + Br, vb + Ar, Ar + Br))
            if (P != cp.prec and not beyond_cap) or S != cs.prec or not (
                    pr.add_bigoh(min(P, cp.prec)) - cp.element()).is_zero() or not (sr.add_bigoh(S) - cs.element()).is_zero():
                bad += 1
        self.assertEqual(bad, 0)

    def test_flat_round_trip(self):
        rng = seeded(35002)
        n = 0
        for i in range(N_LIFT):
            p, kind, cap, K, _ = pick(rng, i)
            f = random_series(K, rng, rng.randint(1, 6))
            vals = [v for v, A in zip(f.valuations(), f.precisions()) if A != Infinity]
            sh = min([0] + vals)
            N = max([A - sh for A in f.precisions() if A != Infinity] + [1])
            buf, shift = f.to_flat(N)
            self.assertEqual(shift, sh)
            self.assertTrue(all(isinstance(c, type(ZZ(1))) for c in buf))
            g = TruncatedSeries.from_flat(K, buf, N, shift, precisions=f.precisions(), n=f.prec())
            for a, b, A, B in zip(f.coefficients(), g.coefficients(), f.precisions(), g.precisions()):
                if A == Infinity:
                    self.assertTrue(b.is_zero())
                    continue
                self.assertEqual(A, B)
                self.assertTrue((a - b).is_zero(), (kind, p, f, g))
            n += 1
        count("flat_round_trip", n)


class TestOldDefectsAndEdges(unittest.TestCase):
    def test_log_one_plus_O_pi(self):
        """Q_2(sqrt 2), u = 1 + O(pi): the bound min_j (p^j A - e j) = 0 is sound but not tight here: the two terms of
        valuation 0 of log(1 + pi w), -(pi w)^2/2 and -(pi w)^4/4, cancel modulo pi (residue field F_2), so the old
        claim O(pi) is correct; the new function claims O(pi^0) (documented). A < 1 raises."""
        Q = Qp(2, 10)
        L = Q.extension((X ** 2 - 2).change_ring(Q), names="pi")
        u = L(1).add_bigoh(1)
        self.assertEqual(old_ta.log_principal(u).precision_absolute(), 1)
        self.assertEqual(new.log_principal(u).precision_absolute(), 0)
        self.assertEqual(new.log_bound(2, 2, 1), 0)
        rng = seeded(36001)
        Lb = make_field("eis", 2, 40)
        for _ in range(50):
            ul = random_completion(u, Lb, rng)
            self.assertGreaterEqual(ul.log().valuation(), 1)
        with self.assertRaises(PrecisionError):
            new.log_principal(L(1).add_bigoh(0))

    def test_exp_inexact_zero_boundary(self):
        """exp(O(2)) over Q_2: some lifts (v = 1) are outside the disc of convergence; old: 1 + O(2)."""
        K = Qp(2, 10)
        self.assertEqual(old_ta.exp_small(K(0).add_bigoh(1)), K(1).add_bigoh(1))
        with self.assertRaises(PrecisionError):
            new.exp_small(K(0).add_bigoh(1))
        self.assertEqual(new.exp_small(K(0).add_bigoh(2)).precision_absolute(), 2)
        with self.assertRaises(ValueError):
            new.exp_small(K(2))
        # explicit prec beyond the precision of an inexact zero: the old function claimed it
        self.assertEqual(old_ta.exp_small(K(0).add_bigoh(3), prec=8).precision_absolute(), 8)
        self.assertEqual(new.exp_small(K(0).add_bigoh(3), prec=8).precision_absolute(), 3)
        L = Qp(3, 10).extension((X ** 2 - 3).change_ring(Qp(3, 10)), names="pi")  # e = 2, p = 3: needs v > 1
        with self.assertRaises(PrecisionError):
            new.exp_small(L(0).add_bigoh(1))
        self.assertEqual(new.exp_small(L(0).add_bigoh(2)).precision_absolute(), 2)

    def test_series_edges(self):
        K = Qp(5, 10)
        with self.assertRaises(TypeError):
            TruncatedSeries(Zp(5, 10), [1])
        with self.assertRaises(PrecisionError):
            TruncatedSeries(K, [K(1).add_bigoh(2)], precisions=[3])
        with self.assertRaises(ZeroDivisionError):
            TruncatedSeries(K, [0, 1]).inverse()
        with self.assertRaises(PrecisionError):
            TruncatedSeries(K, [K(0).add_bigoh(3), 1]).inverse()
        with self.assertRaises(PrecisionError):
            TruncatedSeries(K, [K(0).add_bigoh(3), 1]).revert()
        with self.assertRaises(ValueError):
            TruncatedSeries(K, [K(5), 1]).revert()
        with self.assertRaises(ValueError):
            TruncatedSeries(K, [0, 0, 1]).revert()
        with self.assertRaises(PrecisionError):
            TruncatedSeries(K, [0, K(0).add_bigoh(4), 1]).revert()
        with self.assertRaises(ValueError):
            TruncatedSeries(K, [2, 1]).log()
        with self.assertRaises(ValueError):
            TruncatedSeries(K, [1, 1]).exp()
        with self.assertRaises(ValueError):
            TruncatedSeries(K, [1, 1]).compose(TruncatedSeries(K, [1, 1]))
        with self.assertRaises(ValueError):
            TruncatedSeries(K, [1, 1])(K(1) / 5)
        # t-adic bookkeeping: t * f is known one degree further; an inexact zero is not structural
        f = TruncatedSeries(K, [1, 2, 3], 3)
        self.assertEqual((TruncatedSeries(K, [0, 1], 5) * f).prec(), 4)  # (t + O(t^5)) f
        self.assertEqual((TruncatedSeries(K, [0, 1], 2) * f).prec(), 2)  # (t + O(t^2)) f
        self.assertEqual((TruncatedSeries(K, [K(0).add_bigoh(5), 1], 5) * f).prec(), 3)
        # an inexact zero coefficient times anything is O(pi^(A + v))
        g = TruncatedSeries(K, [K(0).add_bigoh(3)], 1) * TruncatedSeries(K, [K(25)], 1)
        self.assertEqual(g.precisions(), [5])
        # empty series
        self.assertEqual(TruncatedSeries(K, [], 0).log().prec(), 0)
        self.assertEqual(TruncatedSeries(K, [], 0)(K(5)), 0)
        self.assertEqual(TruncatedSeries(K, [], 0)(K(5), tail=2).precision_absolute(), 2)

    def test_principal_part_log_errors(self):
        K = Qp(5, 10)
        for w in (K(5), K(0).add_bigoh(3), K(1) / 5):
            with self.assertRaises(ValueError):
                new.principal_part_log(w, 5)
        with self.assertRaises(ValueError):
            new.principal_part_log(K(2), 1)
        # p | q - 1 (not a residue cardinality): w^(q-1) is known to power_bound, not to the precision of w
        w = K(6).add_bigoh(3)
        self.assertEqual(new.power_bound(5, 1, 25, 3), 5)
        r = new.principal_part_log(w, 26)  # = log(w), known to 3
        self.assertEqual(r.precision_absolute(), 3)
        self.assertTrue((r - new.log_principal(w)).is_zero())



# ----------------------------------------------------------------------------------------------------------------
# Ramified fields with e >= 3 (review fix: the fields above have e <= 2, where log_bound's loop runs at most once at
# the boundary; a log_bound that stops early was unsound for p = 3, e = 3 and survived the tests above)

RAM_POLYS = (  # (p, Eisenstein polynomial): e = 3, 4, 5 with p = 2, 3, 5; p = 3, e = 3 (x^3 - 3) is the reported case
    (3, X ** 3 - 3),
    (3, X ** 3 + 3 * X + 3),
    (3, X ** 4 - 3),
    (2, X ** 3 - 2),
    (2, X ** 4 - 2),
    (2, X ** 3 + 2 * X + 2),
    (5, X ** 5 - 5),
)


def ram_field(i, prec):
    p, P = RAM_POLYS[i]
    Q = Qp(p, prec)
    return Q.extension(P.change_ring(Q), names="pi")


def pick_ram(rng, i, caps=(10, 20)):
    """(p, kind, cap, K, Kb) over the fields RAM_POLYS: x^3 - 3 for every third input, the others at random."""
    j = 0 if i % 3 == 0 else rng.randrange(len(RAM_POLYS))
    cap = rng.choice(caps)
    return RAM_POLYS[j][0], "ram%d" % j, cap, ram_field(j, cap), ram_field(j, 4 * cap + 10)


def log_bound_brute(p, e, r):
    """min_{0 <= j <= 40} (p^j r - e j): the definition of log_bound, without its stopping rule."""
    return min(p ** j * r - e * j for j in range(41))


class TestRamifiedLifts(unittest.TestCase):
    """The lift tests of log_principal, exp_small, principal_part_log, log_series and of the series log and exp over
    Eisenstein fields with e = 3, 4, 5 (p = 2, 3, 5), and log_bound against its definition."""

    def test_log_bound_brute_force(self):
        n = 0
        for p in (2, 3, 5, 7, 11, 13):
            for e in range(1, 25):
                for r in range(1, 30):
                    self.assertEqual(new.log_bound(p, e, r), log_bound_brute(p, e, r), (p, e, r))
                    n += 1
        count("ram_log_bound_brute_force", n)

    def test_log_one_plus_O_pi_r(self):
        """log(1 + O(pi^r)) for small r in each field: every lift is congruent to 0 to the claimed precision, which is
        log_bound(p, e, r) (= 0 for p = 3, e = 3, r = 1: the term -z^3/3 has valuation 3 - 3 = 0)."""
        rng = seeded(37001)
        C = _LiftCounter("ram_log_one_plus_O_pi_r")
        for j in range(len(RAM_POLYS)):
            K, Kb = ram_field(j, 20), ram_field(j, 90)
            p, e = pe(K)
            for r in range(1, 2 * e + 1):
                u = K(1).add_bigoh(r)
                w = new.log_principal(u)
                self.assertEqual(w.precision_absolute(), log_bound_brute(p, e, r), (j, r))
                C.answered += 1
                for _ in range(2 * LIFTS):
                    C.check(w, _sage_log(random_completion(u, Kb, rng)), Kb, (j, r))
        C.done(self)

    def test_log_principal(self):
        rng = seeded(37002)
        C = _LiftCounter("ram_log_principal")
        for i in range(N_LIFT):
            p, kind, cap, K, Kb = pick_ram(rng, i)
            u = 1 + K.uniformizer() ** rng.randint(1, 4) * random_integral(K, rng)
            u = inexact(u - 1, rng) + 1 if rng.random() < 0.6 else inexact(u, rng)
            prec = None if rng.random() < 0.5 else rng.randint(1, int(K.precision_cap()) + 5)
            w, we = run(new.log_principal, u, prec)
            if we is not None:
                self.assertIn(we, (PrecisionError, ValueError))
                C.raised += 1
                continue
            C.answered += 1
            for _ in range(LIFTS):
                ul = random_completion(u, Kb, rng)
                if (ul - 1).valuation() <= 0:
                    continue
                C.check(w, _sage_log(ul), Kb, (kind, p, cap, u))
        C.done(self)

    def test_exp_small(self):
        rng = seeded(37003)
        C = _LiftCounter("ram_exp_small")
        for i in range(N_LIFT):
            p, kind, cap, K, Kb = pick_ram(rng, i)
            s = K.uniformizer() ** max(1, kmin_exp(K) + rng.randint(-1, 2)) * random_integral(K, rng)
            s = inexact(s, rng)
            prec = None if rng.random() < 0.5 else rng.randint(1, int(K.precision_cap()) + 5)
            w, we = run(new.exp_small, s, prec)
            if we is not None:
                self.assertIn(we, (PrecisionError, ValueError))
                C.raised += 1
                continue
            C.answered += 1
            for _ in range(LIFTS):
                C.check(w, _sage_exp(random_completion(s, Kb, rng)), Kb, (kind, p, cap, s))
        C.done(self)

    def test_principal_part_log(self):
        rng = seeded(37004)
        C = _LiftCounter("ram_principal_part_log")
        for i in range(N_LIFT // 2):
            p, kind, cap, K, Kb = pick_ram(rng, i)
            w = inexact(random_integral(K, rng, unit=True), rng)
            q = K.residue_field().cardinality()
            r, re = run(new.principal_part_log, w, q)
            if re is not None:
                self.assertIn(re, (PrecisionError, ValueError))
                C.raised += 1
                continue
            C.answered += 1
            for _ in range(LIFTS):
                wl = random_completion(w, Kb, rng)
                C.check(r, _sage_log(wl ** (q - 1)) / (q - 1), Kb, (kind, p, cap, w))
        C.done(self)

    def test_log_series(self):
        rng = seeded(37005)
        C = _LiftCounter("ram_log_series")
        for i in range(N_LIFT // 2):
            p, kind, cap, K, Kb = pick_ram(rng, i)
            x = inexact(K.uniformizer() ** rng.randint(1, 3) * random_integral(K, rng), rng)
            prec = rng.randint(1, 8)
            f, fe = run(new.log_series, x, prec)
            if fe is not None:
                self.assertIs(fe, ValueError)
                C.raised += 1
                continue
            C.answered += 1
            for _ in range(LIFTS):
                xl = random_completion(x, Kb, rng)
                for m in range(1, prec + 1):
                    C.check(f[m], -(xl ** m) / m, Kb, (kind, p, cap, x, m))
        C.done(self)

    def _run_series(self, name, make, op, oracle, seed):
        rng = seeded(seed)
        C = _LiftCounter("ram_series_" + name)
        for i in range(N_LIFT // 2):
            p, kind, cap, K, Kb = pick_ram(rng, i)
            f = make(K, rng)
            res, err = run(op, f)
            if err is not None:
                self.assertIn(err, (PrecisionError, ValueError), (name, f))
                C.raised += 1
                continue
            C.answered += 1
            R = PowerSeriesRing(Kb, "t")
            for _ in range(LIFTS):
                truth, terr = run(oracle, lift_series(f, Kb, rng, R))
                if terr is not None:
                    C.unchecked += 1
                    continue
                check_series(C, res, truth, Kb, (kind, p, cap))
        C.done(self)

    def test_series_log(self):
        def oracle(f):
            f0 = f[0]
            return (f / f0).log() + f0.log()

        mk = lambda K, rng: random_series(K, rng, rng.randint(1, 6), const="principal")
        self._run_series("log", mk, lambda f: f.log(), oracle, 37006)

    def test_series_exp(self):
        def oracle(f):
            f0 = f[0]
            return (f - f0).exp() * (f0.exp() if f0 != 0 else 1)

        mk = lambda K, rng: random_series(K, rng, rng.randint(1, 6), const=rng.choice(("zero", "small")))
        self._run_series("exp", mk, lambda f: f.exp(), oracle, 37007)



class TestFlatKernelLayout(unittest.TestCase):
    """Review fix (alignment with WP 1b2's kernel contract, padic/kernels/README.md on branch s1/1b2-kernels): the
    relation of ``to_flat`` to 1b2's point buffers, pinned. 1b2: points of ``Z[g]/(g^2 - t1 g - t0)`` (``dK = 2``) or
    ``Z`` (``dK = 1``) as pairs ``(x0, x1)`` in the basis ``1, g``, stride 2 (``x1 = 0`` when ``dK = 1``), one modulus
    ``N = p^n``. ``to_flat``: stride ``d``, basis ``pi^i g^j`` of ``ok_coordinates``, one modulus per coordinate.
    - unramified quadratic fields with integral coefficients: the buffer IS a 1b2 point buffer (stride 2, coordinates
      in ``1, g`` of the defining polynomial, all moduli ``p^N``);
    - Q_p: stride 1 (a 1b2 buffer interleaves ``x1 = 0``);
    - ramified quadratic fields: basis ``1, pi`` with moduli ``p^ceil(N/2), p^ceil((N-1)/2)`` (1b2 reduces both
      coordinates modulo one ``p^n``).
    The adapter (padding for ``d = 1``, one modulus for ``e = 2``) belongs to Stage 3b, where the series meet the
    kernels."""

    def test_unramified_quadratic_is_point_buffer(self):
        from darmonpoints.padic.integers import ok_coordinates

        rng = seeded(38001)
        n_cmp = 0
        for i in range(N_LIFT // 2):
            p = (2, 3)[i % 2] if i % 3 != 2 else rng.choice(PRIMES)
            kind = "Qq" if p == 2 else rng.choice(("Qq", "B1", "leg"))
            cap = rng.choice((10, 20))
            K = make_field(kind, p, cap)
            P = K.defining_polynomial().change_ring(ZZ) if kind != "Qq" else K.modulus().change_ring(ZZ)
            self.assertEqual((P.degree(), P.leading_coefficient()), (2, 1))  # Z[g]/(g^2 - t1 g - t0)
            O = ok_coordinates(K)
            self.assertEqual((O.d, list(O.basis)), (2, [K(1), K.gen()]))
            N = rng.randint(1, cap)
            self.assertEqual(O.moduli(N), [ZZ(p) ** N] * 2)
            f = random_series(K, rng, rng.randint(1, 6), inexact_rate=0.0, low=0)
            buf, shift = f.to_flat(N)
            self.assertEqual((shift, len(buf)), (0, 2 * f.prec()))
            for k, a in enumerate(f.coefficients()):
                c = a.polynomial().padded_list(2) if a != 0 else [0, 0]
                x = [ZZ(ci) % ZZ(p) ** N for ci in c]
                self.assertEqual(buf[2 * k : 2 * k + 2], x, (kind, p, N, k, a))
                n_cmp += 1
        count("flat_kernel_layout_unramified_coefficients", n_cmp)

    def test_qp_and_ramified_differences(self):
        from darmonpoints.padic.integers import ok_coordinates

        K = Qp(5, 10)
        f = TruncatedSeries(K, [K(7), K(3), 0], 3)
        buf, _ = f.to_flat(4)
        self.assertEqual(buf, [7, 3, 0])  # stride 1: 1b2 would take [7, 0, 3, 0, 0, 0]
        for p in (2, 3, 5):
            L = make_field("eis", p, 20)
            O = ok_coordinates(L)
            self.assertEqual(list(O.basis), [L(1), L.uniformizer()])
            for N in range(1, 12):
                self.assertEqual(O.moduli(N), [ZZ(p) ** ((N + 1) // 2), ZZ(p) ** (N // 2)])


if __name__ == "__main__":
    unittest.main()
