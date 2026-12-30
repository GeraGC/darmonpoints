"""WP 3b part ii, review fix F2 (review_ii): the input counts that the WP prompt requires for oracles 2, 3, 4, and the
oracle-8 lift tests that were missing (IntegerBackend operations; the OLD functions on the same lift inputs).

Counts. Oracle 2 (Mer vs ``meromorphic.py``) needs >= 1000 random inputs, oracles 3 (IntegerBackend vs
``MeromorphicIntegerArithmetic``) and 4 (log kind vs ``theta_additive.LogSeries`` / ``log_series_of_divisor``) >= 500.
The comparisons of ``test_mer``, ``test_integer_backend`` and ``test_additive`` are repeated here on further inputs
(own seeds; same generators, same ``compare`` with resolution of every disagreement by exact completions, same raise
checks), with the degenerate inputs handled per input: the reviewed loops stop at the first typed PrecisionError of
a random degenerate input (a point at the pole of a chart to its precision, a value zero to its precision), so they
cannot simply be rerun with other seeds. A new PrecisionError where the old function answered with digits that agree
with 4 exact completions fails the test (B4); where the old function raises, the new values are checked against the
exact value of the representatives. Inputs are counted under ``rfii.o2/o3/o4.*`` in ``test_oracle_counts_ii.json``;
the total per function is the sum with the reviewed count files (REVIEW_FIX.md).

Oracle 8 additions. ``IntegerBackend`` mul, inverse, normalize, act, valuation: every coefficient is claimed modulo
p^n; for 4 exact completions of the inputs (coefficients known to >= n digits, matrix entries) in the same field model
with a larger cap, the exact result must agree modulo p^n (``unsound == 0``); the old class runs on the same inputs
and lifts ("old unsound"). The old Mer / LogSeries functions (act, evaluate, product, inverse, power, from_divisor,
log act / evaluate) run on the same exact-polynomial lift inputs as the new ones; new unsound must be 0, the old
counts are recorded. The old ``MeromorphicFunctions`` monkey-patches Sage: every class runs in a forked child."""
import os
import unittest

import sage.all  # noqa: F401
from sage.all import ZZ, Infinity, Matrix, PowerSeriesRing

from darmonpoints.core.errors import PrecisionError
from darmonpoints.padic.integers import ok_coordinates
from darmonpoints.series import mer as MER
from darmonpoints.series.mer import IntegerBackend, IntegerBackendPrecisionError
from darmonpoints.series.module import SeriesModule

from ._helpers import count, dump_counts, isolated, scaled, seeded
from ._lift import (big_field, chart_matrices, chart_of, compare, exact_compose, exact_divisor_coeffs, field,
                    fields_for, lift_elt, lift_or_rep, lower_precisions, moebius_exact, poly_value, rand_divisor,
                    rand_int_elt, rand_unit_elt, series_dlog_coeffs, soundness_gap)
from .test_integer_backend import _rand_coeffs
from .test_lift_ii import _rand_g
from .test_mer import _imm, _old_div, _old_mer, _rand_matrix


def _claimed(G, j):
    A = G.precisions()[j]
    return G.coefficients()[j] if A == Infinity else G.coefficients()[j].add_bigoh(A)


def _dump(st, tag):
    for k, v in st.items():
        if k != "b4_cases":
            count("%s.%s" % (tag, k), v)
    print("SERIES-ORACLE test_oracle_counts_ii %s %s" % (tag, st))


def _old_or_none(fn, st, name):
    """The old result, or None if the old function raises (a Sage PrecisionError, or the old defects that
    ``test_mer`` lists: AttributeError, ArithmeticError, IndexError, TypeError/KeyError of the cached Qq path)."""
    try:
        return fn()
    except (ArithmeticError, AttributeError, IndexError, TypeError, KeyError, ValueError) as e:
        st["%s.old_raised.%s" % (name, type(e).__name__)] = st.get("%s.old_raised.%s" % (name, type(e).__name__), 0) + 1
        return None


def _new_raised(tc, st, name, old_vals, exact_fn, rng):
    """B4: the new function raised PrecisionError. If the old function answered with a claimed digit that agrees
    with 4 exact completions, the old answer is (very likely) correct and the new raise is a failure."""
    st[name + ".new_raised"] = st.get(name + ".new_raised", 0) + 1
    if old_vals is None or exact_fn is None:
        return
    claims = [y.precision_absolute() for y in old_vals]
    if not any(A != Infinity and A > 0 for A in claims):
        return
    for _ in range(4):
        try:
            ex = exact_fn(rng)
        except (ZeroDivisionError, ArithmeticError):
            return
        for y, e in zip(old_vals, ex):
            if soundness_gap(y, e) not in (None, "inconclusive"):
                return
    tc.fail((name, "new PrecisionError where the old answer agrees with 4 completions", old_vals))


def _compare(tc, new_vals, new_precs, old_vals, label, st, exact_fn):
    """``_lift.compare`` index by index, except that an old claim above the new one that 12 completions do not refute
    (a B4 dominance violation: the new value is checked against the exact value first, by ``resolve``) is recorded,
    printed (``SERIES-B4``) and counted (``b4_underclaim``, digits in ``b4_digits``) instead of stopping the test;
    ``_b4_rare`` asserts that such cases are the listed ones (``KNOWN_B4``, default run) or stay rare (REVIEW_FIX.md,
    new finding N1)."""
    for j, (x, A, y) in enumerate(zip(new_vals, new_precs, old_vals)):
        try:
            compare(tc, [x], [A], [y], label, st, exact_fn=(lambda r, j=j: [exact_fn(r)[j]]) if exact_fn else None)
        except AssertionError as err:
            if "old claim not refuted" not in str(err):
                raise
            st["b4_underclaim"] = st.get("b4_underclaim", 0) + 1
            st["b4_digits"] = st.get("b4_digits", 0) + int(y.precision_absolute() - A)
            st["compared"] = st.get("compared", 0) + 1
            st.setdefault("b4_cases", []).append((label, j, int(A), int(y.precision_absolute())))
            print("SERIES-B4 %r j=%s new_prec=%s old_prec=%s" % (label, j, A, y.precision_absolute()))


# The B4 dominance violations that the default run (SERIES_SEED and SERIES_SCALE unset) meets, each examined by hand
# (REVIEW_FIX.md, N1 and "Verify fix round"): the old claim holds for 400 exact completions, the new value is sound and
# claims fewer digits. Entry: (label, index j, new precision, old precision). The three action_data cases of the review
# fix (Qq, p = 2, z^2 row) are gone since the certified square (verify fix round); the evaluate case remains: the
# coefficient-wise certified sum cannot see that the coefficient errors of a divisor series are correlated.
KNOWN_B4 = {
    ("evaluate", "leg", 7): [(1, 4, 7)],
}


def _default_run():
    return os.environ.get("SERIES_SEED") in (None, "", "20261229") and os.environ.get("SERIES_SCALE") in (None, "", "1")


def _b4_rare(tc, st):
    """In the default run every B4 dominance violation must be one of ``KNOWN_B4`` (exactly; a new one fails the test,
    verify fix round of 3bii); with another seed or scale the violations must stay rare (``<= max(3, compared / 200)``
    per function, the review-fix rule) and are printed for examination."""
    if _default_run():
        for label, j, A, B in st.get("b4_cases", []):
            tc.assertIn((j, A, B), KNOWN_B4.get(label, []),
                        ("B4 dominance violation not in KNOWN_B4", label, j, A, B))
    tc.assertLessEqual(st.get("b4_underclaim", 0), max(3, st.get("compared", 0) // 200), st)


def _check_new(tc, vals, exs, label):
    for j, (v, e) in enumerate(zip(vals, exs)):
        tc.assertIn(soundness_gap(v, e), (None, "inconclusive"), (label, j, v, e))


class _O2:
    """Oracle 2 (Mer vs meromorphic.py): the comparisons of test_mer.py (same generators, same compare / exact
    resolution), further inputs, with the degenerate inputs handled per input (typed PrecisionError of the new code:
    B4 check above; old raises: the new values are checked against exact completions instead)."""
    p = None
    N = {"from_divisor": 200, "action_data": 200, "act": 210, "evaluate": 300}

    def test_from_divisor(self):
        p = self.p
        rng = seeded("rfii_o2_from_divisor_p%s" % p)
        st = {"compared": 0, "inputs": 0}
        for _ in range(scaled(self.N["from_divisor"])):
            kind = rng.choice(fields_for(p))
            cap = rng.choice([10, 20])
            prec = rng.choice([1, 2, 5, 9])
            K, L = field(kind, p, cap), big_field(kind, p, cap)
            P = rng.choice(chart_matrices(p, rng))
            D = [] if rng.random() < 0.1 else rand_divisor(rng, K, p, npts=rng.randint(1, 3), vmin=-3, vmax=0)
            M = SeriesModule(K, p, prec, "mer", chart=chart_of(P, p))
            ex = lambda r, D=D, P=P, prec=prec, L=L: exact_divisor_coeffs(D, P, prec, L, r)  # noqa: E731
            old_fn = lambda: list(_old_mer(K, p, prec)(_old_div(K, D), param=Matrix(K, P))._value)  # noqa: E731
            try:
                F = M.from_divisor(D, exact_poly=True)
            except ZeroDivisionError:
                with self.assertRaises(ZeroDivisionError):
                    old_fn()
                st["same_raise"] = st.get("same_raise", 0) + 1
                continue
            except PrecisionError:
                _new_raised(self, st, "from_divisor", _old_or_none(old_fn, st, "from_divisor"), ex, rng)
                continue
            old = _old_or_none(old_fn, st, "from_divisor")
            if old is None:
                _check_new(self, [_claimed(F, j) for j in range(prec)], ex(None), "from_divisor")
            else:
                _compare(self, F.coefficients(), F.precisions(), old, ("from_divisor", kind, prec), st, ex)
            st["inputs"] += 1
        _dump(st, "rfii.o2.from_divisor")
        _b4_rare(self, st)

    def test_action_data(self):
        p = self.p
        rng = seeded("rfii_o2_action_data_p%s" % p)
        st = {"compared": 0, "inputs": 0, "moebius": 0, "series": 0}
        I2 = Matrix(ZZ, 2, 2, [1, 0, 0, 1])
        for it in range(scaled(self.N["action_data"])):
            kind = rng.choice(fields_for(p))
            cap = rng.choice([10, 20])
            K, L = field(kind, p, cap), big_field(kind, p, cap)
            prec = rng.choice([1, 2, 4, 7])
            P0, P1 = rng.choice(chart_matrices(p, rng)), rng.choice(chart_matrices(p, rng))
            g = _rand_matrix(rng, K, p, rng.choice(["gamma0", "unit_c", "general", "wp"]))
            if it < 4:
                P0 = P1 = I2
                g = _rand_matrix(rng, K, p, "gamma0" if it % 2 else "general")
                prec = max(prec, 2)
            M = SeriesModule(K, p, prec, "mer")
            c0, c1 = chart_of(P0, p, "A"), chart_of(P1, p, "B")
            Mold = _old_mer(K, p, prec)

            def ex(r, g=g, P0=P0, P1=P1, prec=prec, L=L):
                abcd = moebius_exact(g, P0, P1, L, r)
                out = []
                for i in range(prec):
                    out += exact_compose([L(0)] * i + [L(1)], abcd, prec, L)
                return out

            old_fn = lambda: (lambda o: [o[i, j] for i in range(prec) for j in range(prec)])(  # noqa: E731
                Mold.compute_action_data(g, Matrix(K, P0), Matrix(K, P1)))
            try:
                A = MER.action_data(M, g, c0, c1)
            except ValueError:
                with self.assertRaises(AttributeError):
                    old_fn()
                st["pole_same_raise"] = st.get("pole_same_raise", 0) + 1
                continue
            except PrecisionError:
                _new_raised(self, st, "action_data", _old_or_none(old_fn, st, "action_data"), ex, rng)
                continue
            new_vals = [A.entry(i, j) for i in range(prec) for j in range(prec)]
            new_precs = [A.precisions()[i][j] for i in range(prec) for j in range(prec)]
            old = _old_or_none(old_fn, st, "action_data")
            if old is None:
                _check_new(self, [x if B == Infinity else x.add_bigoh(B) for x, B in zip(new_vals, new_precs)],
                           ex(None), "action_data")
            else:
                _compare(self, new_vals, new_precs, old, ("action_data", kind, prec), st, ex)
            st[A.branch] += 1
            st["inputs"] += 1
        self.assertGreater(st["moebius"], 0)
        self.assertGreater(st["series"], 0)
        _dump(st, "rfii.o2.action_data")
        _b4_rare(self, st)

    def test_act(self):
        p = self.p
        rng = seeded("rfii_o2_act_p%s" % p)
        st = {"compared": 0, "inputs": 0}
        for _ in range(scaled(self.N["act"])):
            kind = rng.choice(fields_for(p))
            cap = rng.choice([10, 20])
            K, L = field(kind, p, cap), big_field(kind, p, cap)
            prec = rng.choice([1, 2, 4, 7])
            P0, P1 = rng.choice(chart_matrices(p, rng)), rng.choice(chart_matrices(p, rng))
            c0, c1 = chart_of(P0, p, "A"), chart_of(P1, p, "B")
            g = _rand_matrix(rng, K, p, rng.choice(["gamma0", "unit_c", "general"]))
            D = rand_divisor(rng, K, p, npts=2, vmin=-3, vmax=-1)
            M = SeriesModule(K, p, prec, "mer", chart=c0)

            def ex(r, D=D, g=g, P0=P0, P1=P1, prec=prec, L=L):
                co = exact_divisor_coeffs(D, P0, prec, L, r)
                res = exact_compose(co, moebius_exact(g, P0, P1, L, r), prec, L)
                return [x / res[0] for x in res]

            def old_fn():
                f = _old_mer(K, p, prec)(_old_div(K, D), param=Matrix(K, P0))
                return list(f.left_act_by_matrix(_imm(g), param=_imm(Matrix(K, P1)))._value)[:prec]

            try:
                F = M.from_divisor(D, exact_poly=True)
                G = F.act(g, to_chart=c1)
            except (ValueError, ZeroDivisionError) as e:
                st["new_raised.%s" % type(e).__name__] = st.get("new_raised.%s" % type(e).__name__, 0) + 1
                continue
            except PrecisionError:
                _new_raised(self, st, "act", _old_or_none(old_fn, st, "act"), ex, rng)
                continue
            old = _old_or_none(old_fn, st, "act")
            if old is None:
                _check_new(self, [_claimed(G, j) for j in range(prec)], ex(None), "act")
            else:
                _compare(self, G.coefficients(), G.precisions(), old, ("act", kind, prec), st, ex)
            self.assertEqual(G.chart, c1)
            st["inputs"] += 1
        _dump(st, "rfii.o2.act")
        _b4_rare(self, st)

    def test_evaluate(self):
        p = self.p
        rng = seeded("rfii_o2_evaluate_p%s" % p)
        st = {"compared": 0, "inputs": 0, "divisors": 0}
        for _ in range(scaled(self.N["evaluate"])):
            kind = rng.choice(fields_for(p))
            cap = rng.choice([10, 20])
            K, L = field(kind, p, cap), big_field(kind, p, cap)
            prec = rng.choice([2, 4, 7])
            P = rng.choice(chart_matrices(p, rng))
            c = chart_of(P, p)
            D = rand_divisor(rng, K, p, npts=2, vmin=-3, vmax=-1)
            M = SeriesModule(K, p, prec, "mer", chart=c)
            try:
                F = M.from_divisor(D, exact_poly=True)
            except (ZeroDivisionError, PrecisionError) as e:
                st["divisor_raised.%s" % type(e).__name__] = st.get("divisor_raised.%s" % type(e).__name__, 0) + 1
                continue
            f = _old_or_none(lambda: _old_mer(K, p, prec)(_old_div(K, D), param=Matrix(K, P)), st, "evaluate")
            pts = []
            for _ in range(6):
                x = K(p) ** rng.randint(0, 2) * rand_unit_elt(rng, K, p)
                try:
                    t = c.coordinate(x)
                except (PrecisionError, ZeroDivisionError):
                    continue
                if t != Infinity and not t.is_zero() and t.valuation() >= 0 and not (P[1, 0] * x + P[1, 1]).is_zero():
                    pts.append(x)
            if not pts:
                continue

            def ex1(r, x, D=D, P=P, prec=prec, L=L):
                co = exact_divisor_coeffs(D, P, prec, L, r)
                dco = [k * co[k] for k in range(1, prec)]
                lco = series_dlog_coeffs(co, prec - 1)
                xl = lift_or_rep(r, x, L, p)
                a, b, cc, d = [L(e) for e in P.list()]
                t = (a * xl + b) / (cc * xl + d)
                ch = (a * d - b * cc) / (cc * xl + d) ** 2
                return [poly_value(co, t), poly_value(dco, t) * ch, poly_value(co, t), poly_value(lco, t) * ch]

            for x in pts:
                exf = lambda r, x=x: ex1(r, x)  # noqa: E731
                old = None if f is None else _old_or_none(
                    lambda: [f.evaluate(x)] + list(f.eval_derivative(x, return_value=True)) + [f.eval_dlog(x)],
                    st, "evaluate")
                try:
                    dn, dv = F.evaluate_derivative(x, return_value=True)
                    new = [F.evaluate_at_point(x), dn, dv, F.eval_dlog(x)]
                except PrecisionError:
                    _new_raised(self, st, "evaluate", old, exf, rng)
                    continue
                if old is None:
                    _check_new(self, new, exf(None), "evaluate")
                else:
                    _compare(self, new, [v.precision_absolute() for v in new], old, ("evaluate", kind, prec), st, exf)
                st["points"] = st.get("points", 0) + 1
            if len(pts) >= 2 and f is not None:
                Dx = [(pts[0], 1), (pts[1], -2)]
                e1 = lambda r: [(lambda u, w: u[0] * w[0] ** -2)(ex1(r, pts[0]), ex1(r, pts[1]))]  # noqa: E731
                old = _old_or_none(lambda: [f.evaluate(_old_div(K, Dx))], st, "evaluate_divisor")
                try:
                    a = [F.evaluate(Dx)]
                except PrecisionError:
                    _new_raised(self, st, "evaluate_divisor", old, e1, rng)
                    a = None
                if a is not None:
                    if old is None:
                        _check_new(self, a, e1(None), "evaluate_divisor")
                    else:
                        _compare(self, a, [a[0].precision_absolute()], old, ("divisor", kind, prec), st, e1)
                    st["divisors"] += 1
            st["inputs"] += 1
        _dump(st, "rfii.o2.evaluate")
        _b4_rare(self, st)


@isolated
class Oracle2MerP2(_O2, unittest.TestCase):
    p = 2


@isolated
class Oracle2MerP3(_O2, unittest.TestCase):
    p = 3


@isolated
class Oracle2MerP5(_O2, unittest.TestCase):
    p = 5


@isolated
class Oracle2MerP7(_O2, unittest.TestCase):
    p = 7


class _O3:
    """Oracle 3: IntegerBackend vs MeromorphicIntegerArithmetic bit for bit (the comparison of
    test_integer_backend.test_vs_old), further inputs."""
    p = None

    def test_vs_old(self):
        from darmonpoints.meromorphic import MeromorphicIntegerArithmetic

        p = self.p
        rng = seeded("rfii_o3_p%s" % p)
        st = {"inputs": 0}
        for _ in range(scaled(100)):
            kind = rng.choice(fields_for(p))
            n = rng.choice([1, 2, 3, 5, 8, 9])
            K = field(kind, p, n + rng.randint(0, 6))
            M, Mo = SeriesModule(K, p, n, "mer"), _old_mer(K, p, n)
            I, Io = IntegerBackend(M), MeromorphicIntegerArithmetic(Mo)
            cf, ch = _rand_coeffs(rng, K, p, n), _rand_coeffs(rng, K, p, n, unit_const=rng.random() < 0.5)
            F, Fo = I.from_series(M(cf, exact_poly=True)), Io.from_element(Mo(cf, check=False))
            self.assertEqual(F, Fo)
            H = I.from_series(ch)
            Ho = [Io._R(x) for x in H]
            self.assertEqual(I.mul(F, H), Io.mul(Fo, Ho))
            try:
                Hi = I.inverse(H)
            except ValueError:
                with self.assertRaises(ValueError):
                    Io.inverse(Ho)
                st["not_unit"] = st.get("not_unit", 0) + 1
            else:
                self.assertEqual(Hi, Io.inverse(Ho))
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
                st["action_matrix_same_raise"] = st.get("action_matrix_same_raise", 0) + 1
                continue
            Bo = Io.action_matrix(Ao)
            self.assertEqual(B, Bo)
            self.assertEqual(I.act(F, B), Io.act(Fo, Bo))
            try:
                Na = I.normalize(I.act(F, B))
            except ValueError:
                with self.assertRaises(ValueError):
                    Io.normalize(Io.act(Fo, Bo))
                st["normalize_same_raise"] = st.get("normalize_same_raise", 0) + 1
            else:
                self.assertEqual(Na, Io.normalize(Io.act(Fo, Bo)))
            st["inputs"] += 1
        _dump(st, "rfii.o3")


@isolated
class Oracle3IBP2(_O3, unittest.TestCase):
    p = 2


@isolated
class Oracle3IBP3(_O3, unittest.TestCase):
    p = 3


@isolated
class Oracle3IBP5(_O3, unittest.TestCase):
    p = 5


@isolated
class Oracle3IBP7(_O3, unittest.TestCase):
    p = 7


class _O4:
    """Oracle 4: the log kind vs log_series_of_divisor and LogSeries (act, evaluate, eval_dlog) of
    theta_additive (the comparisons of test_additive.py), further inputs; divisors that are not principal units in
    the chart give the same NotImplementedError (counted, not inputs), so the generator keeps the x_Q in p O_K
    more often than test_additive (points of valuation <= -1 in charts e0 and random)."""
    p = None

    def test_log_series_of_divisor(self):
        from darmonpoints.theta_additive import log_series_of_divisor as old_lsd

        p = self.p
        rng = seeded("rfii_o4_lsd_p%s" % p)
        st = {"compared": 0, "inputs": 0}
        for _ in range(scaled(300)):
            kind = rng.choice(fields_for(p))
            cap = rng.choice([10, 20])
            K, Lb = field(kind, p, cap), big_field(kind, p, cap)
            prec = rng.choice([1, 2, 5, 9])
            P = rng.choice(chart_matrices(p, rng)[:1] * 2 + chart_matrices(p, rng))
            D = rand_divisor(rng, K, p, npts=rng.randint(1, 3), vmin=-3, vmax=rng.choice([0, -1, -1]))
            M = SeriesModule(K, p, prec, "log", chart=chart_of(P, p))
            ex = lambda r, D=D, P=P, prec=prec, Lb=Lb: exact_divisor_coeffs(D, P, prec, Lb, r, "log")[1:]  # noqa
            old_fn = lambda: list(old_lsd(_old_div(K, D), Matrix(K, P), prec))[1:]  # noqa: E731
            try:
                Ln = M.from_divisor(D, exact_poly=True)
            except NotImplementedError:
                with self.assertRaises(NotImplementedError):
                    old_fn()
                st["same_raise_not_principal"] = st.get("same_raise_not_principal", 0) + 1
                continue
            except ZeroDivisionError:
                continue
            except PrecisionError:
                _new_raised(self, st, "lsd", _old_or_none(old_fn, st, "lsd"), ex, rng)
                continue
            self.assertEqual(Ln.precisions()[0], Infinity)
            old = _old_or_none(old_fn, st, "lsd")
            if old is None:
                _check_new(self, [_claimed(Ln, j) for j in range(1, prec)], ex(None), "lsd")
            else:
                _compare(self, Ln.coefficients()[1:], Ln.precisions()[1:], old, ("lsd", kind, prec), st, ex)
            st["inputs"] += 1
        _dump(st, "rfii.o4.lsd")
        _b4_rare(self, st)

    def test_logseries(self):
        from darmonpoints.theta_additive import LogSeries
        from darmonpoints.theta_additive import log_series_of_divisor as old_lsd

        p = self.p
        rng = seeded("rfii_o4_logseries_p%s" % p)
        st = {"compared": 0, "inputs": 0, "points": 0}
        for _ in range(scaled(260)):
            kind = rng.choice(fields_for(p))
            cap = rng.choice([10, 20])
            K, Lb = field(kind, p, cap), big_field(kind, p, cap)
            prec = rng.choice([2, 4, 7])
            mats = chart_matrices(p, rng)
            P0, P1 = rng.choice(mats[:1] * 2 + mats), rng.choice(mats)
            c0, c1 = chart_of(P0, p, "A"), chart_of(P1, p, "B")
            D = rand_divisor(rng, K, p, npts=2, vmin=-3, vmax=-1)
            M = SeriesModule(K, p, prec, "log", chart=c0)
            try:
                Ln = M.from_divisor(D, exact_poly=True)
                old_v = old_lsd(_old_div(K, D), Matrix(K, P0), prec)
            except (NotImplementedError, ZeroDivisionError, PrecisionError) as e:
                st["divisor_raised.%s" % type(e).__name__] = st.get("divisor_raised.%s" % type(e).__name__, 0) + 1
                continue
            LS = LogSeries(old_v, Matrix(K, P0))
            g = _rand_matrix(rng, K, p, rng.choice(["gamma0", "unit_c", "general"]))

            def ex_act(r, D=D, g=g, P0=P0, P1=P1, prec=prec, Lb=Lb):
                co = exact_divisor_coeffs(D, P0, prec, Lb, r, "log")
                return exact_compose(co, moebius_exact(g, P0, P1, Lb, r), prec, Lb)[1:]

            old_act = lambda: list(LS.act((_old_mer(K, p, prec).compute_action_data(g, Matrix(K, P0), Matrix(K, P1)),  # noqa
                                           Matrix(K, P1)))._value)[1:]
            try:
                G = Ln.act(g, to_chart=c1)
            except ValueError:
                st["act_raised.ValueError"] = st.get("act_raised.ValueError", 0) + 1
                G = None
            except PrecisionError:
                _new_raised(self, st, "log_act", _old_or_none(old_act, st, "log_act"), ex_act, rng)
                G = None
            if G is not None:
                self.assertEqual(G.precisions()[0], Infinity)
                old = _old_or_none(old_act, st, "log_act")
                if old is None:
                    _check_new(self, [_claimed(G, j) for j in range(1, prec)], ex_act(None), "log_act")
                else:
                    _compare(self, G.coefficients()[1:], G.precisions()[1:], old, ("log_act", kind, prec), st, ex_act)
            for _ in range(4):
                x = K(p) ** rng.randint(0, 2) * rand_unit_elt(rng, K, p)
                try:
                    t = c0.coordinate(x)
                except (PrecisionError, ZeroDivisionError):
                    continue
                if t == Infinity or t.is_zero() or t.valuation() < 0 or (P0[1, 0] * x + P0[1, 1]).is_zero():
                    continue

                def ex_ev(r, x=x, D=D, P0=P0, prec=prec, Lb=Lb):
                    co = exact_divisor_coeffs(D, P0, prec, Lb, r, "log")
                    dco = [k * co[k] for k in range(1, prec)]
                    xl = lift_or_rep(r, x, Lb, p)
                    a, b, cc, d = [Lb(e) for e in P0.list()]
                    t = (a * xl + b) / (cc * xl + d)
                    return [poly_value(co, t), poly_value(dco, t) * (a * d - b * cc) / (cc * xl + d) ** 2]

                old = _old_or_none(lambda: [LS.evaluate(x), LS.eval_dlog(x)], st, "log_evaluate")
                try:
                    new = [Ln.evaluate_at_point(x), Ln.eval_dlog(x)]
                except PrecisionError:
                    _new_raised(self, st, "log_evaluate", old, ex_ev, rng)
                    continue
                if old is None:
                    _check_new(self, new, ex_ev(None), "log_evaluate")
                else:
                    _compare(self, new, [v.precision_absolute() for v in new], old, ("log_evaluate", kind, prec), st,
                             ex_ev)
                st["points"] += 1
            st["inputs"] += 1
        _dump(st, "rfii.o4.logseries")
        _b4_rare(self, st)


@isolated
class Oracle4LogP2(_O4, unittest.TestCase):
    p = 2


@isolated
class Oracle4LogP3(_O4, unittest.TestCase):
    p = 3


@isolated
class Oracle4LogP5(_O4, unittest.TestCase):
    p = 5


@isolated
class Oracle4LogP7(_O4, unittest.TestCase):
    p = 7


# -- oracle 8: IntegerBackend lift tests (new and old on the same inputs) ----------------------------------------------


def _ib_values(I, F, O):
    """The coefficients (elements of K known modulo p^n) of the integer representation F."""
    n, d = I.n, I.d
    lists = [f.padded_list(n) for f in F]
    return [O.element([lists[r][k] for r in range(d)], n) for k in range(n)]


class _IBLift:
    p = None

    def test_lift(self):
        from darmonpoints.meromorphic import MeromorphicIntegerArithmetic

        p = self.p
        rng = seeded("rfii_iblift_p%s" % p)
        st = {"inputs": 0, "raised": 0, "checks": 0, "unsound": 0, "old_checks": 0, "old_unsound": 0,
              "valuation": 0, "not_unit": 0}
        I2 = Matrix(ZZ, 2, 2, [1, 0, 0, 1])
        for _ in range(scaled(40)):
            fk = rng.choice(fields_for(p))
            n = rng.choice([1, 2, 3, 5, 8])
            cap = n + rng.randint(0, 6)
            K, L = field(fk, p, cap), big_field(fk, p, cap)
            O = ok_coordinates(K)
            M, Mo = SeriesModule(K, p, n, "mer"), _old_mer(K, p, n)
            I, Io = IntegerBackend(M), MeromorphicIntegerArithmetic(Mo)
            cf = _rand_coeffs(rng, K, p, n)
            ch = _rand_coeffs(rng, K, p, n, unit_const=rng.random() < 0.7)
            # some coefficients known to exactly n digits (the least that the backend accepts)
            cf = [c.add_bigoh(n) if (m and rng.random() < 0.4) else c for m, c in enumerate(cf)]
            ch = [c.add_bigoh(n) if rng.random() < 0.4 else c for c in ch]
            F, H = I.from_series(cf), I.from_series(ch)
            Fo, Ho = Io.from_element(Mo(cf, check=False)), [Io._R(x) for x in I.from_series(ch)]
            g = _rand_g(rng, K, p, n, rng.choice(["iwahori", "gamma0", "low_g"]))
            st["inputs"] += 1
            new, old = {}, {}
            new["mul"], old["mul"] = I.mul(F, H), Io.mul(Fo, Ho)
            try:
                new["inverse"], new["normalize"] = I.inverse(H), I.normalize(H)
                old["inverse"], old["normalize"] = Io.inverse(Ho), Io.normalize(Ho)
            except ValueError:
                with self.assertRaises(ValueError):
                    Io.inverse(Ho)
                st["not_unit"] += 1
            try:
                B = I.action_matrix(MER.action_data(M, g))
                new["act"] = I.act(F, B)
            except IntegerBackendPrecisionError:
                st["raised"] += 1
            except ValueError:
                # an entry of the action matrix is not integral (g of Gamma_0 type with a non-unit): no integer form
                st["not_integral"] = st.get("not_integral", 0) + 1
            try:
                Bo = Io.action_matrix(Mo.compute_action_data(g, Matrix(K, I2), Matrix(K, I2)))
                old["act"] = Io.act(Fo, Bo)
            except (ValueError, ArithmeticError, TypeError, KeyError, IndexError, AttributeError) as e:
                # the old defects that test_mer lists; AttributeError: ``compute_action_data`` calls
                # ``map_coefficients`` on a Laurent series when the quotient (b + a t)/(d + c t) of its series branch
                # has a pole at t = 0 (seen with SERIES_SEED=2, verify fix round of 3bii); the new side is still checked
                k = "old_act_raised.%s" % type(e).__name__
                st[k] = st.get(k, 0) + 1
            R = PowerSeriesRing(L, "t", default_prec=n)
            for _ in range(4):
                fl = [lift_elt(rng, c, L, p) for c in cf]
                hl = [lift_elt(rng, c, L, p) for c in ch]
                Fs, Hs = R(fl).add_bigoh(n), R(hl).add_bigoh(n)
                exact = {"mul": (Fs * Hs).padded_list(n)}
                if "inverse" in new:
                    exact["inverse"] = (~Hs).padded_list(n)
                    exact["normalize"] = (Hs / hl[0]).padded_list(n)
                if "act" in new or "act" in old:
                    exact["act"] = exact_compose(fl, moebius_exact(g, I2, I2, L, rng), n, L)
                for name, ex in exact.items():
                    for side, res, key in (("new", new, "checks"), ("old", old, "old_checks")):
                        if name not in res:
                            continue
                        for j, v in enumerate(_ib_values(I, res[name], O)):
                            st[key] += 1
                            if soundness_gap(v, ex[j]) not in (None, "inconclusive"):
                                if side == "new":
                                    st["unsound"] += 1
                                    self.fail((name, j, v, ex[j], cf, ch, g))
                                st["old_unsound"] += 1
                # valuation of F - 1 (at most n): the true valuation of a completion, capped at n
                vex = min([n] + [(x - (1 if j == 0 else 0)).valuation() for j, x in enumerate(fl)
                                 if not (x - (1 if j == 0 else 0)).is_zero()])
                self.assertEqual(I.valuation(F), vex)
                st["valuation"] += 1
        for k, v in st.items():
            count("rfii.iblift.%s" % k, v)
        print("SERIES-LIFT test_oracle_counts_ii integer_backend p=%s %s" % (p, st))
        self.assertEqual(st["unsound"], 0)
        self.assertGreater(st["checks"], 0)


@isolated
class IBLiftP2(_IBLift, unittest.TestCase):
    p = 2


@isolated
class IBLiftP3(_IBLift, unittest.TestCase):
    p = 3


@isolated
class IBLiftP5(_IBLift, unittest.TestCase):
    p = 5


@isolated
class IBLiftP7(_IBLift, unittest.TestCase):
    p = 7


# -- oracle 8: the old Mer / LogSeries functions on the lift inputs of the new ones --------------------------------------


class _OldLift:
    p = None

    def _check(self, st, name, new_vals, old_vals, ex):
        """new_vals / old_vals: claimed values (elements with their precision) or None; ex: exact values."""
        for side, vals in (("new", new_vals), ("old", old_vals)):
            if vals is None:
                continue
            for j, v in enumerate(vals):
                st["%s.%s.checks" % (name, side)] = st.get("%s.%s.checks" % (name, side), 0) + 1
                gap = soundness_gap(v, ex[j])
                if gap in (None, "inconclusive"):
                    continue
                st["%s.%s.unsound" % (name, side)] = st.get("%s.%s.unsound" % (name, side), 0) + 1
                if side == "new":
                    self.fail((name, j, v, ex[j]))

    def test_old_on_lift_inputs(self):
        from darmonpoints.theta_additive import LogSeries
        from darmonpoints.theta_additive import log_series_of_divisor as old_lsd

        p = self.p
        rng = seeded("rfii_oldlift_p%s" % p)
        st = {"inputs": 0, "new_raised": 0, "old_raised": 0}
        I2 = Matrix(ZZ, 2, 2, [1, 0, 0, 1])
        for _ in range(scaled(40)):
            fk = rng.choice(fields_for(p))
            cap = rng.choice([12, 16])
            K, L = field(fk, p, cap), big_field(fk, p, cap)
            n = rng.choice([2, 3, 5])
            M, Mo = SeriesModule(K, p, n, "mer"), _old_mer(K, p, n)

            def rand_co():
                co = [K(1)] + [K(p) ** rng.randint(0, 2) * rand_int_elt(rng, K, p) for _ in range(1, n)]
                return co[:1] + lower_precisions(rng, co[1:], prob=0.4, low=1)

            co1, co2 = rand_co(), rand_co()
            el1, el2 = M(co1, exact_poly=True), M(co2, exact_poly=True)
            f1, f2 = Mo(co1, check=False), Mo(co2, check=False)
            st["inputs"] += 1
            g = _rand_g(rng, K, p, n, rng.choice(["iwahori", "gamma0", "low_g", "general", "inexact_b"]))
            k = rng.choice([-3, -1, 2, 3])
            v = rng.randint(0, 2)
            x = K(p) ** v * rand_unit_elt(rng, K, p)
            if rng.random() < 0.4:
                x = x.add_bigoh(v + rng.randint(1, 5))
            D = [(Q.add_bigoh(Q.valuation() + rng.randint(1, 6)) if rng.random() < 0.6 else Q, m)
                 for Q, m in rand_divisor(rng, K, p, npts=2, vmin=-3, vmax=-1, repeat=False)]

            def run(fn):
                try:
                    return fn()
                except (PrecisionError, ValueError, ZeroDivisionError, ArithmeticError, TypeError, KeyError,
                        IndexError, NotImplementedError):
                    return None

            new = {"act": run(lambda: [_claimed(G, j) for G in [el1.act(g)] for j in range(n)]),
                   "evaluate": run(lambda: [el1.evaluate_at_point(x)]),
                   "product": run(lambda: [_claimed(G, j) for G in [el1 + el2] for j in range(n)]),
                   "inverse": run(lambda: [_claimed(G, j) for G in [-el1] for j in range(n)]),
                   "power": run(lambda: [_claimed(G, j) for G in [k * el1] for j in range(n)]),
                   "from_divisor": run(lambda: [_claimed(G, j) for G in [M.from_divisor(D, exact_poly=True)]
                                                for j in range(n)])}
            old = {"act": run(lambda: list(f1.left_act_by_matrix(_imm(g))._value)[:n]),
                   "evaluate": run(lambda: [f1.evaluate(x)]),
                   "product": run(lambda: list((f1 + f2)._value)[:n]),
                   "inverse": run(lambda: list((-f1)._value)[:n]),
                   "power": run(lambda: list(f1.scale_by(k)._value)[:n]),
                   "from_divisor": run(lambda: list(Mo(_old_div(K, D))._value)[:n])}
            # the log kind: divisor series, act and evaluate; old LogSeries on the old log_series_of_divisor
            Ml = SeriesModule(K, p, n, "log")
            lnew = run(lambda: Ml.from_divisor(D, exact_poly=True))
            lold = run(lambda: old_lsd(_old_div(K, D), Matrix(K, I2), n))
            LS = None if lold is None else LogSeries(lold, Matrix(K, I2))
            new["log_act"] = None if lnew is None else run(lambda: [_claimed(G, j) for G in [lnew.act(g)]
                                                                    for j in range(1, n)])
            new["log_evaluate"] = None if lnew is None else run(lambda: [lnew.evaluate_at_point(x)])
            old["log_act"] = None if LS is None else run(
                lambda: list(LS.act((Mo.compute_action_data(_imm(g), Matrix(K, I2), Matrix(K, I2)),
                                     Matrix(K, I2)))._value)[1:n])
            old["log_evaluate"] = None if LS is None else run(lambda: [LS.evaluate(x)])
            for d_ in (new, old):
                for name, vals in d_.items():
                    if vals is None:
                        st["%s_raised" % ("new" if d_ is new else "old")] += 1
            R = PowerSeriesRing(L, "t", default_prec=n)
            for _ in range(4):
                l1 = [L(1)] + [lift_elt(rng, c, L, p) for c in co1[1:]]
                l2 = [L(1)] + [lift_elt(rng, c, L, p) for c in co2[1:]]
                F1, F2 = R(l1).add_bigoh(n), R(l2).add_bigoh(n)
                ac = exact_compose(l1, moebius_exact(g, I2, I2, L, rng), n, L)
                ex = {"act": [y / ac[0] for y in ac],
                      "evaluate": [poly_value(l1, lift_elt(rng, x, L, p))],
                      "product": (F1 * F2).padded_list(n),
                      "inverse": (~F1).padded_list(n),
                      "power": (F1 ** k).padded_list(n)}
                Dl = [(lift_elt(rng, Q, L, p), m) for Q, m in D]
                ex["from_divisor"] = exact_divisor_coeffs(Dl, I2, n, L, None, "mer")
                lco = exact_divisor_coeffs(Dl, I2, n, L, None, "log")
                ex["log_act"] = exact_compose(lco, moebius_exact(g, I2, I2, L, rng), n, L)[1:]
                ex["log_evaluate"] = [poly_value(lco, lift_elt(rng, x, L, p))]
                for name in ex:
                    self._check(st, name, new[name], old[name], ex[name])
        for k_, v_ in st.items():
            count("rfii.oldlift.%s" % k_, v_)
        print("SERIES-LIFT test_oracle_counts_ii old_on_lift_inputs p=%s %s" % (p, st))
        self.assertEqual(sum(v_ for k_, v_ in st.items() if k_.endswith(".new.unsound")), 0)
        self.assertGreater(st.get("act.new.checks", 0), 0)


@isolated
class OldLiftP2(_OldLift, unittest.TestCase):
    p = 2


@isolated
class OldLiftP3(_OldLift, unittest.TestCase):
    p = 3


@isolated
class OldLiftP5(_OldLift, unittest.TestCase):
    p = 5


@isolated
class OldLiftP7(_OldLift, unittest.TestCase):
    p = 7


def tearDownModule():
    dump_counts("test_oracle_counts_ii")


if __name__ == "__main__":
    unittest.main()
