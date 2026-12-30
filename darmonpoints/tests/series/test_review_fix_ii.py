"""WP 3b part ii, review fixes (review_ii): one class per finding.

F1  series inputs known modulo t^k, k < prec (Sage power series with O(t^k), shorter TruncatedSeries) raise
    PrecisionError instead of padding the unknown coefficients with exact zeros (reviewer's probe: a wrong certified
    digit of evaluate_at_point).
F3  truncating an element with a tail to a smaller prec: the dropped coefficients join the tail (lift test; the
    reviewer's mutant R8 survived every other test).
F4  the default tails of the kinds checked against the mathematics (exact series), not against literals: the log
    default is attained by log(1 - pi t) at m = p^k (mutant R7: L = 0), the mer default by 1/(1 - pi t), and the dlog
    default is the derivative of the log default (derivative_tail; mutant R2) and holds on the derivatives of series
    that attain the log default.
F5  ramified K: the typed error names the way out (an explicit chart), and the e-dependent tails, act and evaluate are
    lift-tested on Q_p(sqrt p) for p = 2, 3, 5 with a hand-built identity chart.
F6  (a) exact polynomial vs series with a tail: documented inequality, pinned; (b) given coefficients of index >= prec
    that contradict the tail raise ValueError (they used to be dropped silently).

p = 2, 3, 5, 7 by name in every class with a prime. Seeds printed (``seeded``)."""
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Infinity, Matrix, PowerSeriesRing, Qp, Qq, identity_matrix

from darmonpoints.core.errors import PrecisionError
from darmonpoints.padic.truncated import TruncatedSeries
from darmonpoints.series import mer as MER
from darmonpoints.series.charts import Chart, ChartDomain
from darmonpoints.series.module import SeriesModule

from ._helpers import count, dump_counts, scaled, seeded
from ._lift import (big_field, exact_compose, exact_compose_w2, field, fields_for, lift_elt, poly_value,
                    rand_int_elt, rand_unit_elt, soundness_gap, tail_terms, to_field)

EXTRA = 60


def _ramified(p, cap):
    return Qp(p, cap).extension(QQ["x"]([-p, 0, 1]), names="w")


def _id_chart(p):
    return Chart("id", identity_matrix(ZZ, 2), ChartDomain(p))


def _pi(K):
    """A uniformizer of K."""
    return K.gen() if K.absolute_e() > 1 else K(K.prime())


# -- F1 ----------------------------------------------------------------------------------------------------------------


class _F1:
    p = None

    def test_short_series_raise(self):
        p = self.p
        rng = seeded("rfii_f1_p%s" % p)
        n_cases = 0
        for _ in range(scaled(24)):
            fk = rng.choice(fields_for(p))
            K = field(fk, p, rng.choice([10, 20]))
            n = rng.randint(2, 6)
            kind = rng.choice(["mer", "log", "dlog"])
            M = SeriesModule(K, p, n, kind)
            pi = _pi(K)
            # coefficients that obey the default tail of the kind at every index (so that complete inputs are valid)
            T = MER.default_tail(kind, K)
            co = [K(1) if kind == "mer" else K(0) if kind == "log" else pi * rand_int_elt(rng, K, p)]
            co += [pi ** max(int(T.at(m, p)), 0) * rand_int_elt(rng, K, p) for m in range(1, n + 3)]
            k = rng.randint(1, n - 1)
            R = PowerSeriesRing(K, "t")
            short = [R(co[:k]).add_bigoh(k), TruncatedSeries(K, co[:k], k)]
            for x in short:
                for ep in (False, True):
                    with self.assertRaises(PrecisionError):
                        M(x, exact_poly=ep)
                    n_cases += 1
            # complete inputs (precision n or more; polynomials) are still accepted, with the given coefficients
            ref = M(co[:n])           # a list is a polynomial (unchanged path)
            for x in [R(co[:n + 2]).add_bigoh(n + 2), R(co[:n]).add_bigoh(n), TruncatedSeries(K, co[:n + 1], n + 1),
                      K["t"](co[:n])]:
                y = M(x)
                self.assertEqual(y.precisions(), ref.precisions(), x)
                for j in range(n):
                    self.assertTrue((y.coefficients()[j] - ref.coefficients()[j]).is_zero(), (x, j))
                n_cases += 1
        count("rfii.f1.cases", n_cases)

    def test_reviewer_probe(self):
        """The reviewer's case: 1 + 5t + O(t^2) used to evaluate to 1 + 5 + O(5^4) at t = 1, while the admissible
        completion 1 + 5t + 25t^2 gives 1 + 5 + 5^2 + O(5^4)."""
        p = self.p
        K = Qp(p, 10)
        M = SeriesModule(K, p, 4, "mer")
        R = PowerSeriesRing(K, "t")
        t = R.gen()
        with self.assertRaises(PrecisionError):
            M((1 + p * t).add_bigoh(2))
        with self.assertRaises(PrecisionError):
            M(TruncatedSeries(K, [1, p], 2))
        with self.assertRaises(PrecisionError):
            SeriesModule(K, p, 4, "log")((p * t).add_bigoh(2))
        # the true series known to 3 terms gives the digit that the padded input claimed wrongly
        a = M((1 + p * t + p**2 * t**2).add_bigoh(4))
        b = M([1, p, p**2])
        self.assertEqual(a.precisions(), b.precisions())
        self.assertTrue((a.evaluate_at_point(K(1)) - (1 + p + p**2)).add_bigoh(4).is_zero())
        count("rfii.f1.probe", 4)


class F1ShortSeriesP2(_F1, unittest.TestCase):
    p = 2


class F1ShortSeriesP3(_F1, unittest.TestCase):
    p = 3


class F1ShortSeriesP5(_F1, unittest.TestCase):
    p = 5


class F1ShortSeriesP7(_F1, unittest.TestCase):
    p = 7


# -- F3 ----------------------------------------------------------------------------------------------------------------


class _F3:
    p = None

    def test_truncation_tail_lift(self):
        """An element of prec n1 (coefficients of any valuation at the indices n .. n1 - 1, the declared tail for
        indices >= n1) truncated into prec n < n1: every claimed digit and the claimed tail bound of the result hold
        for exact completions (coefficients lifted, random tail terms obeying the declared tail)."""
        p = self.p
        rng = seeded("rfii_f3_p%s" % p)
        st = {"inputs": 0, "checks": 0, "tail_checks": 0, "unsound": 0, "tight": 0}
        for _ in range(scaled(40)):
            fk = rng.choice(fields_for(p))
            cap = rng.choice([12, 16])
            K, L = field(fk, p, cap), big_field(fk, p, cap)
            n1 = rng.randint(3, 6)
            n = rng.randint(1, n1 - 1)
            kind = rng.choice(["mer", "log", "dlog"])
            mode = rng.choice(["default", "default", "zero", "vp"])
            if mode == "default":
                tail = MER.default_tail(kind, K)
            elif mode == "zero":
                tail = MER.TailBound(Infinity)
            else:
                tail = MER.TailBound(0, 1, 1, vp=True)
            co = [K(1) if kind == "mer" else K(0) if kind == "log" else rand_int_elt(rng, K, p)]
            for m in range(1, n1):
                c = K(p) ** rng.randint(0, 3) * rand_unit_elt(rng, K, p)
                if rng.random() < 0.3:
                    c = c.add_bigoh(c.valuation() + rng.randint(1, 4))
                co.append(c)
            # a unit at one dropped index: below every default bound there, so the dropped part decides the tail
            co[rng.randint(max(n, 1), n1 - 1)] = rand_unit_elt(rng, K, p)
            el = SeriesModule(K, p, n1, kind)(co, tail=tail)
            T = SeriesModule(K, p, n, kind)(el)
            st["inputs"] += 1
            self.assertEqual(T.precisions(), el.precisions()[:n])
            self.assertIsInstance(T.tail, MER.TailBound)
            for _ in range(4):
                ex = []
                for m, (c, A) in enumerate(zip(el.coefficients(), el.precisions())):
                    ex.append(to_field(c, L) if A == Infinity else lift_elt(rng, c, L, p))
                ex += tail_terms(rng, el.tail, n1, n1 + EXTRA, L, p)
                for j in range(n):
                    A = T.precisions()[j]
                    v = T.coefficients()[j] if A == Infinity else T.coefficients()[j].add_bigoh(A)
                    st["checks"] += 1
                    if soundness_gap(v, ex[j]) not in (None, "inconclusive"):
                        st["unsound"] += 1
                        self.fail(("coefficient", kind, mode, j, v, ex[j]))
                for j in range(n, n1 + 4):
                    b = T.tail.at(j, p)
                    st["tail_checks"] += 1
                    if not ex[j].is_zero():
                        if ex[j].valuation() < b:
                            st["unsound"] += 1
                            self.fail(("tail", kind, mode, n, n1, j, b, ex[j].valuation(), T.tail, el.tail))
                        st["tight"] += ex[j].valuation() == b
        for k, v in st.items():
            count("rfii.f3.%s" % k, v)
        print("SERIES-LIFT test_review_fix_ii truncation p=%s %s" % (p, st))
        self.assertEqual(st["unsound"], 0)
        self.assertGreater(st["tight"], 0)

    def test_zero_tail_polynomial(self):
        """The reviewer's case: a polynomial with a zero tail truncated: its dropped coefficient enters the tail."""
        p = self.p
        K = Qp(p, 10)
        F = SeriesModule(K, p, 4, "mer")([1, 0, 0, 1], tail=MER.TailBound(Infinity))
        self.assertEqual(SeriesModule(K, p, 3, "mer")(F).tail, MER.TailBound(0, 0, 0))
        G = SeriesModule(K, p, 5, "log")([0, p, 0, p**2, p], tail=MER.default_tail("log", K))
        T = SeriesModule(K, p, 3, "log")(G).tail
        self.assertLessEqual(T.at(3, p), 2)
        self.assertLessEqual(T.at(4, p), 1)
        count("rfii.f3.examples", 2)


class F3TruncationTailP2(_F3, unittest.TestCase):
    p = 2


class F3TruncationTailP3(_F3, unittest.TestCase):
    p = 3


class F3TruncationTailP5(_F3, unittest.TestCase):
    p = 5


class F3TruncationTailP7(_F3, unittest.TestCase):
    p = 7


# -- F4 ----------------------------------------------------------------------------------------------------------------


def _default_fields(p):
    out = [(Qp(p, 30), None), (Qq(ZZ(p) ** 2, 30, names="g"), None)]
    out.append((_ramified(p, 30), _id_chart(p)))
    return out


class _F4:
    p = None

    def test_default_tails_against_exact_series(self):
        p = self.p
        st = {"checks": 0, "attained_log": 0, "attained_mer": 0, "attained_dlog": 0}
        for K, chart in _default_fields(p):
            e = int(K.absolute_e())
            pi = _pi(K)
            U = 3 * p**2 + 3
            mods = {k: SeriesModule(K, p, 2, k, chart=chart) for k in ("mer", "log", "dlog")}
            # log(1 - pi t) = -sum pi^m t^m / m: v = m - e v_p(m), equal to the default m - e floor(log_p m) at p^k
            ell = [K(0)] + [-pi**m / m for m in range(1, U + 1)]
            L = mods["log"](ell[:2])
            self.assertEqual(L.tail, MER.default_tail("log", K))
            for m in range(2, U):
                b = L.tail.at(m, p)
                v = ell[m].valuation()
                st["checks"] += 1
                self.assertLessEqual(b, v, ("log", K, m))
                if ZZ(m).is_power_of(p):
                    self.assertEqual(b, v, ("log default not attained", K, m))
                    st["attained_log"] += 1
            # 1/(1 - pi t) = sum pi^m t^m: v(F_m) = m, the mer default everywhere
            F = mods["mer"]([1, pi])
            for m in range(2, U):
                self.assertEqual(F.tail.at(m, p), m)
                st["checks"] += 1
                st["attained_mer"] += 1
            # dlog: the derivative of the log default (the documented derivation), sound on the derivative of a
            # series that attains the log default at every index (ell_j = pi^j / p^floor(log_p j))
            fl = lambda j: MER._floor_log(j, p)  # noqa: E731
            lt = [K(0)] + [pi**j / ZZ(p) ** fl(j) for j in range(1, U + 2)]
            D = [(m + 1) * lt[m + 1] for m in range(U + 1)]
            d = mods["dlog"](D[:2])
            self.assertEqual(d.tail, MER.derivative_tail(MER.default_tail("log", K), p, e))
            self.assertEqual(d.tail, MER.derivative_tail(mods["log"](lt[:2]).tail, p, e))
            for m in range(2, U):
                b = d.tail.at(m, p)
                v = D[m].valuation()
                st["checks"] += 1
                self.assertLessEqual(b, v, ("dlog", K, m))
                st["attained_dlog"] += v - b <= 1
            # the dlog of 1 - pi t: -pi^(m+1), valuation m + 1
            dd = mods["dlog"]([-pi, -pi**2])
            for m in range(2, U):
                self.assertLessEqual(dd.tail.at(m, p), m + 1)
                st["checks"] += 1
        for k, v in st.items():
            count("rfii.f4.%s" % k, v)
        self.assertGreater(st["attained_log"], 0)


class F4DefaultTailsP2(_F4, unittest.TestCase):
    p = 2


class F4DefaultTailsP3(_F4, unittest.TestCase):
    p = 3


class F4DefaultTailsP5(_F4, unittest.TestCase):
    p = 5


class F4DefaultTailsP7(_F4, unittest.TestCase):
    p = 7


# -- F5 ----------------------------------------------------------------------------------------------------------------


def _ram_lift(rng, x, L, p):
    """A random exact completion in the ramified L of x (known modulo w^A): representative + w^A * random."""
    A = x.precision_absolute()
    y = to_field(x, L)
    if A == Infinity:
        return y
    return y + L.gen() ** int(A) * rand_int_elt(rng, L, p)


def _ram_tail_terms(rng, tail, prec, upto, L, p):
    out = []
    w = L.gen()
    for i in range(prec, upto):
        b = tail.at(i, p)
        if b == Infinity:
            out.append(L(0))
            continue
        b = max(int(b), -50)
        u = rand_unit_elt(rng, L, p) if rng.random() < 0.34 else rand_int_elt(rng, L, p)
        out.append(w**b * u)
    return out


class _F5:
    p = None

    def test_default_chart_error_names_the_chart(self):
        E = _ramified(self.p, 10)
        for kind in ("mer", "log", "dlog"):
            with self.assertRaisesRegex(NotImplementedError, r"chart=") as cm:
                SeriesModule(E, self.p, 3, kind)
            self.assertIn("ramified", str(cm.exception))
        # with a chart the module exists; IntegerBackend itself refuses ramified K (test_integer_backend.test_raises
        # builds the module without a chart, so its NotImplementedError came from the chart, not from the backend)
        M = SeriesModule(E, self.p, 3, "mer", chart=_id_chart(self.p))
        with self.assertRaisesRegex(NotImplementedError, "Only implemented for Qp"):
            MER.IntegerBackend(M)
        count("rfii.f5.typed_error", 4)

    def test_ramified_lift(self):
        """act (certified mode, with tails) and evaluate_at_point of the three kinds over Q_p(sqrt p) with the identity
        chart: every claimed digit and claimed result tail holds for exact completions (in the same field model with a
        cap larger by 40; coefficients known modulo w^A lifted by w^A * random, tails by random terms at the bound)."""
        p = self.p
        rng = seeded("rfii_f5_p%s" % p)
        st = {"answered": 0, "raised": 0, "checks": 0, "tail_checks": 0, "unsound": 0, "inconclusive": 0,
              "eval_answered": 0, "eval_raised": 0}
        ch = _id_chart(p)
        I = Matrix(ZZ, 2, 2, [1, 0, 0, 1])
        for _ in range(scaled(30)):
            cap = rng.choice([12, 16])
            K, L = _ramified(p, cap), _ramified(p, cap + 40)
            w = K.gen()
            n = rng.choice([2, 3, 5])
            kind = rng.choice(["mer", "log", "dlog"])
            M = SeriesModule(K, p, n, kind, chart=ch)
            if rng.random() < 0.5:
                D = []
                for _ in range(rng.randint(1, 2)):
                    x = w ** rng.randint(1, 4) * rand_unit_elt(rng, K, p)   # x_Q = 1/Q in the identity chart
                    D.append((1 / x, rng.choice([1, -1, 2])))
                el = M.from_divisor(D)
            else:
                T = MER.default_tail(kind, K)
                co = [K(1) if kind == "mer" else K(0) if kind == "log" else w * rand_int_elt(rng, K, p)]
                for m in range(1, n):
                    c = w ** max(int(T.at(m, p)), 0) * rand_int_elt(rng, K, p)
                    if rng.random() < 0.4 and not c.is_zero():
                        c = c.add_bigoh(c.valuation() + rng.randint(1, 4))
                    co.append(c)
                el = M(co)
            u = lambda: K(1) + w * rand_int_elt(rng, K, p)  # noqa: E731
            r = lambda: rand_int_elt(rng, K, p)  # noqa: E731
            cls = rng.choice(["iwahori", "low_g"])
            g = Matrix(K, 2, 2, [u(), r(), p * r(), u()])
            if cls == "low_g":
                k = rng.randint(2, 2 * n + 2)
                g = Matrix(K, 2, 2, [x.add_bigoh(k) for x in g.list()])

            def completion():
                co = []
                for m, (c, A) in enumerate(zip(el.coefficients(), el.precisions())):
                    co.append(to_field(c, L) if A == Infinity else _ram_lift(rng, c, L, p))
                return co + _ram_tail_terms(rng, el.tail, n, n + EXTRA, L, p)

            try:
                G = el.act(g)
            except PrecisionError:
                st["raised"] += 1
                G = None
            if G is not None:
                st["answered"] += 1
                extra = 4 if isinstance(G.tail, MER.TailBound) else 0
                for _ in range(4):
                    co = completion()
                    gl = Matrix(L, 2, 2, [_ram_lift(rng, x, L, p) for x in g.list()])
                    a, b, c, d = gl.list()
                    abcd = (d, -b, -c, a)          # identity charts: P0 adj(P1 g) = adj(g)
                    m = n + extra
                    ex = exact_compose_w2(co, abcd, m, L) if kind == "dlog" else exact_compose(co, abcd, m, L)
                    if kind == "mer":
                        ex = [x / ex[0] for x in ex]
                    elif kind == "log":
                        ex = [L(0)] + ex[1:]
                    for j in range(n):
                        A = G.precisions()[j]
                        val = G.coefficients()[j] if A == Infinity else G.coefficients()[j].add_bigoh(A)
                        gap = soundness_gap(val, ex[j])
                        st["checks"] += 1
                        if gap == "inconclusive":
                            st["inconclusive"] += 1
                        elif gap is not None:
                            st["unsound"] += 1
                            self.fail(("act", kind, cls, j, val, ex[j]))
                    for j in range(n, m):
                        st["tail_checks"] += 1
                        if not ex[j].is_zero() and ex[j].valuation() < G.tail.at(j, p):
                            st["unsound"] += 1
                            self.fail(("act tail", kind, j, G.tail, ex[j].valuation()))
            # evaluate at a point of integral coordinate (some inexact)
            v = rng.randint(0, 3)
            x = w**v * rand_unit_elt(rng, K, p)
            if rng.random() < 0.4:
                x = x.add_bigoh(v + rng.randint(1, 5))
            try:
                val = el.evaluate_at_point(x)
            except PrecisionError:
                st["eval_raised"] += 1
                continue
            st["eval_answered"] += 1
            for _ in range(4):
                co = completion()
                e = poly_value(co, _ram_lift(rng, x, L, p))
                gap = soundness_gap(val, e)
                st["checks"] += 1
                if gap == "inconclusive":
                    st["inconclusive"] += 1
                elif gap is not None:
                    st["unsound"] += 1
                    self.fail(("evaluate", kind, x, val, e))
        for k, v in st.items():
            count("rfii.f5.%s" % k, v)
        print("SERIES-LIFT test_review_fix_ii ramified p=%s %s" % (p, st))
        self.assertEqual(st["unsound"], 0)
        self.assertGreater(st["answered"], 0)
        self.assertGreater(st["eval_answered"], 0)
        self.assertLessEqual(st["inconclusive"], st["checks"] // 10)


class F5RamifiedP2(_F5, unittest.TestCase):
    p = 2


class F5RamifiedP3(_F5, unittest.TestCase):
    p = 3


class F5RamifiedP5(_F5, unittest.TestCase):
    p = 5


# -- F6 ----------------------------------------------------------------------------------------------------------------


class _F6:
    p = None

    def test_exact_poly_never_equals_tailed(self):
        """(a) documented: an exact polynomial and a series with a tail are different structures."""
        p = self.p
        K = Qp(p, 10)
        for kind, co in (("mer", [1, p]), ("log", [0, p]), ("dlog", [p, p])):
            M = SeriesModule(K, p, 3, kind)
            a, b = M(co), M(co, exact_poly=True)
            self.assertIsNone(a.equal_to_precision(b))
            self.assertNotEqual(a, b)
            self.assertEqual(hash(a), hash(b))
            self.assertIsNotNone(a.equal_to_precision(M(co, tail=MER.TailBound(5))))
        from darmonpoints.series.module import SeriesElement

        self.assertIn("exact polynomial", SeriesElement.equal_to_precision.__doc__)
        count("rfii.f6a", 3)

    def test_contradicting_coefficients(self):
        """(b) a given coefficient of index >= prec (dropped) whose known valuation is below the tail bound raises
        ValueError, for the default tail and for a given one; coefficients at the bound, unknown ones (zero to their
        precision), tail=None and exact polynomials are accepted. The visible coefficients (index < prec) are not
        checked against the default tail (an assumption of the caller, B2): the reviewer's [1, 1, 1, 1] is accepted,
        and is_ml_integral says that it does not satisfy v(F_m) >= m."""
        p = self.p
        rng = seeded("rfii_f6b_p%s" % p)
        n_cases = 0
        for fk in fields_for(p):
            K = field(fk, p, 12)
            R = PowerSeriesRing(K, "t")
            for kind in ("mer", "log", "dlog"):
                M = SeriesModule(K, p, 4, kind)
                T = MER.default_tail(kind, K)
                c0 = K(1) if kind == "mer" else K(0) if kind == "log" else K(p)
                good = [c0] + [K(p) ** max(int(T.at(m, p)), 0) * rand_unit_elt(rng, K, p) for m in range(1, 7)]
                ref = M(good[:4])
                for x in (good, good[:4] + [K(0).add_bigoh(1)], R(good).add_bigoh(7)):
                    y = M(x)                                       # at the bound / unknown: accepted, same element
                    self.assertEqual(y.precisions(), ref.precisions())
                    self.assertIsNotNone(y.equal_to_precision(ref))
                for i in range(1, 7):
                    bad = list(good)
                    bad[i] = rand_unit_elt(rng, K, p)
                    if i >= 4:
                        for tl in (MER.TailBound(1, 1), T):
                            with self.assertRaises(ValueError):
                                M(bad, tail=tl)
                        with self.assertRaises(ValueError):
                            M(bad)
                        with self.assertRaises(ValueError):
                            M(R(bad).add_bigoh(7))
                        self.assertIsNotNone(M(bad, tail=MER.TailBound(0)))     # consistent with a weaker tail
                    else:
                        self.assertEqual(M(bad).tail, T)                   # visible part: the caller's assumption
                        if kind == "mer":
                            self.assertFalse(MER.is_ml_integral(M(bad)))
                    self.assertIsNone(M(bad, tail=None).tail)
                    self.assertTrue(M(bad, exact_poly=True).exact_poly)
                    n_cases += 1
            M = SeriesModule(K, p, 4, "mer")
            self.assertEqual(M([1, 1, 1, 1]).tail, MER.TailBound(0, 1))
            with self.assertRaises(ValueError):
                M([1, 1, 1, 1, 1])
        count("rfii.f6b.cases", n_cases)


class F6SemanticsP2(_F6, unittest.TestCase):
    p = 2


class F6SemanticsP3(_F6, unittest.TestCase):
    p = 3


class F6SemanticsP5(_F6, unittest.TestCase):
    p = 5


class F6SemanticsP7(_F6, unittest.TestCase):
    p = 7


def tearDownModule():
    dump_counts("test_review_fix_ii")


if __name__ == "__main__":
    unittest.main()
