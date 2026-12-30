"""WP 3b part ii, oracle 8: random lift tests (the guard against silent precision loss) for the kinds mer, log, dlog.

Each inexact input (coefficients known to fewer digits, inexact matrix entries and points) is lifted to 4 exact
completions in the same field model with a cap larger by 40; in certified mode the series also gets random tail
coefficients obeying its declared tail bound (B2), up to 60 terms beyond ``prec`` (the omitted terms are far beyond every
claimed digit). Every claimed digit of the result must agree with the exact value of every lift (``unsound == 0``); the
claimed tail bounds of results are checked on 4 coefficients beyond ``prec``. Counts: answered, raised
(``PrecisionError``), checks, unsound; the answered ratio is asserted on the inputs where an answer is expected
(Iwahori-type matrices: z(0) integral, p | c/d; series from divisors or of Mittag-Leffler type, not the "rough" ones
whose acted constant term may be zero to its precision). p = 2 and p = 3 are always tested by name (and 5, 7).

Inputs known to strictly fewer than prec + 1 digits (``low_g``: matrix entries known to 2 .. prec digits) are included by
name: they catch an action matrix that claims prec + 1 digits (mutant M12)."""
import unittest

import sage.all  # noqa: F401
from sage.all import ZZ, Infinity, Matrix

from darmonpoints.core.errors import PrecisionError
from darmonpoints.series import mer as MER
from darmonpoints.series.charts import standard_charts
from darmonpoints.series.module import SeriesModule

from ._helpers import count, dump_counts, scaled, seeded
from ._lift import (big_field, exact_compose, exact_compose_w2, field, fields_for, lift_elt, lift_or_rep,
                    lower_precisions, moebius_exact, poly_value, rand_divisor, rand_int_elt, rand_unit_elt,
                    soundness_gap, tail_terms, to_field)

EXTRA = 60


def _rand_element(rng, M, p, low=True):
    """A random element of M (certified mode): from a divisor (tail from its points) or from random coefficients obeying
    the default tail bound of the kind at their index (default tail); some coefficients known to fewer digits."""
    K, n, kind = M.K, M.prec, M.kind
    if rng.random() < 0.5:
        if M.chart.name == "ebar":   # x_Q = p Q: points of D0 (v >= 0) give a principal unit
            D = rand_divisor(rng, K, p, npts=2, vmin=rng.choice([0, 1]), vmax=2, repeat=False)
        else:
            D = rand_divisor(rng, K, p, npts=2, vmin=-3, vmax=rng.choice([-1, -2]), repeat=False)
        el = M.from_divisor(D)
        mode = "divisor"
        if not low:
            return el, mode
        coeffs = el.coefficients()
        tail = el.tail
    else:
        # "ml": coefficients obeying the default tail bound at their index; "rough": any integral coefficients (the
        # tail concerns only the indices >= prec; low-valuation known coefficients then dominate the result tails)
        rough = rng.random() < 0.4
        mode = "rough" if rough else "ml"
        tail = MER.default_tail(kind, K)
        coeffs = []
        if rng.random() < 0.2:
            # "zero head": every known coefficient a structural zero (F = 1 + O(t^prec)), only the tail is non-trivial;
            # then the result digits come from the tail contribution alone
            mode = "zero_head"
            z = SeriesModule(K, p, n, kind).zero()
            return M(z.coefficients() if kind != "mer" else [1], tail=tail), mode
        for m in range(n):
            if (kind in ("mer", "log") and m == 0):
                coeffs.append(K(1) if kind == "mer" else K(0))
                continue
            b = 0 if rough else (max(int(tail.at(m, p)), 0) if m >= 1 else 0)
            coeffs.append(K(p) ** b * (rand_int_elt(rng, K, p) if rng.random() < 0.7 else rand_unit_elt(rng, K, p)))
    if low:
        head, rest = coeffs[:1], coeffs[1:]
        coeffs = head + lower_precisions(rng, rest, prob=0.4, low=1)
        if rest and rng.random() < 0.3:
            # an inexact zero O(p^k) with small k (it is not an exact zero: its lifts have valuation k)
            i = rng.randrange(1, n) if n > 1 else 0
            if i:
                coeffs[i] = K(0).add_bigoh(rng.randint(1, 3))
    if kind == "mer":
        return M([1] + coeffs[1:], tail=tail), mode
    return M(coeffs, tail=tail), mode


def _lift_coeffs(rng, el, L, p, U):
    """Exact completion of the coefficients of ``el`` (structural zeros and the constant 1 of mer stay exact) and, in
    certified mode, random tail coefficients up to index U."""
    n = el.prec
    out = []
    for m, (c, A) in enumerate(zip(el.coefficients(), el.precisions())):
        if A == Infinity:
            out.append(to_field(c, L) if not (el.kind == "mer" and m == 0) else L(1))
        else:
            out.append(lift_elt(rng, c, L, p))
    if not el.exact_poly and U > n:
        out += tail_terms(rng, el.tail, n, U, L, p)
    return out


def _rand_g(rng, K, p, n, cls):
    u = lambda: rand_unit_elt(rng, K, p)  # noqa: E731
    r = lambda: rand_int_elt(rng, K, p)  # noqa: E731
    if cls == "iwahori":
        g = Matrix(K, 2, 2, [u(), r(), p * r(), u()])
    elif cls == "gamma0":
        g = Matrix(K, 2, 2, [r(), r(), p * r(), u()])
    elif cls == "low_g":
        k = rng.randint(2, max(2, n))
        g = Matrix(K, 2, 2, [x.add_bigoh(k) for x in (u(), r(), p * r(), u())])
    elif cls == "general":
        g = Matrix(K, 2, 2, [r(), r(), r(), u()])
    elif cls == "inexact_b":
        # b an inexact zero: z(0) = -b/a is zero only to its precision (its lifts are not)
        g = Matrix(K, 2, 2, [u(), K(0).add_bigoh(rng.randint(1, 3)), p * r(), u()])
    else:
        raise ValueError(cls)
    return g


class _Lift:
    p = None

    def _act(self, kind, exact):
        p = self.p
        rng = seeded("lift_act_%s_%s_p%s" % (kind, exact, p))
        st = {"answered": 0, "raised": 0, "checks": 0, "unsound": 0, "inconclusive": 0, "tail_checks": 0,
              "iwahori_answered": 0, "iwahori_raised": 0, "low_g": 0}
        ch = standard_charts(None, p)
        for _ in range(scaled(30)):
            fk = rng.choice(fields_for(p))
            cap = rng.choice([12, 16])
            K, L = field(fk, p, cap), big_field(fk, p, cap)
            n = rng.choice([2, 3, 5])
            M = SeriesModule(K, p, n, kind)
            el, mode = _rand_element(rng, M, p)
            if exact:
                el = M(el.coefficients() if kind != "mer" else [1] + el.coefficients()[1:], exact_poly=True)
            cls = rng.choice(["iwahori", "gamma0", "low_g", "general", "inexact_b"])
            g = _rand_g(rng, K, p, n, cls)
            c1 = ch["e0"]
            try:
                G = el.act(g, to_chart=c1)
            except PrecisionError:
                st["raised"] += 1
                if cls == "iwahori" and mode != "rough":
                    st["iwahori_raised"] += 1
                continue
            except (ValueError, ZeroDivisionError):
                continue
            st["answered"] += 1
            st["low_g"] += cls == "low_g"
            if cls == "iwahori" and mode != "rough":
                st["iwahori_answered"] += 1
            I = Matrix(ZZ, 2, 2, [1, 0, 0, 1])
            U = n if exact else n + EXTRA
            extra = 0 if exact or not isinstance(G.tail, MER.TailBound) else 4
            for _ in range(4):
                co = _lift_coeffs(rng, el, L, p, U)
                abcd = moebius_exact(g, I, I, L, rng)
                m = n + extra
                if kind == "dlog":
                    ex = exact_compose_w2(co, abcd, m, L)
                else:
                    ex = exact_compose(co, abcd, m, L)
                if kind == "mer":
                    ex = [x / ex[0] for x in ex]
                elif kind == "log":
                    ex = [L(0)] + ex[1:]
                for j in range(n):
                    gap = soundness_gap(G.coefficients()[j].add_bigoh(G.precisions()[j])
                                        if G.precisions()[j] != Infinity else G.coefficients()[j], ex[j])
                    st["checks"] += 1
                    if gap == "inconclusive":
                        st["inconclusive"] += 1
                    elif gap is not None:
                        st["unsound"] += 1
                        self.assertIsNone(gap, (kind, exact, cls, j, G, ex[j]))
                for j in range(n, m):
                    b = G.tail.at(j, p)
                    st["tail_checks"] += 1
                    if not ex[j].is_zero() and ex[j].valuation() < b:
                        st["unsound"] += 1
                        self.fail(("tail", kind, j, b, ex[j].valuation(), G.tail))
        tag = "lift.act.%s.%s" % (kind, "exact" if exact else "certified")
        for k, v in st.items():
            count("%s.%s" % (tag, k), v)
        print("SERIES-LIFT test_lift_ii %s p=%s %s" % (tag, p, st))
        self.assertEqual(st["unsound"], 0)
        self.assertGreater(st["answered"], 0)
        self.assertLessEqual(st["inconclusive"], st["checks"] // 10)
        # B4: on the Iwahori-type matrices an answer is expected (ratio threshold 0.95; no PrecisionError)
        if st["iwahori_answered"] + st["iwahori_raised"]:
            self.assertGreaterEqual(st["iwahori_answered"], 0.95 * (st["iwahori_answered"] + st["iwahori_raised"]))

    def test_act_mer_certified(self):
        self._act("mer", False)

    def test_act_log_certified(self):
        self._act("log", False)

    def test_act_dlog_certified(self):
        self._act("dlog", False)

    def test_act_mer_exact(self):
        self._act("mer", True)

    def test_act_log_exact(self):
        self._act("log", True)

    def test_act_dlog_exact(self):
        self._act("dlog", True)

    def test_divisor_tails(self):
        """The tail bounds claimed by from_divisor (mer: v >= r m; log: v >= r m - e v_p(m); dlog: v >= r (m + 1))
        hold on the exact coefficients beyond prec, for completions of the points; the bound is attained by single
        points (so a bound one digit too high fails)."""
        p = self.p
        rng = seeded("lift_divtails_p%s" % p)
        st = {"checks": 0, "unsound": 0, "attained": 0}
        for _ in range(scaled(30)):
            fk = rng.choice(fields_for(p))
            cap = 14
            K, L = field(fk, p, cap), big_field(fk, p, cap)
            n = rng.choice([2, 3, 4])
            D = rand_divisor(rng, K, p, npts=rng.randint(1, 2), vmin=-3, vmax=-1, repeat=False)
            for kind in ("mer", "log", "dlog"):
                el = SeriesModule(K, p, n, kind).from_divisor(D)
                T = el.tail
                for _ in range(2):
                    Dl = [(lift_elt(rng, Q, L, p), m) for Q, m in D]
                    from ._lift import exact_divisor_coeffs
                    ex = exact_divisor_coeffs(Dl, Matrix(ZZ, 2, 2, [1, 0, 0, 1]), n + 6, L, None, kind)
                    for j in range(n, n + 6):
                        st["checks"] += 1
                        b = T.at(j, p)
                        if not ex[j].is_zero():
                            if ex[j].valuation() < b:
                                st["unsound"] += 1
                                self.fail((kind, j, T, ex[j].valuation(), D))
                            st["attained"] += ex[j].valuation() == b
        for k, v in st.items():
            count("lift.divisor_tails.%s" % k, v)
        self.assertEqual(st["unsound"], 0)
        self.assertGreater(st["attained"], 0)

    def test_evaluate(self):
        """evaluate_at_point (mer, log, dlog), eval_dlog (mer, log), evaluate_derivative (mer) at points with an
        integral chart coordinate (some inexact), certified mode, in the charts e0 and ebar."""
        p = self.p
        rng = seeded("lift_eval_p%s" % p)
        st = {"answered": 0, "raised": 0, "checks": 0, "unsound": 0, "inconclusive": 0}
        ch = standard_charts(None, p)
        for _ in range(scaled(40)):
            fk = rng.choice(fields_for(p))
            cap = rng.choice([12, 16])
            K, L = field(fk, p, cap), big_field(fk, p, cap)
            n = rng.choice([2, 3, 5])
            kind = rng.choice(["mer", "log", "dlog"])
            cname = rng.choice(["e0", "ebar"])
            c = ch[cname]
            M = SeriesModule(K, p, n, kind, chart=c)
            el, _ = _rand_element(rng, M, p)
            # a point with integral coordinate: e0: v(x) >= 0; ebar: v(x) <= -1
            v = rng.randint(0, 2) if cname == "e0" else -rng.randint(1, 3)
            x = K(p) ** v * rand_unit_elt(rng, K, p)
            if rng.random() < 0.4:
                x = x.add_bigoh(v + rng.randint(1, 5))
            ops = [("value", el.evaluate_at_point)]
            if kind != "dlog":
                ops.append(("dlog", el.eval_dlog))
            if kind == "mer":
                ops.append(("derivative", el.evaluate_derivative))
            P = c.matrix
            for name, fn in ops:
                try:
                    val = fn(x)
                except PrecisionError:
                    st["raised"] += 1
                    continue
                st["answered"] += 1
                for _ in range(4):
                    co = _lift_coeffs(rng, el, L, p, n + EXTRA)
                    xl = lift_or_rep(rng, x, L, p)
                    a, b, cc, d = [L(e) for e in P.list()]
                    t = (a * xl + b) / (cc * xl + d)
                    chain = (a * d - b * cc) / (cc * xl + d) ** 2
                    if name == "value":
                        e = poly_value(co, t) * (chain if kind == "dlog" else 1)
                    elif name == "derivative":
                        e = poly_value([k * co[k] for k in range(1, len(co))], t) * chain
                    else:
                        dv = poly_value([k * co[k] for k in range(1, len(co))], t)
                        e = (dv / poly_value(co, t) if kind == "mer" else dv) * chain
                    gap = soundness_gap(val, e)
                    st["checks"] += 1
                    if gap == "inconclusive":
                        st["inconclusive"] += 1
                    elif gap is not None:
                        st["unsound"] += 1
                        self.assertIsNone(gap, (kind, name, cname, val, e, el))
        for k, v in st.items():
            count("lift.evaluate.%s" % k, v)
        print("SERIES-LIFT test_lift_ii evaluate p=%s %s" % (p, st))
        self.assertEqual(st["unsound"], 0)
        self.assertGreater(st["answered"], 0)

    def test_mer_ops(self):
        """product, inverse, power (mer, certified mode, with tails) and from_divisor with inexact points: claimed
        digits and claimed tail bounds against exact completions."""
        p = self.p
        rng = seeded("lift_ops_p%s" % p)
        st = {"answered": 0, "raised": 0, "checks": 0, "unsound": 0, "tail_checks": 0}
        from sage.all import PowerSeriesRing

        for _ in range(scaled(30)):
            fk = rng.choice(fields_for(p))
            cap = rng.choice([12, 16])
            K, L = field(fk, p, cap), big_field(fk, p, cap)
            n = rng.choice([2, 3, 5])
            M = SeriesModule(K, p, n, "mer")
            F1, F2 = _rand_element(rng, M, p)[0], _rand_element(rng, M, p)[0]
            k = rng.choice([-3, -1, 2, 3])
            ops = [("product", F1 + F2, [F1, F2]), ("inverse", -F1, [F1]), ("power", k * F1, [F1])]
            # from_divisor with inexact points
            D = [(Q.add_bigoh(Q.valuation() + rng.randint(1, 6)), m) for Q, m in
                 rand_divisor(rng, K, p, npts=2, vmin=-3, vmax=-1, repeat=False)]
            ops.append(("from_divisor", M.from_divisor(D), None))
            R = PowerSeriesRing(L, "t", default_prec=n + 4)
            for name, res, ins in ops:
                st["answered"] += 1
                for _ in range(4):
                    if name == "from_divisor":
                        t = R.gen()
                        ex = R(1)
                        for Q, m in D:
                            ex = (ex * (1 - t / lift_elt(rng, Q, L, p)) ** m).add_bigoh(n + 4)
                    else:
                        fs = [R(_lift_coeffs(rng, f, L, p, n + EXTRA)).add_bigoh(n + 4) for f in ins]
                        ex = (fs[0] * fs[1] if name == "product" else ~fs[0] if name == "inverse" else fs[0] ** k)
                    ex = ex.padded_list(n + 4)
                    for j in range(n):
                        A = res.precisions()[j]
                        val = res.coefficients()[j] if A == Infinity else res.coefficients()[j].add_bigoh(A)
                        gap = soundness_gap(val, ex[j]) if j else (None if (ex[0] - 1).is_zero() else 0)
                        st["checks"] += 1
                        if gap not in (None, "inconclusive"):
                            st["unsound"] += 1
                            self.fail((name, j, val, ex[j]))
                    if isinstance(res.tail, MER.TailBound):
                        for j in range(n, n + 4):
                            st["tail_checks"] += 1
                            if not ex[j].is_zero() and ex[j].valuation() < res.tail.at(j, p):
                                st["unsound"] += 1
                                self.fail(("tail", name, j, res.tail, ex[j].valuation()))
        for k_, v in st.items():
            count("lift.mer_ops.%s" % k_, v)
        print("SERIES-LIFT test_lift_ii mer_ops p=%s %s" % (p, st))
        self.assertEqual(st["unsound"], 0)


class LiftP2(_Lift, unittest.TestCase):
    p = 2


class LiftP3(_Lift, unittest.TestCase):
    p = 3


class LiftP5(_Lift, unittest.TestCase):
    p = 5


class LiftP7(_Lift, unittest.TestCase):
    p = 7


def tearDownModule():
    dump_counts("test_lift_ii")


if __name__ == "__main__":
    unittest.main()
