"""WP 3b part ii: the kinds "log" and "dlog" against the old ``theta_additive.LogSeries`` and
``log_series_of_divisor`` (oracle 4), and the internal identities dlog(act F) = act(dlog F) (weight 2, chain rule).

Comparisons to the smaller precision, precisions recorded; exact-polynomial mode for the old semantics (B2). The old
``MeromorphicFunctions`` (for the old action data) monkey-patches Sage, so the classes run in a forked child."""
import unittest

import sage.all  # noqa: F401
from sage.all import ZZ, Infinity, Matrix, Qp

from darmonpoints.core.errors import PrecisionError
from darmonpoints.series import mer as MER
from darmonpoints.series.module import SeriesModule

from ._helpers import count, dump_counts, isolated, scaled, seeded
from ._lift import (agree, big_field, chart_matrices, chart_of, compare, exact_compose, exact_compose_w2,
                    exact_divisor_coeffs, field, fields_for, lift_or_rep, moebius_exact, poly_value, rand_divisor,
                    rand_unit_elt)
from .test_mer import _imm, _old_div, _old_mer, _rand_matrix


class _Additive:
    p = None

    def test_log_series_of_divisor_vs_old(self):
        from darmonpoints.theta_additive import log_series_of_divisor as old_lsd

        p = self.p
        rng = seeded("add_lsd_p%s" % p)
        stats = {"compared": 0, "new_lower": 0}
        n = 0
        for _ in range(scaled(50)):
            kind = rng.choice(fields_for(p))
            cap = rng.choice([10, 20])
            K = field(kind, p, cap)
            prec = rng.choice([1, 2, 5, 9])
            P = rng.choice(chart_matrices(p, rng))
            D = rand_divisor(rng, K, p, npts=rng.randint(1, 3), vmin=-3, vmax=0)
            M = SeriesModule(K, p, prec, "log", chart=chart_of(P, p))
            try:
                L = M.from_divisor(D, exact_poly=True)
            except NotImplementedError:
                with self.assertRaises(NotImplementedError):
                    old_lsd(_old_div(K, D), Matrix(K, P), prec)
                count("log.lsd.same_raise_not_principal")
                continue
            except ZeroDivisionError:
                continue
            old = old_lsd(_old_div(K, D), Matrix(K, P), prec)
            # the old constant term is O(p^prec), the new one an exact 0 (the log kind)
            self.assertEqual(L.precisions()[0], Infinity)
            Lb = big_field(kind, p, cap)
            ex = lambda r, D=D, P=P, prec=prec, Lb=Lb: exact_divisor_coeffs(D, P, prec, Lb, r, "log")[1:]  # noqa
            compare(self, L.coefficients()[1:], L.precisions()[1:], list(old)[1:], "lsd", stats, exact_fn=ex)
            n += 1
        count("log.lsd.old_overclaim_proven", stats.get("old_overclaim_proven", 0))
        count("log.lsd.vs_old.inputs", n)
        count("log.lsd.vs_old.coefficients", stats["compared"])

    def test_logseries_vs_old(self):
        """evaluate, eval_dlog, act of the log kind = the old LogSeries on the same data (old action data)."""
        from darmonpoints.theta_additive import LogSeries
        from darmonpoints.theta_additive import log_series_of_divisor as old_lsd

        p = self.p
        rng = seeded("add_logseries_p%s" % p)
        stats = {"compared": 0, "new_lower": 0}
        n = 0
        for _ in range(scaled(50)):
            kind = rng.choice(fields_for(p))
            cap = rng.choice([10, 20])
            K = field(kind, p, cap)
            prec = rng.choice([2, 4, 7])
            P0, P1 = rng.choice(chart_matrices(p, rng)), rng.choice(chart_matrices(p, rng))
            c0, c1 = chart_of(P0, p, "A"), chart_of(P1, p, "B")
            D = rand_divisor(rng, K, p, npts=2, vmin=-3, vmax=-1)
            M = SeriesModule(K, p, prec, "log", chart=c0)
            try:
                L = M.from_divisor(D, exact_poly=True)
                old_v = old_lsd(_old_div(K, D), Matrix(K, P0), prec)
            except (NotImplementedError, ZeroDivisionError):
                continue
            LS = LogSeries(old_v, Matrix(K, P0))
            Lb = big_field(kind, p, cap)
            # act
            g = _rand_matrix(rng, K, p, rng.choice(["gamma0", "unit_c", "general"]))
            try:
                G = L.act(g, to_chart=c1)
            except (ValueError, PrecisionError):
                continue
            Mold = _old_mer(K, p, prec)
            Ao = Mold.compute_action_data(g, Matrix(K, P0), Matrix(K, P1))
            Go = LS.act((Ao, Matrix(K, P1)))
            self.assertEqual(G.precisions()[0], Infinity)

            def ex_act(r, D=D, g=g, P0=P0, P1=P1, prec=prec, Lb=Lb):
                co = exact_divisor_coeffs(D, P0, prec, Lb, r, "log")
                return exact_compose(co, moebius_exact(g, P0, P1, Lb, r), prec, Lb)[1:]

            compare(self, G.coefficients()[1:], G.precisions()[1:], list(Go._value)[1:], "act", stats, exact_fn=ex_act)
            # evaluate, eval_dlog at points whose chart coordinate is integral
            pts = []
            for _ in range(4):
                x = K(p) ** rng.randint(0, 2) * rand_unit_elt(rng, K, p)
                try:
                    t = c0.coordinate(x)
                except (PrecisionError, ZeroDivisionError):
                    continue
                if t == Infinity or t.is_zero() or t.valuation() < 0 or (P0[1, 0] * x + P0[1, 1]).is_zero():
                    continue
                pts.append(x)

            def ex_ev(r, D=D, P0=P0, prec=prec, Lb=Lb, pts=pts):
                co = exact_divisor_coeffs(D, P0, prec, Lb, r, "log")
                dco = [k * co[k] for k in range(1, prec)]
                out = []
                for x in pts:
                    xl = lift_or_rep(r, x, Lb, p)
                    a, b, cc, d = [Lb(e) for e in P0.list()]
                    t = (a * xl + b) / (cc * xl + d)
                    out += [poly_value(co, t), poly_value(dco, t) * (a * d - b * cc) / (cc * xl + d) ** 2]
                return out

            newv, oldv = [], []
            for x in pts:
                newv += [L.evaluate_at_point(x), L.eval_dlog(x)]
                oldv += [LS.evaluate(x), LS.eval_dlog(x)]
                count("log.vs_old.evaluate_eval_dlog", 2)
            compare(self, newv, [v.precision_absolute() for v in newv], oldv, "evaluate", stats, exact_fn=ex_ev)
            n += 1
        count("log.vs_old.inputs", n)
        count("log.vs_old.coefficients", stats["compared"])
        count("log.vs_old.old_overclaim_proven", stats.get("old_overclaim_proven", 0))

    def test_dlog_act_vs_old(self):
        """The dlog kind: the dlog of a divisor and act(g) (weight 2) against the dlog coefficients of the old
        (acted) principal unit, for the matrices with z(0) = 0 (then the truncations of the two semantics agree);
        disagreements are resolved by the exact values (old ``_dlog_coeffs`` uses Sage's power series log, which
        over-claims)."""
        p = self.p
        rng = seeded("add_dlog_p%s" % p)
        stats = {"compared": 0}
        n = 0
        for _ in range(scaled(40)):
            kind = rng.choice(fields_for(p))
            cap = rng.choice([10, 20])
            K = field(kind, p, cap)
            Lb = big_field(kind, p, cap)
            prec = rng.choice([2, 4, 6])
            D = rand_divisor(rng, K, p, npts=2, vmin=-3, vmax=-1)
            Md = SeriesModule(K, p, prec, "dlog")
            Mold = _old_mer(K, p, prec + 1)
            f = Mold(_old_div(K, D))
            d = Md.from_divisor(D, exact_poly=True)
            od = f._dlog_coeffs()[:prec]
            P1 = Matrix(ZZ, 2, 2, [1, 0, 0, 1])
            ex_d = lambda r, D=D, prec=prec, Lb=Lb: exact_divisor_coeffs(D, P1, prec, Lb, r, "dlog")  # noqa: E731
            compare(self, d.coefficients(), d.precisions(), od, "dlog_divisor", stats, exact_fn=ex_d, dominance=False)
            a = rand_unit_elt(rng, K, p)
            c = K(p) * rand_unit_elt(rng, K, p)
            dd = rand_unit_elt(rng, K, p)
            g = Matrix(K, 2, 2, [a, 0, c, dd])  # adj(g) has b = 0: z(0) = 0
            G = d.act(g)
            og = f.left_act_by_matrix(_imm(g))._dlog_coeffs()[:prec]

            def ex_a(r, D=D, g=g, prec=prec, Lb=Lb):
                co = exact_divisor_coeffs(D, P1, prec, Lb, r, "dlog")
                return exact_compose_w2(co, moebius_exact(g, P1, P1, Lb, r), prec, Lb)

            compare(self, G.coefficients(), G.precisions(), og, "dlog_act", stats, exact_fn=ex_a, dominance=False)
            count("dlog.act.vs_old", prec)
            n += 1
        count("dlog.vs_old.inputs", n)
        count("dlog.vs_old.old_overclaim_proven", stats.get("old_overclaim_proven", 0))


@isolated
class AdditiveP2(_Additive, unittest.TestCase):
    p = 2


@isolated
class AdditiveP3(_Additive, unittest.TestCase):
    p = 3


@isolated
class AdditiveP5(_Additive, unittest.TestCase):
    p = 5


@isolated
class AdditiveP7(_Additive, unittest.TestCase):
    p = 7


class _Identities:
    p = None

    def test_dlog_of_act_is_act_of_dlog(self):
        """Certified mode: dlog(g F) (from the mer kind) = g (dlog F) (weight 2) to the common precision, with a
        non-trivial common precision; also log: derivative of g L = g (L') with the chain rule."""
        p = self.p
        rng = seeded("id_dlog_p%s" % p)
        nontrivial = 0
        for _ in range(scaled(30)):
            K = field(rng.choice(fields_for(p)), p, 16)
            prec = rng.choice([3, 5])
            D = rand_divisor(rng, K, p, npts=2, vmin=-3, vmax=-1, repeat=False)
            g = _rand_matrix(rng, K, p, "gamma0")
            Mm = SeriesModule(K, p, prec + 1, "mer")
            Md = SeriesModule(K, p, prec, "dlog")
            F = Mm.from_divisor(D)
            dF = Md.from_divisor(D)
            try:
                GF = F.act(g)
                Gd = dF.act(g)
            except PrecisionError:
                count("id.dlog.raised")
                continue
            S, _ = MER.dlog_coefficients(GF.series(), GF.tail)
            for j in range(prec):
                x, A = S[j], S.precisions()[j]
                y, B = Gd.coefficients()[j], Gd.precisions()[j]
                C = min(A, B)
                self.assertTrue(agree(x, y, C), (j, x, y))
                if C >= 1:
                    nontrivial += 1
            count("id.dlog.compared", prec)
        self.assertGreater(nontrivial, 0)

    def test_left_action(self):
        """act(g1, act(g2, F)) = act(g1 g2, F) for elements with declared tails (mer, log, dlog), to the common
        precision, which is required to be non-trivial (>= 1 on every coefficient of index >= 1) for the
        Gamma_0(p) matrices used here; the precisions of both sides are compared and recorded."""
        p = self.p
        rng = seeded("id_left_p%s" % p)
        for kind in ("mer", "log", "dlog"):
            for _ in range(scaled(12)):
                K = field(rng.choice(fields_for(p)), p, 16)
                prec = rng.choice([3, 5])
                M = SeriesModule(K, p, prec, kind)
                D = rand_divisor(rng, K, p, npts=2, vmin=-3, vmax=-1, repeat=False)
                F = M.from_divisor(D)
                g1, g2 = _rand_matrix(rng, K, p, "gamma0"), _rand_matrix(rng, K, p, "gamma0")
                try:
                    a = F.act(g2).act(g1)
                    b = F.act(g1 * g2)
                except PrecisionError:
                    count("id.left.%s.raised" % kind)
                    continue
                common = a.equal_to_precision(b)
                self.assertIsNotNone(common, (kind, a, b))
                start = 1 if kind != "dlog" else 0
                # non-vacuous: every coefficient keeps a digit for p >= 3; at p = 2 the logarithmic losses of the log
                # tails are large, and only the first coefficient is required to keep one
                need = common[start:] if p > 2 else common[start:start + 1]
                self.assertTrue(all(c >= 1 for c in need), (kind, common))
                count("id.left.%s.precision_gap" % kind, sum(abs(x - y) for x, y in zip(a.precisions()[start:],
                                                                                        b.precisions()[start:])))
                count("id.left.%s" % kind)


class IdentitiesP2(_Identities, unittest.TestCase):
    p = 2


class IdentitiesP3(_Identities, unittest.TestCase):
    p = 3


class IdentitiesP5(_Identities, unittest.TestCase):
    p = 5


class IdentitiesP7(_Identities, unittest.TestCase):
    p = 7


def tearDownModule():
    dump_counts("test_additive")


if __name__ == "__main__":
    unittest.main()
