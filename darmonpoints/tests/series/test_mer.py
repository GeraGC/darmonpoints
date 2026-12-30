"""WP 3b part ii: the kind "mer" against the old ``meromorphic.py`` (oracle 2), the action data against the old
``compute_action_data`` (both branches, two different charts), the stored levels (oracles 7(b), 7(c)) and the
Atkin-Lehner twist of the old ``phi_tw`` (B7).

Every comparison is value to the smaller precision with both precisions recorded; in exact-polynomial mode (the old
semantics, B2) the new precision must dominate the old one coefficient by coefficient (B4), except old over-claims,
which are proved by an exact completion. The old ``MeromorphicFunctions`` monkey-patches Sage's p-adic inversion, so
every class that builds it runs in a forked child (``isolated``)."""
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Infinity, Matrix, Qp

from darmonpoints.core.errors import PrecisionError
from darmonpoints.series import mer as MER
from darmonpoints.series.charts import standard_charts
from darmonpoints.series.module import SeriesModule

from ._helpers import count, dump_counts, isolated, scaled, seeded
from ._lift import (agree, big_field, chart_matrices, chart_of, compare, exact_compose, exact_divisor_coeffs, field,
                    fields_for, lift_or_rep, moebius_exact, poly_value, rand_divisor, rand_int_elt, rand_unit_elt,
                    series_dlog_coeffs, soundness_gap, to_field)


def _old_mer(K, p, prec):
    from darmonpoints.meromorphic import MeromorphicFunctions

    return MeromorphicFunctions(K, p, prec)


def _imm(m):
    """An immutable copy (the old cached get_action_data hashes its matrix arguments)."""
    m = m.__copy__()
    m.set_immutable()
    return m


def _old_div(K, D):
    from darmonpoints.divisors import Divisors

    return Divisors(K)([(n, Q) for Q, n in D])


def _cmp_lists(tc, new_vals, new_precs, old_vals, label, stats, dominance=True, exact_fn=None):
    """``_lift.compare``: agreement to the smaller precision, dominance of the new precision; exceptions resolved by
    exact completions (an old over-claim must be proved)."""
    compare(tc, new_vals, new_precs, old_vals, label, stats, exact_fn=exact_fn, dominance=dominance)


def _rand_matrix(rng, K, p, kind):
    """A random 2x2 matrix over K: kind 'gamma0' (p | c, d unit), 'unit_c' (c/d integral, any), 'general' (c/d not
    integral), 'wp' (w_p type: (p a, b; p c, p d) with a, d units)."""
    u = lambda: rand_unit_elt(rng, K, p)  # noqa: E731
    r = lambda: rand_int_elt(rng, K, p)  # noqa: E731
    while True:
        if kind == "gamma0":
            g = Matrix(K, 2, 2, [r(), r(), p * r(), u()])
        elif kind == "unit_c":
            g = Matrix(K, 2, 2, [u(), r(), u(), r()])
        elif kind == "general":
            g = Matrix(K, 2, 2, [p * r(), r(), u(), r()])
        elif kind == "wp":
            g = Matrix(K, 2, 2, [p * r(), u(), p * u(), p * r()])
        else:
            raise ValueError(kind)
        if not g.determinant().is_zero():
            return g


class _OldMer:
    p = None

    def _setup(self, name):
        self.rng = seeded("mer_%s_p%s" % (name, self.p))
        return self.rng

    def test_from_divisor_vs_old(self):
        p = self.p
        rng = self._setup("from_divisor")
        stats = {"compared": 0}
        n_inputs = 0
        for _ in range(scaled(60)):
            kind = rng.choice(fields_for(p))
            cap = rng.choice([10, 20])
            prec = rng.choice([1, 2, 5, 9])
            K = field(kind, p, cap)
            P = rng.choice(chart_matrices(p, rng))
            D = [] if rng.random() < 0.1 else rand_divisor(rng, K, p, npts=rng.randint(1, 3), vmin=-3, vmax=0)
            M = SeriesModule(K, p, prec, "mer", chart=chart_of(P, p))
            try:
                F = M.from_divisor(D, exact_poly=True)
            except ZeroDivisionError:
                with self.assertRaises(ZeroDivisionError):
                    _old_mer(K, p, prec)(_old_div(K, D), param=Matrix(K, P))
                count("mer.from_divisor.same_raise")
                continue
            old = _old_mer(K, p, prec)(_old_div(K, D), param=Matrix(K, P))
            L = big_field(kind, p, cap)
            ex = lambda rng, D=D, P=P, prec=prec, L=L: exact_divisor_coeffs(D, P, prec, L, rng)  # noqa: E731
            _cmp_lists(self, F.coefficients(), F.precisions(), list(old._value), (kind, cap, prec, P.list(), D), stats,
                       exact_fn=ex)
            n_inputs += 1
        count("mer.from_divisor.vs_old.inputs", n_inputs)
        count("mer.from_divisor.vs_old.coefficients", stats["compared"])
        count("mer.from_divisor.old_overclaim_proven", stats.get("old_overclaim_proven", 0))

    def test_negative_multiplicities_and_repeats(self):
        """M8 target: multiplicities n_Q < 0 and repeated points, against the old function and the rational function."""
        p = self.p
        rng = self._setup("negmult")
        K = Qp(p, 20)
        for _ in range(scaled(20)):
            Q = K(p) ** -rng.randint(1, 2) * rand_unit_elt(rng, K, p)
            n = -rng.randint(1, 3)
            D = [(Q, n), (Q, n)]
            F = SeriesModule(K, p, 6, "mer").from_divisor(D, exact_poly=True)
            x = 1 / Q
            R = K["t"]
            t = R.gen()
            # (1 - x t)^(2n) = 1/(1 - x t)^(2|n|): coefficient k is binom(2|n| + k - 1, k) x^k
            for k in range(6):
                self.assertTrue(agree(F.coefficients()[k], ZZ(-2 * n + k - 1).binomial(k) * x**k, F.precisions()[k]
                                      if k else 30))
            old = _old_mer(K, p, 6)(_old_div(K, D))
            for k in range(6):
                self.assertTrue(agree(F.coefficients()[k], old._value[k], old._value[k].precision_absolute()))
            count("mer.from_divisor.negative_multiplicity")

    def test_action_data_vs_old(self):
        p = self.p
        rng = self._setup("action_data")
        stats = {"compared": 0}
        branches = {"moebius": 0, "series": 0}
        old_exact_zero = 0
        I2 = Matrix(ZZ, 2, 2, [1, 0, 0, 1])
        for it in range(scaled(60)):
            kind = rng.choice(fields_for(p))
            cap = rng.choice([10, 20])
            K = field(kind, p, cap)
            L = big_field(kind, p, cap)
            prec = rng.choice([1, 2, 4, 7])
            P0, P1 = rng.choice(chart_matrices(p, rng)), rng.choice(chart_matrices(p, rng))
            g = _rand_matrix(rng, K, p, rng.choice(["gamma0", "unit_c", "general", "wp"]))
            if it < 4:
                # both branches occur: in the chart e0, gamma0 has c/d integral, general does not
                P0 = P1 = I2
                g = _rand_matrix(rng, K, p, "gamma0" if it % 2 else "general")
                prec = max(prec, 2)
            M = SeriesModule(K, p, prec, "mer")
            c0, c1 = chart_of(P0, p, "A"), chart_of(P1, p, "B")
            Mold = _old_mer(K, p, prec)
            try:
                A = MER.action_data(M, g, c0, c1)
            except ValueError:
                # d = 0: z has a pole; the old code raised AttributeError (a Laurent series)
                with self.assertRaises(AttributeError):
                    Mold.compute_action_data(g, Matrix(K, P0), Matrix(K, P1))
                count("mer.action_data.pole_old_attributeerror")
                continue
            try:
                old = Mold.compute_action_data(g, Matrix(K, P0), Matrix(K, P1))
            except IndexError:
                # old defect: the general branch at prec = 1 builds two rows of a 1 x 1 matrix
                self.assertEqual((prec, A.branch), (1, "series"))
                count("mer.action_data.old_indexerror_prec1")
                continue
            branches[A.branch] += 1

            def ex(r, g=g, P0=P0, P1=P1, prec=prec, L=L):
                abcd = moebius_exact(g, P0, P1, L, r)
                out = []
                for i in range(prec):
                    out += exact_compose([L(0)] * i + [L(1)], abcd, prec, L)
                return out

            new_vals = [A.entry(i, j) for i in range(prec) for j in range(prec)]
            new_precs = [A.precisions()[i][j] for i in range(prec) for j in range(prec)]
            old_vals = [old[i, j] for i in range(prec) for j in range(prec)]
            before = stats.get("old_overclaim_proven", 0)
            compare(self, new_vals, new_precs, old_vals, ("action_data", kind, prec), stats, exact_fn=ex)
            old_exact_zero += sum(1 for y, A_ in zip(old_vals, new_precs) if y.is_zero() and y.precision_absolute()
                                  == Infinity and A_ != Infinity)
            # both branches agree where both apply
            if A.branch == "moebius" and prec > 1:
                A2 = MER.action_data(M, g, c0, c1, branch="series", cache=False)
                for i in range(prec):
                    for j in range(prec):
                        C = min(A.precisions()[i][j], A2.precisions()[i][j])
                        self.assertTrue(agree(A.entry(i, j), A2.entry(i, j), C))
                count("mer.action_data.branches_agree")
        self.assertGreater(branches["moebius"], 0)
        self.assertGreater(branches["series"], 0)
        count("mer.action_data.vs_old.entries", stats["compared"])
        count("mer.action_data.old_overclaim_proven", stats.get("old_overclaim_proven", 0))
        count("mer.action_data.old_exact_zero_entries", old_exact_zero)
        count("mer.action_data.branch.moebius", branches["moebius"])
        count("mer.action_data.branch.series", branches["series"])

    def test_act_vs_old(self):
        """act(g, to_chart=P1) = left_act_by_matrix(g, param=P1), fast and slow old paths (two different charts:
        M10); renormalisation of the constant term (M9)."""
        p = self.p
        rng = self._setup("act")
        stats = {"compared": 0}
        fast_slow_disagree = 0
        n_inputs = 0
        for _ in range(scaled(50)):
            kind = rng.choice(fields_for(p))
            cap = rng.choice([10, 20])
            K = field(kind, p, cap)
            L = big_field(kind, p, cap)
            prec = rng.choice([1, 2, 4, 7])
            P0, P1 = rng.choice(chart_matrices(p, rng)), rng.choice(chart_matrices(p, rng))
            c0, c1 = chart_of(P0, p, "A"), chart_of(P1, p, "B")
            g = _rand_matrix(rng, K, p, rng.choice(["gamma0", "unit_c", "general"]))
            D = rand_divisor(rng, K, p, npts=2, vmin=-3, vmax=-1)
            M = SeriesModule(K, p, prec, "mer", chart=c0)
            try:
                F = M.from_divisor(D, exact_poly=True)
                G = F.act(g, to_chart=c1)
            except (ValueError, ZeroDivisionError, PrecisionError) as e:
                count("mer.act.vs_old.raised.%s" % type(e).__name__)
                continue
            Mold = _old_mer(K, p, prec)
            f = Mold(_old_div(K, D), param=Matrix(K, P0))
            try:
                try:
                    oslow = f.left_act_by_matrix(_imm(g), param=_imm(Matrix(K, P1)), fast=False)
                except (AttributeError, ArithmeticError):
                    # old defect (slow path): evalpoly on a power series with a None coefficient, or a Sage
                    # PrecisionError dividing by an inexact zero
                    count("mer.act.old_slow_path_raised")
                    oslow = None
                ofast = f.left_act_by_matrix(_imm(g), param=_imm(Matrix(K, P1)))
                if oslow is None:
                    oslow = ofast
            except IndexError:
                # old defect: the general branch of compute_action_data at prec = 1
                self.assertEqual(prec, 1)
                count("mer.act.old_indexerror_prec1")
                continue
            except (TypeError, KeyError):
                # old defect: the cached get_action_data cannot hash matrices over Qq (FLINT q-adics)
                count("mer.act.old_fast_path_unhashable.%s" % kind)
                ofast = oslow

            def ex(r, D=D, g=g, P0=P0, P1=P1, prec=prec, L=L):
                co = exact_divisor_coeffs(D, P0, prec, L, r)
                res = exact_compose(co, moebius_exact(g, P0, P1, L, r), prec, L)
                return [x / res[0] for x in res]

            compare(self, G.coefficients(), G.precisions(), list(ofast._value)[:prec], ("act", kind, prec), stats,
                    exact_fn=ex)
            slow = list(oslow._value)[:prec]
            for a, b in zip(list(ofast._value)[:prec], slow):
                if not agree(a, b, min(a.precision_absolute(), b.precision_absolute())):
                    fast_slow_disagree += 1
            n_inputs += 1
            self.assertEqual(G.chart, c1)
        count("mer.act.vs_old.inputs", n_inputs)
        count("mer.act.vs_old.coefficients", stats["compared"])
        count("mer.act.old_overclaim_proven", stats.get("old_overclaim_proven", 0))
        count("mer.act.old_fast_slow_disagree", fast_slow_disagree)

    def test_evaluate_vs_old(self):
        """evaluate (divisor), evaluate_at_point, evaluate_derivative, eval_dlog against the old methods, in random
        charts with c != 0 (so that the chain-rule factor is not 1: M11), to the smaller precision; the new precision
        dominates in exact-polynomial mode (B4; M23 target); exceptions are proved old over-claims."""
        p = self.p
        rng = self._setup("evaluate")
        stats = {"compared": 0}
        n = 0
        for _ in range(scaled(60)):
            kind = rng.choice(fields_for(p))
            cap = rng.choice([10, 20])
            K = field(kind, p, cap)
            L = big_field(kind, p, cap)
            prec = rng.choice([2, 4, 7])
            P = rng.choice(chart_matrices(p, rng))
            c = chart_of(P, p)
            D = rand_divisor(rng, K, p, npts=2, vmin=-3, vmax=-1)
            M = SeriesModule(K, p, prec, "mer", chart=c)
            try:
                F = M.from_divisor(D, exact_poly=True)
            except ZeroDivisionError:
                continue
            f = _old_mer(K, p, prec)(_old_div(K, D), param=Matrix(K, P))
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

            def ex(r, D=D, P=P, prec=prec, L=L, pts=pts):
                co = exact_divisor_coeffs(D, P, prec, L, r)
                dco = [k * co[k] for k in range(1, prec)]
                lco = series_dlog_coeffs(co, prec - 1)
                out = []
                for x in pts:
                    xl = lift_or_rep(r, x, L, p)
                    a, b, cc, d = [L(e) for e in P.list()]
                    t = (a * xl + b) / (cc * xl + d)
                    ch = (a * d - b * cc) / (cc * xl + d) ** 2
                    out += [poly_value(co, t), poly_value(dco, t) * ch, poly_value(co, t), poly_value(lco, t) * ch]
                return out

            good = []
            for x in pts:
                try:
                    f.evaluate(x), f.eval_derivative(x, return_value=True), f.eval_dlog(x)
                    good.append(x)
                except ArithmeticError:
                    # old defect: Sage PrecisionError (division by an inexact zero) in the old evaluation; the new
                    # values are still checked against the exact ones below
                    count("mer.evaluate.old_raised")
            new_vals, old_vals = [], []
            for x in pts:
                dn, dv = F.evaluate_derivative(x, return_value=True)
                new_vals += [F.evaluate_at_point(x), dn, dv, F.eval_dlog(x)]
                if x in good:
                    on, ov = f.eval_derivative(x, return_value=True)
                    old_vals += [f.evaluate(x), on, ov, f.eval_dlog(x)]
                else:
                    exv = ex(None)[4 * pts.index(x): 4 * pts.index(x) + 4]
                    for a_, e_ in zip(new_vals[-4:], exv):
                        self.assertIn(soundness_gap(a_, e_), (None, "inconclusive"))
                    old_vals += new_vals[-4:]
                count("mer.evaluate.vs_old.point", 4)
            compare(self, new_vals, [v.precision_absolute() for v in new_vals], old_vals, ("evaluate", kind, prec),
                    stats, exact_fn=ex)
            if len(pts) >= 2 and pts[0] in good and pts[1] in good:
                Dx = [(pts[0], 1), (pts[1], -2)]
                a = F.evaluate(Dx)
                try:
                    b = f.evaluate(_old_div(K, Dx))
                except ArithmeticError:
                    count("mer.evaluate.divisor.old_raised")
                    b = a
                e1 = lambda r, ex=ex: [(lambda v: v[0] * v[4] ** -2)(ex(r))]  # noqa: E731
                compare(self, [a], [a.precision_absolute()], [b], ("divisor", kind, prec), stats, exact_fn=e1)
                count("mer.evaluate.vs_old.divisor")
            n += 1
        self.assertGreater(n, 5)
        count("mer.evaluate.vs_old.inputs", n)
        count("mer.evaluate.old_overclaim_proven", stats.get("old_overclaim_proven", 0))

    def test_old_defects(self):
        """bool(zero) is True in the old code (M14 target on the new side), twisting_matrix is dropped, the
        non-integral point raises AssertionError (new: ValueError), infinity in a divisor (old TypeError; new
        supported), the module is a global UniqueRepresentation."""
        from darmonpoints.meromorphic import MeromorphicFunctions

        p = self.p
        K = Qp(p, 10)
        Mold = MeromorphicFunctions(K, p, 4)
        self.assertTrue(bool(Mold(0)))
        self.assertIs(MeromorphicFunctions(K, p, 4, twisting_matrix=Matrix(ZZ, 2, 2, [0, 1, p, 0])), Mold)
        N = SeriesModule(K, p, 4, "mer")
        self.assertFalse(bool(N.zero()))
        self.assertTrue(bool(N([1, p])))
        self.assertIsNot(SeriesModule(K, p, 4, "mer"), N)
        self.assertEqual(SeriesModule(K, p, 4, "mer"), N)
        f = Mold(_old_div(K, [(K(1) / p, 1), (K(2) / p, -1)]))
        with self.assertRaises(AssertionError):
            f.evaluate(K(1) / p)
        F = N.from_divisor([(K(1) / p, 1), (K(2) / p, -1)])
        with self.assertRaises(ValueError):
            F.evaluate_at_point(K(1) / p)
        with self.assertRaises(TypeError):
            Mold(_old_div(K, [(Infinity, 1), (K(1) / p, -1)]))
        Finf = N.from_divisor([(Infinity, 1), (K(1) / p, -1)], exact_poly=True)
        self.assertEqual(Finf.coefficients()[1], K(p))  # the factor of infinity is 1 in e0 (x = c/a = 0)
        count("mer.old_defects", 5)


@isolated
class OldMerP2(_OldMer, unittest.TestCase):
    p = 2


@isolated
class OldMerP3(_OldMer, unittest.TestCase):
    p = 3


@isolated
class OldMerP5(_OldMer, unittest.TestCase):
    p = 5


@isolated
class OldMerP7(_OldMer, unittest.TestCase):
    p = 7


class KernelAgreement(unittest.TestCase):
    """Oracle 6 (Mer side): the action matrix of an integral Gamma_0(p)-type g in the chart e0 equals the kernel
    moment_matrix (rows z^i) and the moment action matrix of fact 2 (adjugate), mod p^n; for Q_p and Q_{p^2} via
    coordinates (OKArith)."""

    def _run(self, p):
        from darmonpoints.padic.kernels.moebius import moment_matrix
        from darmonpoints.series.moments import MomentModule

        rng = seeded("mer_kernel_p%s" % p)
        for _ in range(scaled(30)):
            n = rng.randint(2, 8)
            K = Qp(p, n + 6)
            a, b, d = [ZZ(rng.randrange(p**n)) for _ in range(3)]
            while d % p == 0:
                d = ZZ(rng.randrange(p**n))
            while a % p == 0:  # adj(g) has lower right entry a: it must be a unit for the kernel
                a = ZZ(rng.randrange(p**n))
            c = p * ZZ(rng.randrange(p**n))
            g = Matrix(ZZ, 2, 2, [a, b, c, d])
            if g.determinant() == 0:
                continue
            M = SeriesModule(K, p, n, "mer")
            A = MER.action_data(M, g)
            # z = adj(g) = (d, -b, -c, a) as (a', b', c', d'): rows of ((b' + a' t)/(d' + c' t))^i
            ad = g.adjugate()
            mm = moment_matrix(*[ZZ(x) % p**n for x in ad.list()], p**n, n)
            V = MomentModule(p, n + 1)
            U = V.unfiltered_matrix(ad)
            for i in range(n):
                for j in range(n):
                    e = A.entry(i, j)
                    self.assertTrue(agree(e, K(mm[i, j]), min(n, A.precisions()[i][j])), (i, j))
                    self.assertTrue(agree(e, K(U[i, j]), min(n, A.precisions()[i][j])), (i, j))
            count("mer.kernel.moment_matrix.p%s" % p)

    def test_p3(self):
        self._run(3)

    def test_p5(self):
        self._run(5)

    def test_p7(self):
        self._run(7)


@isolated
class StoredLevelsMer(unittest.TestCase):
    """Oracles 7(b), 7(c) and B7: on the stored levels (new ``sgroups.store.load``), for K = Q_p and Q_{p^2} at
    precision 30 (100 on 5_6_1 and 7_6_5): the action data of the embedded Gn generators, U_p representatives and w_p
    from the chart e0 to ebar equal the old ``compute_action_data(g, 1, (0 1; p 0))``; the series of a random divisor
    acted on and evaluated agrees with the old code; and the w_p twist of the old ``phi_tw`` is ``act(u)`` into ebar
    with ``u = P_ebar^-1 w_p``."""

    def _level(self, level, prec, slen):
        from ._helpers import new_sgroup

        G = new_sgroup(level)
        p = ZZ(level[0])
        rng = seeded("mer_stored_%s_%s" % ("_".join(map(str, level)), prec))
        mats = [G.embed(g, prec) for g in G.large_group().gens()] + [G.embed(u, prec) for u in G.get_Up_reps()]
        wp = G.embed(G.wp(), prec)
        mats.append(wp)
        ch = standard_charts(None, p)
        e0, eb = ch["e0"], ch["ebar"]
        Pw = Matrix(ZZ, 2, 2, [0, 1, p, 0])
        digits = []
        stats = {"compared": 0}
        for fkind in ("Qp", "Qq"):
            K = field(fkind, p, prec)
            M = SeriesModule(K, p, slen, "mer")
            Mold = _old_mer(K, p, slen)
            for g in mats:
                gK = g.change_ring(K)
                try:
                    A = MER.action_data(M, gK, e0, eb)
                except (ValueError, PrecisionError) as e:
                    count("stored.mer.action_data.raised.%s" % type(e).__name__)
                    continue
                old = Mold.compute_action_data(gK, Matrix(K, 2, 2, 1), Matrix(K, Pw))
                for i in range(slen):
                    for j in range(slen):
                        y = old[i, j]
                        B = y.precision_absolute()
                        if B == Infinity and y.is_zero() and A.precisions()[i][j] != Infinity:
                            continue  # old exact trailing zero (listed over-claim)
                        C = min(A.precisions()[i][j], B)
                        self.assertTrue(agree(A.entry(i, j), y, C), (level, fkind, i, j))
                        digits.append(C)
                count("stored.mer.action_data.equal")
            # 7(c): a random divisor deep in D1 (x_Q of valuation >= 2), acted on and evaluated
            D = rand_divisor(rng, K, p, npts=2, vmin=-3, vmax=-2, repeat=False)
            F = M.from_divisor(D, exact_poly=True)
            f = Mold(_old_div(K, D))
            for g in mats:
                gK = g.change_ring(K)
                try:
                    Gn = F.act(gK)
                except (ValueError, PrecisionError):
                    count("stored.mer.act.raised")
                    continue
                Go = f.left_act_by_matrix(_imm(gK))
                x = K(rng.randrange(1, p)) + K(p) * rand_int_elt(rng, K, p)
                Lb = big_field(fkind, p, prec)

                def ex(r, D=D, gK=gK, x=x, Lb=Lb):
                    I = Matrix(ZZ, 2, 2, [1, 0, 0, 1])
                    co = exact_divisor_coeffs(D, I, slen, Lb, r)
                    res = exact_compose(co, moebius_exact(gK, I, I, Lb, r), slen, Lb)
                    res = [y / res[0] for y in res]
                    return res + [poly_value(res, lift_or_rep(r, x, Lb, p))]

                newv = Gn.coefficients() + [Gn.evaluate_at_point(x)]
                compare(self, newv, Gn.precisions() + [newv[-1].precision_absolute()], list(Go._value) + [Go.evaluate(x)],
                        ("stored", level, fkind), stats, exact_fn=ex)
                count("stored.mer.act_evaluate.equal")
            # B7: the w_p twist (old phi_tw) is act(u) into the chart ebar, u = P^-1 w_p (same coefficients)
            wK = wp.change_ring(K)
            uK = Matrix(K, 2, 2, [wK[1, 0] / p, wK[1, 1] / p, wK[0, 0], wK[0, 1]])  # P^-1 w = (0 1/p; 1 0) w
            self.assertTrue(uK[1, 1].valuation() == 0 and uK[1, 0].valuation() >= 1, (level, uK))
            Ftw = F.act(wK)
            Fu = F.act(uK, to_chart=eb)
            self.assertEqual(Fu.chart, eb)
            phi_tw = f.left_act_by_matrix(_imm(wK))
            for x, A, y, B in zip(Ftw.coefficients(), Ftw.precisions(), Fu.coefficients(), Fu.precisions()):
                self.assertTrue(agree(x, y, min(A, B)))
            self.assertEqual(Ftw.precisions(), Fu.precisions())
            Lb = big_field(fkind, p, prec)

            def exw(r, D=D, wK=wK, Lb=Lb):
                I = Matrix(ZZ, 2, 2, [1, 0, 0, 1])
                co = exact_divisor_coeffs(D, I, slen, Lb, r)
                res = exact_compose(co, moebius_exact(wK, I, I, Lb, r), slen, Lb)
                return [y / res[0] for y in res]

            compare(self, Ftw.coefficients(), Ftw.precisions(), list(phi_tw._value), ("phi_tw", level, fkind), stats,
                    exact_fn=exw)
            count("stored.mer.wp_twist.equal")
            # certified mode: the same twist with the tail of the divisor (r >= 2 makes it converge)
            Fc = M.from_divisor(D)
            try:
                Fc.act(wK)
                count("stored.mer.wp_twist.certified")
            except PrecisionError:
                count("stored.mer.wp_twist.certified_raised")
        count("stored.mer.digits_compared.%s.prec%s" % ("_".join(map(str, level)), prec), min(digits) if digits else 0)
        count("stored.mer.old_overclaim_proven", stats.get("old_overclaim_proven", 0))

    def test_all_levels_prec30(self):
        for level in [(3, 10, 1), (3, 10, 7), (3, 14, 5), (5, 14, 3), (5, 6, 1), (5, 6, 7), (7, 6, 5)]:
            self._level(level, 30, 8)

    def test_5_6_1_and_7_6_5_prec100(self):
        for level in [(5, 6, 1), (7, 6, 5)]:
            self._level(level, 100, 20)


def tearDownModule():
    dump_counts("test_mer")


if __name__ == "__main__":
    unittest.main()
