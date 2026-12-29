"""WP 3b part i, verify fix round (PLAN/stage3/3b/REVIEW_FIX.md, "Verify fix round"). Each test class fails on the
code before its fix (V1-V3: module.py of a78f3f0; V5: moments.py of a78f3f0; logs in PLAN/stage3/3b/verify_fix2/).

V1. ebar -> e0: the chart matrix is scaled by p^v(d) (not by det P0), so admissible ebar -> e0 actions (c a unit)
    are computed again (independent Dirac-mass oracle).
V2. w_p and scalars: w_p acts in both directions between e0 and ebar; M and lambda M act alike between charts that
    are not both e0 (e0 alone keeps the old rule: p I raises there).
V3. p-adic and Zmod matrices on the chart path: equal to the integer matrix; d zero to its precision raises
    PrecisionError; digits lost by the scaling raise PrecisionError; an exact zero d raises ValueError.
V4. random lift / oracle audit of every chart pair (p = 2 and p = 3 by name, also 5, 7): every lift of a p-adic,
    Zmod or rational matrix and of a moment vector of lower precision gives the answered digits (projective oracle
    over QQ, independent of the moments code); a ValueError is never raised when some lift is admissible.
V5. (new finding of the V4 audit) a Zmod matrix whose determinant is 0 modulo m is zero to its precision, not
    singular: it acts as its nonsingular lifts (e0 and ebar).
"""
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Matrix, PowerSeriesRing, Qp, Zmod, identity_matrix

from darmonpoints.core.errors import PrecisionError
from darmonpoints.series.charts import Chart, ChartDomain, standard_charts
from darmonpoints.series.moments import MomentModule

from ._helpers import adj, count, dump_counts, moments_input, rand_admissible, rand_unit, random_moments, scaled, seeded


def tearDownModule():
    dump_counts("test_verify_fix_i")


def _charts(p):
    ch = standard_charts(None, p)
    D = ChartDomain(p, included=((0, 0),))
    return {
        "e0": ch["e0"],
        "ebar": ch["ebar"],
        "T": Chart("T", Matrix(ZZ, 2, 2, [1, 1, 0, 1]), D),          # unimodular
        "S": Chart("S", Matrix(ZZ, 2, 2, [1, 0, 0, p]), D),          # det p, d not a unit
    }


def _moebius(x, s):
    a, b, c, d = x.list()
    return (a * s + b) / (c * s + d)


def _x_exact(M, c0, c1):
    # P1 M P0^-1 over QQ (M exact)
    return c1.matrix.change_ring(QQ) * M.change_ring(QQ) * c0.matrix.change_ring(QQ).inverse()


def _oracle_x(M, c0, c1, p):
    """The representative the action uses, computed independently: P1 M P0^-1 over QQ scaled by p^-v(d) between charts
    that are not both the identity chart; M itself (no scaling: the old rule) in e0 alone. None if d = 0."""
    if c0.matrix.is_one() and c1.matrix.is_one():
        return M.change_ring(QQ)
    x = _x_exact(M, c0, c1)
    if x[1, 1] == 0:
        return None
    return x * QQ(p) ** (-x[1, 1].valuation(p))


def _admissible(x, p, need_det=True):
    # need_det=False: a lift of an inexact matrix may be singular (check_admissible: the action is defined for every
    # lift of a matrix whose determinant is zero to its precision)
    if x is None or (need_det and x.det() == 0):
        return False
    if any(e != 0 and e.valuation(p) < 0 for e in x.list()):
        return False
    a, b, c, d = x.list()
    return d.valuation(p) == 0 and (c == 0 or c.valuation(p) >= 1)


def _oracle_moments(x, mu, p, n):
    """Moment i of x . mu = sum_{j <= n} [z^j] ((b + a z) / (d + c z))^i mu_j, exactly over QQ (for admissible x the
    terms j > n vanish modulo p^(n - i)); independent of the moments code."""
    R = PowerSeriesRing(QQ, "z", default_prec=n + 1)
    z = R.gen()
    a, b, c, d = x.list()
    f = (b + a * z) / (d + c * z)
    out, fi = [], R(1).add_bigoh(n + 1)
    for _ in range(n + 1):
        co = fi.padded_list(n + 1)
        out.append(sum(co[j] * mu[j] for j in range(n + 1)))
        fi = (fi * f).add_bigoh(n + 1)
    return out


def _agrees(r, ref, p):
    # every answered digit of r equals ref (rational with p-unit denominators)
    for rep, A, t in zip(r.list(), r.precisions(), ref):
        diff = QQ(rep) - QQ(t)
        if diff != 0 and diff.valuation(p) < A:
            return False
    return True


class V1EbarToE0(unittest.TestCase):
    def _check(self, p):
        r = seeded("vfix_ebar_e0_p%s" % p)
        ch = _charts(p)
        e0, eb = ch["e0"], ch["ebar"]
        # the verify example
        n = 4
        W = MomentModule(p, n + 1, chart=eb)
        M = Matrix(ZZ, 2, 2, [1, 0, 1, 1])
        s = ZZ(3)
        w = W([s**k for k in range(n + 1)])
        got = W.act(M, w, to_chart=e0)
        t1 = _moebius(_x_exact(M, eb, e0), s)
        self.assertEqual(got.chart, e0)
        self.assertTrue(_agrees(got, [t1**i for i in range(n + 1)], p))
        self.assertEqual(list(got.precisions()), list(range(n, -1, -1)))
        checks = 1
        for _ in range(scaled(40)):
            n = r.choice([1, 2, 3, 5, 6])
            W = MomentModule(p, n + 1, chart=eb)
            N = p ** (n + 2)
            while True:
                a, b, d = (ZZ(r.randrange(-N, N)) for _ in range(3))
                c = rand_unit(r, p, N) * r.choice([1, -1])
                M = Matrix(ZZ, 2, 2, [a, b, c, d])
                if M.det() != 0:
                    break
            # a combination of Dirac masses at chart points s_k of ebar (t in Z_p)
            pts = [(ZZ(r.randrange(-50, 50)), ZZ(r.randrange(p**n + 1))) for _ in range(r.randint(1, 3))]
            mu = [sum(wk * sk**j for wk, sk in pts) for j in range(n + 1)]
            got = W.act(M, W(mu), to_chart=e0)
            x = _x_exact(M, eb, e0)
            ref = [sum(wk * _moebius(x, sk) ** i for wk, sk in pts) for i in range(n + 1)]
            self.assertEqual(got.chart, e0)
            self.assertTrue(_agrees(got, ref, p), (p, n, M.list(), pts, got.list()))
            self.assertEqual(list(got.precisions()), list(range(n, -1, -1)))
            # left action across the charts: (h g) from ebar to ebar = h (e0 -> ebar) after g (ebar -> e0), when h
            # acts from e0 to ebar (h = w_p g', g' admissible in e0)
            g1 = rand_admissible(r, p, n, "int")
            h = Matrix(ZZ, 2, 2, [0, -1, p, 0]) * g1
            back = W.act(h, got, to_chart=eb)
            direct = W.act(h * M, W(mu))
            self.assertEqual((back.chart, list(back.precisions())), (eb, list(direct.precisions())))
            self.assertTrue(_agrees(back, direct.list(), p), (back, direct))
            checks += 3
        count("vfix.ebar_to_e0", checks)

    def test_p2(self):
        self._check(2)

    def test_p3(self):
        self._check(3)

    def test_p5(self):
        self._check(5)

    def test_p7(self):
        self._check(7)


class V2WpAndScalars(unittest.TestCase):
    def _check(self, p):
        r = seeded("vfix_wp_scalars_p%s" % p)
        ch = _charts(p)
        e0, eb = ch["e0"], ch["ebar"]
        wp = Matrix(ZZ, 2, 2, [0, -1, p, 0])
        checks = 0
        for _ in range(scaled(10)):
            n = r.choice([1, 3, 4, 6])
            V, W = MomentModule(p, n + 1), MomentModule(p, n + 1, chart=eb)
            reps, _ = random_moments(r, p, n)
            sign = [(-1) ** k * reps[k] for k in range(n + 1)]
            # w_p: z -> -1/(p z) is t -> -t from e0 to ebar and from ebar to e0
            for S, tgt in ((V, eb), (W, e0)):
                got = S.act(wp, S(reps), to_chart=tgt)
                self.assertEqual((got.chart, list(got.precisions())), (tgt, list(range(n, -1, -1))))
                self.assertTrue(_agrees(got, sign, p), (p, n, got.list(), sign))
            # scalars: lambda M acts as M between charts that are not both e0
            for c0, c1 in ((eb, eb), (eb, e0), (e0, eb), (ch["T"], eb), (ch["S"], ch["T"])):
                S = MomentModule(p, n + 1, chart=c0)
                g = rand_admissible(r, p, n, "int")
                # M with P1 M P0^-1 = g up to scalars: adj(P1) g P0
                M = adj(c1.matrix) * g * c0.matrix
                v = S(reps)
                ref = S.act(M, v, to_chart=c1)
                for lam in (ZZ(p), ZZ(p) ** 2, QQ(1) / p, ZZ(-1), rand_unit(r, p, p**n)):
                    self.assertEqual(S.act(lam * M, v, to_chart=c1), ref, (c0.name, c1.name, lam))
                checks += 5
            # e0 alone keeps the old rule (d must be a unit): p I raises
            with self.assertRaises(ValueError):
                V.act(p * identity_matrix(ZZ, 2), V(reps))
            checks += 3
        count("vfix.wp_scalars", checks)

    def test_p2(self):
        self._check(2)

    def test_p3(self):
        self._check(3)

    def test_p5(self):
        self._check(5)

    def test_p7(self):
        self._check(7)


class V3PadicZmodOnCharts(unittest.TestCase):
    def _check(self, p):
        r = seeded("vfix_padic_zmod_p%s" % p)
        ch = _charts(p)
        e0, eb = ch["e0"], ch["ebar"]
        checks = 0
        for _ in range(scaled(10)):
            n = r.choice([2, 3, 5])
            W = MomentModule(p, n + 1, chart=eb)
            reps, _ = random_moments(r, p, n)
            w = W(reps)
            g = rand_admissible(r, p, n, "int", det_p=False)
            ref = W.act(g, w)
            # ebar -> ebar: x = P g adj(P) = [[-p d, -c], [-p^2 b, -p a]] (a a unit) is scaled by p; the entry -c/p
            # keeps n digits iff c has n + 1
            k = 1
            K = Qp(p, n + 20)
            gK = Matrix(K, 2, 2, [K(e).add_bigoh(n + k) for e in g.list()])
            self.assertEqual(W.act(gK, w), ref)
            gZ = Matrix(Zmod(p ** (n + k) * 7 if p != 7 else p ** (n + k) * 11), 2, 2, g.list())
            self.assertEqual(W.act(gZ, w), ref)
            # one digit fewer: not enough digits after the scaling
            with self.assertRaises(PrecisionError):
                W.act(Matrix(K, 2, 2, [K(e).add_bigoh(n + k - 1) for e in g.list()]), w)
            with self.assertRaises(PrecisionError):
                W.act(Matrix(Zmod(p ** (n + k - 1)), 2, 2, g.list()), w)
            # d zero to its precision (a = O(p^A)): the scaling is not determined
            gz = Matrix(K, 2, 2, [K(0).add_bigoh(n + 2), K(g[0, 1]), K(g[1, 0]), K(g[1, 1])])
            with self.assertRaises(PrecisionError):
                W.act(gz, w)
            with self.assertRaises(PrecisionError):
                W.act(Matrix(Zmod(p ** (n + 2)), 2, 2, [0, g[0, 1], g[1, 0], g[1, 1]]), w)
            # an exact zero d: no scaling can help (ebar -> e0 with c = 0)
            with self.assertRaises(ValueError):
                W.act(Matrix(ZZ, 2, 2, [1, 2, 0, 1]), w, to_chart=e0)
            checks += 7
        count("vfix.padic_zmod", checks)

    def test_p2(self):
        self._check(2)

    def test_p3(self):
        self._check(3)

    def test_p5(self):
        self._check(5)

    def test_p7(self):
        self._check(7)


class V5ZmodZeroDeterminant(unittest.TestCase):
    """New finding of the lift audit: a Zmod matrix whose determinant is 0 modulo m was rejected as singular
    (ValueError), although its lifts include nonsingular matrices and the action depends only on g modulo p^n; it is
    zero to its precision, as for p-adic entries."""

    def _check(self, p):
        r = seeded("vfix_zmod_det_p%s" % p)
        ch = _charts(p)
        checks = 0
        for _ in range(scaled(8)):
            n = r.choice([1, 2, 4])
            V = MomentModule(p, n + 1)
            reps, _ = random_moments(r, p, n)
            v = V(reps)
            # e0: g = [[p^n a, b], [p c, d]] modulo p^n has determinant 0 modulo p^n (b c = 0 there when p^(n-1) | b)
            a, c, d = ZZ(r.randrange(1, 50)), ZZ(r.randrange(50)), rand_unit(r, p, p**n)
            b = p ** (n - 1) * ZZ(r.randrange(50))
            gZ_int = Matrix(ZZ, 2, 2, [p**n * a, b, p * c, d])
            for m in (p**n, p ** (n + 1)):
                gZ = Matrix(Zmod(m), 2, 2, gZ_int.list())
                if gZ.det() != 0:
                    continue
                self.assertEqual(V.act(gZ, v), V.act(gZ_int, v))      # gZ_int is a nonsingular lift
                K = Qp(p, n + 10)
                self.assertEqual(V.act(Matrix(K, 2, 2, [K(e).add_bigoh(n) for e in gZ.list()]), v), V.act(gZ_int, v))
                checks += 2
            # through the chart path too (ebar -> ebar: P M adj(P) = p^2 g, scaled by p^2 from Zmod(p^(n+2)) to
            # Zmod(p^n), where its determinant is 0)
            W = MomentModule(p, n + 1, chart=ch["ebar"])
            M = adj(ch["ebar"].matrix) * gZ_int * ch["ebar"].matrix
            MZ = Matrix(Zmod(p ** (n + 2)), 2, 2, M.list())
            self.assertEqual(W.act(MZ, W(reps)), W.act(M, W(reps)))
            # an exact singular matrix still raises
            with self.assertRaises(ValueError):
                V.act(Matrix(ZZ, 2, 2, [0, 0, p, 1]), v)
            checks += 2
        count("vfix.zmod_det", checks)

    def test_p2(self):
        self._check(2)

    def test_p3(self):
        self._check(3)

    def test_p5(self):
        self._check(5)

    def test_p7(self):
        self._check(7)


def _random_matrix(r, p, n, c0, c1):
    # mostly matrices that act from c0 to c1 (adj(P1) g P0 times a power of p or a unit), sometimes any matrix
    if r.random() < 0.25:
        N = p ** (n + 2)
        return Matrix(ZZ, 2, 2, [r.randrange(-N, N) for _ in range(4)])
    g = rand_admissible(r, p, n, "int")
    M = adj(c1.matrix) * g * c0.matrix
    return M * r.choice([ZZ(1), ZZ(p), ZZ(p) ** 2, ZZ(-1), rand_unit(r, p, 50)])


def _as_kind(r, p, n, M, kind):
    # (the input matrix, a function giving a random exact lift of it)
    if kind == "int":
        return M, lambda: M.change_ring(QQ)
    if kind == "rational":
        u = rand_unit(r, p, 30) if p != 2 else 3
        k = r.choice([0, 0, 1, 2])
        Mq = M.change_ring(QQ) / (u * ZZ(p) ** k)
        return Mq, lambda: Mq
    if kind == "padic":
        K = Qp(p, n + 30)
        precs = [n + r.randint(-1, 4) for _ in range(4)]
        MK = Matrix(K, 2, 2, [K(e).add_bigoh(A) for e, A in zip(M.list(), precs)])

        def lift():
            out = []
            for e in MK.list():
                A = e.precision_absolute()
                base = ZZ(0) if e.is_zero() else ZZ(e.lift())
                out.append(QQ(base + p**A * r.randrange(-p**3, p**3)))
            return Matrix(QQ, 2, 2, out)

        return MK, lift
    if kind == "zmod":
        m = p ** (n + r.randint(0, 3)) * r.choice([1, 1, 5 if p != 5 else 7])
        MZ = Matrix(Zmod(m), 2, 2, M.list())

        def liftz():
            return Matrix(QQ, 2, 2, [ZZ(e.lift()) + m * r.randrange(-3, 4) for e in MZ.list()])

        return MZ, liftz
    raise ValueError(kind)


class V4LiftOracle(unittest.TestCase):
    """Soundness audit of the chart path: answered / raised / checks / unsound (= 0)."""

    def _check(self, p, reps_total):
        r = seeded("vfix_lift_p%s" % p)
        ch = _charts(p)
        names = list(ch)
        stats = {"answered": 0, "ValueError": 0, "PrecisionError": 0, "checks": 0, "unsound": 0, "overclaim": 0, "empty": 0}
        bad = []
        for _ in range(scaled(reps_total)):
            n = r.choice([0, 1, 1, 2, 3, 4, 5])
            c0, c1 = ch[r.choice(names)], ch[r.choice(names)]
            S = MomentModule(p, n + 1, chart=c0)
            kind = r.choice(["int", "rational", "padic", "zmod"])
            Min, lift = _as_kind(r, p, n, _random_matrix(r, p, n, c0, c1), kind)
            full = r.random() < 0.5
            reps, precs = random_moments(r, p, n, full=full)
            v = S(moments_input(p, n, reps, precs))
            try:
                res = S.act(Min, v, to_chart=c1)
            except PrecisionError:
                stats["PrecisionError"] += 1
                continue
            except ValueError:
                stats["ValueError"] += 1
                # a ValueError claims that no lift acts: check some lifts
                for _ in range(4):
                    stats["checks"] += 1
                    if _admissible(_oracle_x(lift(), c0, c1, p), p):
                        stats["overclaim"] += 1
                        bad.append(("ValueError", kind, c0.name, c1.name, n, Min.list()))
                        break
                continue
            self.assertEqual(res.chart, c1)
            if max(res.precisions()) <= 0:
                stats["empty"] += 1  # no digit claimed (n = 0)
                continue
            stats["answered"] += 1
            for _ in range(4):
                stats["checks"] += 1
                x = _oracle_x(lift(), c0, c1, p)
                if not _admissible(x, p, need_det=(kind in ("int", "rational"))):
                    stats["unsound"] += 1
                    bad.append(("not admissible", kind, c0.name, c1.name, n, Min.list()))
                    break
                mu = [QQ(rep + p ** A * r.randrange(-p**2, p**2)) for rep, A in zip(reps, precs)]
                if not _agrees(res, _oracle_moments(x, mu, p, n), p):
                    stats["unsound"] += 1
                    bad.append(("digits", kind, c0.name, c1.name, n, Min.list(), res.list(), res.precisions()))
                    break
        print("SERIES-LIFT test_verify_fix_i p=%s %s" % (p, stats))
        for k, val in stats.items():
            count("vfix.lift.p%s.%s" % (p, k), val)
        self.assertEqual((stats["unsound"], stats["overclaim"]), (0, 0), bad[:5])
        self.assertGreater(stats["answered"], scaled(reps_total) // 5)

    def test_p2(self):
        self._check(2, 400)

    def test_p3(self):
        self._check(3, 400)

    def test_p5(self):
        self._check(5, 200)

    def test_p7(self):
        self._check(7, 200)


if __name__ == "__main__":
    unittest.main()
