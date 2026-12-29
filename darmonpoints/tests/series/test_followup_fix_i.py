"""WP 3b part i, follow-up fix round (PLAN/stage3/3b/REVIEW_FIX.md, "Follow-up fix round"). Each class fails on the
code before its fix (logs in PLAN/stage3/3b/followup/).

F1. fixed-modulus (ZpFM) matrices on the chart path: x / p^v of a ZpFM matrix landed in a floating-point field that
    claims v digits nobody knows (wrong digits answered). Now each ZpFM entry counts as known modulo p^cap, and the
    result equals the one of the same matrix over a precision-tracking ring (the verify's reproducers included).
F2. (found by the F4 audit) floating-point (ZpFP, QpFP) matrices: the determinant (and the chart product) is computed
    in floating point, so a determinant that is zero only to the precision of the entries came out as an exact zero
    and the matrix was rejected as singular (ValueError), although lifts act (the N1 rule of the verify fix round).
    Now each entry counts as known to its precision_absolute() (equal to the tracked ring; lift oracle).
F3. README: the chart scaling is by p^v with v = v_p(d) of either sign.
F4. random lift / oracle audit of the chart path and of the chart e0 over every p-adic ring type the code accepts
    (ZpCR, ZpCA, ZpFM, ZpFP, Qp (capped relative), QpFP, Zmod, integers, rationals), p = 2, 3, 5, 7 by name: every
    lift of the matrix and of the moment vector gives the answered digits (projective oracle over QQ, independent of
    the moments code); a ValueError is never raised when some lift acts. One module per (n, chart) is shared by all
    ring types, so a cache key that ignored the ring or the precision would show up as unsound.
F5. (found by the F4 audit) n = 0 on the chart path with a p-adic d that is zero to its (possibly negative) precision:
    the unscaled matrix was checked, so entries with p in a denominator raised ValueError ("no lift acts") although
    lifts act. Now the matrix is scaled by p^precision_absolute(d); a ValueError holds for every lift (lift oracle).
"""
import os
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Matrix, Qp, QpFP, ZpCA, ZpCR, ZpFM, ZpFP, Zmod

from darmonpoints.core.errors import PrecisionError
from darmonpoints.series.charts import Chart, ChartDomain
from darmonpoints.series.moments import MomentModule

from ._helpers import adj as adj_
from ._helpers import count, dump_counts, moments_input, rand_unit, random_moments, scaled, seeded
from .test_verify_fix_i import _admissible, _agrees, _charts, _oracle_moments, _oracle_x, _random_matrix


def tearDownModule():
    dump_counts("test_followup_fix_i")


def _outcome(S, M, v, c1):
    try:
        r = S.act(M, v, to_chart=c1)
    except (PrecisionError, ValueError, TypeError, ZeroDivisionError) as e:
        return ("raise", type(e).__name__)
    return ("ok", tuple(ZZ(t) for t in r.list()), tuple(r.precisions()))


def _qq(e):
    # the rational number of the stored digits of a p-adic element (any valuation)
    if e.is_zero():
        return QQ(0)
    v = e.valuation()
    return QQ(e.unit_part().lift()) * QQ(e.parent().prime()) ** v


def _as_tracked(Min, A_of):
    # the same matrix over a capped-relative Q_p, each entry with the absolute precision A_of(entry) (None: exact)
    P = Min.base_ring()
    K = Qp(ZZ(P.prime()), 80)
    out = []
    for e in Min.list():
        A = A_of(e)
        val = K(0) if e.is_zero() else K(_qq(e))
        out.append(val if A is None else val.add_bigoh(A))
    return Matrix(K, 2, 2, out)


def _charts6(p):
    # the four charts of test_verify_fix_i and two charts whose matrices make P1 M adj(P0) add entries (cancellation)
    ch = _charts(p)
    D = ChartDomain(p, included=((0, 0),))
    ch["Q"] = Chart("Q", Matrix(ZZ, 2, 2, [2, 1, 1, 1]), D)
    ch["R"] = Chart("R", Matrix(ZZ, 2, 2, [1, 1, p, 1 + 2 * p]), D)
    return ch


class F1ZpFMChartPath(unittest.TestCase):
    """ZpFM input acts as the same matrix with every entry known modulo p^cap (shared modules)."""

    def test_verify_reproducers_p2(self):
        p, n = 2, 3
        ch = _charts(p)
        R = ZpFM(2, 3)
        # e0 -> ebar, moments 12^j: the fixed code answered [1, 5, 1, 0] at precisions [3, 2, 1, 0], wrong for the
        # lift [-4, -50, -12, -60] of the same matrix modulo 8
        cases = [(ch["e0"], ch["ebar"], [4, 6, 4, 4], [12**j for j in range(n + 1)], [-4, -50, -12, -60]),
                 (ch["ebar"], ch["e0"], [0, 2, 4, 4], [1] * (n + 1), [8, -6, 12, -4])]
        for c0, c1, ent, mu, other in cases:
            S = MomentModule(p, n + 1, chart=c0)
            v = S(mu)
            M = Matrix(R, 2, 2, ent)
            out = _outcome(S, M, v, c1)
            for lift in (ent, other):
                x = _oracle_x(Matrix(QQ, 2, 2, lift), c0, c1, p)
                if out[0] == "ok":
                    self.assertTrue(_admissible(x, p, need_det=False), (c0.name, c1.name, lift))
                    ref = _oracle_moments(x, [QQ(t) for t in mu], p, n)
                    res = S.act(M, v, to_chart=c1)
                    self.assertTrue(_agrees(res, ref, p), (c0.name, c1.name, lift, out))
            count("followup.fm.reproducers")

    def _random(self, p, reps_total):
        r = seeded("followup_fm_p%s" % p)
        ch = _charts(p)
        names = list(ch)
        mods = {}
        stats = {"compared": 0, "answered": 0, "raised": 0}
        for _ in range(scaled(reps_total)):
            n = r.choice([1, 2, 3, 4])
            c0, c1 = ch[r.choice(names)], ch[r.choice(names)]
            S = mods.setdefault((n, c0.name), MomentModule(p, n + 1, chart=c0))
            cap = max(1, n + r.choice([-1, 0, 0, 1, 1, 2]))
            M = _random_matrix(r, p, n, c0, c1)
            Min = Matrix(ZpFM(p, cap), 2, 2, M.list())
            reps, precs = random_moments(r, p, n, full=r.random() < 0.5)
            v = S(moments_input(p, n, reps, precs))
            got = _outcome(S, Min, v, c1)
            want = _outcome(S, _as_tracked(Min, lambda e: cap), v, c1)
            self.assertEqual(got, want, (p, n, cap, c0.name, c1.name, M.list()))
            stats["compared"] += 1
            stats["answered" if got[0] == "ok" and max(got[2]) > 0 else "raised"] += 1
        print("SERIES-FM test_followup_fix_i p=%s %s" % (p, stats))
        for k, val in stats.items():
            count("followup.fm.p%s.%s" % (p, k), val)
        self.assertGreater(stats["answered"], scaled(reps_total) // 10)

    def test_p2(self):
        self._random(2, 300)

    def test_p3(self):
        self._random(3, 300)

    def test_p5(self):
        self._random(5, 200)

    def test_p7(self):
        self._random(7, 200)


class F2FloatingPointChartPath(unittest.TestCase):
    """ZpFP / QpFP input acts as the same matrix with every entry known to its precision_absolute()."""

    def _singular(self, p, n, cap, ring, c0, c1, ent, mu):
        # an FP matrix whose stored digits give an exactly singular P1 M adj(P0) (the FP determinant is an exact zero)
        # but whose lifts include nonsingular admissible matrices: it acts (the fixed code raised "singular")
        ch = _charts6(p)
        c0, c1 = ch[c0], ch[c1]
        S = MomentModule(p, n + 1, chart=c0)
        v = S([ZZ(t) for t in mu])
        M = Matrix(ring(p, cap), 2, 2, ent)
        res = S.act(M, v, to_chart=c1)
        self.assertGreater(max(res.precisions()), 0)
        rr = seeded("followup_fp_singular")
        for _ in range(8):
            lift = Matrix(QQ, 2, 2, [e + p**(cap + (QQ(e).valuation(p) if e else 0)) * rr.randrange(-9, 10)
                                     for e in ent])
            x = _oracle_x(lift, c0, c1, p)
            self.assertTrue(_admissible(x, p, need_det=False), (ent, lift))
            self.assertTrue(_agrees(res, _oracle_moments(x, [QQ(t) for t in mu], p, n), p), (ent, lift))
        count("followup.fp.singular")

    def test_singular_lifts_p2(self):
        self._singular(2, 1, 1, QpFP, "S", "T", [-4, 4, 1, -1], [1, 0])

    def test_singular_lifts_p3(self):
        self._singular(3, 1, 1, ZpFP, "Q", "Q", [-4, 2, 5, 2], [2, 1])
        self._singular(3, 2, 3, ZpFP, "e0", "e0", [3, 1, 3, 1], [1, 2, 4])

    def _random(self, p, reps_total):
        r = seeded("followup_fp_p%s" % p)
        ch = _charts6(p)
        names = list(ch)
        mods = {}
        stats = {"compared": 0, "answered": 0, "raised": 0}
        for _ in range(scaled(reps_total)):
            n = r.choice([1, 2, 3, 4])
            c0, c1 = ch[r.choice(names)], ch[r.choice(names)]
            S = mods.setdefault((n, c0.name), MomentModule(p, n + 1, chart=c0))
            cap = max(1, n + r.choice([-1, 0, 0, 1, 2]))
            ring = r.choice([ZpFP, QpFP])
            M = _random_matrix(r, p, n, c0, c1)
            Min = Matrix(ring(p, cap), 2, 2, M.list())
            if ring is QpFP and r.random() < 0.3:
                Min = Min / ZZ(p)
            reps, precs = random_moments(r, p, n, full=r.random() < 0.5)
            v = S(moments_input(p, n, reps, precs))
            got = _outcome(S, Min, v, c1)
            want = _outcome(S, _as_tracked(Min, lambda e: None if e.is_zero() else e.precision_absolute()), v, c1)
            self.assertEqual(got, want, (p, n, cap, ring.__name__, c0.name, c1.name, Min.list()))
            stats["compared"] += 1
            stats["answered" if got[0] == "ok" and max(got[2]) > 0 else "raised"] += 1
        print("SERIES-FP test_followup_fix_i p=%s %s" % (p, stats))
        for k, val in stats.items():
            count("followup.fp.p%s.%s" % (p, k), val)
        self.assertGreater(stats["answered"], scaled(reps_total) // 10)

    def test_p2(self):
        self._random(2, 200)

    def test_p3(self):
        self._random(3, 200)

    def test_p5(self):
        self._random(5, 150)

    def test_p7(self):
        self._random(7, 150)


class F3ReadmeScaling(unittest.TestCase):
    def test_readme_either_sign(self):
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, "..", "..", "series", "README.md")) as f:
            text = " ".join(f.read().split())
        self.assertNotIn("v = v_p(d) > 0", text)
        self.assertIn("`v = v_p(d)` of either sign", text)
        # the behaviour the README states: M / p acts between ebar charts as M (v < 0 is scaled out)
        p, n = 5, 3
        ch = _charts(p)
        S = MomentModule(p, n + 1, chart=ch["ebar"])
        v = S([ZZ(1), ZZ(7), ZZ(3), ZZ(2)])
        M = Matrix(ZZ, 2, 2, [2, 1, 5, 3])
        self.assertEqual(S.act(M / p, v, to_chart=ch["ebar"]), S.act(M, v, to_chart=ch["ebar"]))


_KINDS = ("int", "rational", "ZpCR", "ZpCA", "ZpFM", "ZpFP", "QpCR", "QpFP", "Zmod")


def _input(r, p, n, M, kind):
    """(the input matrix of ring type ``kind`` for the integer matrix M, a function giving a random exact lift)."""
    if kind == "int":
        return M, lambda: M.change_ring(QQ)
    if kind == "rational":
        u = rand_unit(r, p, 30) if p != 2 else 3
        Mq = M.change_ring(QQ) / (u * ZZ(p) ** r.choice([0, 0, 1, 2]))
        return Mq, lambda: Mq
    if kind in ("ZpCR", "ZpCA", "ZpFM", "ZpFP"):
        # Z_p rings: clear p from the denominators (a p-power scalar; e0 alone then checks another matrix)
        k = max([0] + [-QQ(e).valuation(p) for e in M.list() if e])
        M = M * ZZ(p) ** k
    if kind in ("ZpCR", "ZpCA", "QpCR"):
        K = {"ZpCR": ZpCR, "ZpCA": ZpCA, "QpCR": Qp}[kind](p, n + 30)
        lo = -1 if kind == "QpCR" else 0  # a Z_p element cannot be known modulo p^-1 only
        Min = Matrix(K, 2, 2, [K(e).add_bigoh(max(lo, n + r.randint(-1, 4))) for e in M.list()])
        if kind == "QpCR" and r.random() < 0.3:
            Min = Min / ZZ(p) ** r.choice([1, 2])

        def lift():
            out = []
            for e in Min.list():
                A = e.precision_absolute()
                base = _qq(e)
                out.append(base + QQ(p) ** A * r.randrange(-p**3, p**3))
            return Matrix(QQ, 2, 2, out)

        return Min, lift
    if kind == "ZpFM":
        cap = max(1, n + r.randint(-1, 3))
        Min = Matrix(ZpFM(p, cap), 2, 2, M.list())
        return Min, lambda: Matrix(QQ, 2, 2, [ZZ(e.lift()) + p**cap * r.randrange(-p**3, p**3) for e in Min.list()])
    if kind in ("ZpFP", "QpFP"):
        cap = max(1, n + r.randint(-1, 3))
        Min = Matrix((ZpFP if kind == "ZpFP" else QpFP)(p, cap), 2, 2, M.list())
        if kind == "QpFP" and r.random() < 0.3:
            Min = Min / ZZ(p)

        def liftf():
            # Sage's reading: a floating-point zero is exact, a nonzero entry is known modulo p^precision_absolute
            return Matrix(QQ, 2, 2, [QQ(0) if e.is_zero() else
                                     _qq(e) + QQ(p) ** e.precision_absolute() * r.randrange(-p**3, p**3)
                                     for e in Min.list()])

        return Min, liftf
    if kind == "Zmod":
        m = p ** (n + r.randint(0, 3)) * r.choice([1, 1, 5 if p != 5 else 7])
        Min = Matrix(Zmod(m), 2, 2, M.list())
        return Min, lambda: Matrix(QQ, 2, 2, [ZZ(e.lift()) + m * r.randrange(-3, 4) for e in Min.list()])
    raise ValueError(kind)


class F4LiftOracleAllRings(unittest.TestCase):
    """Soundness audit of the chart path and of e0 over every accepted ring type: unsound = over-claims = 0."""

    def _check(self, p, reps_total):
        r = seeded("followup_lift_p%s" % p)
        ch = _charts6(p)
        names = list(ch)
        mods = {}
        keys = ("answered", "empty", "ValueError", "PrecisionError", "TypeError", "checks", "unsound", "overclaim")
        stats = {k: {s: 0 for s in keys} for k in _KINDS}
        bad = []
        for i in range(scaled(reps_total)):
            n = r.choice([0, 1, 1, 2, 3, 4, 5])
            c0, c1 = ch[r.choice(names)], ch[r.choice(names)]
            S = mods.setdefault((n, c0.name), MomentModule(p, n + 1, chart=c0))
            kind = _KINDS[i % len(_KINDS)]
            st = stats[kind]
            Min, lift = _input(r, p, n, _random_matrix(r, p, n, c0, c1), kind)
            reps, precs = random_moments(r, p, n, full=r.random() < 0.5)
            v = S(moments_input(p, n, reps, precs))
            try:
                res = S.act(Min, v, to_chart=c1)
            except PrecisionError:
                st["PrecisionError"] += 1
                continue
            except TypeError:
                st["TypeError"] += 1
                bad.append(("TypeError", kind, c0.name, c1.name, n, Min.list()))
                continue
            except ValueError:
                st["ValueError"] += 1
                for _ in range(4):
                    st["checks"] += 1
                    if _admissible(_oracle_x(lift(), c0, c1, p), p):
                        st["overclaim"] += 1
                        bad.append(("ValueError", kind, c0.name, c1.name, n, Min.list()))
                        break
                continue
            self.assertEqual(res.chart, c1)
            if max(res.precisions()) <= 0:
                st["empty"] += 1
                continue
            st["answered"] += 1
            for _ in range(4):
                st["checks"] += 1
                x = _oracle_x(lift(), c0, c1, p)
                if not _admissible(x, p, need_det=(kind in ("int", "rational"))):
                    st["unsound"] += 1
                    bad.append(("not admissible", kind, c0.name, c1.name, n, Min.list()))
                    break
                mu = [QQ(rep + p ** A * r.randrange(-p**2, p**2)) for rep, A in zip(reps, precs)]
                if not _agrees(res, _oracle_moments(x, mu, p, n), p):
                    st["unsound"] += 1
                    bad.append(("digits", kind, c0.name, c1.name, n, Min.list(), res.list(), res.precisions()))
                    break
        for kind in _KINDS:
            print("SERIES-LIFT test_followup_fix_i p=%s %s %s" % (p, kind, stats[kind]))
            for k, val in stats[kind].items():
                count("followup.lift.p%s.%s.%s" % (p, kind, k), val)
        tot = {k: sum(stats[kind][k] for kind in _KINDS) for k in keys}
        self.assertEqual((tot["unsound"], tot["overclaim"], tot["TypeError"]), (0, 0, 0), bad[:5])
        for kind in _KINDS:
            self.assertGreater(stats[kind]["answered"], 0, kind)

    def test_p2(self):
        self._check(2, 2700)

    def test_p3(self):
        self._check(3, 2700)

    def test_p5(self):
        self._check(5, 1800)

    def test_p7(self):
        self._check(7, 1800)


class F5ZeroDepthUndeterminedScaling(unittest.TestCase):
    """n = 0, d zero to its precision: no ValueError when a lift acts; ValueErrors that remain hold for every lift."""

    def test_found_case_p3(self):
        p = 3
        ch = _charts6(p)
        K = Qp(p, 20)
        t = K(1) / 3
        M = Matrix(K, 2, 2, [(2 * t**2 + t).add_bigoh(0), (t**2).add_bigoh(0), t.add_bigoh(0), K(0).add_bigoh(-2)])
        S = MomentModule(p, 1, chart=ch["R"])
        # part ii decision (director note 22:30): n = 0 accepts and rejects the same matrices as n = 1; these entries
        # are known modulo p^0 / p^-2 only, so the admissibility (read modulo p) is not decided: PrecisionError, as
        # at n = 1 (the follow-up fix answered O(p^0) here)
        with self.assertRaises(PrecisionError):
            S.act(M, S([ZZ(0)]), to_chart=ch["e0"])
        S1 = MomentModule(p, 2, chart=ch["R"])
        with self.assertRaises(PrecisionError):
            S1.act(M, S1([ZZ(0), ZZ(0)]), to_chart=ch["e0"])
        lift = Matrix(QQ, 2, 2, [_qq(e) for e in M.list()[:3]] + [QQ(1) / 9])
        self.assertTrue(_admissible(_oracle_x(lift, ch["R"], ch["e0"], p), p))
        count("followup.n0.found")

    def _random(self, p, reps_total):
        r = seeded("followup_n0_p%s" % p)
        ch = _charts6(p)
        names = list(ch)
        K = Qp(p, 30)
        stats = {"tried": 0, "d_inexact_zero": 0, "answered": 0, "ValueError": 0, "PrecisionError": 0, "overclaim": 0}
        bad = []
        for _ in range(scaled(reps_total)):
            c0, c1 = ch[r.choice(names)], ch[r.choice(names)]
            S = MomentModule(p, 1, chart=c0)
            ent = [K(QQ(r.randrange(-p**3, p**3)) / p ** r.randint(0, 3)).add_bigoh(r.randint(-3, 1)) for _ in range(4)]
            M = Matrix(K, 2, 2, ent)
            x = c1.matrix * M * adj_(c0.matrix)
            if x[1, 1].is_zero():
                stats["d_inexact_zero"] += 1
            stats["tried"] += 1
            try:
                S.act(M, S([ZZ(0)]), to_chart=c1)
                stats["answered"] += 1
            except PrecisionError:
                stats["PrecisionError"] += 1
            except ValueError:
                stats["ValueError"] += 1
                for _ in range(30):
                    lift = Matrix(QQ, 2, 2, [_qq(e) + QQ(p) ** e.precision_absolute() * r.randrange(-p**3, p**3)
                                             for e in ent])
                    if _admissible(_oracle_x(lift, c0, c1, p), p):
                        stats["overclaim"] += 1
                        bad.append((c0.name, c1.name, ent))
                        break
        print("SERIES-N0 test_followup_fix_i p=%s %s" % (p, stats))
        for k, val in stats.items():
            count("followup.n0.p%s.%s" % (p, k), val)
        self.assertEqual(stats["overclaim"], 0, bad[:5])
        self.assertGreater(stats["ValueError"], 0)
        self.assertGreater(stats["d_inexact_zero"], 0)

    def test_p2(self):
        self._random(2, 400)

    def test_p3(self):
        self._random(3, 400)

    def test_p5(self):
        self._random(5, 300)

    def test_p7(self):
        self._random(7, 300)


if __name__ == "__main__":
    unittest.main()
