"""WP 3b part ii, verify of the review fixes (verify_iifix): one class per finding and prime.

V1  Laurent series (and other Sage ring elements, matrices, lazy series) given to the series or moments constructors
    were iterated as plain lists: coefficients from the valuation on (shifted) and without the t-adic precision (an
    O(u^k) became exact zeros). They now raise TypeError (Sage's Laurent series also drop leading coefficients that
    are zero only to their precision, so no reading of them can be certified). Lists, tuples, vectors, polynomials,
    power series, TruncatedSeries and divisors (lists of pairs, old DivisorsElement) are read as before (oracle).
V2  N1 of the review fix: the series branch of action_data claimed one digit less than the old code in row 2 (z^2) at
    p = 2, because the certified product treats s_i s_j and s_j s_i as independent; the certified square gains v(2)
    (the old code squared a Sage polynomial). Lift test of the square (p = 2, 3, 5, 7), the reviewer's input, and the
    oracle-2 comparison restricted to the series branch with strict dominance (no B4 exception allowed), plus an act
    lift test through the series branch.

p = 2, 3, 5, 7 by name in every class. Seeds printed (``seeded``)."""
import unittest

import sage.all  # noqa: F401
from sage.all import (ZZ, Infinity, LaurentPolynomialRing, LaurentSeriesRing, Matrix, PowerSeriesRing, Qq,
                      identity_matrix, vector)

from darmonpoints.core.errors import PrecisionError
from darmonpoints.padic.truncated import TruncatedSeries
from darmonpoints.series import mer as MER
from darmonpoints.series.moments import MomentModule
from darmonpoints.series.module import SeriesModule

from ._helpers import count, dump_counts, scaled, seeded
from ._lift import (big_field, chart_matrices, chart_of, compare, exact_compose, field, fields_for, lift_elt,
                    moebius_exact, rand_divisor, rand_int_elt, rand_unit_elt, soundness_gap, to_field)
from .test_mer import _old_div, _old_mer, _rand_matrix

KINDS = ("mer", "log", "dlog")


def _pi(K):
    return K.gen() if K.absolute_e() > 1 else K(K.prime())


def _same(tc, x, y, label):
    tc.assertEqual(x.precisions(), y.precisions(), label)
    tc.assertEqual(x.tail, y.tail, label)
    for j, (a, b) in enumerate(zip(x.coefficients(), y.coefficients())):
        tc.assertTrue((a - b).is_zero(), (label, j, a, b))


# -- V1 ----------------------------------------------------------------------------------------------------------------


class _V1:
    p = None

    def test_padic_number_rejected(self):
        """A p-adic number is not a series: TypeError (a Sage ring element; p-adic numbers have no padded_list and
        are not iterable, so this already held before the verify fix round; pinned)."""
        p = self.p
        K = field("Qp", p, 10)
        for kind in KINDS:
            for x in (K(1 + p + p**3), K(p**2 + 1).add_bigoh(5)):
                with self.assertRaises(TypeError):
                    SeriesModule(K, p, 4, kind)(x)
        count("vfii.v1.padic_number", 6)

    def test_reviewer_cases(self):
        """The verifier's probes: M((1 + p u).add_bigoh(2)) used to return coefficients 2, 3 as exact zeros, and
        L(p u + p^2 u^2) read the list from the valuation on (constant term p); in the mer kind such a shifted input
        was accepted as the wrong series."""
        p = self.p
        K = field("Qp", p, 10)
        u = LaurentSeriesRing(K, "u").gen()
        M = SeriesModule(K, p, 4, "mer")
        L = SeriesModule(K, p, 4, "log")
        for ep in (False, True):
            for V, x in [(M, (1 + p * u).add_bigoh(2)), (L, p * u + p**2 * u**2), (M, u + p * u**2),
                         (M, 1 + p * u + p**2 * u**2), (M, (1 + p * u).add_bigoh(9)), (L, (p * u).add_bigoh(4))]:
                with self.assertRaises(TypeError):
                    V(x, exact_poly=ep)
        # the shifted reading would have been accepted: the list [1, p] is a valid mer input
        self.assertEqual(M([1, p]).coefficients()[1], p)
        count("vfii.v1.reviewer", 12)

    def test_sage_elements_rejected(self):
        """Random Laurent series (valuation -1 .. 2, t-adic precision below / at / above prec, infinite), Laurent
        polynomials, lazy power series, p-adic numbers and matrices: TypeError in every kind, field and mode; in the
        moments constructor also Sage polynomials and power series."""
        p = self.p
        rng = seeded("vfii_v1_reject_p%s" % p)
        n_cases = 0
        for _ in range(scaled(12)):
            K = field(rng.choice(fields_for(p)), p, rng.choice([10, 20]))
            n = rng.randint(1, 6)
            pi = _pi(K)
            co = [rand_int_elt(rng, K, p) * pi ** m for m in range(n + 3)]
            u = LaurentSeriesRing(K, "u").gen()
            v0 = rng.randint(-1, 2)
            f = sum(c * u ** (v0 + m) for m, c in enumerate(co))
            k = rng.choice([v0 + 1, n, n + 2, None])
            lau = f if k is None else f.add_bigoh(k)
            w = LaurentPolynomialRing(K, "w").gen()
            LP = w.parent()
            lpoly = LP(K["w"](co[:n])) * w ** v0  # (scalar * Laurent polynomial fails inside Sage over p-adic fields)
            from sage.rings.lazy_series_ring import LazyPowerSeriesRing
            z = LazyPowerSeriesRing(K, "z").gen()
            bad = [lau, lpoly, ~(1 - z), K(1), Matrix(K, 2, 2, [1, 0, 0, 1])]
            for kind in KINDS:
                V = SeriesModule(K, p, n, kind)
                for x in bad:
                    for ep in (False, True):
                        with self.assertRaises(TypeError, msg=(kind, x)):
                            V(x, exact_poly=ep)
                        n_cases += 1
            W = MomentModule(p, n)
            R = PowerSeriesRing(K, "t")
            for x in bad + [K["t"](co[:n + 1]), R(co[:n + 1]).add_bigoh(n + 1)]:
                with self.assertRaises(TypeError, msg=("moments", x)):
                    W(x)
                n_cases += 1
        count("vfii.v1.rejected", n_cases)

    def test_accepted_inputs_unchanged(self):
        """Oracle: every input type that is still read gives the element of the plain list (lists, tuples, vectors,
        polynomials, power series of precision >= prec, TruncatedSeries; divisors as pair lists and as old
        DivisorsElement give from_divisor), and the moments constructor reads lists, tuples and vectors alike."""
        p = self.p
        rng = seeded("vfii_v1_accept_p%s" % p)
        n_cases = 0
        for _ in range(scaled(16)):
            K = field(rng.choice(fields_for(p)), p, rng.choice([10, 20]))
            n = rng.randint(1, 6)
            kind = rng.choice(KINDS)
            V = SeriesModule(K, p, n, kind)
            T = MER.default_tail(kind, K)
            pi = _pi(K)
            co = [K(1) if kind == "mer" else K(0) if kind == "log" else pi * rand_int_elt(rng, K, p)]
            co += [pi ** max(int(T.at(m, p)), 0) * rand_int_elt(rng, K, p) for m in range(1, n)]
            # lower precisions keep the coefficients nonzero to their precision: Sage power series over extension
            # fields drop trailing coefficients that are zero only to their precision (README; checked below)
            co = [c.add_bigoh(int(c.valuation()) + rng.randint(1, 6)) if (m and not c.is_zero() and rng.random() < 0.3)
                  else c for m, c in enumerate(co)]
            ref = V(list(co))
            R = PowerSeriesRing(K, "t")
            for x in [tuple(co), vector(K, co), K["t"](co), R(co).add_bigoh(n + rng.randint(0, 2)),
                      TruncatedSeries(K, co, n)]:
                _same(self, V(x), ref, (kind, type(x).__name__))
                n_cases += 1
            # inexact zeros are kept by lists and TruncatedSeries (the documented way to pass them)
            if n >= 2:
                z = K(0).add_bigoh(rng.randint(2, 6))
                co2 = list(co[:n - 1]) + [z]
                for x in (co2, TruncatedSeries(K, co2, n)):
                    y = V(x, tail=None)
                    self.assertEqual(y.precisions()[n - 1], z.precision_absolute(), (kind, x))
                    n_cases += 1
            if kind == "mer":
                D = rand_divisor(rng, K, p, npts=2, vmin=-3, vmax=-1, repeat=False)
                try:
                    ref = V.from_divisor(D)
                except (ZeroDivisionError, PrecisionError):
                    continue
                _same(self, V(D), ref, "divisor list")
                _same(self, V(_old_div(K, D)), ref, "old DivisorsElement")
                n_cases += 2
            W = MomentModule(p, n)
            mo = [rng.randrange(p ** (n + 2)) for _ in range(n)]  # MomentModule(p, n) has n moments
            for x in [tuple(mo), vector(ZZ, mo)]:
                self.assertEqual(W(x), W(mo))
                n_cases += 1
        count("vfii.v1.accepted", n_cases)


class V1SageElementsP2(_V1, unittest.TestCase):
    p = 2


class V1SageElementsP3(_V1, unittest.TestCase):
    p = 3


class V1SageElementsP5(_V1, unittest.TestCase):
    p = 5


class V1SageElementsP7(_V1, unittest.TestCase):
    p = 7


# -- V2 ----------------------------------------------------------------------------------------------------------------


class _V2:
    p = None

    def test_square_lift(self):
        """MER._square: every claimed digit holds for exact completions of the coefficients (the exact square of the
        completion, in a field with a larger cap); the claim is never below the generic product's; at p = 2 it gains
        on some cross terms (not vacuous); at odd p it equals the generic product's."""
        p = self.p
        rng = seeded("vfii_v2_square_p%s" % p)
        st = {"inputs": 0, "checks": 0, "unsound": 0, "gain": 0, "tight": 0}
        for _ in range(scaled(60)):
            fk = rng.choice(fields_for(p))
            cap = rng.choice([10, 20])
            K, L = field(fk, p, cap), big_field(fk, p, cap)
            n = rng.randint(1, 8)
            co, pr = [], []
            for m in range(n):
                if rng.random() < 0.1:
                    co.append(K(0))
                    pr.append(Infinity)
                    continue
                c = K(p) ** rng.randint(-3, 3) * (rand_unit_elt(rng, K, p) if rng.random() < 0.6 else
                                                  rand_int_elt(rng, K, p))
                A = int(c.valuation()) + rng.randint(0, 8) if not c.is_zero() else rng.randint(-2, 6)
                co.append(c.add_bigoh(A))
                pr.append(A)
            S = TruncatedSeries(K, co, n, precisions=pr)
            Q = MER._square(S, n)
            G = (S * S).truncate(n)
            for k in range(n):
                a, b = Q.precisions()[k], G.precisions()[k]
                self.assertGreaterEqual(a, b, (k, S))
                if p != 2:
                    self.assertEqual(a, b, (k, S))
                elif a > b:
                    st["gain"] += 1
                if b != Infinity:
                    self.assertTrue((Q.coefficients()[k] - G.coefficients()[k]).add_bigoh(b).is_zero(), (k, S))
            Rl = PowerSeriesRing(L, "t")
            for _ in range(4):
                lift = [L(0) if A == Infinity else lift_elt(rng, c, L, p) for c, A in zip(S.coefficients(), pr)]
                ex = (Rl(lift).add_bigoh(n) ** 2).padded_list(n)
                for k in range(n):
                    gap = soundness_gap(Q.coefficients()[k].add_bigoh(Q.precisions()[k])
                                        if Q.precisions()[k] != Infinity else Q.coefficients()[k], ex[k])
                    st["checks"] += 1
                    if gap not in (None, "inconclusive"):
                        st["unsound"] += 1
                    elif Q.precisions()[k] != Infinity:
                        d = to_field(Q.coefficients()[k], L) - ex[k]
                        if not d.is_zero() and d.valuation() == Q.precisions()[k]:
                            st["tight"] += 1
            st["inputs"] += 1
        self.assertEqual(st["unsound"], 0, st)
        if p == 2:
            self.assertGreater(st["gain"], 0, st)
        self.assertGreater(st["tight"], 0, st)
        count("vfii.v2.square.p%s" % p, st["checks"])
        for k_, v_ in st.items():
            count("vfii.v2.square.p%s.%s" % (p, k_), v_)

    def test_series_branch_vs_old_strict(self):
        """Oracle 2 (action_data vs the old compute_action_data) on inputs of the series branch only, with strict B4
        dominance: an old claim above the new one must be refuted by exact completions (``compare`` fails
        otherwise; no tolerated cases)."""
        p = self.p
        rng = seeded("vfii_v2_series_p%s" % p)
        st = {"compared": 0, "inputs": 0}
        tries = 0
        while st["inputs"] < scaled(70) and tries < scaled(70) * 20:
            tries += 1
            kind = rng.choice(fields_for(p))
            cap = rng.choice([10, 20])
            K, L = field(kind, p, cap), big_field(kind, p, cap)
            prec = rng.choice([3, 5, 7])
            P0, P1 = rng.choice(chart_matrices(p, rng)), rng.choice(chart_matrices(p, rng))
            g = _rand_matrix(rng, K, p, rng.choice(["general", "wp", "unit_c"]))
            M = SeriesModule(K, p, prec, "mer")
            c0, c1 = chart_of(P0, p, "A"), chart_of(P1, p, "B")
            try:
                A = MER.action_data(M, g, c0, c1)
            except (ValueError, PrecisionError):
                continue
            if A.branch != "series":
                continue
            try:
                o = _old_mer(K, p, prec).compute_action_data(g, Matrix(K, P0), Matrix(K, P1))
            except Exception:
                continue

            def ex(r, g=g, P0=P0, P1=P1, prec=prec, L=L):
                abcd = moebius_exact(g, P0, P1, L, r)
                out = []
                for i in range(prec):
                    out += exact_compose([L(0)] * i + [L(1)], abcd, prec, L)
                return out

            new_vals = [A.entry(i, j) for i in range(prec) for j in range(prec)]
            new_precs = [A.precisions()[i][j] for i in range(prec) for j in range(prec)]
            old = [o[i, j] for i in range(prec) for j in range(prec)]
            compare(self, new_vals, new_precs, old, ("vfii action_data series", kind, prec), st, ex)
            st["inputs"] += 1
        self.assertGreaterEqual(st["inputs"], scaled(70) // 2, st)
        count("vfii.v2.series_vs_old.p%s.inputs" % p, st["inputs"])
        count("vfii.v2.series_vs_old.p%s.compared" % p, st["compared"])
        count("vfii.v2.series_vs_old.p%s.old_overclaim_proven" % p, st.get("old_overclaim_proven", 0))

    def test_act_series_branch_lift(self):
        """act (mer kind, exact polynomial and default tail) through matrices of the series branch: every claimed
        digit holds for exact completions of g and of the coefficients (exact composition in L[[t]])."""
        p = self.p
        rng = seeded("vfii_v2_act_p%s" % p)
        st = {"answered": 0, "raised": 0, "checks": 0, "unsound": 0}
        I2 = identity_matrix(ZZ, 2)
        while st["answered"] < scaled(40) and st["answered"] + st["raised"] < scaled(40) * 10:
            kind = rng.choice(fields_for(p))
            cap = rng.choice([10, 20])
            K, L = field(kind, p, cap), big_field(kind, p, cap)
            prec = rng.choice([2, 4, 6])
            g = _rand_matrix(rng, K, p, "general")
            M = SeriesModule(K, p, prec, "mer", chart=chart_of(I2, p, "I"))
            try:
                if MER.action_data(M, g).branch != "series":
                    continue
            except (ValueError, PrecisionError):
                continue
            co = [K(1)] + [K(p) ** m * rand_int_elt(rng, K, p) for m in range(1, prec)]
            F = M(co, exact_poly=True)
            try:
                G = F.act(g)
            except PrecisionError:
                st["raised"] += 1
                continue
            st["answered"] += 1
            for _ in range(3):
                abcd = moebius_exact(g, I2, I2, L, rng)
                # g acts by composing with z = (a t + b)/(c t + d), (a, b, c, d) = adj(g); mer then normalises
                comp = exact_compose([to_field(c, L) for c in co], abcd, prec, L)
                comp = [c / comp[0] for c in comp]
                for k, (x, A) in enumerate(zip(G.coefficients(), G.precisions())):
                    if A == Infinity:
                        continue
                    st["checks"] += 1
                    if soundness_gap(x.add_bigoh(A), comp[k]) not in (None, "inconclusive"):
                        st["unsound"] += 1
        self.assertEqual(st["unsound"], 0, st)
        self.assertGreater(st["answered"], 0, st)
        self.assertGreaterEqual(st["answered"] / max(1, st["answered"] + st["raised"]), 0.95, st)
        for k_, v_ in st.items():
            count("vfii.v2.act_series.p%s.%s" % (p, k_), v_)


class V2SquareP2(_V2, unittest.TestCase):
    p = 2

    def test_reviewer_input(self):
        """The N1 input (Qq, p = 2, cap 10, charts ebar -> ebar, prec 7): entries (2, 1), (2, 3), (2, 5) were claimed
        to 5, 3, 1 digits, the old code 6, 4, 2 (not refuted by 400 completions, verify_fix_ii/logs/dbg_b4.log); now
        at least the old claims, and sound for exact completions."""
        K = Qq(ZZ(4), 10, names="a")
        a = K.gen()
        g = Matrix(K, 2, 2, [
            (2 + 2**2 + a * 2**3 + 2**4 + (a + 1) * 2**5 + a * 2**6).add_bigoh(11),
            (a + (a + 1) * 2 + (a + 1) * 2**4).add_bigoh(10),
            (a * 2 + a * 2**3 + (a + 1) * 2**5 + a * 2**6).add_bigoh(11),
            (2**2 + a * 2**4 + 2**5 + (a + 1) * 2**6).add_bigoh(12)])
        P = Matrix(ZZ, 2, 2, [0, 1, 2, 0])
        M = SeriesModule(K, 2, 7, "mer")
        c = chart_of(P, 2, "E")
        A = MER.action_data(M, g, c, c)
        self.assertEqual(A.branch, "series")
        o = _old_mer(K, 2, 7).compute_action_data(g, Matrix(K, P), Matrix(K, P))
        L = big_field("Qq", 2, 10)
        import random
        rng = random.Random(7)
        for j in (1, 3, 5):
            self.assertGreaterEqual(A.precisions()[2][j], o[2, j].precision_absolute(), j)
            self.assertTrue((A.entry(2, j) - o[2, j]).add_bigoh(o[2, j].precision_absolute()).is_zero(), j)
        for _ in range(12):
            abcd = moebius_exact(g, P, P, L, rng)
            for i in range(7):
                ex = exact_compose([L(0)] * i + [L(1)], abcd, 7, L)
                for j in range(7):
                    B = A.precisions()[i][j]
                    x = A.entry(i, j)
                    self.assertIn(soundness_gap(x if B == Infinity else x.add_bigoh(B), ex[j]),
                                  (None, "inconclusive"), (i, j))
        count("vfii.v2.reviewer_input", 3 + 12 * 49)


class V2SquareP3(_V2, unittest.TestCase):
    p = 3


class V2SquareP5(_V2, unittest.TestCase):
    p = 5


class V2SquareP7(_V2, unittest.TestCase):
    p = 7


def tearDownModule():
    dump_counts("test_verify_fix_ii")


if __name__ == "__main__":
    unittest.main()
