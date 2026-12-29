"""WP 3b part i: the moments kind (``series.moments``, ``series.module``) against the old ``ocmodule.OCVn``.

Oracles: the old ``OCVn`` (bit for bit on the integer matrices; values modulo the filtration for the action), the old
compiled ``darmonpoints.moments`` kernels (independent of ``padic.kernels``) for exact completions in the lift tests,
the old ``Sigma0`` / ``our_adjuster``, the old ``_accumulate_products`` and ``padic.linalg.filtration_valuation``.
Primes 2, 3, 5, 7 by name.
"""
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Infinity, Matrix, PolynomialRing, Qp

from darmonpoints.core.errors import PrecisionError
from darmonpoints.series.module import SeriesModule
from darmonpoints.series.moments import MomentModule, accumulate_scaled_products, sigma0_action

from ._helpers import (adj, count, dump_counts, isolated, moments_input, rand_admissible, rand_unit, random_moments,
                       scaled, seeded)


def tearDownModule():
    dump_counts("test_moments")


def _old(p, depth):
    from darmonpoints.ocmodule import OCVn

    return OCVn(p, depth)


def _run(f, *a):
    try:
        return f(*a), None
    except Exception as e:  # noqa: BLE001 (exception types are compared)
        return None, type(e)


def _rand_matrix(rng, p, n):
    """A random 2x2 matrix of one of the kinds the old acting_matrix sees (some it rejects)."""
    N = p ** max(n, 1)
    kind = rng.choice(["adm", "adm", "adm_p", "cunit", "dnonunit", "det0", "padic", "rational", "negval", "pden"])
    if kind == "adm":
        return kind, rand_admissible(rng, p, n, "int", det_p=False)
    if kind == "adm_p":
        return kind, rand_admissible(rng, p, n, "int", det_p=True)
    if kind == "cunit":
        return kind, Matrix(ZZ, 2, 2, [rng.randrange(N), rng.randrange(N), rand_unit(rng, p, N), rand_unit(rng, p, N)])
    if kind == "dnonunit":
        return kind, Matrix(ZZ, 2, 2, [rand_unit(rng, p, N), rng.randrange(N), p * rng.randrange(N), p * rng.randrange(N)])
    if kind == "det0":
        d = rand_unit(rng, p, N)
        c = p * ZZ(rng.randrange(N))
        t = ZZ(rng.randrange(N))
        return kind, Matrix(ZZ, 2, 2, [t * c, t * d, c, d])
    if kind == "padic":
        return kind, rand_admissible(rng, p, n, "padic")
    if kind == "rational":
        return kind, rand_admissible(rng, p, n, "rational")
    if kind == "negval":
        K = Qp(p, n + 10)
        return kind, Matrix(K, 2, 2, [K(1), K(1) / p, K(p), K(1)])
    return kind, Matrix(QQ, 2, 2, [1, QQ(1) / p, p, 1])


def _filtered_equal(A, B, p, n):
    return all((A[i, j] - B[i, j]) % p ** max(n - i, 0) == 0 for i in range(A.nrows()) for j in range(A.ncols()))


class _ActionMatrixVsOld:
    """Bit for bit with OCVn.acting_matrix / _get_powers / _get_powers_reference (each prime by name)."""

    P = None
    N_INPUTS = 600

    def test_action_matrix_vs_old(self):
        p = self.P
        r = seeded("action_matrix_p%s" % p)
        kinds = {}
        for _ in range(scaled(self.N_INPUTS)):
            depth = r.choice([1, 2, 3, 4, 5, 8, 13, 21, 30, 41])
            n = depth - 1
            kind, g = _rand_matrix(r, p, n)
            V, W = MomentModule(p, depth), _old(p, depth)
            for M in sorted({depth, r.randint(0, depth), max(depth - 1, 0)}):
                new, enew = _run(V.action_matrix, g, M)
                old, eold = _run(W.acting_matrix, g, M)
                if depth == 1 and kind == "rational" and eold is not None:
                    # old quirk: depth 1 (n = 0) with non-integer entries goes through ZpCA(p, 0) and raises
                    self.assertIsNone(enew)
                    self.assertIn(eold, (ValueError, TypeError))
                    count("action_matrix.depth1_rational_old_raises")
                    continue
                if enew is not None or eold is not None:
                    self.assertEqual(enew, eold, (p, depth, M, kind, g.list(), enew, eold))
                    kinds[(kind, "raise")] = kinds.get((kind, "raise"), 0) + 1
                    count("action_matrix.raise_same_type")
                    continue
                self.assertTrue(new.is_immutable())
                if kind == "rational" and M == depth:
                    # old quirk: non-integer entries take the unfiltered path even for M == depth
                    self.assertTrue(_filtered_equal(new, old, p, n))
                    count("action_matrix.rational_filtered_equal")
                else:
                    self.assertEqual(new, old, (p, depth, M, kind, g.list()))
                    count("action_matrix.bit_for_bit")
                kinds[(kind, M == depth)] = kinds.get((kind, M == depth), 0) + 1
            U, eU = _run(V.unfiltered_matrix, g)
            if eU is None and not (depth == 1 and kind == "rational"):
                self.assertEqual(U, W._get_powers(g))
                count("unfiltered_matrix.bit_for_bit")
                if 2 <= depth <= 8 and kind != "padic":
                    self.assertEqual(U, W._get_powers_reference(g.list()))
                    count("unfiltered_matrix.vs_reference")
        # every category was exercised
        for k in ("adm", "adm_p", "cunit", "det0", "padic", "rational"):
            self.assertTrue(any(key[0] == k and key[1] is True for key in kinds), (k, kinds))
        for k in ("dnonunit", "negval", "pden"):
            self.assertIn((k, "raise"), kinds)

    def test_size_beyond_depth(self):
        p = self.P
        V, W = MomentModule(p, 4), _old(p, 4)
        g = Matrix(ZZ, 2, 2, [1, 2, p, 1])
        self.assertEqual(_run(V.action_matrix, g, 5)[1], _run(W.acting_matrix, g, 5)[1])
        self.assertIs(_run(V.action_matrix, g, 5)[1], IndexError)
        self.assertEqual(V.action_matrix(g, 0).nrows(), 0)

    def test_under_precise_entries_raise(self):
        # the old function used the garbage digits of the lift; the new one refuses
        p = self.P
        K = Qp(p, 20)
        V = MomentModule(p, 6)
        g = Matrix(K, 2, 2, [K(1), K(2), K(p), K(1).add_bigoh(4)])
        with self.assertRaises(PrecisionError):
            V.action_matrix(g)
        g = Matrix(K, 2, 2, [K(1), K(2), K(p), K(1).add_bigoh(5)])
        self.assertEqual(V.action_matrix(g), _old(p, 6).acting_matrix(g, 6))
        count("action_matrix.precision_boundary")


class TestActionMatrixP2(_ActionMatrixVsOld, unittest.TestCase):
    P = 2


class TestActionMatrixP3(_ActionMatrixVsOld, unittest.TestCase):
    P = 3


class TestActionMatrixP5(_ActionMatrixVsOld, unittest.TestCase):
    P = 5


class TestActionMatrixP7(_ActionMatrixVsOld, unittest.TestCase):
    P = 7


def _exact_action(g_ints, reps, p, Nexp):
    """The moments 0..len(reps)-1 of g acting on the exact (completed) vector ``reps``, modulo p^Nexp, with the OLD
    compiled kernel (independent of padic.kernels)."""
    from darmonpoints.moments import moebius_moment_matrix

    depth = len(reps)
    A = moebius_moment_matrix(*[ZZ(x) % p**Nexp for x in g_ints], p**Nexp, depth)
    col = Matrix(ZZ, depth, 1, reps)
    return [ZZ(x) % p**Nexp for x in (A * col).list()]


class _ActLift:
    """The action on moments: old-vs-new to the certified digits, the old over-claim, and the random lift test."""

    P = None
    N_INPUTS = 130
    LIFTS = 4
    EXTRA = 6

    def test_act_vs_old(self):
        p = self.P
        r = seeded("act_vs_old_p%s" % p)
        overclaim_found = False
        for _ in range(scaled(150)):
            depth = r.choice([2, 3, 5, 9, 17, 30])
            n = depth - 1
            g = rand_admissible(r, p, n, r.choice(["int", "padic"]), det_p=r.choice([True, False, None]))
            reps, _ = random_moments(r, p, n)
            V, W = MomentModule(p, depth), _old(p, depth)
            new = V(reps).act(g)
            old = W(reps)._acted_upon_(g, False)
            self.assertEqual(new.precisions(), [n - i for i in range(depth)])
            for i in range(depth):
                A = new.precisions()[i]
                self.assertEqual((new[i] - ZZ(old._val[i, 0])) % p**A, 0, (p, depth, i))
                # the old claim: precision n for every moment
                self.assertEqual(old.moment(i).precision_absolute(), n)
            count("act.vs_old")
            if not overclaim_found and n >= 2:
                # a completion of the input that the filtration allows changes the old output beyond the filtration
                j = r.randint(1, n)
                reps2 = list(reps)
                reps2[j] = (reps2[j] + p ** (n - j)) % p**n
                old2 = W(reps2)._acted_upon_(g, False)
                if any((ZZ(old._val[i, 0]) - ZZ(old2._val[i, 0])) % p**n != 0 for i in range(1, depth)):
                    overclaim_found = True
                    count("act.old_overclaim_counterexample")
        self.assertTrue(overclaim_found)

    def test_lift(self):
        """Every claimed digit of act(g)(v) agrees with the exact action on every completion of v and g (moments
        known only to their filtration precision or less; matrices known modulo p^n)."""
        p = self.P
        r = seeded("act_lift_p%s" % p)
        answered = raised = checked = unsound = old_unsound = 0
        for t in range(scaled(self.N_INPUTS)):
            depth = r.choice([2, 3, 5, 9, 17, 33])
            n = depth - 1
            full = t % 3 != 0
            reps, precs = random_moments(r, p, n, full=full)
            kind = r.choice(["int", "padic"])
            g = rand_admissible(r, p, n, kind, det_p=r.choice([True, False, None]))
            V = MomentModule(p, depth)
            v = V(moments_input(p, n, reps, precs))
            self.assertEqual(v.precisions(), precs)
            try:
                w = v.act(g)
            except PrecisionError:
                raised += 1
                continue
            answered += 1
            old = _old(p, depth)(reps)._acted_upon_(Matrix(ZZ, 2, 2, [ZZ(x) % p**n if not hasattr(x, "lift") else
                                                                         ZZ(x.lift()) for x in g.list()]), False)
            nE = n + self.EXTRA
            for _ in range(self.LIFTS):
                # completion of the moments: digits beyond each precision, and moments n + 1 .. nE (unknown)
                lifted = [(reps[m] % p ** precs[m]) + p ** precs[m] * ZZ(r.randrange(p**nE)) for m in range(depth)]
                lifted += [ZZ(r.randrange(p**nE)) for _ in range(self.EXTRA)]
                # completion of g: g known modulo p^n
                gl = [(ZZ(x) if not hasattr(x, "lift") else ZZ(x.lift())) % p**n + p**n * ZZ(r.randrange(p**4))
                      for x in g.list()]
                if (gl[3] % p == 0) or (gl[2] % p != 0) or gl[0] * gl[3] - gl[1] * gl[2] == 0:
                    continue
                true = _exact_action(gl, lifted, p, nE)
                for i in range(depth):
                    A = w.precisions()[i]
                    checked += 1
                    if (w[i] - true[i]) % p**A != 0:
                        unsound += 1
                    if (ZZ(old._val[i, 0]) - true[i]) % p**n != 0:
                        old_unsound += 1
        count("act.lift.answered", answered)
        count("act.lift.raised", raised)
        count("act.lift.checked", checked)
        count("act.lift.unsound", unsound)
        count("act.lift.old_unsound", old_unsound)
        self.assertEqual(unsound, 0)
        self.assertGreaterEqual(answered / max(answered + raised, 1), 0.95)
        self.assertEqual(raised, 0)  # every input here is answerable
        self.assertGreater(checked, 0)

    def test_left_action(self):
        p = self.P
        r = seeded("left_action_p%s" % p)
        for _ in range(scaled(60)):
            depth = r.choice([2, 4, 9, 20])
            n = depth - 1
            V = MomentModule(p, depth)
            reps, precs = random_moments(r, p, n, full=r.random() < 0.5)
            v = V(moments_input(p, n, reps, precs))
            g = rand_admissible(r, p, n, "int")
            h = rand_admissible(r, p, n, "int")
            x, y = v.act(h).act(g), v.act(g * h)
            self.assertEqual(x, y)
            # the composition can only lose information relative to the product
            self.assertTrue(all(a <= b for a, b in zip(x.precisions(), y.precisions())), (x.precisions(), y.precisions()))
            if v.precisions() == [n - m for m in range(depth)]:
                self.assertEqual(x.precisions(), y.precisions())
            count("act.left_action")

    def test_non_admissible_act_raises(self):
        p = self.P
        V = MomentModule(p, 5)
        v = V([1, 2, 3, 4, 5])
        for g, exc in ((Matrix(ZZ, 2, 2, [1, 1, 1, 2]), ValueError), (Matrix(ZZ, 2, 2, [1, 1, p, p]), ValueError),
                       (Matrix(ZZ, 2, 2, [p, 1, p, 1]), ValueError)):
            with self.assertRaises(exc):
                v.act(g)
        K = Qp(p, 10)
        with self.assertRaises(PrecisionError):
            v.act(Matrix(K, 2, 2, [K(1), K(0), K(p), K(1).add_bigoh(3)]))
        count("act.non_admissible")


class TestActLiftP2(_ActLift, unittest.TestCase):
    P = 2


class TestActLiftP3(_ActLift, unittest.TestCase):
    P = 3


class TestActLiftP5(_ActLift, unittest.TestCase):
    P = 5


class TestActLiftP7(_ActLift, unittest.TestCase):
    P = 7


class _OtherLifts:
    """Lift tests of the other operations with a claimed precision: combine, power, scale (p-adic scalar known to fewer
    digits), evaluate_at_poly. Each inexact input is replaced by exact completions; every claimed digit must agree."""

    P = None

    def test_lifts(self):
        p = self.P
        r = seeded("other_lifts_p%s" % p)
        K = Qp(p, 60)
        R = PolynomialRing(QQ, "x")
        stats = dict(answered=0, checked=0, unsound=0)
        for _ in range(scaled(80)):
            depth = r.choice([2, 4, 7, 12])
            n = depth - 1
            V = MomentModule(p, depth)
            a, pa = random_moments(r, p, n, full=r.random() < 0.5)
            b, pb = random_moments(r, p, n, full=r.random() < 0.5)
            x, y = V(moments_input(p, n, a, pa)), V(moments_input(p, n, b, pb))
            k = r.choice([0, 1, -1, p, -p**2, r.randint(-100, 100)])
            s = K(r.randrange(1, p**n)).add_bigoh(r.randint(0, n))
            P = R([r.randint(-9, 9) for _ in range(r.randint(1, depth))])
            res = dict(comb=x + y, pow=k * x, scale=x.scale(s), ev=x.evaluate_at_poly(P) if P != 0 else None)
            stats["answered"] += 1
            for _ in range(4):
                al = [(a[m] % p**pa[m]) + p**pa[m] * ZZ(r.randrange(p**(n + 3))) for m in range(depth)]
                bl = [(b[m] % p**pb[m]) + p**pb[m] * ZZ(r.randrange(p**(n + 3))) for m in range(depth)]
                sl = ZZ(s.lift()) + p**s.precision_absolute() * ZZ(r.randrange(p**4))
                exact = dict(comb=[u + v for u, v in zip(al, bl)], pow=[k * u for u in al], scale=[sl * u for u in al])
                for key in ("comb", "pow", "scale"):
                    w = res[key]
                    for m in range(depth):
                        stats["checked"] += 1
                        if (w[m] - exact[key][m]) % p**w.precisions()[m]:
                            stats["unsound"] += 1
                if res["ev"] is not None:
                    ev = res["ev"]
                    true = sum(al[i] * P[i] for i in range(min(P.degree() + 1, depth)))
                    stats["checked"] += 1
                    if (ev - true).add_bigoh(ev.precision_absolute()) != 0:
                        stats["unsound"] += 1
        for kk, vv in stats.items():
            count("other_lifts." + kk, vv)
        self.assertEqual(stats["unsound"], 0)
        self.assertGreater(stats["checked"], 0)


class TestOtherLiftsP2(_OtherLifts, unittest.TestCase):
    P = 2


class TestOtherLiftsP3(_OtherLifts, unittest.TestCase):
    P = 3


class TestOtherLiftsP5(_OtherLifts, unittest.TestCase):
    P = 5


class TestOtherLiftsP7(_OtherLifts, unittest.TestCase):
    P = 7


class TestFiltrationEquality(unittest.TestCase):
    """Equality compares moment m modulo p^(n-m) (deviation from the old unfiltered comparison); not transitive, hash by
    module."""

    def test_filtered_equality_p3_p7(self):
        for p in (3, 7):
            V, W = MomentModule(p, 5), _old(p, 5)
            base = [1, 2, 3, 4, 5]
            for m in range(5):
                up = list(base)
                up[m] += p ** (4 - m)
                self.assertEqual(V(base), V(up))
                self.assertFalse(W(base) == W(up))  # the old comparison is unfiltered
                if m < 4:
                    low = list(base)
                    low[m] += p ** (3 - m)
                    self.assertNotEqual(V(base), V(low))
                count("equality.filtered")

    def test_lost_digits_equal_but_precisions_differ(self):
        p = 5
        K = Qp(p, 10)
        V = MomentModule(p, 4)
        x = V([1, 2, 3, 4])
        y = V([1, K(2 + 25).add_bigoh(1), 3, 4])
        self.assertEqual(x, y)
        self.assertNotEqual(x.precisions(), y.precisions())
        self.assertEqual(x.equal_to_precision(y), [3, 1, 1, 0])
        self.assertEqual(hash(x), hash(y))
        self.assertEqual(hash(x), hash(V.zero()))

    def test_inexact_zero_is_not_exact(self):
        p = 3
        K = Qp(p, 10)
        V = MomentModule(p, 4)
        z = V([K(0).add_bigoh(1), 0, 0, 0])
        self.assertEqual(z.precisions(), [1, 2, 1, 0])
        self.assertTrue(z.is_zero())
        self.assertNotEqual(z.precisions(), V.zero().precisions())
        g = Matrix(ZZ, 2, 2, [1, 1, 3, 1])
        self.assertEqual(z.act(g).precisions()[0], 1)


class TestSigma0(unittest.TestCase):
    """sigma0_action against the old Sigma0(p, ZpCA(p, n), our_adjuster) and our_adjuster."""

    def _check(self, p):
        from darmonpoints.ocmodule import our_adjuster

        r = seeded("sigma0_p%s" % p)
        n = 5
        S0 = _old(p, n + 1).Sigma0()
        adjuster = our_adjuster()
        seen = set()
        for _ in range(scaled(300)):
            kind, g = _rand_matrix(r, p, n)
            if r.random() < 0.15:
                g = Matrix(ZZ, 2, 2, [p, r.randrange(1, 50), p * r.randrange(50), rand_unit(r, p, 50)])  # Up-type
            new, enew = _run(sigma0_action, g, p, n)
            old, eold = _run(lambda x: S0(x), g)
            self.assertEqual(enew, eold, (p, kind, g.list(), enew, eold))
            if enew is None:
                self.assertEqual(new, adjuster(g))
                self.assertEqual(tuple(new), (g[1, 1], g[0, 1], g[1, 0], g[0, 0]))
            seen.add((kind, enew))
            count("sigma0.vs_old")
        self.assertTrue(any(e is None for _, e in seen))
        self.assertTrue(any(e is TypeError for _, e in seen))
        self.assertTrue(any(e is ValueError for _, e in seen))

    def test_p2(self):
        self._check(2)

    def test_p3(self):
        self._check(3)

    def test_p5(self):
        self._check(5)

    def test_p7(self):
        self._check(7)

    def test_det_divisible_by_p_accepted(self):
        for p in (3, 5, 7):
            g = Matrix(ZZ, 2, 2, [p, 1, 0, 1])
            self.assertEqual(sigma0_action(g, p), (1, 1, 0, p))


class _ElementOps:
    P = None

    def test_module_law_vs_old(self):
        p = self.P
        r = seeded("ops_p%s" % p)
        for _ in range(scaled(100)):
            depth = r.choice([1, 2, 5, 12])
            n = depth - 1
            V, W = MomentModule(p, depth), _old(p, depth)
            a, _ = random_moments(r, p, n)
            b, _ = random_moments(r, p, n)
            k = r.randint(-50, 50)
            x, y = V(a), V(b)
            if depth == 1:  # the old OCVn(p, 1) cannot multiply (ZpCA(p, 0)): new only
                self.assertEqual((k * x + y).list(), [0])
                continue
            X, Y = W(a), W(b)
            pairs = [(x + y, X + Y), (x - y, X - Y), (-x, -X), (k * x, X._rmul_(k)), (x * k, X._rmul_(k)),
                     (x.combine(y), X + Y), (x.inverse(), -X), (x.power(k), X._rmul_(k))]
            for new, old in pairs:
                for i in range(depth):
                    A = new.precisions()[i]
                    self.assertEqual((new[i] - ZZ(old._val[i, 0])) % p**A, 0)
            count("ops.vs_old", len(pairs))
            self.assertEqual((k * x).precisions(), [min(n - m, n - m + (Infinity if k == 0 else ZZ(k).valuation(p)))
                                                    for m in range(depth)])

    def test_int_times_vector_old_defect(self):
        p = self.P
        W = _old(p, 4)
        with self.assertRaises(AttributeError):
            2 * W([1, 2, 3, 4])  # old defect: int * v went through _acted_upon_ (listed in the report)
        self.assertEqual((2 * MomentModule(p, 4)([1, 2, 3, 4])).list(), [2, 4, 6, 8 % p**3])

    def test_bool_and_zero(self):
        p = self.P
        V, W = MomentModule(p, 4), _old(p, 4)
        self.assertTrue(bool(W(W._R(0) * W.basis()[0])))  # old defect: bool of the zero is True
        self.assertFalse(bool(V.zero()))
        self.assertTrue(bool(V([0, 0, 1, 0])))
        self.assertFalse(bool(V([0, 0, p**2, 7])))  # zero to the filtration precision
        count("ops.bool")

    def test_reduce_mod_returns_new(self):
        p = self.P
        V = MomentModule(p, 4)
        v = V([p**3 - 1, 2, 3, 4])
        before = (v.list(), v.precisions())
        w = v.reduce_mod(p)
        self.assertEqual((v.list(), v.precisions()), before)
        self.assertEqual(w.list(), [x % p for x in before[0]])
        self.assertEqual(w.precisions(), [1, 1, 1, 0])
        self.assertIsNot(v, w)

    def test_valuation_vs_kernel(self):
        from darmonpoints.padic.kernels.threads import KernelContext
        from darmonpoints.padic.linalg import filtration_valuation

        p = self.P
        r = seeded("valuation_p%s" % p)
        for _ in range(scaled(60)):
            depth = r.choice([2, 4, 9])
            n = depth - 1
            reps = [p ** r.randint(0, n) * r.randrange(p**n) % p**n for _ in range(depth)]
            if r.random() < 0.2:
                reps = [0] * depth
            v = MomentModule(p, depth)(reps)
            col = Matrix(ZZ, depth, 1, reps)
            self.assertEqual(v.valuation(), filtration_valuation(KernelContext(1), col, p, n, depth))
            count("valuation.vs_kernel")
        with self.assertRaises(ValueError):
            MomentModule(p, 3)([1, 2, 3]).valuation(l=p + 1 if p != 2 else 3)

    def test_evaluate_at_poly_vs_old(self):
        p = self.P
        r = seeded("eval_poly_p%s" % p)
        R = PolynomialRing(QQ, "x")
        for _ in range(scaled(60)):
            depth = r.choice([2, 4, 9])
            n = depth - 1
            reps, _ = random_moments(r, p, n)
            P = R([r.randint(-20, 20) for _ in range(r.randint(1, depth + 2))])
            if P == 0:
                continue
            new = MomentModule(p, depth)(reps).evaluate_at_poly(P)
            old = _old(p, depth)(reps).evaluate_at_poly(P)
            A = min(new.precision_absolute(), old.precision_absolute())
            self.assertEqual((new - old).add_bigoh(A), 0)
            self.assertLessEqual(new.precision_absolute(), old.precision_absolute())
            # independent value: the sum of the certified terms
            exact = sum(ZZ(reps[i]) * P[i] for i in range(min(P.degree() + 1, depth)))
            self.assertEqual((new - exact).add_bigoh(new.precision_absolute()), 0)
            count("evaluate_at_poly.vs_old")

    def test_moment_accessors(self):
        p = self.P
        V = MomentModule(p, 4)
        v = V([5, 6, 7, 8])
        self.assertEqual([m.precision_absolute() for m in v.moments()], [3, 2, 1, 0])
        self.assertEqual([v[i] for i in range(4)], v.list())
        self.assertEqual(v.element(), v.list())
        self.assertIs(v.lift(), v)
        self.assertEqual([b.list() for b in V.basis()], [[int(i == j) for i in range(4)] for j in range(4)])
        self.assertEqual(V.an_element().list(), [1, 2, 3, 4 % p**3])
        self.assertEqual(V.from_column(Matrix(ZZ, 4, 1, [5, 6, 7, 8])), v)
        self.assertEqual((V.depth(), V.dimension(), V.precision_cap(), V.is_exact()), (4, 4, 4, False))


class TestElementOpsP2(_ElementOps, unittest.TestCase):
    P = 2


class TestElementOpsP3(_ElementOps, unittest.TestCase):
    P = 3


class TestElementOpsP5(_ElementOps, unittest.TestCase):
    P = 5


class TestElementOpsP7(_ElementOps, unittest.TestCase):
    P = 7


def _scaled_reference(products, p, n, depth, shape):
    """Plain-Python block sum of the scaled moment matrices (from the old compiled moment matrix)."""
    from darmonpoints.moments import moebius_moment_matrix

    U = Matrix(ZZ, *shape)
    for a, b, c, d, targets in products:
        M = moebius_moment_matrix(a, b, c, d, p**n, depth)
        for r0, c0, coeff in targets:
            for i in range(depth):
                for j in range(depth):
                    if i + j < n:
                        U[r0 + i, c0 + j] += coeff * (ZZ(M[i, j]) // p**j)
    return U


def _random_products(r, p, n, nblocks, nprods):
    out = []
    for _ in range(nprods):
        g = rand_admissible(r, p, n, "int", det_p=True)  # c/d and det/d^2 divisible by p
        a, b, c, d = [ZZ(x) % p**n for x in g.list()]
        targets = [((r.randrange(nblocks)) * (n + 1), (r.randrange(nblocks)) * (n + 1), r.randint(-3, 3))
                   for _ in range(r.randint(1, 3))]
        out.append((a, b, c, d, targets))
    return out


@isolated
class TestBatch(unittest.TestCase):
    """In a forked child (FLINT thread pools must not exist in the parent of forked tests). The two batch entry points (B6): thread-count independence, the plain-Python block sum, the old kernel."""

    def test_unscaled_action_matrices(self):
        from darmonpoints.padic.kernels.threads import KernelContext

        for p in (2, 3, 5, 7):
            r = seeded("unscaled_batch_p%s" % p)
            for depth in (1, 3, 9, 20):
                V = MomentModule(p, depth)
                gs = [rand_admissible(r, p, depth - 1, r.choice(["int", "padic"])) for _ in range(6)]
                for M in (None, max(depth - 2, 0)):
                    one = V.unscaled_action_matrices(gs, M, ctx=KernelContext(1))
                    eight = V.unscaled_action_matrices(gs, M, ctx=KernelContext(8))
                    self.assertEqual(one, eight)
                    self.assertEqual(one, [V.action_matrix(g, M) for g in gs])
                    self.assertTrue(all(A.is_immutable() for A in one))
                    count("unscaled_batch.matrices", len(gs))
            with self.assertRaises(ValueError):
                MomentModule(p, 3).unscaled_action_matrices([Matrix(ZZ, 2, 2, [1, 0, 0, p])])

    def test_accumulate_scaled_products(self):
        from darmonpoints.cohomology_arithmetic import _accumulate_products
        from darmonpoints.padic.kernels.threads import KernelContext

        for p in (2, 3, 5, 7):
            r = seeded("scaled_batch_p%s" % p)
            for n in (1, 3, 6, 10):
                depth = n + 1
                nblocks = 3
                products = _random_products(r, p, n, nblocks, 12)
                shape = (nblocks * depth, nblocks * depth)
                U1, U8, Uold = Matrix(ZZ, *shape), Matrix(ZZ, *shape), Matrix(ZZ, *shape)
                accumulate_scaled_products(U1, products, p, n, depth, ctx=KernelContext(1))
                accumulate_scaled_products(U8, products, p, n, depth, ctx=KernelContext(8))
                _accumulate_products(Uold, products, p, n, depth, True)
                self.assertEqual(U1, U8)
                self.assertEqual(U1, Uold)
                ref = _scaled_reference(products, p, n, depth, shape)
                for bi in range(nblocks):
                    for bj in range(nblocks):
                        for i in range(depth):
                            for j in range(depth):
                                if i + j < n:
                                    x = U1[bi * depth + i, bj * depth + j] - ref[bi * depth + i, bj * depth + j]
                                    self.assertEqual(x % p ** (n - i - j), 0)
                count("scaled_batch.products", len(products))
        with self.assertRaises(ValueError):
            accumulate_scaled_products(Matrix(ZZ, 4, 4), [(1, 1, 0, 1, [(0, 0, 1)])], 3, 3, 4)


@isolated
class StoredLevels(unittest.TestCase):
    """Oracle 7(a), moments side (B5): action matrices of the embedded Gpn generators, U_p representatives and their
    products (and adjugated products), from the NEW stored group, equal the old OCVn.acting_matrix of the same matrices
    from the OLD group; for wp and the Gn generators with v(d) >= 1 both sides raise the same type, and this case
    occurs. Also: the old Horner evaluation of cohomology_abstract on OCVn equals Horner through the work hooks, and
    accumulate_scaled_products equals the old _accumulate_products on products of a stored level."""

    def _matrices(self, G, prec):
        Gpn, Gn = G.small_group(), G.large_group()
        ups = G.get_Up_reps()
        mats = {}
        mats["gpn"] = [G.embed(g, prec) for g in Gpn.gens()]
        mats["up"] = [G.embed(u, prec) for u in ups]
        mats["prod"] = [G.embed(u * g.quaternion_rep, prec) for u in ups for g in Gpn.gens()[:3]]
        mats["adjprod"] = [G.embed(g.quaternion_rep * u, prec).adjugate() for u in ups[:2] for g in Gpn.gens()[:3]]
        mats["wp"] = [G.embed(G.wp(), prec)]
        mats["gn"] = [G.embed(g, prec) for g in Gn.gens()]
        return mats

    def _level(self, level, prec):
        from ._helpers import new_sgroup, old_group

        Gnew, Gold = new_sgroup(level), old_group(level)
        p = ZZ(level[0])
        mnew, mold = self._matrices(Gnew, prec), self._matrices(Gold, prec)
        n = min(x.precision_absolute() for ms in mnew.values() for m in ms for x in m.list() if not x.is_zero())
        n = min(n, prec) - 1
        V, W = MomentModule(p, n + 1), _old(p, n + 1)
        raised = {}
        for key in mnew:
            self.assertEqual(len(mnew[key]), len(mold[key]))
            for A, B in zip(mnew[key], mold[key]):
                new, enew = _run(V.action_matrix, A)
                old, eold = _run(W.acting_matrix, B, n + 1)
                self.assertEqual(enew, eold, (level, key, enew, eold))
                if enew is None:
                    self.assertEqual(new, old, (level, key))
                    count("stored.action_matrix.equal")
                else:
                    raised[key] = raised.get(key, 0) + 1
                    count("stored.action_matrix.raise_same_type")
        self.assertIn("wp", raised)
        self.assertNotIn("gpn", raised)
        self.assertNotIn("up", raised)
        self.assertNotIn("prod", raised)
        count("stored.digits_compared.%s.prec%s" % ("_".join(map(str, level)), prec), int(n))
        return raised

    def test_all_levels_prec30(self):
        gn_raised = {}
        for level in [(3, 10, 1), (3, 10, 7), (3, 14, 5), (5, 14, 3), (5, 6, 1), (5, 6, 7), (7, 6, 5)]:
            raised = self._level(level, 30)
            gn_raised[level] = raised.get("gn", 0)
        self.assertGreater(gn_raised[(5, 6, 1)], 0)

    def test_5_6_1_and_7_6_5_prec100(self):
        for level in [(5, 6, 1), (7, 6, 5)]:
            self._level(level, 100)

    def test_horner_hooks_equal_old_horner(self):
        """Horner through the four work hooks (as 3a's kernel, correction C4) equals the old
        cohomology_abstract._evaluate_word_tietze_horner on OCVn, value and precision of every moment (new: the
        certified n - m; old: n, an over-claim listed in the report)."""
        from darmonpoints.cohomology_abstract import CohomologyGroup

        from ._helpers import new_sgroup, old_group
        from .test_protocol import horner_hooks

        level = (5, 6, 1)
        Gold, Gnew = old_group(level), new_sgroup(level)
        p = 5
        Gp_old, Gp_new = Gold.small_group(), Gnew.small_group()
        prec = Gold.embedding_precision() if hasattr(Gold, "embedding_precision") else 30
        n = 12
        depth = n + 1
        W = _old(p, depth)
        HH = CohomologyGroup(Gp_old, W)
        r = seeded("horner_stored")
        ngens = len(Gp_old.gens())
        vals = [random_moments(r, p, n)[0] for _ in range(ngens)]
        c = HH([W(v) for v in vals])
        gens_new = Gp_new.gens()
        V = MomentModule(p, depth, embed=lambda g: Gnew.embed(g, prec))
        cvals = [V(v) for v in vals]
        for _ in range(scaled(25)):
            word = tuple(r.choice([1, -1]) * r.randint(1, ngens) for _ in range(r.randint(1, 8)))
            old = c._evaluate_word_tietze_horner(word)
            new = horner_hooks(V, cvals, gens_new, word)
            self.assertEqual(new.precisions(), [n - m for m in range(depth)])
            for m in range(depth):
                self.assertEqual((new[m] - ZZ(old._val[m, 0])) % p ** (n - m), 0, (word, m))
                self.assertEqual(old.moment(m).precision_absolute(), n)
            # bit for bit on the work representatives (the hooks follow the old reduction modulo p^n)
            self.assertEqual(new.list(), [ZZ(x) for x in old._val.list()])
            count("stored.horner_vs_old")

    def test_scaled_products_stored(self):
        from darmonpoints.cohomology_arithmetic import _accumulate_products
        from darmonpoints.padic.kernels.threads import KernelContext

        from ._helpers import old_group

        level = (3, 10, 1)
        G = old_group(level)
        p, n = 3, 15
        depth = n + 1
        Gpn = G.small_group()
        ups = [G.embed(u, n) for u in G.get_Up_reps()]
        r = seeded("scaled_stored")
        products = []
        for _ in range(20):
            h = Gpn.gen(r.randrange(len(Gpn.gens())))
            if r.random() < 0.5:
                h = h * Gpn.gen(r.randrange(len(Gpn.gens())))
            abcd = tuple(ZZ(o.lift() if hasattr(o, "lift") else o) % p**n for o in (r.choice(ups) * h.matrix()).list())
            products.append(abcd + ([(r.randrange(2) * depth, r.randrange(2) * depth, r.randint(-2, 2))],))
        U1, U2, U8 = (Matrix(ZZ, 2 * depth, 2 * depth) for _ in range(3))
        _accumulate_products(U1, products, p, n, depth, True)
        accumulate_scaled_products(U2, products, p, n, depth, ctx=KernelContext(1))
        accumulate_scaled_products(U8, products, p, n, depth, ctx=KernelContext(8))
        self.assertEqual(U1, U2)
        self.assertEqual(U2, U8)
        count("stored.scaled_products", len(products))


if __name__ == "__main__":
    unittest.main()
