"""WP 3b part ii: state, cache, pickling, mutable-input and precision tests of the kinds mer, log, dlog (S3_COMMON review
items 1-4, B9), and the two part i leftovers (director note 22:30): n = 0 accepts and rejects the same matrices as n = 1
(decision), lattice-precision rings raise a typed error."""
import unittest
import warnings

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Infinity, Matrix, Qp, loads, dumps

from darmonpoints.core.errors import PrecisionError
from darmonpoints.series import mer as MER
from darmonpoints.series.charts import standard_charts
from darmonpoints.series.module import ActionCache, SeriesModule
from darmonpoints.series.moments import MomentModule

from ._helpers import count, dump_counts, scaled, seeded
from ._lift import agree, field, fields_for, rand_divisor, rand_int_elt, rand_unit_elt


def _g(rng, K, p):
    return Matrix(K, 2, 2, [rand_unit_elt(rng, K, p), rand_int_elt(rng, K, p), p * rand_int_elt(rng, K, p),
                            rand_unit_elt(rng, K, p)])


class CacheKeysII(unittest.TestCase):
    """The same g in two source charts, two target charts, two precisions, two fields with the same p (one shared
    ActionCache) and two matrices equal mod p^n but not mod p^(n+1): different and correct (= uncached) results."""

    def _check(self, p):
        rng = seeded("state_cache_p%s" % p)
        ch = standard_charts(None, p)
        e0, eb = ch["e0"], ch["ebar"]
        shared = ActionCache()
        K1, K2 = Qp(p, 12), field("Qq", p, 12)
        M1 = SeriesModule(K1, p, 6, "mer", cache=shared)
        M2 = SeriesModule(K2, p, 6, "mer", cache=shared)
        g = Matrix(ZZ, 2, 2, [1 + p, 1, p, 1])
        keys = [(M1, e0, e0, None), (M1, e0, eb, None), (M1, eb, e0, None), (M1, eb, eb, None), (M1, e0, e0, 3),
                (M2, e0, e0, None), (M2, e0, eb, None)]
        results = []
        for M, c0, c1, prec in keys:
            A = MER.action_data(M, g, c0, c1, prec=prec)
            B = MER.action_data(M, g, c0, c1, prec=prec, cache=False)
            self.assertEqual(A, B)
            results.append(A)
        for i in range(len(results)):
            self.assertIs(results[i].matrix().base_ring(), keys[i][0].K)  # the field of its own module
            for j in range(i + 1, len(results)):
                self.assertNotEqual(results[i], results[j], (keys[i], keys[j]))
        # equal mod p^n, different mod p^(n+1)
        n = 6
        h = Matrix(ZZ, 2, 2, [1 + p, 1 + p**n, p, 1])
        A, B = MER.action_data(M1, g), MER.action_data(M1, h)
        self.assertNotEqual(A, B)
        self.assertEqual(B, MER.action_data(M1, h, cache=False))
        # through elements: act in the same module with both matrices equals fresh modules
        F = M1.from_divisor([(K1(1) / p, 1), (K1(2) / p**2, -1)])
        for m in (g, h):
            x = F.act(m)
            y = SeriesModule(K1, p, 6, "mer").from_divisor([(K1(1) / p, 1), (K1(2) / p**2, -1)]).act(m)
            self.assertEqual(x.precisions(), y.precisions())
            self.assertIsNotNone(x.equal_to_precision(y))
        count("state.cache_keys_ii.p%s" % p, len(keys) + 2)

    def test_p3(self):
        self._check(3)

    def test_p5(self):
        self._check(5)

    def test_p7(self):
        self._check(7)

    def test_clear_cache(self):
        for p in (2, 3):
            K = Qp(p, 12)
            for kind in ("mer", "log", "dlog"):
                M = SeriesModule(K, p, 5, kind)
                F = M.from_divisor([(K(1) / p, 1), (K(3) / p**2, -1)])
                g = Matrix(ZZ, 2, 2, [1, 1, p, 1])
                x = F.act(g)
                self.assertGreater(len(M.cache), 0)
                M.clear_cache()
                self.assertEqual(len(M.cache), 0)
                y = F.act(g)
                self.assertEqual(x.precisions(), y.precisions())
                self.assertEqual(x.tail, y.tail)
                self.assertIsNotNone(x.equal_to_precision(y))
                count("state.clear_ii")


class PicklingII(unittest.TestCase):
    def test_round_trips(self):
        rng = seeded("state_pickle")
        for p in (2, 3, 5, 7):
            for kind in ("mer", "log", "dlog"):
                K = field(rng.choice(fields_for(p)), p, 12)
                for chart in standard_charts(None, p).values():
                    M = SeriesModule(K, p, 4, kind, chart=chart)
                    M2 = loads(dumps(M))
                    self.assertEqual(M2, M)
                    self.assertEqual(hash(M2), hash(M))
                    self.assertEqual(len(M2.cache), 0)
                    vmin, vmax = (-3, -1) if chart.name == "e0" else (0, 2)
                    D = rand_divisor(rng, K, p, npts=2, vmin=vmin, vmax=vmax, repeat=False)
                    for el in (M.from_divisor(D), M.from_divisor(D, exact_poly=True),
                               M(M.from_divisor(D).coefficients() if kind != "mer" else
                                 [1] + M.from_divisor(D).coefficients()[1:], tail=None)):
                        el2 = loads(dumps(el))
                        self.assertEqual(el2, el)
                        self.assertEqual(hash(el2), hash(el))
                        self.assertEqual(el2.precisions(), el.precisions())
                        self.assertEqual(el2.tail, el.tail)
                        self.assertEqual(el2.chart, el.chart)
                        self.assertEqual(el2.exact_poly, el.exact_poly)
                        g = Matrix(ZZ, 2, 2, [1, 0, p, 1])
                        try:
                            a = el.act(g)
                        except PrecisionError:
                            with self.assertRaises(PrecisionError):
                                el2.act(g)
                            continue
                        b = el2.act(g)
                        self.assertEqual(a.precisions(), b.precisions())
                        self.assertIsNotNone(a.equal_to_precision(b))
                        count("state.pickle_ii.element")
                    A = MER.action_data(M, Matrix(ZZ, 2, 2, [1, 1, p, 1]))
                    self.assertEqual(loads(dumps(A)), A)
                    count("state.pickle_ii.module")
        for T in (MER.TailBound(0, 1), MER.TailBound(-2, 3, 1, vp=True), MER.TailBound(Infinity)):
            self.assertEqual(loads(dumps(T)), T)
            self.assertEqual(hash(loads(dumps(T))), hash(T))


class MutableInputsII(unittest.TestCase):
    def test_inputs_not_modified(self):
        p = 5
        K = Qp(p, 12)
        M = SeriesModule(K, p, 4, "mer")
        F = M.from_divisor([(K(1) / 5, 1), (K(2) / 25, -1)])
        g = Matrix(K, 2, 2, [1, 2, 5, 3])
        before = list(g)
        self.assertFalse(g.is_immutable())
        F.act(g)
        MER.action_data(M, g)
        M.right_act(F, g)
        self.assertFalse(g.is_immutable())
        self.assertEqual(list(g), before)
        lst = [1, K(5), K(25), K(0)]
        x = M(lst)
        lst[1] = K(7)
        self.assertEqual(x.coefficients()[1], K(5))
        L = SeriesModule(K, p, 4, "log")
        lst2 = [0, K(5), K(25), K(0)]
        y = L(lst2)
        lst2.append(3)
        lst2[2] = K(1)
        self.assertEqual(y.coefficients()[2], K(25))
        s = x.series()
        s._c[1] = K(99)
        self.assertEqual(x.coefficients()[1], K(5))  # series() is a copy
        self.assertTrue(MER.action_data(M, g).matrix().is_immutable())
        count("state.mutable_ii", 6)


class PrecisionII(unittest.TestCase):
    def test_inexact_zero_stays_inexact(self):
        for p in (2, 3, 5):
            K = Qp(p, 12)
            for kind in ("mer", "log", "dlog"):
                M = SeriesModule(K, p, 4, kind)
                head = [1] if kind == "mer" else [0] if kind == "log" else [K(p)]
                el = M(head + [K(0).add_bigoh(3), K(p**2), K(p**3)])
                self.assertEqual(el.precisions()[1], 3)
                self.assertFalse(el.is_zero())
                I = Matrix(ZZ, 2, 2, [1, 0, 0, 1])
                a = el.act(I)
                self.assertNotEqual(a.precisions()[1], Infinity)
                self.assertLessEqual(a.precisions()[1], 3)
                b = el.combine(el)
                self.assertNotEqual(b.precisions()[1], Infinity)
                count("precision_ii.inexact_zero")

    def test_identity_and_diagonal_keep_every_digit(self):
        """Answered precision of act (B4, M23): the identity and the diagonal matrices diag(1, u) with z(0) = 0
        lose no digit: the precisions of the result equal those of the input (exact and certified modes), for
        p = 2, 3, 5, 7."""
        rng = seeded("precision_identity")
        for p in (2, 3, 5, 7):
            K = Qp(p, 14)
            for kind in ("mer", "log", "dlog"):
                M = SeriesModule(K, p, 5, kind)
                for exact in (False, True):
                    D = rand_divisor(rng, K, p, npts=2, vmin=-3, vmax=-1, repeat=False)
                    el = M.from_divisor(D, exact_poly=exact)
                    a = el.act(Matrix(ZZ, 2, 2, [1, 0, 0, 1]))
                    # the entries of the identity are known to the cap of K (relative precision 14): a coefficient
                    # keeps min(its precision, its valuation + 14), nothing less
                    for x, A, B in zip(el.coefficients(), el.precisions(), a.precisions()):
                        if A == Infinity:
                            self.assertEqual(B, Infinity)
                            continue
                        v = x.valuation() if not x.is_zero() else A
                        self.assertEqual(B, min(A, v + 14), (kind, exact, A, B, v))
                    self.assertIsNotNone(a.equal_to_precision(el))
                    count("precision_ii.identity")

    def test_unknown_tail_and_divergence_raise(self):
        p = 3
        K = Qp(p, 12)
        M = SeriesModule(K, p, 4, "mer")
        F = M([1, 3, 9, 27], tail=None)
        with self.assertRaises(PrecisionError):
            F.evaluate_at_point(K(1))
        with self.assertRaises(PrecisionError):
            F.act(Matrix(ZZ, 2, 2, [1, 1, 3, 1]))
        self.assertIsNotNone(F.act(Matrix(ZZ, 2, 2, [1, 0, 3, 1])))  # z(0) = 0: the tail is not needed
        G = M.from_divisor([(K(1), 1)])  # x_Q a unit: tail slope 0, divergent at a unit point
        with self.assertRaises(PrecisionError):
            G.evaluate_at_point(K(1))
        count("precision_ii.raise", 4)


class PartIleftovers(unittest.TestCase):
    """Director note 22:30. (a) n = 0: the same matrices act (or raise the same type) as at n = 1, since the
    admissibility of the Moebius map does not depend on n (decision; part i's follow-up answered O(p^0) for some
    inputs whose admissibility its digits do not decide). (b) lattice-precision rings: typed TypeError."""

    def _result_of(self, S, M, c1):
        try:
            S.act(M, S([ZZ(0)] * S.rank()), to_chart=c1)
            return "ok"
        except PrecisionError:
            return "PrecisionError"
        except ValueError:
            return "ValueError"

    def test_n0_same_as_n1(self):
        from .test_verify_fix_i import _charts

        for p in (2, 3, 5):
            rng = seeded("leftover_n0_p%s" % p)
            ch = _charts(p)
            names = list(ch)
            K = Qp(p, 30)
            stats = {}
            for _ in range(scaled(300)):
                c0, c1 = ch[rng.choice(names)], ch[rng.choice(names)]
                ent = [K(QQ(rng.randrange(-p**3, p**3)) / p ** rng.randint(0, 2)).add_bigoh(rng.randint(-2, 4))
                       for _ in range(4)]
                if rng.random() < 0.3:
                    ent = [ZZ(rng.randrange(-p**3, p**3)) for _ in range(4)]
                M = Matrix(K if not isinstance(ent[0], type(ZZ(1))) else ZZ, 2, 2, ent)
                o0 = self._result_of(MomentModule(p, 1, chart=c0), M, c1)
                o1 = self._result_of(MomentModule(p, 2, chart=c0), M, c1)
                self.assertEqual(o0, o1, (p, c0.name, c1.name, ent))
                stats[o0] = stats.get(o0, 0) + 1
            for k, v in stats.items():
                count("leftover.n0.p%s.%s" % (p, k), v)
            self.assertGreater(stats.get("ok", 0), 0)
            self.assertGreater(stats.get("ValueError", 0) + stats.get("PrecisionError", 0), 0)

    def test_lattice_rings_typed_error(self):
        from sage.all import ZpLC, ZpLF

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for R in (ZpLC(5, 10), ZpLF(5, 10)):
                g = Matrix(R, 2, 2, [R(1), R(2), R(5), R(3)])
                V = MomentModule(5, 4)
                with self.assertRaises(TypeError):
                    V.action_matrix(g)
                with self.assertRaises(TypeError):
                    V([1, 2, 3, 4]).act(g)
                with self.assertRaises(TypeError):
                    V([R(1), R(2), R(3), R(4)])
                M = SeriesModule(Qp(5, 10), 5, 3, "mer")
                F = M([1, 5, 25])
                with self.assertRaises(TypeError):
                    F.act(g)
                with self.assertRaises(TypeError):
                    M([1, R(5), R(25)])
                count("leftover.lattice", 5)


class TailBoundUnits(unittest.TestCase):
    """TailBound against brute force: at, min_from (the minima at n or at powers / multiples of powers of p),
    PrecisionError for a divergent bound, meet and derivative_tail valid coefficient by coefficient (p = 2, 3, 5, 7)."""

    def test_min_from_brute_force(self):
        from sage.all import ZZ as Z

        rng = seeded("tailbound_min")
        for p in (2, 3, 5, 7):
            for _ in range(scaled(300)):
                T = MER.TailBound(rng.randint(-5, 5), rng.randint(0, 3), rng.randint(0, 3), vp=rng.random() < 0.5)
                n, w = rng.randint(0, 40), rng.randint(-2, 2)
                lam = (lambda i: Z(i).valuation(p) if i >= 1 else 0) if T.vp else (lambda i: MER._floor_log(i, p))
                if T.s + w <= 0:
                    with self.assertRaises(PrecisionError):
                        T.min_from(n, w, p)
                    continue
                brute = min(T.c + (T.s + w) * i - T.L * lam(i) for i in range(n, n + 3000))
                self.assertEqual(T.min_from(n, w, p), brute, (T, n, w, p))
                for i in (max(n, 1), n + 1, n + p):
                    self.assertEqual(T.at(i, p), T.c + T.s * i - T.L * lam(i))
                count("tailbound.min_from")

    def test_meet_and_derivative(self):
        from sage.all import ZZ as Z

        rng = seeded("tailbound_meet")
        for p in (2, 3, 5, 7):
            for _ in range(scaled(200)):
                A = MER.TailBound(rng.randint(-5, 5), rng.randint(0, 3), rng.randint(0, 3), vp=rng.random() < 0.5)
                B = MER.TailBound(rng.randint(-5, 5), rng.randint(0, 3), rng.randint(0, 3), vp=rng.random() < 0.5)
                C = A.meet(B)
                e = rng.choice([1, 2])
                D = MER.derivative_tail(A, p, e)
                for m in range(1, 200):
                    self.assertLessEqual(C.at(m, p), min(A.at(m, p), B.at(m, p)))
                    # the derivative coefficient (m + 1) f_{m+1} has valuation >= A.at(m + 1) + e v_p(m + 1)
                    self.assertLessEqual(D.at(m, p), A.at(m + 1, p) + e * Z(m + 1).valuation(p), (A, D, m, e))
                count("tailbound.meet_derivative")


class MLIntegrality(unittest.TestCase):
    """ml_integrality_check against the condition of the old darmonvonk._improve_log.scaled_log (copied here, about
    darmonvonk.py:200): F[0] == 1 and v(F[m]) >= m; inexact zeros of too low precision: the old check accepts them,
    the new one raises PrecisionError."""

    def test_vs_old_condition(self):
        rng = seeded("ml_check")
        for p in (2, 3, 5, 7):
            K = Qp(p, 12)
            for _ in range(scaled(100)):
                n = rng.randint(2, 6)
                F = [K(1)] + [K(p) ** rng.randint(max(0, m - 1), m + 2) * rand_unit_elt(rng, K, p) for m in range(1, n)]
                old_bad = F[0] != 1 or any(F[m] != 0 and F[m].valuation() < m for m in range(1, n))
                self.assertEqual(MER.is_ml_integral(F), not old_bad)
                if old_bad:
                    with self.assertRaisesRegex(ValueError, "principal units of the right kind"):
                        MER.ml_integrality_check(F)
                M = SeriesModule(K, p, n, "mer")
                self.assertEqual(MER.is_ml_integral(M([1] + F[1:])), not old_bad)
                count("ml_check.compared")
            G = [K(1), K(0).add_bigoh(1), K(p**2)]
            old_ok = not (G[0] != 1 or any(G[m] != 0 and G[m].valuation() < m for m in range(1, 3)))
            self.assertTrue(old_ok)  # the old check accepts an O(p) at index 1 ... and index 2 needs v >= 2
            self.assertTrue(MER.is_ml_integral(G))
            H = [K(1), K(p), K(0).add_bigoh(1)]
            with self.assertRaises(PrecisionError):
                MER.ml_integrality_check(H)


class ProtocolSeriesKinds(unittest.TestCase):
    """B1 on a stub harness (no coh import): the kinds mer, log, dlog are not composable, not exact, not finite free,
    have clear_cache; zero/coerce/act (with embed)/is_zero/right_act and the module law behave as the protocol says."""

    def test_protocol(self):
        for p in (2, 3, 5, 7):
            K = Qp(p, 14)
            emb = lambda k, p=p: Matrix(ZZ, 2, 2, [1, k, 0, 1]) if k != "w" else Matrix(ZZ, 2, 2, [1, 0, p, 1])  # noqa
            for kind in ("mer", "log", "dlog"):
                M = SeriesModule(K, p, 4, kind, embed=emb)
                self.assertFalse(M.composable)
                self.assertFalse(M.exact)
                self.assertFalse(getattr(M, "finite_free", False))
                self.assertTrue(callable(getattr(M, "clear_cache", None)))
                x = M.from_divisor([(K(1) / p, 1), (K(2) / p**2, -1)])
                z = M.zero()
                self.assertTrue(M.is_zero(z))
                self.assertFalse(bool(z))
                self.assertIsNotNone((x + z).equal_to_precision(x))
                self.assertTrue((x - x).is_zero())
                self.assertTrue(((-x) + x).is_zero())
                self.assertIsNotNone((2 * x).equal_to_precision(x + x))
                self.assertIs(M.coerce(x), x)
                with self.assertRaises(ValueError):
                    M.coerce(SeriesModule(K, p, 5, kind).zero())
                with self.assertRaises(TypeError):
                    M.coerce(3)
                for k in (1, "w"):
                    a = M.act(k, x)
                    b = M.act(emb(k), x)
                    self.assertEqual(a.precisions(), b.precisions())
                    self.assertIsNotNone(a.equal_to_precision(b))
                    # right_act = the left action of g^-1 (the adjugate): act(g, right_act(x, g)) = x
                    r = M.right_act(x, emb(k))
                    back = M.act(emb(k), r)
                    common = back.equal_to_precision(x)
                    self.assertIsNotNone(common)
                count("protocol_ii.%s" % kind)


def tearDownModule():
    dump_counts("test_state_ii")


if __name__ == "__main__":
    unittest.main()
