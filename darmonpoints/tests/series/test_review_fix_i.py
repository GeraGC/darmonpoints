"""WP 3b part i, review fixes (PLAN/stage3/3b/REVIEW_FIX.md): one test class per finding. Each test fails on the
code before its fix (checked by running this file against the head 7848e86 of part i).

1. buffers: a layout field whose precision cap is below n must not pad digits with zeros.
2. evaluate_at_poly: moments of index > n are unknown (integral), they bound the certified precision.
3. the ebar chart (det P = -p): elements can be acted on (x = P1 M P0^-1, scalar normalised).
4. the chart is never dropped or relabelled (work hooks, the module constructor).
5. input edge cases (negative valuation at low precision, negative precision, bound-method embed equality).
6. every public function of the series package has a doctest.
"""
import ast
import os
import pickle
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Infinity, Matrix, Qp, Qq, identity_matrix, polygen

from darmonpoints.core.errors import PrecisionError
from darmonpoints.series.buffers import KernelLayout, from_point_buffer, to_point_buffer
from darmonpoints.series.charts import Chart, ChartDomain, standard_charts
from darmonpoints.series.moments import MomentModule

from ._helpers import count, dump_counts, rand_admissible, random_moments, scaled, seeded

PRIMES = (2, 3, 5, 7)


def tearDownModule():
    dump_counts("test_review_fix_i")


class F1BufferCapPrecision(unittest.TestCase):
    def _check(self, p):
        K5 = Qq(ZZ(p) ** 2, 5, names="a")
        K20 = Qq(ZZ(p) ** 2, 20, names="a")
        u = K20.gen() * (1 + p**8) + p**9
        self.assertEqual(u.precision_absolute(), 20)
        # the true coordinates (a layout whose cap holds n digits): [p^9, 1 + p^8]
        self.assertEqual(to_point_buffer([u], 10, KernelLayout(K20)).tolist(), [p**9, 1 + p**8])
        with self.assertRaises(PrecisionError):
            to_point_buffer([u], 10, KernelLayout(K5))
        with self.assertRaises(PrecisionError):
            KernelLayout(K5).coordinates(u, 6)
        # within the cap the digits are right
        self.assertEqual(to_point_buffer([u], 5, KernelLayout(K5)).tolist(), [0, 1])
        self.assertEqual(KernelLayout(K5).coordinates(u, 5), [0, 1])
        # from_point_buffer: never fewer digits than n
        L5 = KernelLayout(K5)
        with self.assertRaises(PrecisionError):
            from_point_buffer([1, 0], 10, L5)
        with self.assertRaises(PrecisionError):
            from_point_buffer([1, 0], 10, KernelLayout(Qp(p, 5)))
        y = from_point_buffer([1, 0], 5, L5)[0]
        self.assertEqual(y.precision_absolute(), 5)
        # a value whose own digits reach n in the small field is fine
        y = from_point_buffer([p**9, 0], 10, KernelLayout(Qp(p, 5)))[0]
        self.assertEqual((y.precision_absolute(), ZZ(y.lift())), (10, p**9))
        count("buffers.cap_precision", 9)

    def test_p2(self):
        self._check(2)

    def test_p3(self):
        self._check(3)

    def test_p5(self):
        self._check(5)

    def test_p7(self):
        self._check(7)


class F2EvaluateTail(unittest.TestCase):
    def test_reviewer_cases(self):
        x = polygen(QQ)
        for p in PRIMES:
            v = MomentModule(p, 4)([1, 1, 1, 1])  # n = 3
            for P in (x**4, x**6):
                r = v.evaluate_at_poly(P)
                self.assertEqual(r.precision_absolute(), 0)
                self.assertTrue(r.is_zero())
                self.assertEqual(v.evaluate(P).precision_absolute(), 0)
            r = v.evaluate_at_poly(1 + x**5)
            self.assertEqual(r.precision_absolute(), 0)
            r = v.evaluate_at_poly(1 + p**2 * x**5)
            self.assertEqual(r.precision_absolute(), 2)
            self.assertEqual(ZZ(r.lift()) % p**2, 1)
            count("evaluate.tail_cases", 5)

    def test_random_tail_oracle(self):
        """Soundness against random lifts and random integral tail moments, and the exact precision formula."""
        x = polygen(QQ)
        for p in PRIMES:
            r = seeded("eval_tail_p%s" % p)
            for _ in range(scaled(40)):
                n = r.choice([1, 2, 4, 6])
                V = MomentModule(p, n + 1)
                reps, precs = random_moments(r, p, n, full=r.random() < 0.5)
                K = Qp(p, n + 5)
                v = V([rep if A == n - m else K(rep).add_bigoh(A) for m, (rep, A) in enumerate(zip(reps, precs))])
                self.assertEqual(v.precisions(), precs)
                deg = n + r.randint(1, 4)
                coeffs = []
                for i in range(deg + 1):
                    if r.random() < 0.2:
                        coeffs.append(ZZ(0))
                    else:
                        coeffs.append(ZZ(p) ** r.randint(0, n + 2) * (r.randrange(1, 50) * (1 if r.random() < 0.5 else -1)))
                coeffs[deg] = coeffs[deg] or ZZ(p) ** r.randint(0, n + 2)
                P = sum(c * x**i for i, c in enumerate(coeffs))
                res = v.evaluate_at_poly(P)
                # expected precision: known terms A_i + v(P_i), unknown terms (i > n) v(P_i)
                bounds = []
                for i, c in enumerate(coeffs):
                    if c == 0:
                        continue
                    bounds.append((precs[i] if i <= n else 0) + c.valuation(p))
                exp = min(bounds) if bounds else Infinity
                self.assertEqual(res.precision_absolute(), exp)
                # soundness: every lift of the known moments with any integral tail
                for _ in range(5):
                    mu = [reps[i] + p ** precs[i] * r.randrange(p**3) for i in range(n + 1)]
                    mu += [ZZ(r.randrange(-(p**6), p**6)) for _ in range(deg - n)]
                    true = sum(QQ(c) * m for c, m in zip(coeffs, mu))
                    if exp != Infinity:
                        diff = true - QQ(res.lift())
                        self.assertTrue(diff == 0 or diff.valuation(p) >= exp, (p, n, coeffs, mu, res))
                count("evaluate.tail_oracle", 6)


class F3EbarAction(unittest.TestCase):
    def _check(self, p):
        r = seeded("ebar_action_p%s" % p)
        ch = standard_charts(None, p)
        e0, eb = ch["e0"], ch["ebar"]
        I = identity_matrix(ZZ, 2)
        for _ in range(scaled(15)):
            n = r.choice([1, 3, 5])
            W = MomentModule(p, n + 1, chart=eb)
            V = MomentModule(p, n + 1)
            reps, _ = random_moments(r, p, n)
            w = W(reps)
            # the identity acts trivially in ebar (it raised before)
            t = w.act(I)
            self.assertEqual((t, t.precisions(), t.chart), (w, w.precisions(), eb))
            # a Gamma_0(p) matrix with unit a: in ebar it acts as P g P^-1 = [[d, c/p], [p b, a]] acts in e0
            g = rand_admissible(r, p, n, "int", det_p=False)
            a, b, c, d = g.list()
            conj = Matrix(QQ, 2, 2, [d, c / p, p * b, a])
            got = W.act(g, w)
            ref = V.act(conj, V(reps))
            self.assertEqual(got.chart, eb)
            self.assertEqual((got.list(), got.precisions()), (ref.list(), ref.precisions()))
            # left action in ebar
            h = rand_admissible(r, p, n, "int", det_p=False)
            self.assertEqual(W.act(g, W.act(h, w)), W.act(g * h, w))
            # the work hooks of an ebar module
            self.assertEqual(W.from_work(W.reduce_work(W.act_work(g, W.to_work(w)))), got)
            # between e0 and ebar the moments action is not admissible (expected)
            with self.assertRaises(ValueError):
                V(reps).act(I, to_chart=eb)
            with self.assertRaises(ValueError):
                w.act(I, to_chart=e0)
            count("ebar.action", 6)

    def test_p2(self):
        self._check(2)

    def test_p3(self):
        self._check(3)

    def test_p5(self):
        self._check(5)

    def test_p7(self):
        self._check(7)


def _T(p):
    return Chart("T", Matrix(ZZ, 2, 2, [1, 1, 0, 1]), ChartDomain(p, included=((0, 0),)))


class F4ChartNeverRelabelled(unittest.TestCase):
    def test_work_hooks_reject_other_chart(self):
        for p in (3, 5, 7):
            r = seeded("hooks_chart_p%s" % p)
            T = _T(p)
            V = MomentModule(p, 5)
            reps, _ = random_moments(r, p, 4)
            vT = V(reps).act(identity_matrix(ZZ, 2), to_chart=T)
            with self.assertRaises(ValueError):
                V.to_work(vT)
            g = rand_admissible(r, p, 4, "int", det_p=False)
            u = vT.act(identity_matrix(ZZ, 2), to_chart=V.chart)
            self.assertEqual(V.from_work(V.reduce_work(V.act_work(g, V.to_work(u)))), V.act(g, vT, to_chart=V.chart))
            # a module whose chart is T accepts vT's numbers in T
            VT = MomentModule(p, 5, chart=T)
            wT = VT(vT)
            self.assertEqual((wT.chart, wT.list(), wT.precisions()), (T, vT.list(), vT.precisions()))
            self.assertEqual(VT.from_work(VT.to_work(wT)), wT)
            count("chart.hooks", 4)

    def test_constructor_transports(self):
        for p in (2, 3, 5, 7):
            r = seeded("ctor_chart_p%s" % p)
            T = _T(p)
            eb = standard_charts(None, p)["ebar"]
            I = identity_matrix(ZZ, 2)
            for _ in range(scaled(10)):
                V = MomentModule(p, 6)
                reps, _ = random_moments(r, p, 5)
                v = V(reps)
                vT = v.act(I, to_chart=T)
                # V(vT): the element in V's chart e0, transported (it was relabelled before)
                x = V(vT)
                ref = vT.act(I, to_chart=V.chart)
                self.assertEqual((x.chart, x.list(), x.precisions()), (V.chart, ref.list(), ref.precisions()))
                self.assertEqual(x, v)
                # explicit chart argument
                y = V(v, chart=T)
                self.assertEqual((y.chart, y.list(), y.precisions()), (T, vT.list(), vT.precisions()))
                # a module of chart T built from an e0 element
                z = MomentModule(p, 6, chart=T)(v)
                self.assertEqual((z.chart, z.list(), z.precisions()), (T, vT.list(), vT.precisions()))
                # truncation and transport commute
                V4 = MomentModule(p, 4)
                a, b = V4(vT), V4(V4(v, chart=T))
                self.assertEqual((a.chart, b.chart), (V.chart, V.chart))
                self.assertEqual((a, a.precisions()), (b, b.precisions()))
                self.assertEqual(a, V4(v))
                # ebar -> e0 is not admissible for moments: raise, never relabel
                w = MomentModule(p, 6, chart=eb)(reps)
                with self.assertRaises(ValueError):
                    V(w)
                count("chart.constructor", 6)


class _Owner:
    """A picklable owner of an ``embed`` method, with value equality."""

    def __init__(self, k):
        self.k = k

    def embed(self, g):
        return Matrix(ZZ, 2, 2, [1, self.k, 0, 1])

    def __eq__(self, other):
        return isinstance(other, _Owner) and self.k == other.k

    def __hash__(self):
        return hash(("_Owner", self.k))


class _PlainOwner:
    def embed(self, g):
        return Matrix(ZZ, 2, 2, [1, 0, 5, 1])


class F5InputEdgeCases(unittest.TestCase):
    def test_negative_valuation_at_low_precision(self):
        for p in (3, 5, 7):
            V = MomentModule(p, 4)
            K = Qp(p, 10)
            for bad in ((K(1) / p**2).add_bigoh(0), (K(1) / p).add_bigoh(0), (K(1) / p**2).add_bigoh(-1)):
                with self.assertRaises(ValueError):
                    V([1, bad, 1, 1])
                with self.assertRaises(ValueError):
                    V([1, 1, 1, 1]).scale(bad)
            for unknown in (K(0).add_bigoh(-1), K(0).add_bigoh(-3)):
                with self.assertRaises(PrecisionError):
                    V([1, unknown, 1, 1])
                with self.assertRaises(PrecisionError):
                    V([1, 1, 1, 1]).scale(unknown)
            # precision 0 and integral is still accepted
            self.assertEqual(V([1, K(3).add_bigoh(0), 1, 1]).precisions(), [3, 0, 1, 0])
            self.assertEqual(V([1, 1, 1, 1]).scale(K(0).add_bigoh(0)).precisions(), [0, 0, 0, 0])
            count("edge.inputs", 12)

    def test_bound_method_embed(self):
        h = _PlainOwner()
        V, W = MomentModule(5, 3, embed=h.embed), MomentModule(5, 3, embed=h.embed)
        self.assertEqual(V, W)
        self.assertEqual(hash(V), hash(W))
        self.assertEqual(V([1, 2, 3]), W([1, 2, 3]))
        self.assertNotEqual(V, MomentModule(5, 3, embed=_PlainOwner().embed))  # another owner without value equality
        self.assertNotEqual(V, MomentModule(5, 3))
        # an owner with value equality: equal modules, also after a pickle round trip
        A, B = MomentModule(5, 3, embed=_Owner(2).embed), MomentModule(5, 3, embed=_Owner(2).embed)
        self.assertEqual(A, B)
        self.assertEqual(hash(A), hash(B))
        self.assertNotEqual(A, MomentModule(5, 3, embed=_Owner(3).embed))
        C = pickle.loads(pickle.dumps(A))
        self.assertEqual(C, A)
        self.assertEqual(hash(C), hash(A))
        self.assertEqual(C.act(7, C([1, 2, 3])), A.act(7, A([1, 2, 3])))
        count("edge.embed", 10)


class F6DoctestCoverage(unittest.TestCase):
    def test_every_public_function_has_a_doctest(self):
        import darmonpoints.series as S

        d = os.path.dirname(S.__file__)
        missing = []
        total = 0
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".py"):
                continue
            with open(os.path.join(d, fn)) as f:
                tree = ast.parse(f.read())

            def visit(body, prefix):
                nonlocal total
                for node in body:
                    if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                        visit(node.body, prefix + node.name + ".")
                    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                        total += 1
                        if "EXAMPLES" not in (ast.get_docstring(node) or ""):
                            missing.append(fn + ":" + prefix + node.name)

            visit(tree.body, "")
        self.assertGreater(total, 100)
        self.assertEqual(missing, [])
        count("doctest_coverage.public_functions", total)


if __name__ == "__main__":
    unittest.main()
