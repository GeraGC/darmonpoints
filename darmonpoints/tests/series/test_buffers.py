"""WP 3b part i: ``series.buffers`` (the kernel layout of a field, points, series coefficients, moment columns).

Independent checks: Python arithmetic in the field (the points and series built from the buffers), the kernels
(``power_sums``, ``OKArith``) called on the converted buffers against the Python evaluation, exact completions of the
inexact inputs (lift tests). Primes 2, 3, 5, 7 by name; fields Q_p, B1 (x^2 - delta), legacy (x^2 - x - c), Conway Qq;
ramified fields only for the typed NotImplementedError.
"""
import pickle
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Infinity, Matrix, Qp, Qq

from darmonpoints.core.errors import FieldMismatchError, PrecisionError
from darmonpoints.padic.kernels.buffers import FmpzVec
from darmonpoints.padic.kernels.moebius import OKArith
from darmonpoints.padic.kernels.powersums import power_sums
from darmonpoints.padic.kernels.threads import KernelContext
from darmonpoints.padic.truncated import TruncatedSeries
from darmonpoints.series.buffers import (KernelLayout, coefficient_buffer_to_series, from_moment_column,
                                         from_point_buffer, moment_column, points_precision,
                                         series_to_coefficient_buffer, to_point_buffer)
from darmonpoints.series.moments import MomentModule

from ._helpers import count, dump_counts, field, scaled, seeded


def tearDownModule():
    dump_counts("test_buffers")


def fields_for(p, prec):
    out = [("Qp", Qp(p, prec)), ("Qq", Qq(ZZ(p) ** 2, prec, names="a"))]
    if p != 2:
        out += [("B1", field("B1", p, prec)), ("leg", field("leg", p, prec))]
    return out


def rand_point(K, r, n, val=0):
    p = ZZ(K.prime())
    x = K(ZZ(r.randrange(p ** (n + 3))))
    if K.absolute_degree() == 2:
        x += K(ZZ(r.randrange(p ** (n + 3)))) * K.gen()
    return x * K(p) ** val


def coords_in_K(K, x):
    """Coordinates of x in 1, g computed with Sage's polynomial representation (independent of the layout)."""
    if K.absolute_degree() == 1:
        return [ZZ(x.lift())]
    f = x.polynomial() if hasattr(x, "polynomial") else None
    c = [QQ(t) if not hasattr(t, "lift") else t for t in (f.list() if f is not None else [x])]
    return [ZZ(ci.lift() if hasattr(ci, "lift") else ci) for ci in (c + [0, 0])[:2]]


class _Layout:
    P = None

    def test_layout(self):
        p = self.P
        for name, K in fields_for(p, 20):
            L = KernelLayout(K)
            if name == "Qp":
                self.assertEqual((L.dK, L.t0, L.t1, L.kind), (1, 0, 0, "Qp"))
            else:
                g = K.gen()
                self.assertEqual(L.dK, 2)
                self.assertEqual(g**2, L.t1 * g + L.t0)
            self.assertEqual(KernelLayout(K), L)
            self.assertEqual(pickle.loads(pickle.dumps(L)), L)
            self.assertEqual(hash(pickle.loads(pickle.dumps(L))), hash(L))
            with self.assertRaises(AttributeError):
                L._dK = 3
            count("layout.fields")
        self.assertNotEqual(KernelLayout(Qp(p, 20)), KernelLayout(Qp(p, 30)))

    def test_ramified_not_implemented(self):
        p = self.P
        if p == 2:
            K = Qp(2, 10)
            from sage.all import PolynomialRing

            R = PolynomialRing(K, "x")
            E = K.extension(R([-2, 0, 1]), names="pi")
        else:
            E = field("eis", p, 10)
        with self.assertRaises(NotImplementedError):
            KernelLayout(E)

    def test_point_round_trip(self):
        p = self.P
        r = seeded("points_p%s" % p)
        for name, K in fields_for(p, 30):
            L = KernelLayout(K)
            for _ in range(scaled(30)):
                n = r.randint(1, 20)
                xs = [rand_point(K, r, n) for _ in range(r.randint(1, 6))]
                buf = to_point_buffer(xs, n, L)
                self.assertIsInstance(buf, FmpzVec)
                vals = buf.tolist()
                self.assertEqual(len(vals), 2 * len(xs))
                self.assertTrue(all(0 <= v < p**n for v in vals))
                if L.dK == 1:
                    self.assertTrue(all(v == 0 for v in vals[1::2]))
                ys = from_point_buffer(buf, n, L)
                for x, y in zip(xs, ys):
                    self.assertEqual(y.precision_absolute(), n)
                    self.assertEqual((x - y).add_bigoh(n), 0)
                    # independent coordinates
                    c = coords_in_K(K, x)
                    self.assertEqual(vals[2 * xs.index(x): 2 * xs.index(x) + L.dK], [ci % p**n for ci in c][: L.dK])
                count("points.round_trip", len(xs))

    def test_point_errors_and_precision(self):
        p = self.P
        for name, K in fields_for(p, 20):
            L = KernelLayout(K)
            with self.assertRaises(PrecisionError):
                to_point_buffer([K(1).add_bigoh(3)], 4, L)
            with self.assertRaises(PrecisionError):
                to_point_buffer([K(1) / p], 2, L)
            with self.assertRaises(PrecisionError):
                to_point_buffer([K(0).add_bigoh(2)], 3, L)  # an inexact zero is not an exact zero
            self.assertEqual(to_point_buffer([K(0).add_bigoh(3)], 3, L).tolist(), [0, 0])
            self.assertEqual(points_precision([K(1).add_bigoh(3), K(2), 7]), 3)
            self.assertEqual(to_point_buffer([K(1).add_bigoh(3), K(2)], None, L).tolist(), [1, 0, 2, 0])
            self.assertEqual(to_point_buffer([QQ(1) / (p + 1) if p != 2 else QQ(1) / 3], 3, L).tolist()[0] *
                             ((p + 1) if p != 2 else 3) % p**3, 1)
            with self.assertRaises(ValueError):
                to_point_buffer([K(1)], 0, L)
            with self.assertRaises(ValueError):
                points_precision([1, 2])
            count("points.errors")
        # a point of Q_{p^2} in a Q_p layout
        with self.assertRaises(FieldMismatchError):
            to_point_buffer([Qq(ZZ(p) ** 2, 10, names="a").gen()], 2, KernelLayout(Qp(p, 10)))

    def test_point_lift(self):
        """Inexact points known to A >= n digits: the buffer is the same for every exact completion (it claims n
        digits)."""
        p = self.P
        r = seeded("points_lift_p%s" % p)
        answered = raised = checked = unsound = 0
        for name, K in fields_for(p, 40):
            L = KernelLayout(K)
            for _ in range(scaled(20)):
                n = r.randint(1, 12)
                A = n + r.randint(-1, 3)
                x = rand_point(K, r, A).add_bigoh(A)
                try:
                    buf = to_point_buffer([x], n, L).tolist()
                except PrecisionError:
                    raised += 1
                    self.assertLess(A, n)
                    continue
                answered += 1
                for _ in range(4):
                    y = x.lift_to_precision() + rand_point(K, r, 5, val=A)
                    checked += 1
                    if to_point_buffer([y], n, L).tolist() != buf:
                        unsound += 1
        for k, v in (("answered", answered), ("raised", raised), ("checked", checked), ("unsound", unsound)):
            count("points.lift." + k, v)
        self.assertEqual(unsound, 0)
        self.assertGreater(answered, 0)

    def test_kernel_agreement_power_sums(self):
        """power_sums on the converted buffers = the Python power sums, coordinates via the layout."""
        p = self.P
        r = seeded("powersums_p%s" % p)
        ctx = KernelContext(1)  # no FLINT thread pool in the parent process (forked tests: see _helpers)
        for name, K in fields_for(p, 30):
            L = KernelLayout(K)
            for _ in range(scaled(10)):
                n = r.randint(2, 15)
                xs = [rand_point(K, r, n) for _ in range(r.randint(1, 5))]
                ws = [r.randint(-3, 3) for _ in xs]
                nterms = r.randint(1, 8)
                ys = to_point_buffer(xs, n, L)
                out = power_sums(ctx, ys, list(range(len(xs) + 1)), FmpzVec.from_list(ws), [0, len(xs)], nterms,
                                 p**n, L.t0, L.t1, L.dK).tolist()
                for m in range(nterms):
                    S = sum((K(w) * x**m for w, x in zip(ws, xs)), K(0))
                    c = L.coordinates(S.add_bigoh(n), n) if S.precision_absolute() >= n else None
                    got = [out[rr * nterms + m] % p**n for rr in range(L.dK)]
                    self.assertEqual(got, c[: L.dK], (name, n, m))
                count("kernel.power_sums", nterms)

    def test_kernel_agreement_okarith(self):
        p = self.P
        r = seeded("okarith_p%s" % p)
        for name, K in fields_for(p, 30):
            if name == "Qp":
                continue
            L = KernelLayout(K)
            for _ in range(scaled(20)):
                n = r.randint(1, 15)
                x, y = rand_point(K, r, n), rand_point(K, r, n)
                O = OKArith(p**n, L.t0, L.t1, L.dK)
                bx, by = to_point_buffer([x], n, L).tolist(), to_point_buffer([y], n, L).tolist()
                self.assertEqual(O.mul(bx, by), to_point_buffer([x * y], n, L).tolist())
                count("kernel.okarith")


class TestLayoutP2(_Layout, unittest.TestCase):
    P = 2


class TestLayoutP3(_Layout, unittest.TestCase):
    P = 3


class TestLayoutP5(_Layout, unittest.TestCase):
    P = 5


class TestLayoutP7(_Layout, unittest.TestCase):
    P = 7


def rand_series(K, r, length, prec, negative=False):
    coeffs = []
    for k in range(length):
        if r.random() < 0.15:
            coeffs.append(K(0))
            continue
        v = r.randint(-3, 3) if negative else r.randint(0, 3)
        x = rand_point(K, r, prec, val=0)
        if x.valuation() > 0 or x == 0:
            x = x + 1
        x = x * K(K.prime()) ** v
        coeffs.append(x.add_bigoh(prec + v + r.randint(0, 2)))
    return TruncatedSeries(K, coeffs, length)


class _Coefficients:
    P = None

    def test_round_trip(self):
        p = self.P
        r = seeded("coeffs_p%s" % p)
        for name, K in fields_for(p, 40):
            L = KernelLayout(K)
            for _ in range(scaled(15)):
                n = r.randint(1, 15)
                F = rand_series(K, r, r.randint(1, 8), n + 4, negative=r.random() < 0.5)
                try:
                    buf, s = series_to_coefficient_buffer(F, n, L)
                except PrecisionError:
                    count("coeffs.raised")
                    continue
                vals = buf.tolist()
                self.assertEqual(len(vals), 2 * len(F))
                if L.dK == 1:
                    self.assertTrue(all(v == 0 for v in vals[1::2]))
                    flat, s2 = F.to_flat(n)
                    self.assertEqual(vals[0::2], flat)
                else:
                    flat, s2 = F.to_flat(n)
                    self.assertEqual(vals, flat)
                self.assertEqual(s, s2)
                self.assertLessEqual(s, 0)
                G = coefficient_buffer_to_series(buf, n, L, s)
                for k in range(len(F)):
                    A = G.precisions()[k]
                    self.assertEqual(A, n + s)
                    self.assertEqual((F[k] - G[k]).add_bigoh(A), 0, (name, n, s, k))
                count("coeffs.round_trip")

    def test_negative_shift_and_precision(self):
        p = self.P
        K = Qp(p, 20)
        L = KernelLayout(K)
        F = TruncatedSeries(K, [K(1) / p**2, K(3), K(p)], 3)
        buf, s = series_to_coefficient_buffer(F, 5, L)
        self.assertEqual(s, -2)
        self.assertEqual(buf.tolist()[0::2], [1, 3 * p**2 % p**5, p**3 % p**5])
        G = coefficient_buffer_to_series(buf, 5, L, s)
        self.assertEqual([(F[k] - G[k]).add_bigoh(3) for k in range(3)], [0, 0, 0])
        self.assertEqual(G.precisions(), [3, 3, 3])
        with self.assertRaises(PrecisionError):
            series_to_coefficient_buffer(TruncatedSeries(K, [K(1) / p, K(1).add_bigoh(3)], 2), 5, L)
        with self.assertRaises(ValueError):
            coefficient_buffer_to_series([1, 1], 3, L)
        with self.assertRaises(FieldMismatchError):
            series_to_coefficient_buffer(F, 5, KernelLayout(Qp(p, 30)))

    def test_kernel_evaluation(self):
        """Horner with OKArith on the converted coefficient and point buffers = TruncatedSeries.__call__."""
        p = self.P
        r = seeded("coeffs_eval_p%s" % p)
        for name, K in fields_for(p, 40):
            L = KernelLayout(K)
            O = None
            for _ in range(scaled(10)):
                n = r.randint(1, 12)
                F = rand_series(K, r, r.randint(1, 6), n + 3)
                x = rand_point(K, r, n + 3)
                buf, s = series_to_coefficient_buffer(F, n, L)
                self.assertEqual(s, 0)
                xb = to_point_buffer([x], n, L).tolist()
                O = OKArith(p**n, L.t0, L.t1, 2)
                c = buf.tolist()
                acc = [0, 0]
                xx = xb if L.dK == 2 else [xb[0], 0]
                for k in reversed(range(len(F))):
                    acc = O.mul(acc, xx)
                    acc = [(acc[0] + c[2 * k]) % p**n, (acc[1] + c[2 * k + 1]) % p**n]
                val = F(x)
                self.assertGreaterEqual(val.precision_absolute(), n)
                self.assertEqual(acc[: L.dK], L.coordinates(val, n), (name, n))
                count("coeffs.kernel_eval")


class TestCoefficientsP2(_Coefficients, unittest.TestCase):
    P = 2


class TestCoefficientsP3(_Coefficients, unittest.TestCase):
    P = 3


class TestCoefficientsP5(_Coefficients, unittest.TestCase):
    P = 5


class TestCoefficientsP7(_Coefficients, unittest.TestCase):
    P = 7


class TestMomentColumn(unittest.TestCase):
    def test_round_trip(self):
        for p in (2, 3, 5, 7):
            r = seeded("column_p%s" % p)
            for _ in range(scaled(20)):
                n = r.randint(0, 12)
                v = [ZZ(r.randrange(p ** (n + 2))) for _ in range(n + 1)]
                c = moment_column(v, p, n)
                self.assertEqual((c.nrows(), c.ncols()), (n + 1, 1))
                self.assertEqual(c.list(), [v[m] % p ** (n - m) for m in range(n + 1)])
                self.assertEqual(from_moment_column(c, p, n), c.list())
                e = MomentModule(p, n + 1)(v)
                self.assertEqual(moment_column(e, p, n), c)
                self.assertEqual(MomentModule(p, n + 1).from_column(c), e)
                count("column.round_trip")
        K = Qp(3, 10)
        with self.assertRaises(PrecisionError):
            moment_column(MomentModule(3, 3)([K(1).add_bigoh(1), 0, 0]), 3, 2)
        with self.assertRaises(ValueError):
            moment_column([1, 2], 3, 2)
        with self.assertRaises(ValueError):
            moment_column(MomentModule(3, 3).zero(), 3, 3)


if __name__ == "__main__":
    unittest.main()
