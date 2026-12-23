"""Random LIFT tests of the precision claims of the kernels (README "Precision"), p = 2 and p = 3 explicit.

Each input known modulo p^W (or p^n) is replaced by many exact lifts (the residue plus random multiples of p^W); the
exact value of every lift is computed independently with Sage (p-adic fields of a much larger precision, rational
power series), and every output of the kernel must agree with it to the precision the kernel claims (edge data: x_P
mod p^n, c0 mod p^prec_c0, the valuations exactly, and status 1 only if some x_P is outside the maximal ideal for
every lift; transforms: y mod p^(n-1), the constant mod p^n; the scaled accumulation: entry (i, j) mod p^(n-i-j);
scaled_matvec / valuations: rows mod p^(n-m), entries of U with m + m' >= n arbitrary).
"""
import random
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, PolynomialRing, PowerSeriesRing, Qp, Qq, matrix

from darmonpoints.padic.kernels import adapters as new
from darmonpoints.padic.kernels.threads import KernelContext
from darmonpoints.tests.kernels._helpers import count, dump_counts, quad, unit

LIFT_PRIMES = (2, 3, 5, 7)
LIFTS = 8
CTX = KernelContext(3)


def tearDownModule():
    dump_counts("test_lifts")


def _field(p, prec, dK, t0, t1):
    if dK == 1:
        K = Qp(p, prec)
        return K, lambda c: K(c[0])
    x = PolynomialRing(ZZ, "x").gen()
    K = Qq(ZZ(p) ** 2, prec, modulus=x ** 2 - t1 * x - t0, names="g")
    g = K.gen()
    return K, lambda c: K(c[0]) + K(c[1]) * g


def _lift(rng, x, mod):
    return x + mod * rng.randrange(-10 ** 6, 10 ** 6)


def _vq(x, p):
    """p-adic valuation of a rational (infinity for 0)."""
    return QQ(x).valuation(p) if x != 0 else 10 ** 9


class TestEdgeLifts(unittest.TestCase):
    def test_edge_data(self):
        for i in range(240):
            rng = random.Random("elift-%d" % i)
            p = LIFT_PRIMES[i % 4]
            dK = 1 + (i // 4) % 2
            t0, t1 = quad(rng, p) if dK == 2 else (0, 0)
            if dK == 2 and any((x * x - t1 * x - t0) % p == 0 for x in range(p)):
                t0, t1 = next((a, b) for a in range(-9, 9) for b in range(-9, 9)
                              if all((x * x - b * x - a) % p for x in range(p)))
            W = rng.choice((12, 20, 40))
            M = p ** W
            v = rng.randrange(0, W // 4 + 1)
            n = max(1, min(W - 1, rng.choice((W - 2 * v - 1, W - 2 * v, rng.randrange(1, W)))))
            npts = rng.randrange(1, 5)
            pts = []
            for _ in range(npts):
                kind = rng.random()
                if kind < 0.5:
                    pts.append([rng.randrange(M) for _ in range(dK)])
                elif kind < 0.85:
                    pts.append([p ** v * unit(rng, p, M)] + [p ** v * rng.randrange(M) for _ in range(dK - 1)])
                else:
                    pts.append([0] * dK)  # an inexact zero O(p^W)
            ns = [rng.choice((-2, -1, 1, 2, 3)) for _ in range(npts)]
            edges = []
            for _ in range(4):
                kind = rng.random()
                if kind < 0.4:
                    edges.append((p * rng.randrange(M), 1 + p * rng.randrange(M), p * rng.randrange(M),
                                  p * rng.randrange(M)))
                elif kind < 0.7:
                    edges.append((1, 0, p ** (v + 1) * rng.randrange(M), p ** (v + 1) * rng.randrange(M)))
                elif kind < 0.8:
                    edges.append((1, 0, rng.randrange(M), rng.randrange(M)))  # x_P likely outside: status 1
                elif kind < 0.85:
                    edges.append((1, 0, rng.randrange(M), 0))  # at a zero point: 0/0 mod p^W, undetermined
                else:
                    edges.append(tuple(rng.randrange(M) for _ in range(4)))
            ans = new.edge_data_many(edges, pts, ns, p, W, n, t0, t1, dK, ctx=CTX)
            K, elt = _field(p, 4 * W + 10, dK, t0, t1)
            for (a, b, c, d), r in zip(edges, ans):
                count("edges:" + ("subdivide" if r is None else "fallback" if r is False else "ok"))
                if r is False:
                    continue
                for _ in range(LIFTS):
                    a1, b1, c1, d1 = (_lift(rng, z, M) for z in (a, b, c, d))
                    P1 = [elt([_lift(rng, z, M) for z in P] + [0]) for P in pts]
                    hs = [a1 * P + b1 for P in P1]
                    nums = [c1 * P + d1 for P in P1]
                    if r is None:
                        # some x_P outside the maximal ideal, for every lift
                        self.assertTrue(any(h.valuation() >= num.valuation() for h, num in zip(hs, nums)),
                                        "case %d: status 1 not justified by a lift" % i)
                        count("edges:lifts_subdivide")
                        continue
                    xs, c0, prec_c0, c0val = r
                    vs = [h.valuation() for h in hs]
                    self.assertEqual(c0val, sum(m * vh for m, vh in zip(ns, vs)), "case %d: c0val" % i)
                    for X, h, num in zip(xs, hs, nums):
                        self.assertGreaterEqual((elt(X + [0]) - num / h).valuation(), n, "case %d: x_P" % i)
                    c0_lift = K.one()
                    for h, m, vh in zip(hs, ns, vs):
                        c0_lift *= (-(h / K(p) ** vh)) ** m
                    self.assertGreaterEqual((elt(c0 + [0]) - c0_lift).valuation(), prec_c0, "case %d: c0" % i)
                    count("edges:lifts_ok")


class TestTransformLifts(unittest.TestCase):
    def test_transform_points(self):
        for i in range(160):
            rng = random.Random("tlift-%d" % i)
            p = LIFT_PRIMES[i % 4]
            dK = 1 + (i // 4) % 2
            t0, t1 = (3, 1) if dK == 2 else (0, 0)
            if dK == 2 and any((x * x - t1 * x - t0) % p == 0 for x in range(p)):
                t0, t1 = next((a, b) for a in range(-9, 9) for b in range(-9, 9)
                              if all((x * x - b * x - a) % p for x in range(p)))
            n = rng.choice((6, 12, 20))
            N = p ** n
            m = rng.randrange(1, 5)
            xs = [[p * rng.randrange(N // p) if rng.random() < 0.8 else 0 for _ in range(dK)] for _ in range(m)]
            ns = [rng.choice((-2, -1, 1, 2)) for _ in range(m)]
            tasks = [(rng.randrange(N), rng.randrange(N), p * rng.randrange(N // p), unit(rng, p, N),
                      rng.choice((-2, -1, 1, 3)), 0) for _ in range(rng.randrange(1, 4))]
            pts, ws, u = new.mobius_transform_points_many(tasks, [(xs, ns)], p, N, t0, t1, dK, ctx=CTX)
            K, elt = _field(p, 3 * n + 10, dK, t0, t1)
            for _ in range(LIFTS):
                X1 = [elt([_lift(rng, z, N) for z in P] + [0]) for P in xs]
                U1 = K.one()
                k = 0
                for a, b, c, d, coeff, _ in tasks:
                    a1, b1, c1, d1 = (_lift(rng, z, N) for z in (a, b, c, d))
                    beta = K(b1) / K(d1)
                    for x, nP in zip(X1, ns):
                        y = (a1 * x - c1) / ((d1 - b1 * x) * p)
                        self.assertGreaterEqual((elt(pts[k] + [0]) - y).valuation(), n - 1, "case %d: y" % i)
                        U1 *= (1 - x * beta) ** (nP * coeff)
                        k += 1
                self.assertGreaterEqual((elt(u + [0]) - U1).valuation(), n, "case %d: constant" % i)
                count("transform:lifts")


class TestAccumulateLifts(unittest.TestCase):
    def test_accumulate_scaled(self):
        for i in range(120):
            rng = random.Random("alift-%d" % i)
            p = LIFT_PRIMES[i % 4]
            n = rng.choice((4, 8, 12))
            depth = n + 1
            N = p ** n
            a, c = p * rng.randrange(N // p), p * rng.randrange(N // p)
            b, d = rng.randrange(N), unit(rng, p, N)
            coeff = rng.randrange(-50, 50)
            U = matrix(ZZ, depth, depth)
            new.moebius_moment_accumulate_scaled(U, 0, 0, coeff, a, b, c, d, p, n, depth, ctx=CTX)
            R = PowerSeriesRing(QQ, "z", default_prec=depth)
            z = R.gen()
            for _ in range(4):
                a1, b1, c1, d1 = (_lift(rng, w, N) for w in (a, b, c, d))
                r = (b1 + a1 * z) / (d1 + c1 * z)
                y = R(1)
                for ii in range(n):
                    for j in range(n - ii):
                        zij = y[j] / QQ(p) ** j
                        self.assertGreaterEqual(_vq(zij, p), 0, "case %d: z not integral" % i)
                        self.assertGreaterEqual(_vq(U[ii, j] - coeff * zij, p), n - ii - j,
                                                "case %d: entry (%d, %d)" % (i, ii, j))
                    y = (y * r).add_bigoh(depth)
                count("accumulate_scaled:lifts")


class TestLinalgLifts(unittest.TestCase):
    def test_matvec_and_valuations(self):
        for i in range(200):
            rng = random.Random("llift-%d" % i)
            p = LIFT_PRIMES[i % 4]
            n = rng.choice((3, 6, 10))
            depth = n + 1 if rng.random() < 0.7 else rng.randrange(n, n + 3)  # scaled_matvec needs n <= depth
            nb = rng.randrange(1, 3)
            R = nb * depth
            U = matrix(ZZ, R, R, [rng.randrange(p ** (n + 2)) for _ in range(R * R)])
            v = matrix(ZZ, R, 1, [rng.choice((0, rng.randrange(p ** (n + 2)), p ** rng.randrange(n + 2)))
                                  for _ in range(R)])
            w = new.scaled_matvec(U, v, p, n, depth, ctx=CTX)
            vr = v.__copy__()
            val = new.filtration_valuation(vr, p, n, depth, ctx=CTX)
            wval = new.filtration_weighted_valuation(v, p, n, depth, ctx=CTX)
            for _ in range(LIFTS):
                U1 = U.__copy__()
                for r in range(R):
                    for c in range(R):
                        k = n - r % depth - c % depth
                        # entries with m + m' >= n are arbitrary; the others are known mod p^(n - m - m')
                        U1[r, c] = rng.randrange(-10 ** 9, 10 ** 9) if k <= 0 else _lift(rng, U[r, c], p ** k)
                v1 = matrix(ZZ, R, 1, [_lift(rng, v[r, 0], p ** max(n - r % depth, 0)) if n - r % depth > 0
                                       else rng.randrange(-10 ** 9, 10 ** 9) for r in range(R)])
                w1 = new.scaled_matvec(U1, v1, p, n, depth, ctx=CTX)
                for r in range(R):
                    k = n - r % depth
                    if k > 0:
                        self.assertEqual((w1[r, 0] - w[r, 0]) % p ** k, 0, "case %d: row %d" % (i, r))
                # valuations: v known mod p^(n - m) (rows with m >= n unknown)
                self.assertEqual(new.filtration_valuation(v1.__copy__(), p, n, depth, ctx=CTX), val,
                                 "case %d: filtration valuation" % i)
                self.assertEqual(new.filtration_weighted_valuation(v1, p, n, depth, ctx=CTX), wval,
                                 "case %d: weighted valuation" % i)
                count("linalg:lifts")


class TestPolynomialLifts(unittest.TestCase):
    def test_power_sums_and_moment_matrix(self):
        for i in range(100):
            rng = random.Random("plift-%d" % i)
            p = LIFT_PRIMES[i % 4]
            N = p ** rng.choice((5, 20))
            dK = 1 + i % 2
            t0, t1 = quad(rng, p) if dK == 2 else (0, 0)
            classes = [(rng.randrange(-5, 6), [[rng.randrange(N) for _ in range(dK)] for _ in range(rng.randrange(6))])
                       for _ in range(3)]
            nterms = rng.randrange(1, 12)
            S = new.power_sums_by_class(classes, nterms, N, t0, t1, dK, ctx=CTX)
            a, b, c, d = rng.randrange(N), rng.randrange(N), rng.randrange(N), unit(rng, p, N)
            Mm = new.moebius_moment_matrix(a, b, c, d, N, 6)
            for _ in range(LIFTS):
                cl1 = [(w, [[_lift(rng, y, N) for y in P] for P in pts]) for w, pts in classes]
                self.assertEqual(new.power_sums_by_class(cl1, nterms, N, t0, t1, dK, ctx=CTX), S)
                self.assertEqual(new.moebius_moment_matrix(*(_lift(rng, z, N) for z in (a, b, c, d)), N, 6), Mm)
                count("polynomial:lifts")


if __name__ == "__main__":
    unittest.main()
