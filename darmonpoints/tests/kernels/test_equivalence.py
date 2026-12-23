"""Bit-for-bit equivalence of the new kernels (through the adapters: old signatures) with the old darmonpoints.moments,
on seeded random inputs: p in 2, 3, 5, 7, 11 (2 and 3 explicit), p-adic precision N in {20, 100, 700}, up to 2000
points, degree 1 and 2, valid and invalid inputs (the same exception type and message), old and new run with different
thread counts. KERNELS_CASES cases per kernel (default 1000).

Every comparison is strict (``_helpers.same``: containers, Integer vs int, values), and for the kernels that modify a
matrix in place the matrix after the call is compared too (also when the call raises: it must be unchanged).
"""
import unittest

import sage.all  # noqa: F401
from sage.all import ZZ, matrix

from darmonpoints import moments as old
from darmonpoints.padic.kernels import adapters as new
from darmonpoints.padic.kernels.threads import KernelContext
from darmonpoints.tests.kernels._helpers import (
    CASES,
    count,
    dump_counts,
    outcome,
    prime_prec,
    quad,
    rng_for,
    same,
    same_outcome,
    unit,
    zmat,
)

OLD_THREADS = (1, 4)
NEW_THREADS = (1, 3, 8)


def tearDownModule():
    old.set_num_threads(None)
    dump_counts("test_equivalence")


def _threads(rng):
    old.set_num_threads(rng.choice(OLD_THREADS))
    return KernelContext(rng.choice(NEW_THREADS))


class _Base(unittest.TestCase):
    def check(self, name, i, o1, o2, extra=True):
        count(name)
        if o1[0] == "exc":
            count(name + ":raises")
        if not (same_outcome(o1, o2) and extra):
            self.fail("%s case %d: old %r, new %r" % (name, i, str(o1)[:300], str(o2)[:300]))


class TestMoments(_Base):
    def test_moment_matrix(self):
        for i in range(CASES):
            rng = rng_for("mm", i)
            p, prec = prime_prec(rng, i, big=0.01)
            N = p ** prec if rng.random() < 0.9 else rng.randrange(2, 10 ** 30)
            depth = rng.randrange(0, 4) if rng.random() < 0.1 else rng.randrange(1, 60 if prec < 700 else 25)
            if prec == 700 and i % 500 == 0:
                depth = prec + 1
            a, b, c = (rng.randrange(-N, 2 * N) for _ in range(3))
            d = unit(rng, p, N) if rng.random() < 0.96 else p * rng.randrange(N)
            if N % p and rng.random() < 0.05:
                d = rng.randrange(N)
            args = (a, b, c, d, N, depth)
            self.check("moment_matrix", i, outcome(old.moebius_moment_matrix, *args),
                       outcome(new.moebius_moment_matrix, *args))

    def test_accumulate_unscaled(self):
        for i in range(CASES):
            rng = rng_for("acc", i)
            p, prec = prime_prec(rng, i, big=0.01)
            n = prec if rng.random() < 0.5 else rng.randrange(1, prec + 1)
            depth = min(n + 1, 40) if rng.random() < 0.7 else rng.randrange(1, 40)
            nb = rng.randrange(1, 4)
            U0 = zmat(rng, nb * depth + rng.randrange(0, 3), nb * depth, p ** 5)
            r0 = rng.randrange(0, U0.nrows() - depth + 1)
            c0 = rng.randrange(0, U0.ncols() - depth + 1)
            if rng.random() < 0.05:
                r0, c0 = rng.choice(((-1, c0), (r0, U0.ncols() - depth + 1)))  # IndexError
            N = p ** n
            a, b, c = (rng.randrange(-N, N) for _ in range(3))
            d = unit(rng, p, N) if rng.random() < 0.97 else p * rng.randrange(N)
            coeff = rng.randrange(-10 ** 6, 10 ** 6)
            U1, U2 = U0.__copy__(), U0.__copy__()
            o1 = outcome(old.moebius_moment_accumulate, U1, r0, c0, coeff, a, b, c, d, p, n, depth)
            o2 = outcome(new.moebius_moment_accumulate, U2, r0, c0, coeff, a, b, c, d, p, n, depth)
            self.check("accumulate", i, o1, o2, U1 == U2)

    def test_accumulate_scaled_many(self):
        for i in range(CASES):
            rng = rng_for("accs", i)
            p, prec = prime_prec(rng, i, big=0.01)
            n = prec if rng.random() < 0.5 else rng.randrange(1, prec + 1)
            depth = n + 1 if rng.random() < 0.8 else n + rng.randrange(0, 4)
            if prec == 700:
                nprods, nb = 1, 1
            else:
                nprods, nb = rng.randrange(0, 12), rng.randrange(1, 4)
            nrows = nb * depth + rng.randrange(0, 3)
            U0 = zmat(rng, nrows, nb * depth, p ** 3) if rng.random() < 0.7 else matrix(ZZ, nrows, nb * depth)
            N = p ** n
            prods = []
            for _ in range(nprods):
                a, c = p * rng.randrange(N), p * rng.randrange(N)
                b, d = rng.randrange(-N, N), unit(rng, p, N)
                roll = rng.random()
                if roll < 0.005:
                    a += 1  # det not divisible by p: ValueError
                elif roll < 0.008:
                    d = p * rng.randrange(N)  # ZeroDivisionError
                targets = []
                for _ in range(rng.randrange(1, 4)):
                    r0 = rng.randrange(0, nrows - depth + 1)
                    c0 = depth * rng.randrange(0, nb)
                    if rng.random() < 0.003:
                        c0 = nb * depth  # IndexError
                    targets.append((r0, c0, rng.randrange(-10 ** 9, 10 ** 9)))
                prods.append((a, b, c, d, targets))
            ctx = _threads(rng)
            U1, U2 = U0.__copy__(), U0.__copy__()
            o1 = outcome(old.moebius_moment_accumulate_scaled_many, U1, prods, p, n, depth)
            o2 = outcome(new.moebius_moment_accumulate_scaled_many, U2, prods, p, n, depth, ctx=ctx)
            self.check("accumulate_scaled_many", i, o1, o2, U1 == U2)
            if o1[0] == "exc":
                self.assertEqual(U1, U0)
            if nprods and o1[0] == "ok" and i % 10 == 0:
                # the single-product wrapper
                a, b, c, d, targets = prods[0]
                r0, c0, coeff = targets[0]
                V1, V2 = U0.__copy__(), U0.__copy__()
                o1 = outcome(old.moebius_moment_accumulate_scaled, V1, r0, c0, coeff, a, b, c, d, p, n, depth)
                o2 = outcome(new.moebius_moment_accumulate_scaled, V2, r0, c0, coeff, a, b, c, d, p, n, depth,
                             ctx=ctx)
                self.check("accumulate_scaled", i, o1, o2, V1 == V2)


class TestLinalg(_Base):
    def _scaled(self, rng, i):
        p, prec = prime_prec(rng, i, big=0.01)
        n = rng.randrange(0, prec + 1) if rng.random() < 0.3 else prec
        depth = n + 1 if rng.random() < 0.7 else rng.randrange(1, n + 3)
        if prec == 700:
            nb, nbc = 1, 1
        else:
            nb, nbc = rng.randrange(1, 4), rng.randrange(1, 4)
        depth = min(depth, 120 if prec < 700 else 701)
        return p, n, depth, nb, nbc

    def test_reduce_and_matvec(self):
        for i in range(CASES):
            rng = rng_for("lin", i)
            p, n, depth, nb, nbc = self._scaled(rng, i)
            U0 = zmat(rng, nb * depth, nbc * depth, p ** (n + 3) + 1)
            v = zmat(rng, nbc * depth, 1, p ** (n + 3) + 1)
            ctx = _threads(rng)
            if n > depth and rng.random() < 0.1:
                # the old kernel reads past the matrix (segfault); the new one refuses
                with self.assertRaises(ValueError):
                    new.scaled_matvec(U0, v, p, n, depth, ctx=ctx)
                count("scaled_matvec:refused_n_gt_depth")
            dm = max(depth, n)
            Um = U0 if dm == depth else zmat(rng, nb * dm, nbc * dm, p ** (n + 3) + 1)
            vm = v if dm == depth else zmat(rng, nbc * dm, 1, p ** (n + 3) + 1)
            self.check("scaled_matvec", i, outcome(old.scaled_matvec, Um, vm, p, n, dm),
                       outcome(new.scaled_matvec, Um, vm, p, n, dm, ctx=ctx))
            if rng.random() < 0.05:  # incompatible dimensions
                w = zmat(rng, nbc * dm + 1, 1, 5)
                self.check("scaled_matvec", i, outcome(old.scaled_matvec, Um, w, p, n, dm),
                           outcome(new.scaled_matvec, Um, w, p, n, dm, ctx=ctx))
            U1, U2 = U0.__copy__(), U0.__copy__()
            m = n if rng.random() < 0.5 else rng.randrange(-1, n + 1)
            o1 = outcome(old.reduce_scaled_matrix, U1, p, m, depth)
            o2 = outcome(new.reduce_scaled_matrix, U2, p, m, depth, ctx=ctx)
            self.check("reduce_scaled_matrix", i, o1, o2, U1 == U2)

    def test_valuations(self):
        for i in range(CASES):
            rng = rng_for("val", i)
            p, n, depth, nb, nbc = self._scaled(rng, i)
            rows = nb * depth
            # entries with many factors of p, zeros, and values that vanish modulo their filtration
            ent = []
            for r in range(rows):
                x = rng.choice((0, rng.randrange(-p ** (n + 2), p ** (n + 2)),
                                p ** rng.randrange(0, n + 3) * rng.randrange(-p ** 3, p ** 3)))
                ent.append(x)
            v0 = matrix(ZZ, rows, 1, ent)
            ctx = _threads(rng)
            m = n if rng.random() < 0.8 else rng.randrange(-1, n + 1)
            v1, v2 = v0.__copy__(), v0.__copy__()
            o1 = outcome(old.filtration_valuation, v1, p, m, depth)
            o2 = outcome(new.filtration_valuation, v2, p, m, depth, ctx=ctx)
            self.check("filtration_valuation", i, o1, o2, v1 == v2)
            o1 = outcome(old.filtration_weighted_valuation, v0, p, m, depth)
            o2 = outcome(new.filtration_weighted_valuation, v0, p, m, depth, ctx=ctx)
            self.check("filtration_weighted_valuation", i, o1, o2)
            if rng.random() < 0.02:
                w = zmat(rng, rows, 2, 5)
                self.check("filtration_valuation", i, outcome(old.filtration_valuation, w, p, m, depth),
                           outcome(new.filtration_valuation, w, p, m, depth, ctx=ctx))

    def test_small_inplace(self):
        for i in range(CASES):
            rng = rng_for("small", i)
            p, prec = prime_prec(rng, i, big=0.01)
            r, c = rng.randrange(0, 30), rng.randrange(0, 30)
            q = rng.choice((1, -1, p, p ** rng.randrange(1, prec), rng.randrange(1, 10 ** 6)))
            A0 = zmat(rng, r, c, p ** prec) * q
            A1, A2 = A0.__copy__(), A0.__copy__()
            self.check("divexact_inplace", i, outcome(old.divexact_inplace, A1, q),
                       outcome(new.divexact_inplace, A2, q), A1 == A2)
            B = zmat(rng, r, c, p ** prec) if rng.random() < 0.95 else zmat(rng, r + 1, c, 5)
            k = rng.randrange(-p ** prec, p ** prec)
            A1, A2 = A0.__copy__(), A0.__copy__()
            self.check("matrix_axpy", i, outcome(old.matrix_axpy, A1, k, B), outcome(new.matrix_axpy, A2, k, B),
                       A1 == A2)
            depth = rng.randrange(1, 12)
            n = rng.randrange(-1, depth + 3)
            U0 = zmat(rng, depth + rng.randrange(0, 5), depth + rng.randrange(0, 5), 100)
            S = zmat(rng, depth + rng.randrange(0, 2), depth + rng.randrange(0, 2), p ** prec)
            r0, c0 = rng.randrange(0, U0.nrows() - depth + 1), rng.randrange(0, U0.ncols() - depth + 1)
            roll = rng.random()
            if roll < 0.05:
                S = zmat(rng, depth - 1, depth, 5)  # IndexError: S too small
            elif roll < 0.1:
                r0 = rng.choice((-1, U0.nrows() - depth + 1))  # IndexError: block out of range
            U1, U2 = U0.__copy__(), U0.__copy__()
            self.check("add_block_scaled", i, outcome(old.add_block_scaled, U1, r0, c0, k, S, n, depth),
                       outcome(new.add_block_scaled, U2, r0, c0, k, S, n, depth), U1 == U2)


def _divisors_and_tasks(rng, i, merge=False):
    p, prec = prime_prec(rng, i, big=0.03)
    N = p ** prec
    dK = 1 + (i // 5) % 2
    t0, t1 = quad(rng, p) if dK == 2 else (rng.randrange(-5, 5), rng.randrange(-5, 5))
    total = rng.choice((0, 1, 5, 40, 300, 2000)) if prec < 700 else rng.choice((1, 5, 40, 200))
    ndiv = rng.randrange(1, 5)
    sizes = [rng.randrange(0, total + 1) for _ in range(ndiv - 1)]
    sizes = sorted(sizes)
    sizes = [b - a for a, b in zip([0] + sizes, sizes + [total])]
    divisors = []
    for m in sizes:
        xs = []
        for _ in range(m):
            if rng.random() < 0.9995:
                P = [p * rng.randrange(N // p) for _ in range(dK)]
            else:
                P = [rng.randrange(N) for _ in range(dK)]  # some points outside p O: maybe not in the max ideal
            if dK == 1 and rng.random() < 0.05:
                P = P + [rng.randrange(N)]  # an extra coordinate is ignored when dK = 1
            xs.append(P)
        ns = [rng.randrange(-5, 6) for _ in range(m)]
        divisors.append((xs, ns))
    ntasks = rng.randrange(0, 30) if total <= 300 else rng.randrange(0, 4)
    tasks = []
    for _ in range(ntasks):
        a, b = rng.randrange(-N, 2 * N), rng.randrange(-N, 2 * N)
        c = p * rng.randrange(N)
        d = 1 + p * rng.randrange(N) if rng.random() < 0.5 else unit(rng, p, N)
        tasks.append((a, b, c, d, rng.choice((-3, -2, -1, 1, 1, 2, 3)), rng.randrange(ndiv)))
    if tasks and rng.random() < 0.06:
        k = rng.randrange(len(tasks))
        a, b, c, d, cf, j = tasks[k]
        if rng.random() < 0.5:
            tasks[k] = (a, b, c + 1, d, cf, j)  # not in the maximal ideal: ValueError
        else:
            tasks[k] = (a, b, c, p * rng.randrange(N), cf, j)  # d not a unit: ZeroDivisionError
    if merge and tasks:
        # repeated tasks and cancelling coefficients, so that points merge and weights vanish
        for _ in range(rng.randrange(0, len(tasks) + 1)):
            a, b, c, d, k, j = rng.choice(tasks)
            tasks.append((a, b, c, d, rng.choice((k, -k, 2 * k)), j))
        rng.shuffle(tasks)
    return p, N, dK, t0, t1, divisors, tasks


class TestMoebius(_Base):
    def test_transform_points_many(self):
        for i in range(CASES):
            rng = rng_for("tpm", i)
            p, N, dK, t0, t1, divisors, tasks = _divisors_and_tasks(rng, i)
            wc = rng.random() < 0.6
            ctx = _threads(rng)
            o1 = outcome(old.mobius_transform_points_many, tasks, divisors, p, N, t0, t1, dK, with_constant=wc)
            o2 = outcome(new.mobius_transform_points_many, tasks, divisors, p, N, t0, t1, dK, with_constant=wc,
                         ctx=ctx)
            self.check("mobius_transform_points_many", i, o1, o2)
            count("mobius_transform_points_many:points", sum(len(divisors[t[5]][0]) for t in tasks))

    def test_transform_points_single(self):
        for i in range(CASES):
            rng = rng_for("tp1", i)
            p, N, dK, t0, t1, divisors, tasks = _divisors_and_tasks(rng, i)
            xs, ns = divisors[0]
            if tasks:
                a, b, c, d, k, _ = tasks[0]
            else:
                a, b, c, d, k = 1, 0, p, 1, 1
            o1 = outcome(old.mobius_transform_points, a, b, c, d, xs, ns, k, p, N, t0, t1, dK)
            o2 = outcome(new.mobius_transform_points, a, b, c, d, xs, ns, k, p, N, t0, t1, dK,
                         ctx=_threads(rng))
            self.check("mobius_transform_points", i, o1, o2)

    def test_transform_merge_many(self):
        for i in range(CASES):
            rng = rng_for("tmm", i)
            p, N, dK, t0, t1, divisors, tasks = _divisors_and_tasks(rng, i, merge=True)
            if rng.random() < 0.02 and tasks and divisors[0][0]:
                tasks[0] = tasks[0][:4] + (2 ** 40,) + tasks[0][5:]
                divisors[0][1][0] = 2 ** 30  # OverflowError (both, before any work)
            ctx = _threads(rng)
            o1 = outcome(old.mobius_transform_merge_many, tasks, divisors, p, N, t0, t1, dK)
            o2 = outcome(new.mobius_transform_merge_many, tasks, divisors, p, N, t0, t1, dK, ctx=ctx)
            self.check("mobius_transform_merge_many", i, o1, o2)

    def test_transform_second_coordinate_not_divisible(self):
        # dK = 2: y_0 divisible by p but not y_1 (targeted: rare in random data); both kernels must raise
        for i in range(200):
            rng = rng_for("tp2", i)
            p = (2, 3, 5, 7, 11)[i % 5]
            N = p ** rng.choice((20, 100))
            xs = [[p * rng.randrange(N // p), p * rng.randrange(N // p)] for _ in range(3)]
            k = rng.randrange(3)
            xs[k][1] = unit(rng, p, N)
            tasks = [(1 + p * rng.randrange(N), 0, 0, 1, rng.choice((1, -2)), 0)]
            t0, t1 = quad(rng, p)
            for f_old, f_new in ((old.mobius_transform_points_many, new.mobius_transform_points_many),
                                 (old.mobius_transform_merge_many, new.mobius_transform_merge_many)):
                o1 = outcome(f_old, tasks, [(xs, [1, -1, 2])], p, N, t0, t1, 2)
                o2 = outcome(f_new, tasks, [(xs, [1, -1, 2])], p, N, t0, t1, 2, ctx=KernelContext(2))
                self.assertEqual(o1[:2], ("exc", "ValueError"))
                self.check("mobius_transform:second_coordinate", i, o1, o2)

    def test_merge_equal_first_coordinates(self):
        # points that differ only in their second coordinate must not be merged (targeted: rare in random data)
        for i in range(200):
            rng = rng_for("tmm2", i)
            p = (2, 3, 5, 7, 11)[i % 5]
            N = p ** 20
            y0 = p * rng.randrange(N // p)
            xs = [[y0, p * rng.randrange(N // p)] for _ in range(4)] + [[y0, 0]]
            divisors = [(xs, [1, -1, 2, 1, -3])]
            tasks = [(1, 0, 0, 1, 1, 0), (1, 0, 0, 1, 2, 0)]  # identity: y = x / p
            xs2 = [[p * x for x in P] for P in xs]
            divisors = [(xs2, [1, -1, 2, 1, -3])]
            o1 = outcome(old.mobius_transform_merge_many, tasks, divisors, p, N, 3, 1, 2)
            o2 = outcome(new.mobius_transform_merge_many, tasks, divisors, p, N, 3, 1, 2, ctx=KernelContext(2))
            self.check("mobius_transform_merge_many:equal_y0", i, o1, o2)
            self.assertEqual(sum(len(pts) for w, pts in o2[1][0]), 5)


class TestPowerSums(_Base):
    def test_power_sums_many(self):
        for i in range(CASES):
            rng = rng_for("ps", i)
            p, prec = prime_prec(rng, i, big=0.03)
            N = p ** prec if rng.random() < 0.95 else rng.randrange(2, 10 ** 40)
            dK = 1 + (i // 5) % 2
            t0, t1 = quad(rng, p) if dK == 2 else (0, 0)
            total = rng.choice((0, 1, 3, 30, 200, 2000)) if prec < 700 else rng.choice((1, 10, 200))
            problems = []
            for _ in range(rng.randrange(0, 5)):
                classes = []
                for _ in range(rng.randrange(0, 6)):
                    m = rng.randrange(0, max(1, total // 4) + 1)
                    pts = [tuple(rng.randrange(N) for _ in range(dK)) if rng.random() < 0.5
                           else [rng.randrange(N) for _ in range(dK)] for _ in range(m)]
                    classes.append((rng.choice((-3, -1, 1, 2, 5, 0, rng.randrange(-10 ** 6, 10 ** 6))), pts))
                problems.append(classes)
            n = rng.choice((0, 1, 2, rng.randrange(3, 40), rng.randrange(40, 200 if prec < 700 else 60)))
            B = rng.choice((1, 2, 3, 8, 32, 100))
            ctx = _threads(rng)
            o1 = outcome(old.power_sums_many, problems, n, N, t0, t1, dK, B)
            o2 = outcome(new.power_sums_many, problems, n, N, t0, t1, dK, B, ctx=ctx)
            self.check("power_sums_many", i, o1, o2)
            count("power_sums_many:points", sum(len(pts) for prob in problems for _, pts in prob))
            if problems and i % 5 == 0:
                o1 = outcome(old.power_sums_by_class, problems[0], n, N, t0, t1, dK, B)
                o2 = outcome(new.power_sums_by_class, problems[0], n, N, t0, t1, dK, B, ctx=ctx)
                self.check("power_sums_by_class", i, o1, o2)


class TestEdges(_Base):
    def test_edge_data_many(self):
        for i in range(CASES):
            rng = rng_for("edge", i)
            p, W = prime_prec(rng, i, big=0.03)
            dK = 1 + (i // 5) % 2
            t0, t1 = quad(rng, p) if dK == 2 else (rng.randrange(-5, 5), rng.randrange(-5, 5))
            M = p ** W
            npts = rng.choice((0, 1, 3, 10, 60)) if W < 700 else rng.choice((1, 5))
            v = rng.randrange(0, max(1, W // 4) + 1)
            n = rng.choice((W - 2 * v - 1, W - 2 * v, W - 2 * v + 1, rng.randrange(1, W)))  # the boundary
            n = max(1, min(n, W - 1))
            pts = []
            for _ in range(npts):
                kind = rng.random()
                if kind < 0.6:
                    P = [rng.randrange(M) for _ in range(dK)]
                elif kind < 0.9:
                    P = [p ** v * unit(rng, p, M)] + [p ** v * rng.randrange(M) for _ in range(dK - 1)]
                else:
                    P = [rng.randrange(M) for _ in range(dK)]
                    P[0] = 0
                pts.append(P)
            ns = [rng.randrange(-4, 5) for _ in range(npts)]
            edges = []
            for _ in range(rng.randrange(0, 8)):
                kind = rng.random()
                if kind < 0.5:  # a P + b a unit, c P + d in the maximal ideal
                    e = (p * rng.randrange(M), 1 + p * rng.randrange(M), p * rng.randrange(M), p * rng.randrange(M))
                elif kind < 0.75:  # a P + b = P (valuation v), c P + d of valuation > v
                    e = (1, 0, p ** (v + 1) * rng.randrange(M), p ** (v + 1) * rng.randrange(M))
                elif kind < 0.82:  # d = 0: at a zero point both a P + b and c P + d vanish mod p^W
                    e = (1, 0, rng.randrange(M), 0)
                else:
                    e = tuple(rng.randrange(-M, 2 * M) for _ in range(4))
                edges.append(e)
            ctx = _threads(rng)
            o1 = outcome(old.edge_data_many, edges, pts, ns, p, W, n, t0, t1, dK)
            o2 = outcome(new.edge_data_many, edges, pts, ns, p, W, n, t0, t1, dK, ctx=ctx)
            self.check("edge_data_many", i, o1, o2)
            if o1[0] == "ok":
                for r in o1[1]:
                    count("edge_data_many:status_%s" % ("subdivide" if r is None else "fallback" if r is False
                                                        else "ok"))


if __name__ == "__main__":
    unittest.main()
