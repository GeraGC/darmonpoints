"""Unit tests of the kernel contract (WP 1b2): the abstract backend, the context object and the threads, the buffers,
OKArith against Sage's quotient rings, independence of the results from the threads and the leaf size, and the
absence of module-level mutable state.
"""
import random
import types
import unittest

import sage.all  # noqa: F401
from sage.all import ZZ, PolynomialRing, Zmod, matrix

from darmonpoints import moments as old
from darmonpoints.core.config import Settings
from darmonpoints.padic import linalg
from darmonpoints.padic.kernels import accumulate, adapters, buffers, contract, edges, moebius, powersums, precision
from darmonpoints.padic.kernels.buffers import FmpzVec, flint_num_threads
from darmonpoints.padic.kernels.threads import KernelContext
from darmonpoints.tests.kernels._helpers import count, dump_counts, quad, unit


def tearDownModule():
    dump_counts("test_contract")


class TestContract(unittest.TestCase):
    def test_backend_implements_every_kernel(self):
        B = contract.backend()
        self.assertIsInstance(B, contract.KernelBackend)
        self.assertEqual(set(contract.KernelBackend.__abstractmethods__), set(contract.KernelBackend.KERNELS))
        for name in contract.KernelBackend.KERNELS:
            self.assertTrue(callable(getattr(B, name)))
        with self.assertRaises(TypeError):
            contract.KernelBackend()

    def test_backend_table_is_read_only(self):
        # review 1b2: the table of backends is not a mutable module-level registry
        self.assertIsInstance(contract._BACKENDS, types.MappingProxyType)
        with self.assertRaises(TypeError):
            contract._BACKENDS["rust"] = contract.FlintBackend
        self.assertEqual(sorted(contract._BACKENDS), ["flint"])
        self.assertIs(type(contract.backend("flint")), contract.FlintBackend)

    def test_backend_matches_modules(self):
        B = contract.backend()
        ctx = KernelContext(2)
        p, N = 5, 5 ** 12
        self.assertEqual(B.moment_matrix(1, 2, 5, 3, N, 6), moebius.moment_matrix(1, 2, 5, 3, N, 6))
        ys = FmpzVec.from_rows([[3, 4], [1, 2]], 2)
        args = (ys, [0, 2], FmpzVec.from_list([3]), [0, 1], 5, N, 3, 1, 2)
        self.assertEqual(B.power_sums(ctx, *args), powersums.power_sums(ctx, *args))
        self.assertEqual(B.power_sums(ctx, *args).tolist(),
                         adapters.power_sums_by_class([(3, [[3, 4], [1, 2]])], 5, N, 3, 1, 2)[0]
                         + adapters.power_sums_by_class([(3, [[3, 4], [1, 2]])], 5, N, 3, 1, 2)[1])

    def test_old_thread_api_is_gone(self):
        for mod in (adapters, moebius, powersums, accumulate, edges, linalg, buffers):
            self.assertFalse(hasattr(mod, "set_num_threads"), mod.__name__)
            self.assertFalse(hasattr(mod, "get_num_threads"), mod.__name__)

    def test_no_module_level_mutable_state(self):
        from darmonpoints.padic.kernels import threads
        for mod in (adapters, moebius, powersums, accumulate, edges, linalg, buffers, contract, threads, precision):
            for name, val in vars(mod).items():
                if name.startswith("__") or isinstance(val, (types.ModuleType, type, types.FunctionType,
                                                             types.BuiltinFunctionType)):
                    continue
                if name in ("__all__", "KERNELS") or callable(val):
                    continue
                self.assertIsInstance(val, (str, int, tuple, frozenset, type(None), types.MappingProxyType),
                                      "%s.%s is %r" % (mod.__name__, name, type(val)))

    def test_main_guard_is_last(self):
        # verify 1b2: a class defined after `if __name__ == "__main__": unittest.main()` is silently skipped when the
        # file is run directly (unittest.main() exits first); discover still runs it, so nothing else notices
        import ast
        import os
        here = os.path.dirname(os.path.abspath(__file__))
        files = sorted(f for f in os.listdir(here) if f.startswith("test_") and f.endswith(".py"))
        self.assertIn("test_contract.py", files)
        for fname in files:
            with open(os.path.join(here, fname)) as fh:
                body = ast.parse(fh.read(), fname).body
            guards = [k for k, node in enumerate(body) if isinstance(node, ast.If)
                      and "__main__" in ast.dump(node.test) and "__name__" in ast.dump(node.test)]
            self.assertLessEqual(len(guards), 1, fname)
            if guards:
                self.assertEqual(guards[0], len(body) - 1, "%s: statements after the __main__ guard" % fname)
            count("layout:main-guard")


class TestThreads(unittest.TestCase):
    def test_context(self):
        self.assertEqual(KernelContext.from_settings(Settings(threads=1)).threads, 1)
        self.assertEqual(KernelContext.from_env({"DARMONPOINTS_NUM_THREADS": "2"}).threads, 2)
        cores = KernelContext.available_cores()
        self.assertEqual(KernelContext.from_settings(Settings(threads=cores + 5)).threads, cores)
        self.assertEqual(KernelContext.from_settings(Settings()).threads, cores)
        for bad in (0, -1, 1.5, "2", True, None):
            with self.assertRaises(ValueError):
                KernelContext(bad)
        self.assertEqual(KernelContext(ZZ(3)).threads, 3)

    def test_flint_threads_unchanged_and_results_independent(self):
        rng = random.Random(7)
        before = flint_num_threads()
        p, n, depth = 7, 30, 31
        N = p ** n
        prods = [(p * rng.randrange(N), rng.randrange(N), p * rng.randrange(N), unit(rng, p, N),
                  [(0, depth * rng.randrange(3), rng.randrange(-99, 99))]) for _ in range(40)]
        U = matrix(ZZ, depth, 3 * depth)
        adapters.moebius_moment_accumulate_scaled_many(U, prods, p, n, depth, ctx=KernelContext(1))
        for t in (2, 3, 5, 8):
            V = matrix(ZZ, depth, 3 * depth)
            adapters.moebius_moment_accumulate_scaled_many(V, prods, p, n, depth, ctx=KernelContext(t))
            self.assertEqual(U, V)
            self.assertEqual(flint_num_threads(), before)
            count("threads:accumulate")
        dK, (t0, t1) = 2, quad(rng, p)
        probs = [[(w, [[rng.randrange(N), rng.randrange(N)] for _ in range(rng.randrange(80))]) for w in (1, -2, 5)]
                 for _ in range(4)]
        ref = adapters.power_sums_many(probs, 25, N, t0, t1, dK, 32, ctx=KernelContext(1))
        for t in (1, 2, 7):
            for leaf in (1, 2, 5, 32, 1000):
                self.assertEqual(adapters.power_sums_many(probs, 25, N, t0, t1, dK, leaf, ctx=KernelContext(t)), ref)
                count("threads:power_sums")
        self.assertEqual(flint_num_threads(), before)


class TestAccumulateUnaligned(unittest.TestCase):
    def test_unaligned_blocks_threads(self):
        # targets at column offsets that are not multiples of depth overlap two column blocks: with threads the old
        # kernel's per-block locks raced on the shared entries; the new kernel locks whole rows then
        rng = random.Random(11)
        p, n, depth = 5, 20, 21
        N = p ** n
        for trial in range(20):
            prods = [(p * rng.randrange(N), rng.randrange(N), p * rng.randrange(N), unit(rng, p, N),
                      [(rng.randrange(0, 3), rng.randrange(0, 2 * depth + 1), rng.randrange(-99, 99))
                       for _ in range(3)]) for _ in range(60)]
            U1 = matrix(ZZ, depth + 2, 3 * depth)
            old.set_num_threads(1)
            old.moebius_moment_accumulate_scaled_many(U1, prods, p, n, depth)
            old.set_num_threads(None)
            for t in (1, 4, 8):
                U2 = matrix(ZZ, depth + 2, 3 * depth)
                adapters.moebius_moment_accumulate_scaled_many(U2, prods, p, n, depth, ctx=KernelContext(t))
                self.assertEqual(U1, U2)
                count("accumulate:unaligned")

    def test_aligned_rows_unaligned_columns(self):
        # review 1b2: the lock mode must follow the column offsets alone. Rows at multiples of depth and columns at
        # unaligned offsets in two different column blocks (depth - 3 and depth + 1) that overlap: with per-block locks
        # (the mode for aligned columns) two threads add to the same entries
        rng = random.Random(12)
        p, n, depth = 5, 20, 21
        N = p ** n
        for trial in range(10):
            prods = [(p * rng.randrange(N), rng.randrange(N), p * rng.randrange(N), unit(rng, p, N),
                      [(depth * rng.randrange(0, 2), rng.choice((depth - 3, depth + 1)), rng.randrange(-99, 99))
                       for _ in range(4)]) for _ in range(200)]
            U1 = matrix(ZZ, 2 * depth, 3 * depth)
            old.set_num_threads(1)
            old.moebius_moment_accumulate_scaled_many(U1, prods, p, n, depth)
            old.set_num_threads(None)
            for t in (1, 4, 8):
                U2 = matrix(ZZ, 2 * depth, 3 * depth)
                adapters.moebius_moment_accumulate_scaled_many(U2, prods, p, n, depth, ctx=KernelContext(t))
                self.assertEqual(U1, U2, "trial %d, %d threads" % (trial, t))
                count("accumulate:aligned-rows")


class TestOKArith(unittest.TestCase):
    def test_against_quotient_ring(self):
        for i in range(300):
            rng = random.Random("ok-%d" % i)
            p = (2, 3, 5, 7, 11)[i % 5]
            N = p ** rng.choice((1, 5, 30))
            dK = 1 + i % 2
            t0, t1 = quad(rng, p)
            O = moebius.OKArith(N, t0, t1, dK)
            if dK == 2:
                R = PolynomialRing(Zmod(N), "g")
                S = R.quotient(R.gen() ** 2 - t1 * R.gen() - t0)
                el = lambda c: S(c[0]) + S(c[1]) * S.gen()  # noqa: E731
                co = lambda s: [ZZ(x) for x in s.lift().padded_list(2)]  # noqa: E731
            else:
                el = lambda c: Zmod(N)(c[0])  # noqa: E731
                co = lambda s: [ZZ(s)]  # noqa: E731
            a = [rng.randrange(-N, 2 * N) for _ in range(dK)]
            b = [rng.randrange(-N, 2 * N) for _ in range(dK)]
            self.assertEqual(O.mul(a, b), co(el(a) * el(b)))
            e = rng.randrange(0, 50)
            self.assertEqual(O.pow(a, e), co(el(a) ** e))
            nrm = O.norm(a)
            self.assertEqual(O.mul(a, O.conj(a)), [nrm] + [0] * (dK - 1))
            if ZZ(nrm).gcd(N) == 1:
                ai = O.inv(a)
                self.assertEqual(O.mul(a, ai), [1] + [0] * (dK - 1))
                self.assertEqual(O.pow(a, -3), O.pow(ai, 3))
            else:
                with self.assertRaises(ZeroDivisionError):
                    O.inv(a)
            count("okarith")


class TestBuffers(unittest.TestCase):
    def test_roundtrip(self):
        rng = random.Random(3)
        for _ in range(200):
            xs = [rng.randrange(-2 ** 3000, 2 ** 3000) for _ in range(rng.randrange(0, 50))]
            v = FmpzVec.from_list(xs)
            self.assertEqual(v.tolist(), xs)
            self.assertTrue(all(type(x) is type(ZZ(1)) for x in v.tolist()))
            self.assertEqual(v.copy(), v)
            import pickle
            self.assertEqual(pickle.loads(pickle.dumps(v)), v)
            count("buffers")
        with self.assertRaises(IndexError):
            FmpzVec(3)[3]
        with self.assertRaises(ValueError):
            FmpzVec(3).rows(2)
        with self.assertRaises(ValueError):
            FmpzVec(-1)


class TestErrors(unittest.TestCase):
    def test_inconsistent_buffers(self):
        ctx = KernelContext(1)
        with self.assertRaises(ValueError):
            moebius.transform_points(ctx, FmpzVec(3), [1], [0], FmpzVec(2), [1], [0, 1], 5, 125, 0, 0, 1)
        with self.assertRaises(IndexError):
            moebius.transform_points(ctx, FmpzVec.from_list([1, 0, 5, 1]), [1], [1], FmpzVec(2), [1], [0, 1],
                                     5, 125, 0, 0, 1)
        with self.assertRaises(ValueError):
            moebius.transform_points(ctx, FmpzVec(0), [], [], FmpzVec(2), [1], [0, 2], 5, 125, 0, 0, 1)
        with self.assertRaises(NotImplementedError):
            powersums.power_sums(ctx, FmpzVec(0), [0], FmpzVec(0), [0], 3, 125, 0, 0, 3)
        with self.assertRaises(ValueError):
            powersums.power_sums(ctx, FmpzVec(2), [0, 2], FmpzVec(1), [0, 1], 3, 125, 0, 0, 1)
        with self.assertRaises(ValueError):
            edges.edge_data(ctx, FmpzVec(5), FmpzVec(2), [1], 5, 10, 3, 0, 0, 1)
        # n > depth: the old kernel corrupted memory; the new one refuses before touching U
        U = matrix(ZZ, 4, 4)
        with self.assertRaises(ValueError):
            accumulate.accumulate_scaled(ctx, U, FmpzVec.from_list([5, 1, 5, 1]), [0, 1], [0], [0],
                                         FmpzVec.from_list([1]), 5, 6, 4)
        self.assertEqual(U, 0)
        with self.assertRaises(ValueError):
            linalg.reduce_scaled_matrix(ctx, U, 5, 3, 0)
        with self.assertRaises(ValueError):
            linalg.filtration_valuation(ctx, matrix(ZZ, 2, 1, [1, 2]), 5, 3, 0)
        count("errors", 11)

    def test_old_unsafe_case_documented(self):
        # the old kernel with n <= depth agrees (sanity check of the guard's boundary)
        U1, U2 = matrix(ZZ, 4, 4), matrix(ZZ, 4, 4)
        old.moebius_moment_accumulate_scaled_many(U1, [(5, 1, 5, 1, [(0, 0, 1)])], 5, 4, 4)
        adapters.moebius_moment_accumulate_scaled_many(U2, [(5, 1, 5, 1, [(0, 0, 1)])], 5, 4, 4,
                                                       ctx=KernelContext(1))
        self.assertEqual(U1, U2)


class TestDeferredOKArith(unittest.TestCase):
    # review 1b2: the MAP "rewrite" requirement on _OKArith (ramified and general degree) is deferred (README
    # "Deferred"). These tests pin what 1b2 ships: degree 1 and 2 only, and edge_data on ramified or split orders
    # returns the old values without raising (its valuations assume p inert).
    def test_degree_above_two_is_refused(self):
        ctx = KernelContext(1)
        p, N = 5, 5 ** 10
        mat = FmpzVec.from_list([5, 1, 5, 2])
        xs = FmpzVec.from_list([3, 4])
        for dK in (0, 3, 4):
            calls = {
                "OKArith": lambda: moebius.OKArith(N, 2, 1, dK),
                "transform_points": lambda: moebius.transform_points(ctx, mat, [1], [0], xs, [1], [0, 1], p, N, 2, 1,
                                                                     dK, True),
                "transform_merge": lambda: moebius.transform_merge(ctx, mat, [1], [0], xs, [1], [0, 1], p, N, 2, 1,
                                                                   dK),
                "power_sums": lambda: powersums.power_sums(ctx, xs, [0, 1], FmpzVec.from_list([3]), [0, 1], 5, N, 2,
                                                           1, dK),
                "edge_data": lambda: edges.edge_data(ctx, mat, xs, [1], p, 10, 6, 2, 1, dK),
            }
            for name, call in calls.items():
                with self.assertRaises(NotImplementedError, msg="%s dK=%d" % (name, dK)):
                    call()
                count("deferred:degree")

    def test_edge_data_non_inert_orders_as_old(self):
        rng = random.Random(13)
        for p, (t0, t1) in ((5, (5, 0)), (5, (1, 0)), (3, (3, 3)), (2, (2, 0)), (7, (2, 1))):
            W, n = 12, 8
            M = p ** W
            for trial in range(20):
                pts = [[rng.randrange(M), rng.randrange(M)] for _ in range(4)]
                ns = [rng.randrange(-3, 4) for _ in range(4)]
                eds = [(p * rng.randrange(M), 1 + p * rng.randrange(M), p * rng.randrange(M), p * rng.randrange(M))
                       for _ in range(3)]
                ref = old.edge_data_many(eds, pts, ns, p, W, n, t0, t1, 2)
                self.assertEqual(adapters.edge_data_many(eds, pts, ns, p, W, n, t0, t1, 2, ctx=KernelContext(2)), ref)
                count("deferred:edges-non-inert")


if __name__ == "__main__":
    unittest.main()
