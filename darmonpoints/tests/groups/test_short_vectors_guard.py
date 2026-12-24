"""WP 2a4 (e): ``groups.kleinian.basis.short_vectors`` and the PARI crash on degenerate forms (binding correction C12).

The form (exactly the decimal strings PARI would receive) is tested for positive definiteness by exact LDL^T pivots over
QQ. All pivots positive: ``qfminim`` in-process, as before. Otherwise: ``qfminim`` in a forked child, whose result is
returned (``[]`` if the child raises or is killed by a signal). So no result changes. The OLD ``kleinian._short_vectors``
is only ever run in a subprocess here (it can crash the process)."""
import os
import random
import tempfile
import unittest

import gmpy2
import sage.all  # noqa: F401
from gmpy2 import mpfr
from sage.all import ZZ

from darmonpoints.groups.kleinian import basis as NB

from ._h2 import count, dump_counts
from ._sv_helpers import old_short_vectors

SEED = 20261224
BITS = 100


def tearDownModule():
    dump_counts("test_short_vectors_guard")


def mp(rows):
    return [[mpfr(x) for x in row] for row in rows]


class Spy:
    """Stands for ``sage.libs.pari.pari``: records the pid of every ``qfminim`` call, then delegates."""

    def __init__(self, real, path):
        self.real, self.path = real, path

    def __call__(self, *a, **k):
        return self.real(*a, **k)

    def __getattr__(self, name):
        attr = getattr(self.real, name)
        if name == "qfminim":
            def spy(*a, **k):
                with open(self.path, "a") as f:
                    f.write("%d\n" % os.getpid())
                return attr(*a, **k)
            return spy
        return attr


def pids_of_calls(fn):
    import sage.libs.pari as P

    fd, path = tempfile.mkstemp()
    os.close(fd)
    real = P.pari
    P.pari = Spy(real, path)
    try:
        res = fn()
    finally:
        P.pari = real
    with open(path) as f:
        pids = [int(l) for l in f.read().split()]
    os.remove(path)
    return res, pids


class TestPivots(unittest.TestCase):
    def test_exact_pivot_test(self):
        pd = NB._positive_definite_exact
        # definite
        for rows in ([["2", "1"], ["1", "2"]], [["1"]], [["1", "0"], ["0", "1e-40"]], [["4", "2", "1"], ["2", "3", "0"], ["1", "0", "2"]]):
            self.assertTrue(pd(rows), rows)
        # not definite: zero, negative, indefinite, semi-definite (also of rank 2 in dimension 3), non-numbers
        for rows in ([["0"]], [["-1"]], [["1", "2"], ["2", "1"]], [["1", "1"], ["1", "1"]], [["1", "0"], ["0", "0"]],
                     [["1", "0", "1"], ["0", "1", "1"], ["1", "1", "2"]], [["nan"]], [["inf"]], [["0", "1"], ["1", "5"]]):
            self.assertFalse(pd(rows), rows)
        count("guard.pivot_cases", 17)

    def test_nearly_singular_definite_is_definite(self):
        """A definite form with a pivot of 10^-60 is positive definite (and a semi-definite one with a pivot -10^-60 is not)."""
        eps = "1e-60"
        self.assertTrue(NB._positive_definite_exact([["1", "1"], ["1", "1.000000000000000000000000000000000000000000000000000000000000000001"]]))
        self.assertFalse(NB._positive_definite_exact([["1", "1"], ["1", "0.999999999999999999999999999999999999999999999999999999999999999999"]]))
        count("guard.nearly_singular", 2)

    def test_random_forms_agree_with_sage(self):
        """Against Sage's exact definiteness (``is_positive_definite`` over QQ) on seeded random symmetric rational forms,
        including many singular and semi-definite ones."""
        from sage.all import QQ, matrix

        rng = random.Random(SEED)
        n_def = n_non = 0
        for t in range(600):
            n = rng.choice([1, 2, 3, 4])
            if rng.random() < 0.5:  # A^T A (semi-definite or definite)
                r = rng.choice([1, n, n])
                A = [[rng.randint(-3, 3) for _ in range(n)] for _ in range(r)]
                M = matrix(QQ, A).transpose() * matrix(QQ, A)
            else:
                M = matrix(QQ, n, n, [0] * (n * n))
                for i in range(n):
                    for j in range(i, n):
                        M[i, j] = M[j, i] = rng.randint(-4, 6)
            rows = [[str(M[i, j]) for j in range(n)] for i in range(n)]
            expected = bool(M.is_positive_definite())
            self.assertEqual(NB._positive_definite_exact(rows), expected, (rows,))
            n_def += expected
            n_non += not expected
        self.assertGreater(n_def, 50)
        self.assertGreater(n_non, 50)
        count("guard.random_forms", 600)


class TestPaths(unittest.TestCase):
    def setUp(self):
        gmpy2.get_context().precision = BITS

    def tearDown(self):
        gmpy2.get_context().precision = 53

    def test_the_three_forms_give_empty_and_the_process_survives(self):
        for G in ([[0]], [[1, 2], [2, 1]], [[-1]]):
            old = old_short_vectors(G, mpfr(3), 5, bits=BITS)
            self.assertIn(old[0], ("ok", "signal"), (G, old))
            if old[0] == "ok":
                self.assertEqual(old[1], [], G)
            self.assertEqual(NB.short_vectors(mp(G), mpfr(3), 5), [], G)
        count("guard.three_forms", 3)

    def test_non_definite_goes_to_a_child_definite_stays_in_process(self):
        me = os.getpid()
        # definite: in-process, once
        res, pids = pids_of_calls(lambda: NB.short_vectors(mp([[2, 1], [1, 2]]), mpfr(3), 10))
        self.assertEqual(pids, [me])
        self.assertTrue(len(res) > 0)
        # nearly singular but definite: in-process
        res, pids = pids_of_calls(lambda: NB.short_vectors(mp([[1, 1], [1, "1.000000000000000000000000001"]]), mpfr(3), 10))
        self.assertEqual(pids, [me])
        # non-definite: never in this process (the child may or may not call it)
        for G in ([[0]], [[1, 2], [2, 1]], [[-1]], [[1, 0], [0, 0]], [[1, 1], [1, 1]]):
            res, pids = pids_of_calls(lambda: NB.short_vectors(mp(G), mpfr(3), 5))
            self.assertNotIn(me, pids, G)
        count("guard.paths", 8)

    def test_semi_definite_forms_equal_old(self):
        """Probed (2a4): PARI raises ``precision too low`` on every semi-definite form tried (so old gives ``[]``); the
        child path gives the same. (No semi-definite form with vectors exists in the set: pinned as a finding.)"""
        forms = [[[1, 0], [0, 0]], [[1, 1], [1, 1]], [[4, 2], [2, 1]], [[1, 0, 0], [0, 1, 0], [0, 0, 0]], [[2, 2], [2, 2]],
                 [[2, 0, 0], [0, 0, 0], [0, 0, 1]]]
        for G in forms:
            for bound in (mpfr(1), mpfr(3), mpfr(10)):
                old = old_short_vectors(G, bound, 7, bits=BITS)
                new = [[int(c) for c in v] for v in NB.short_vectors(mp(G), bound, 7)]
                if old[0] == "ok":
                    self.assertEqual(new, old[1], (G, bound))
                else:
                    self.assertEqual(new, [], (G, bound, old))
                self.assertEqual(new, [], (G, bound))
                count("guard.semi_definite_vs_old")

    def test_nearly_singular_definite_forms_equal_old(self):
        """Definite forms with a small pivot: in-process, old's result. With pivot 1e-6 PARI returns vectors; with 1e-40
        (exactly definite, but PARI works at 38 digits and raises ``precision too low``) both give ``[]``."""
        forms = [([["1", "0"], ["0", "1e-6"]], True), ([["1e-6", "0"], ["0", "1"]], True),
                 ([["1", "1"], ["1", "1.000001"]], True), ([["1", "0"], ["0", "1e-40"]], False)]
        for G, has_vectors in forms:
            old = old_short_vectors(G, mpfr(3), 7, bits=BITS)
            self.assertEqual(old[0], "ok")
            self.assertEqual(len(old[1]) > 0, has_vectors, G)
            me = os.getpid()
            new, pids = pids_of_calls(lambda: NB.short_vectors(mp(G), mpfr(3), 7))
            self.assertEqual(pids, [me], G)
            self.assertEqual([[int(c) for c in v] for v in new], old[1], G)
            count("guard.nearly_singular_vs_old")

    def test_definite_forms_equal_old(self):
        rng = random.Random(SEED + 1)
        nonempty = 0
        for t in range(25):
            n = rng.choice([2, 3])
            A = [[rng.randint(-3, 3) for _ in range(n)] for _ in range(n)]
            from sage.all import matrix, QQ

            M = matrix(QQ, A).transpose() * matrix(QQ, A) + (1 if t % 5 else 0) * matrix(QQ, n, n, 1)
            G = [[str(M[i, j]) for j in range(n)] for i in range(n)]
            bound = mpfr(rng.choice([2, 5, 20]))
            old = old_short_vectors(G, bound, 9, bits=BITS)
            new = [[int(c) for c in v] for v in NB.short_vectors(mp(G), bound, 9)]
            if old[0] == "ok":
                self.assertEqual(new, old[1], (G, bound))
                nonempty += bool(new)
            else:
                self.assertEqual(new, [], (G, bound, old))
            count("guard.definite_vs_old")
        self.assertGreater(nonempty, 5)

    def test_child_killed_gives_empty_and_child_result_is_returned(self):
        """Mutation guards: a child killed by a signal gives ``[]`` (parent unaffected); the child's vectors are returned."""
        import signal
        import sage.libs.pari as P

        class Killer:
            def __init__(self, real):
                self.real = real

            def __call__(self, *a):
                return self.real(*a)

            def __getattr__(self, name):
                if name == "qfminim":
                    return lambda *a, **k: os.kill(os.getpid(), signal.SIGSEGV)
                return getattr(self.real, name)

        real = P.pari
        P.pari = Killer(real)
        try:
            self.assertEqual(NB.short_vectors(mp([[1, 0], [0, 0]]), mpfr(3), 5), [])  # child killed
        finally:
            P.pari = real
        # the child's result is returned (PARI returns no vectors for a non-definite form, so a fake qfminim stands in)
        class Fake:
            def __init__(self, real):
                self.real = real

            def __call__(self, *a):
                return self.real(*a)

            def __getattr__(self, name):
                if name == "qfminim":
                    return lambda *a, **k: [0, 0, [[1, 0], [-2, 5]]]
                return getattr(self.real, name)

        P.pari = Fake(real)
        try:
            out = NB.short_vectors(mp([[1, 2], [2, 1]]), mpfr(3), 5)
        finally:
            P.pari = real
        self.assertEqual([[int(c) for c in v] for v in out], [[1, 0], [-2, 5]])
        self.assertEqual(type(out[0][0]), type(ZZ(1)))
        count("guard.child_killed")


class TestKleinianCases(unittest.TestCase):
    """Every form met while building the Kleinian cases (fast, and slow with DARMON_SLOW_TESTS=1) is exactly definite: no
    child is forked (expected 0), and the guard costs nothing measurable there."""

    def test_no_child_in_kleinian_constructions(self):
        from ._kleinian_helpers import SLOW, ambient, old_group, working_cases
        from .test_kleinian_group import new_from_old

        forms = []
        children = []
        real_short, real_child = NB.short_vectors, NB._qfminim_isolated

        def rec(G, bound, maxcount):
            forms.append([[str(x) for x in row] for row in G])
            return real_short(G, bound, maxcount)

        def child(*a, **k):
            children.append(a)
            return real_child(*a, **k)

        NB.short_vectors, NB._qfminim_isolated = rec, child
        try:
            cases = working_cases()
            for c in cases:
                with ambient(53):
                    new_from_old(old_group(c))
        finally:
            NB.short_vectors, NB._qfminim_isolated = real_short, real_child
        self.assertGreater(len(forms), 10)
        self.assertEqual(len(children), 0)
        for rows in forms:
            self.assertTrue(NB._positive_definite_exact(rows))
        count("guard.kleinian_cases", len(cases))
        count("guard.kleinian_forms", len(forms))
        count("guard.kleinian_child_path", len(children))


class TestOldSide(unittest.TestCase):
    def test_old_function_is_the_one_of_this_tree(self):
        import os

        import darmonpoints

        from ._sv_helpers import old_module_file

        expected = os.path.join(os.path.dirname(darmonpoints.__file__), "kleinian.py")
        self.assertEqual(os.path.realpath(old_module_file()), os.path.realpath(expected))


if __name__ == "__main__":
    unittest.main()
