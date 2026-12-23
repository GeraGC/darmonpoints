"""Bundled Q-Quadratic against the external one (oracle) and against the stored data.

By default the stored keys with D <= 500 (and random inputs); with QQ_FULL=1 every stored key.
The counts of compared inputs are printed."""
import json
import os
import random
import tempfile
import unittest

import sage.all  # noqa: F401
from sage.all import ZZ, fundamental_discriminant, is_square

from . import sessions as S

MAX_D = None if S.FULL else 500
LABEL_LEVELS = [(6, 5), (6, 7), (10, 7), (14, 3), (14, 5), (6, 1), (10, 1)]


def discriminants(lo, hi):
    return [D for D in range(lo, hi) if D % 4 in (0, 1) and not is_square(D)]


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        S.require(cls(), os.path.isfile(os.path.join(S.ORACLE, "qquadratic.gp")), "no oracle Q-Quadratic")
        S.require(cls(), os.path.isdir(S.PRECOMPUTED), "no datasets")
        cls.sha = S.sha256s()
        cls.qa, cls.eo = S.load("quaternion_algebras.json"), S.load("eichler_orders.json")
        cls.emb = S.load("embeddings.json")
        cls.oracle, cls.bundle = S.Session("oracle"), S.Session("bundle")
        cls.orders = {}
        for B, N in sorted({k[:2] for k in S.stored_keys()}):
            for s in (cls.oracle, cls.bundle):
                cls.orders[B, N] = s.order(B, N, cls.qa, cls.eo)

    @classmethod
    def tearDownClass(cls):
        assert S.sha256s() == cls.sha, "Precomputed_data changed"

    def same(self, expression):
        a, b = self.oracle.value(expression), self.bundle.value(expression)
        self.assertEqual(a, b, expression)
        return b


class TestStoredEmbeddings(Base):
    def test_qa_embed_reproduces_stored_order(self):
        keys = [k for k in S.stored_keys() if MAX_D is None or k[2] <= MAX_D]
        written, n = {}, 0
        for B, N, D in keys:
            Q, O = self.orders[B, N]
            printed = self.same("qa_embed(%s, %s, %d)" % (Q, O, D))
            key = "EMB_%d_%d_%d" % (B, N, D)
            written[key] = S.as_stored(printed)
            with self.subTest(key=key):
                self.assertEqual(written[key], self.emb[key]["embeddings"])
            n += len(written[key])
        with tempfile.TemporaryDirectory() as d:  # written to a temporary directory only (C10)
            path = os.path.join(d, "embeddings.json")
            with open(path, "w") as f:
                json.dump(written, f)
            with open(path) as f:
                self.assertEqual(json.load(f), written)
        print("\nqa_embed: %d stored keys of %d, %d embeddings" % (len(keys), len(S.stored_keys()), n))


class TestLabels(Base):
    def test_el_table(self):
        for s in (self.oracle, self.bundle):
            s.eval("\\r " + (os.path.join(os.environ["GOLDEN_LC_TREE"], "level_computations", "embedding_labels.gp")
                              if s is self.oracle else S.qquadratic.paths().embedding_labels))
        # the (B, N) of lc test_embedding_labels (elsewhere el_table may find no w_q); level 1: D <= 1000 unless QQ_FULL=1
        keys = [k for k in S.stored_keys() if k[:2] in LABEL_LEVELS and (MAX_D is None or k[2] <= MAX_D)
                and (S.FULL or k[1] != 1 or k[2] <= 1000)]
        if S.FULL:
            self.assertEqual(len(keys), sum(k[:2] in LABEL_LEVELS for k in S.stored_keys()))
        for B, N, D in keys:
            Q, O = self.orders[B, N]
            al = [[int(q), int(q**e)] for q, e in ZZ(B * N).factor()]
            E = "[%s]" % ", ".join(self.emb["EMB_%d_%d_%d" % (B, N, D)]["embeddings"])
            self.same("el_table(%s, %s, %s, %d, %s)" % (Q, O, al, D, E))
            self.same("el_sorted_located(%s, %s, %d, %s)" % (Q, O, D, E))
        print("\nel_table / el_sorted_located: %d stored keys" % len(keys))

    @classmethod
    def setUpClass(cls):
        S.require(cls(), os.environ.get("GOLDEN_LC_TREE"), "no GOLDEN_LC_TREE")
        super().setUpClass()


class TestRandomInputs(Base):
    """Functions on seeded random and boundary inputs, outputs compared as printed by gp."""

    def setUp(self):
        self.rng = random.Random(20261222)
        self.count = 0
        self.hangs = 0

    def tearDown(self):
        print("\n%s: %d inputs" % (self._testMethodName, self.count))

    def same(self, expression):
        self.count += 1
        return super().same(expression)

    def test_class_groups_and_forms(self):
        for D in [5, 8, 12, 13, 20, 45, 1129] + self.rng.sample(discriminants(5, 20000), 40):
            self.same("bqf_ncgp_lexic(%d)" % D)
            self.same("bqf_ncgp(%d)" % D)
            self.same("pell(%d)" % D)
            F = "bqf_ncgp_lexic(%d)[3]" % D
            self.same("[bqf_isequiv(f, g, 1) | f <- %s; g <- %s]" % (F, F))
            self.same("[bqf_comp(f, f) | f <- %s]" % F)
            self.same("[bqf_red(f, 1) | f <- %s]" % F)

    def test_representations(self):
        for _ in range(60):
            q = [self.rng.randint(-30, 30) for _ in range(3)]
            D = q[1] ** 2 - 4 * q[0] * q[2]
            if D == 0 or (D > 0 and is_square(D)):
                continue
            n = self.rng.randint(-100, 100) or 1
            self.same("bqf_reps(%s, %d, %d)" % (q, n, self.rng.randint(0, 1)))

    # lat_smallvectors: the bundle carries the patches lat-sign and lat-perm (VENDORED.md), so it is compared with the oracle (the
    # unpatched upstream) bit for bit wherever upstream is correct: it returns, and every vector it lists has the norm it states
    # (it does not in dimension >= 3, patch lat-perm). Where upstream is wrong the bundle must be right (exact check against
    # qfminim: tests/qquadratic/test_defect_lat_*.py).
    def norms_ok(self, session, rows, arguments):
        return session.value("(A -> my(R = lat_smallvectors(A, %s)); if(#R, vecmin(vector(#R, j, abs(R[j][1]~ * A * R[j][1] - "
                             "R[j][2]) < 10^-10)), 1))([%s])" % (arguments, rows)) == "1"

    def same_lattice(self, rows, arguments, hang_possible=False):
        expression = "lat_smallvectors([%s], %s)" % (rows, arguments)
        outputs = []
        for s in (self.oracle, self.bundle):
            out = s.eval("print(alarm(3, %s))" % expression) if hang_possible else s.value(expression)
            outputs.append("no return" if "alarm interrupt" in out else out)
        oracle, bundle = outputs
        self.assertNotEqual(bundle, "no return", expression)  # the patched build always returns
        if oracle == "no return":
            self.hangs += 1
        elif self.norms_ok(self.oracle, rows, arguments):
            self.assertEqual(oracle, bundle, expression)
            self.count += 1
        else:
            self.wrong += 1
            self.assertTrue(self.norms_ok(self.bundle, rows, arguments), expression)

    def test_short_vectors(self):
        # bounds equal to attained norms, at both ends of the interval
        self.hangs = self.wrong = 0
        for _ in range(60):
            n = self.rng.choice([2, 3, 4])
            M = [[self.rng.randint(-4, 4) for _ in range(n)] for _ in range(n)]
            rows = ";".join(",".join(str(sum(M[k][i] * M[k][j] for k in range(n)) + (i == j)) for j in range(n))
                            for i in range(n))
            x = "[1%s]~" % (",0" * (n - 1))
            attained = "(%s~ * [%s] * %s)" % (x, rows, x)
            sign = self.rng.randint(0, 1)
            for bounds in [attained + ", 0", attained + " + 3, 0", "7, 0"]:
                self.same_lattice(rows, "%s, %d, 1" % (bounds, sign))
            if n < 4:
                for bounds in ["%s, %s + 5" % (attained, attained), "3, 3"]:
                    self.same_lattice(rows, "%s, %d, 1" % (bounds, sign), hang_possible=True)
        print("\nlat_smallvectors: %d inputs equal to the oracle, upstream wrong values on %d, upstream does not return (C1 > 0) "
              "on %d (the bundle returns, with correct norms, on all)" % (self.count, self.wrong, self.hangs))

    def test_short_vectors_half_integral(self):
        # half integral off-diagonal entries (rounded exactly when isintegral=1) and non-rational entries (isintegral=0),
        # with the bounds equal to the norm of the first basis vector
        self.hangs = self.wrong = 0
        for _ in range(30):
            a, b, c = self.rng.randint(3, 30), 2 * self.rng.randint(-2, 2) + 1, self.rng.randint(3, 30)
            M = "%d,%d/2;%d/2,%d" % (a, b, b, c)
            for bound in [a, c, a + c + b]:
                for isintegral in (0, 1):
                    self.same_lattice(M, "%d, 0, 0, %d" % (bound, isintegral))
            self.same_lattice("%d,1/3,0;1/3,%d,sqrt(2)/3;0,sqrt(2)/3,7" % (a, c), "%d, 0, 0, 0" % a)
        print("\nlat_smallvectors (half integral): %d inputs equal to the oracle, upstream wrong values on %d" % (self.count, self.wrong))

    def test_algebras_and_orders(self):
        primes = [2, 3, 5, 7, 11, 13, 17, 19, 23]
        for _ in range(12):
            ps = sorted(self.rng.sample(primes, 2))
            self.same("qa_init_primes(%s)" % ps)
            self.same("qa_maximalorder(qa_init_primes(%s))" % ps)
            level = self.rng.choice([p for p in primes if p not in ps])
            Q = "qa_init_primes(%s)" % ps
            O = "qa_eichlerorder(%s, %d)" % (Q, level)
            self.same(O)
            for D in self.rng.sample(discriminants(5, 600), 6) + [20, 45]:  # also non-fundamental, and none at all
                self.same("qa_numemb(%s, %s, %d)" % (Q, O, D))
                self.same("qa_embed(%s, %s, %d)" % (Q, O, D))

    def test_mixed_sign_algebras(self):
        # a*b < 0 takes its own branch of qa_embed (order and signs of the embeddings); the stored algebras and those of
        # qa_init_primes have a, b > 0
        for a, b in [(3, -1), (-1, 3), (2, -5), (-5, 2), (-1, 7), (5, -2)]:
            Q = "qa_init_ab(%d, %d)" % (a, b)
            O = "qa_maximalorder(%s)" % Q
            self.same(O)
            for D in [5, 8, 12, 13, 17, 20, 21, 24, 28, 29, 33, 40, 44, 45, 56, 60]:
                self.same("qa_numemb(%s, %s, %d)" % (Q, O, D))
                self.same("qa_embed(%s, %s, %d)" % (Q, O, D))

    def test_stored_orders(self):
        for (B, N), (Q, O) in self.orders.items():
            for p in [p for p in [2, 3, 5, 7, 11, 13, 17] if N % p]:
                self.same("qa_orbitreps(%s, %s, %d)" % (Q, O, p))
            # upstream qa_sortedembed loops without returning for some non-fundamental D (e.g. 272 into O15_2)
            for D in self.rng.sample([D for D in discriminants(5, 400) if fundamental_discriminant(D) == D], 8):
                self.same("qa_sortedembed(%s, %s, %d)" % (Q, O, D))
            for D in self.rng.sample(discriminants(5, 400), 8):
                self.same("qa_embed(%s, %s, %d, 0, 1)" % (Q, O, D))

    def test_intersections_and_domains(self):
        for B, N in [(6, 1), (10, 1), (6, 5), (14, 3)]:
            Q, O = self.orders[B, N]
            self.same("qa_fdarea(%s, %s)" % (Q, O))
            U = "qa_fundamentaldomain(%s, %s)" % (Q, O)
            self.same(U)
            D1, D2 = sorted(k[2] for k in S.stored_keys() if k[:2] == (B, N))[:2]
            E = "qa_embed(%s, %s, %d)" % (Q, O, D1), "qa_embed(%s, %s, %d)" % (Q, O, D2)
            for i in (1, 2):
                e = "%s[%d], %s[1]" % (E[0], i, E[1])
                self.same("qa_inum_roots(%s, %s, %s)" % (Q, O, e))
                self.same("qa_inum_x(%s, %s, %s)" % (Q, O, e))
                self.same("qa_inum_fd(%s, %s, %s, %s)" % (Q, O, U, e))


if __name__ == "__main__":
    unittest.main()
