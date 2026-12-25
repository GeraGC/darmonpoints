"""WP 2c part i, review fixes: the splitting after a clear keeps the current precision; each relation of ``_check_parts``
is checked to the recorded precision; the ``D = 1`` shortcuts; the places where the new object differs from the old one.
"""
import dataclasses
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, Qp, matrix

from darmonpoints.core.errors import StoredGroupMismatch
from darmonpoints.groups import store
from darmonpoints.sgroups.bigarith import BigArithGroup

from ._helpers import SARITH_LEVELS, STORE, count, dump_counts, exact_matrix, isolated, new_group, old_group, parts


def tearDownModule():
    dump_counts("test_review_fix")


def absprec(M):
    return min(x.precision_absolute() for x in M.list())


def quat(G):
    return G.Gn.B([1, 2, 3, 4])


@isolated
class TestPrecisionAfterClear(unittest.TestCase):
    # each one is the first use of the splitting after the clear, at a precision below the current one
    FIRST = {
        "local_splitting": lambda G: G.local_splitting(10),
        "embed": lambda G: G.embed(quat(G), 10),
        "get_embedding": lambda G: G.get_embedding(10)(quat(G)),
        "edge": lambda G: G.edge_from_quaternion(quat(G)),
        "edge_reps": lambda G: G.construct_edge_reps(2),
        "local_splitting_None": lambda G: G.local_splitting(None),
    }

    def check(self, level, cur):
        for op in ("clear_cache", "clear_local_splitting"):
            for name, first in self.FIRST.items():
                G = new_group(level, fresh=True)
                G.get_embedding(cur)
                q = quat(G)
                precs = (150, cur)
                ref = [exact_matrix(G.embed(q, prec)) for prec in precs]
                ref_iota = exact_matrix(G.get_embedding(cur)(q))
                getattr(G, op)()
                first(G)
                msg = (level, op, name, cur)
                self.assertEqual(G.local_splitting(10)[1].base_ring().precision_cap(), cur, msg)
                for prec, want in zip(precs, ref):
                    M = G.embed(q, prec)
                    self.assertGreaterEqual(absprec(M), prec - 1, msg)
                    self.assertEqual(exact_matrix(M), want, msg)
                self.assertEqual(exact_matrix(G.get_embedding(cur)(q)), ref_iota, msg)
                self.assertEqual(G.embedding_precision(), cur, msg)
                count("clear.precision")

    def test_all_levels_at_the_initial_precision(self):
        for level in SARITH_LEVELS:
            self.check(level, 200)

    def test_after_the_precision_was_raised(self):
        self.check((7, 6, 5), 260)


@isolated
class TestCheckPartsRelations(unittest.TestCase):
    def test_each_relation_alone_is_checked_to_the_recorded_precision(self):
        # one digit at p^100 is changed so that exactly ONE of I^2 = a, J^2 = b, IJ = -JI fails
        for level in ((5, 6, 1), (3, 10, 1), (7, 6, 5)):
            rec, Gn, Gpn = parts(level)
            p, prec = level[0], int(rec.padic_splitting["prec"])
            a, b = rec.abtuple
            II, JJ = rec.splitting(prec)
            R = II.base_ring()
            u = 1 + R(p) ** 100
            T = matrix(R, 2, 2, [1, R(p) ** 100, 0, 1])
            bad = {0: (u * II, JJ), 1: (II, u * JJ), 2: (II, T * JJ * T**-1)}
            for broken, (I1, J1) in bad.items():
                one = I1.parent()(1)
                holds = [I1 * I1 == a * one, J1 * J1 == b * one, I1 * J1 == -J1 * I1]
                self.assertEqual(holds, [k != broken for k in range(3)], (level, broken))
                spl = dict(rec.padic_splitting)
                spl["I"] = store.encode_padic_matrix(I1)
                spl["J"] = store.encode_padic_matrix(J1)
                with self.assertRaises(StoredGroupMismatch) as cm:
                    BigArithGroup.from_parts(dataclasses.replace(rec, padic_splitting=spl), Gn, Gpn)
                self.assertIn("not a splitting of the quaternion algebra", str(cm.exception), (level, broken))
                count("tamper.one_relation")


class TestMatrixAlgebraShortcuts(unittest.TestCase):
    def test_embed_and_get_embedding_at_discriminant_1(self):
        # no stored level has D = 1: the shortcut needs neither groups nor a splitting
        M = matrix(QQ, 2, 2, [1, QQ(2) / 5, 5, QQ(1) / 3])
        for p in (3, 5, 7):
            G = BigArithGroup(p, 1, 1, None, None)
            for prec in (1, 10, 30):
                want = M.change_ring(Qp(p, prec))
                for got in (G.embed(M, prec), G.get_embedding(prec)(M)):
                    self.assertEqual(got.base_ring().precision_cap(), prec)
                    self.assertEqual(exact_matrix(got), exact_matrix(want), (p, prec))
                self.assertTrue(G.embed(M, prec).is_immutable())
                count("d1.embed")
            self.assertEqual(G.embedding_precision(), 30)
            self.assertEqual(G.embed(M, -1).base_ring().precision_cap(), 30)
            self.assertIsNone(G.embed(M, None))
            self.assertEqual(G._lam(M), -M.determinant())


@isolated
class TestDeviationsFromOld(unittest.TestCase):
    def test_clearing_works_where_the_old_object_raises(self):
        level = SARITH_LEVELS[0]
        for op in ("clear_cache", "clear_local_splitting"):
            old = store.load_group(*level, [STORE])
            with self.assertRaises(AttributeError):
                getattr(old, op)()
            getattr(new_group(level, fresh=True), op)()

    def test_set_wp_drops_the_derived_data_the_old_object_keeps(self):
        level = SARITH_LEVELS[0]
        old, G = old_group(level), new_group(level, fresh=True)
        g = G.Gpn.gen(0).quaternion_rep
        w = G.wp()
        for H, changed in ((old, False), (G, True)):
            tw, up = H.get_BT_reps_twisted(), H.get_Up_reps()
            H.set_wp(w * g)
            self.assertEqual(H.get_BT_reps_twisted() != tw, changed)
            self.assertEqual(H.get_Up_reps() != up, changed)


if __name__ == "__main__":
    unittest.main()
