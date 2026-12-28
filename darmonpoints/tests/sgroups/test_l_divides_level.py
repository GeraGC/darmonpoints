"""WP 2c part iii: Hecke representatives for ``l`` dividing the level but not the discriminant ``D`` of the algebra (author
decision 12: the old behaviour, ``U_l`` with ``l`` cosets), the typed ``ValueError`` for ramified ``l`` and where the old
loop could not end, and the ``p``-adic splitting of a from-scratch group at ``D = 1`` (also ``p = 2``)."""
import multiprocessing
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, QuadraticField, set_random_seed

from darmonpoints.groups import store as gstore
from darmonpoints.groups.hecke_reps import number_of_hecke_reps
from darmonpoints.groups.matrix import MatrixGroup
from darmonpoints.sgroups import hecke as H
from darmonpoints.sgroups.bigarith import BigArithGroup

from ._helpers import STORE, count, dump_counts, exact_matrix, isolated, new_group, require_store

Qx = QQ["x"]


def tearDownModule():
    dump_counts("test_l_divides_level")


def old_scratch(p, D, N):
    from darmonpoints.sarithgroup import BigArithGroup as Old

    return Old(p, D, N, outfile="/dev/null")


@isolated
class TestLDividingTheLevel(unittest.TestCase):
    def compare(self, old, new, l, label):
        set_random_seed(3)
        ro = old.get_hecke_reps(l)
        set_random_seed(3)
        rn = new.get_hecke_reps(l)
        self.assertEqual(rn, ro, label)
        self.assertEqual(len(rn), l)
        H.check_coset_reps(new, rn, l)
        d_old, d_new = old.get_hecke_data(l, hecke_reps=ro), new.get_hecke_data(l)
        self.assertEqual(set(d_new), set(d_old))
        for k, v in d_old.items():
            self.assertEqual(d_new[k].quaternion_rep, v.quaternion_rep, (label, k))
            count("hecke_data.entries")
        return rn

    def test_stored_levels_against_the_old_code_and_orbit_reps_U(self):
        from level_computations import hecke_killers as hk

        require_store()
        for level, l in (((3, 10, 7), 7), ((7, 6, 5), 5), ((5, 6, 7), 7)):
            old = gstore.load_group(*level, [STORE])
            G = new_group(level, fresh=True)
            self.assertEqual(number_of_hecke_reps(G.Gn, l), l)
            self.compare(old.Gn, G.Gn, l, level)
            T = Qx(H.abelianization_hecke_matrix(G, l).charpoly())
            self.assertEqual(T, Qx(H.abelianization_hecke_matrix(G, l, hecke_reps=H.orbit_reps_U(G.Gn, l)).charpoly()))
            self.assertEqual(T, Qx(H.abelianization_hecke_matrix(G, l, hecke_reps=hk.orbit_reps_U(old.Gn, l)).charpoly()))
            count("stored")

    def test_matrix_groups(self):
        for N, l in ((11, 11), (5, 5), (14, 7)):
            old = old_scratch(3, 1, N).Gn
            G = MatrixGroup(N, grouptype="PSL2")
            self.compare(old, G, l, N)
            T = Qx(H.abelianization_hecke_matrix(G, l).charpoly())
            self.assertEqual(T, Qx(H.abelianization_hecke_matrix(G, l, hecke_reps=H.orbit_reps_U(G, l)).charpoly()))
            count("matrix")

    def test_l_equal_p_on_the_group_of_level_pN(self):
        require_store()
        for level in ((5, 6, 1), (3, 10, 1), (7, 6, 5), (3, 14, 5)):
            p = level[0]
            old = gstore.load_group(*level, [STORE])
            G = new_group(level, fresh=True)
            self.compare(old.Gpn, G.Gpn, p, level)
            count("Gpn")

    def test_ramified_l_raises_at_once(self):
        require_store()
        for level, ls in (((5, 6, 1), (2, 3)), ((3, 10, 7), (2, 5)), ((5, 6, 7), (2, 3))):
            G = new_group(level)
            for l in ls:
                with self.assertRaises(ValueError) as cm:
                    G.Gn.get_hecke_reps(l)
                msg = str(cm.exception)
                self.assertIn("l = %s divides the reduced discriminant" % l, msg)
                self.assertIn("U_l / W_l", msg)
                count("ramified")

    def test_a_first_element_that_normalises_the_order_raises(self):
        # one coset only: the old loop never ended. Run in a child with a time limit, so that a missing check fails.
        require_store()
        G = new_group((5, 6, 7))
        w = H.atkin_lehner_rep(G.Gn, 7)
        self.assertTrue(H.normalises(G.Gn, w))

        def child(q):
            try:
                G.Gn.get_hecke_reps(7, g0=w)
                q.put("returned")
            except ValueError as e:
                q.put(str(e))

        ctx = multiprocessing.get_context("fork")
        q = ctx.Queue()
        proc = ctx.Process(target=child, args=(q,))
        proc.start()
        proc.join(60)
        if proc.is_alive():
            proc.kill()
            proc.join()
            self.fail("get_hecke_reps with a normalising g0 does not end")
        self.assertIn("normalises the order", q.get(timeout=10))
        count("normalising_g0")

    def test_a_first_element_that_normalises_the_order_raises_at_l_2(self):
        # the boundary case num_reps = l = 2; run in a child with a time limit as above
        G = MatrixGroup(2, grouptype="PSL2")
        w = G.B([0, -1, 2, 0])  # the Atkin-Lehner matrix w_2
        w.set_immutable()
        self.assertEqual(w.determinant(), 2)
        self.assertTrue(H.normalises(G, w))
        self.assertEqual(number_of_hecke_reps(G, 2), 2)

        def child(q):
            try:
                G.get_hecke_reps(2, g0=w)
                q.put("returned")
            except ValueError as e:
                q.put(str(e))

        ctx = multiprocessing.get_context("fork")
        q = ctx.Queue()
        proc = ctx.Process(target=child, args=(q,))
        proc.start()
        proc.join(60)
        if proc.is_alive():
            proc.kill()
            proc.join()
            self.fail("get_hecke_reps with a normalising g0 does not end at l = 2")
        self.assertIn("normalises the order", q.get(timeout=10))
        count("normalising_g0.l2")

    def test_elements_of_norm_p_has_no_answer_at_the_level(self):
        G = MatrixGroup(11, grouptype="PSL2")
        with self.assertRaises(ValueError) as cm:
            H.elements_of_norm_p(G, 11)
        self.assertIn("divides the level", str(cm.exception))


class TestNumberOfReps(unittest.TestCase):
    def test_over_a_number_field(self):
        F = QuadraticField(5, "r")
        p2, p11, p19 = F.ideal(2), F.ideal(11).factor()[0][0], F.ideal(19).factor()[0][0]

        class Stub:
            pass

        G = Stub()
        G.F = F
        G.discriminant = p2 * p11
        G.order_discriminant = lambda: p2 * p11 * p19
        l19 = p19.gens_reduced()[0]
        self.assertEqual(number_of_hecke_reps(G, l19), 19)
        for P in (p2, p11):
            with self.assertRaises(ValueError):
                number_of_hecke_reps(G, P.gens_reduced()[0])
        self.assertEqual(number_of_hecke_reps(G, F.ideal(31).factor()[0][0].gens_reduced()[0]), 32)
        count("number_field.stub")


@isolated
class TestSplittingAtD1(unittest.TestCase):
    def test_local_splitting_of_from_scratch_groups(self):
        for p, N in ((5, 1), (7, 3), (3, 2), (2, 1)):
            G = BigArithGroup.from_orders(p, 1, N, seed=2)
            old = old_scratch(p, 1, N)
            o = old.local_splitting(20)
            n = G.local_splitting(20)
            self.assertEqual(len(n), 4)
            for a, b in zip(n[1:], o[1:]):
                self.assertEqual(a.base_ring().precision_cap(), b.base_ring().precision_cap())
                self.assertEqual(exact_matrix(a), exact_matrix(b), (p, N))
            self.assertEqual(n[3], n[1] * n[2])
            self.assertEqual(n[0], 1)
            # above the shared precision the old code crashes (old defect); the matrices are exact, so they are returned
            high = G.local_splitting(250)
            self.assertEqual(high[1].base_ring().precision_cap(), 260)
            self.assertEqual(high[1].change_ring(n[1].base_ring()), n[1])
            self.assertEqual(G.local_splitting(None)[1].base_ring().precision_cap(), G.embedding_precision() + 10)
            count("D1.splitting")


if __name__ == "__main__":
    unittest.main()
