"""WP 2c part ii review fixes: ``l | N`` (old loop against ``orbit_reps_U``, ``M_2(QQ)`` included), ``p | N`` in ``from_orders``, the
strict lift and the precision of a given splitting, the checks of ``validate_hecke_reps``, and old-against-new for the ``D = 1``
Hecke representatives and data and for the ``U_p`` data of the stored levels. Tests that build an old group run in a forked child.
"""
import unittest
from unittest import mock

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, PolynomialRing, Qp, set_random_seed

from darmonpoints.core.errors import PrecisionError, StoredGroupMismatch
from darmonpoints.groups.matrix import MatrixGroup
from darmonpoints.sgroups import bigarith
from darmonpoints.sgroups import hecke as H
from darmonpoints.sgroups.bigarith import BigArithGroup

from ._helpers import SARITH_LEVELS, count, dump_counts, isolated, new_group, old_group, require_store

Qx = PolynomialRing(QQ, "x")


def tearDownModule():
    dump_counts("test_review_fix_ii")


def old_matrix(p, N):
    from darmonpoints.sarithgroup import BigArithGroup as Old

    return Old(p, 1, N, outfile="/dev/null").Gn


@isolated
class TestLDividingLevel(unittest.TestCase):
    def test_stored_old_loop_ends_and_equals_orbit_reps_U(self):
        from darmonpoints.groups import store

        from ._helpers import STORE

        require_store()
        for level, l in (((3, 10, 7), 7), ((7, 6, 5), 5), ((5, 6, 7), 7)):
            old = store.load_group(*level, [STORE])
            G = new_group(level)
            ro = old.Gn.get_hecke_reps(l)  # the old code ends here: its first element does not normalise the order
            self.assertEqual(len(ro), l)
            H.check_coset_reps(G.Gn, ro, l)
            T_old = H.abelianization_hecke_matrix(G, l, hecke_reps=ro)
            T_new = H.abelianization_hecke_matrix(G, l, hecke_reps=H.orbit_reps_U(G.Gn, l))
            self.assertEqual(Qx(T_new.charpoly()), Qx(T_old.charpoly()), (level, l))
            with self.assertRaises(ValueError) as cm:
                G.Gn.get_hecke_reps(l)
            self.assertIn("orbit_reps_U", str(cm.exception))
            count("l_divides_N.stored")
        # a ramified l: U_l is not the replacement, the message does not name it
        with self.assertRaises(ValueError) as cm:
            new_group((3, 10, 7)).Gn.get_hecke_reps(5)
        self.assertNotIn("orbit_reps_U", str(cm.exception))

    def test_matrix_groups(self):
        for N, l in ((11, 11), (5, 5), (14, 7)):
            old = old_matrix(3, N)
            G = MatrixGroup(N, grouptype="PSL2")
            ro = old.get_hecke_reps(l)
            rn = H.orbit_reps_U(G, l)
            self.assertEqual(len(rn), l)
            self.assertTrue(all(x.determinant() == l and G._is_in_order(x) for x in rn))
            T_old = H.abelianization_hecke_matrix(G, l, hecke_reps=ro)
            T_new = H.abelianization_hecke_matrix(G, l, hecke_reps=rn)
            self.assertEqual(Qx(T_new.charpoly()), Qx(T_old.charpoly()), (N, l))
            with self.assertRaises(ValueError) as cm:
                G.get_hecke_reps(l)
            self.assertIn("orbit_reps_U", str(cm.exception))
            with self.assertRaises(ValueError):  # no enumeration of elements on MatrixGroup: W_l is not given
                H.atkin_lehner_rep(G, l)
            count("l_divides_N.matrix")

    def test_elements_of_norm_p_of_matrices(self):
        # the conjugates of 2x2 matrices are the adjugates (``matrix.conjugate()`` is complex conjugation)
        G = MatrixGroup(11, grouptype="PSL2")
        reps = G.get_hecke_reps(7)
        E = H.elements_of_norm_p(G, 7)
        self.assertEqual(E, tuple(x.adjugate() for x in reps))
        for i, x in enumerate(E):
            self.assertEqual(x.determinant(), 7)
            for y in E[:i]:
                self.assertFalse(G._is_in_order(x * y**-1))  # distinct classes Gamma \ x
        count("elements_of_norm_p.matrix")


class TestPDividesLevel(unittest.TestCase):
    def test_p_dividing_N_is_refused_before_anything_is_built(self):
        # old: (5, 1, 5), (2, 1, 2) search without end; (5, 6, 5), (3, 10, 3): RuntimeError "Found 0 stable lines"
        with mock.patch.object(bigarith, "_build_groups", side_effect=AssertionError("groups built")):
            for p, D, N in ((5, 1, 5), (2, 1, 2), (5, 6, 5), (3, 10, 3), (3, 1, 9)):
                with self.assertRaises(ValueError) as cm:
                    BigArithGroup.from_orders(p, D, N)
                self.assertIn("must not divide the level", str(cm.exception))
                count("p_divides_N")


class TestSplittingPrecision(unittest.TestCase):
    def test_scratch_lift_is_strict(self):
        # the stored splitting of 7_6_5 is a lift only modulo 7^199: given as ``splitting=``, its lift above 200 must refuse
        require_store()
        from darmonpoints.groups.store import Store

        from ._helpers import STORE

        rec, Gn, Gpn = Store([STORE]).load_parts(7, 6, 5)
        G = BigArithGroup.from_orders(7, 6, 5, Gn=Gn, Gpn=Gpn, splitting=rec.splitting(200))
        with self.assertRaises(PrecisionError):
            G.local_splitting(250)
        count("strict_lift")

    def test_precision_is_the_least_of_I_and_J(self):
        p = 5
        G = BigArithGroup.from_orders(p, 6, 1, seed=2)
        _, I, J, _ = G.local_splitting(200)
        R = Qp(p, 200)
        for name in ("I", "J"):
            II, JJ = I, J
            if name == "I":
                II = I.apply_map(lambda x: R(x).add_bigoh(30), R=R)
            else:
                JJ = J.apply_map(lambda x: R(x).add_bigoh(30), R=R)
            self.assertEqual(min(x.precision_absolute() for x in II.list() + JJ.list()), 30)
            h = BigArithGroup.from_orders(p, 6, 1, seed=2, splitting=(II, JJ))
            self.assertEqual(h._splitting0[0], 30, name)
            _, I2, J2, _ = h.local_splitting(200)
            a, b = G.Gn.B.invariants()
            self.assertEqual(min(x.precision_absolute() for x in I2.list() + J2.list()), 200, name)
            self.assertTrue(all(x.valuation() >= 200 for x in (I2 * I2 - a * I2.parent()(1)).list() if x != 0))
            self.assertTrue(all(x.valuation() >= 200 for x in (J2 * J2 - b * I2.parent()(1)).list() if x != 0))
            count("splitting_one_matrix_inexact")


class TestValidateHeckeReps(unittest.TestCase):
    def test_each_check(self):
        G = BigArithGroup.from_orders(5, 6, 1, seed=2).Gn
        reps = list(G.get_hecke_reps(7))
        self.assertTrue(H.validate_hecke_reps(G, 7, reps, full=True))
        # right norm, not in the order
        y = G.element_of_norm(11, use_magma=False)
        outside = next(z for z in (y * r * y**-1 for r in reps) if not G._is_in_order(z))
        self.assertEqual(outside.reduced_norm(), 7)
        with self.assertRaises(StoredGroupMismatch) as cm:
            H.validate_hecke_reps(G, 7, [outside] + reps[1:])
        self.assertIn("not an element of the order", str(cm.exception))
        # in the order, wrong reduced norm (first and last entry): right count, distinct cosets, only the norm check sees it
        z = G.element_of_norm(11, use_magma=False)
        for i in (0, len(reps) - 1):
            bad = list(reps)
            bad[i] = z
            self.assertTrue(G._is_in_order(z))
            self.assertEqual(z.reduced_norm(), 11)
            for full in (False, True):
                with self.assertRaises(StoredGroupMismatch) as cm:
                    H.validate_hecke_reps(G, 7, bad, full=full)
                self.assertIn("reduced norm 7", str(cm.exception))
        # two adjacent entries in one coset (first pair, last pair), and a non-adjacent pair
        g = G.gens()[0].quaternion_rep
        for i, j in ((1, 0), (len(reps) - 1, len(reps) - 2), (4, 1)):
            bad = list(reps)
            bad[i] = reps[j] * g
            self.assertTrue(H.validate_hecke_reps(G, 7, bad))  # only the full check sees it
            with self.assertRaises(StoredGroupMismatch) as cm:
                H.validate_hecke_reps(G, 7, bad, full=True)
            self.assertIn("same coset", str(cm.exception))
        count("validate_hecke_reps")


@isolated
class TestOldAgainstNew(unittest.TestCase):
    def test_D1_hecke_reps_and_data(self):
        for p, N, ls in ((5, 11, (2, 3, 7)), (7, 1, (2, 3, 5)), (3, 14, (3, 5))):
            old = old_matrix(p, N)
            new = MatrixGroup(N, grouptype="PSL2")
            self.assertEqual([g.quaternion_rep for g in new.gens()], [g.quaternion_rep for g in old.gens()])
            for l in ls:
                set_random_seed(1)
                ro = old.get_hecke_reps(l)
                set_random_seed(1)
                rn = new.get_hecke_reps(l)
                self.assertEqual(rn, ro, (N, l))
                self.assertEqual(len(rn), l + 1)
                d_old = old.get_hecke_data(l, hecke_reps=ro)
                d_new = new.get_hecke_data(l, hecke_reps=rn)
                self.assertEqual(set(d_new), set(d_old), (N, l))
                for k, v in d_old.items():
                    self.assertEqual(d_new[k].quaternion_rep, v.quaternion_rep, (N, l, k))
                    count("D1.data")
                count("D1.reps")

    def test_Up_data_of_the_stored_levels(self):
        require_store()
        for level in SARITH_LEVELS:
            old, G = old_group(level), new_group(level)
            ro, rn = tuple(old.get_Up_reps()), tuple(G.get_Up_reps())
            self.assertEqual(rn, ro, level)
            self.assertEqual(len(G.Gpn.gens()), len(old.Gpn.gens()))
            for gn, go in zip(G.Gpn.gens(), old.Gpn.gens()):
                self.assertEqual(gn.quaternion_rep, go.quaternion_rep)
                for x, y in zip(rn, ro):
                    tn = G.Gpn.get_hecke_ti(x, gn, None, reps=rn)
                    to = old.Gpn.get_hecke_ti(y, go, None, reps=ro)
                    self.assertEqual(tn.quaternion_rep, to.quaternion_rep, level)
                    self.assertIs(tn.parent(), G.Gpn)
                    count("Up.ti")


if __name__ == "__main__":
    unittest.main()
