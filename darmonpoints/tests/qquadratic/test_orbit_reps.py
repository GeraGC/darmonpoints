"""``orbit_reps_T/U`` of level-computations on the stored groups, with the oracle and the bundled Q-Quadratic."""
import os
import unittest

import sage.all  # noqa: F401

from . import sessions as S

CASES = {"7_6_5": (7, 6, 5), "3_10_1": (3, 10, 1)}
ELLS = [7, 11, 13]


class TestOrbitReps(unittest.TestCase):
    def test_orbit_reps(self):
        try:
            import arith_group_store
            from level_computations import hecke_killers as hk
        except ImportError as e:
            S.require(self, False, "no level-computations: %s" % e)
        S.require(self, os.path.isfile(os.path.join(S.ORACLE, "qquadratic.gp")), "no oracle Q-Quadratic")
        oracle, bundle = S.Session("oracle"), S.Session("bundle")
        n_T = n_U = 0
        for name, (p, D, N) in CASES.items():
            G = arith_group_store.load_arith_group(p, D, N, check_orders=True)
            self.assertIsNotNone(G, "no stored group " + name)
            Gn = G.Gn  # level N
            for ell in ELLS:
                with self.subTest(case=name, ell=ell):
                    if (D * N) % ell:
                        a = hk.orbit_reps_T(Gn, D, N, ell, oracle.gp)
                        b = hk.orbit_reps_T(Gn, D, N, ell, bundle.gp)
                        self.assertEqual(len(b), ell + 1)
                        self.assertEqual([list(x) for x in a], [list(x) for x in b])
                        n_T += len(b)
            for ell in [q for q in (5,) if N % q == 0]:  # U_l needs l | N and uses no GP
                self.assertEqual(len(hk.orbit_reps_U(Gn, ell)), ell)
                n_U += ell
        print("\norbit_reps_T: %d representatives compared; orbit_reps_U: %d built (no GP)" % (n_T, n_U))


if __name__ == "__main__":
    unittest.main()
