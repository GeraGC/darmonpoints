"""Unit tests of the comparison rules (pure Sage p-adics, no data, no Magma)."""
import unittest

from sage.all import Qp, ZZ

from darmonpoints.tests.golden import rules as R


class TestRules(unittest.TestCase):
    def setUp(self):
        self.K = Qp(5, 60)
        self.p = 5

    def test_min_precision(self):
        self.assertEqual(R.min_precision(700, 699, None, 698), 698)
        with self.assertRaises(ValueError):
            R.min_precision(None)

    def test_exact(self):
        self.assertTrue(R.exact_equal([1, {"a": (2, 3)}], [1, {"a": (2, 3)}]))
        with self.assertRaises(R.RuleViolation):
            R.exact_equal([1, 2], [1, 3])

    def test_digits_min_precision(self):
        K = self.K
        x = K(7 + 3 * 5 ** 40, 60)
        y = K(7, 60) + K(5 ** 50 * 3, 60)
        n = R.agree_to_min_precision(x, y, stored_precisions=(40,), what="t")        # needs only 40 digits
        self.assertGreaterEqual(n, 40)
        with self.assertRaises(R.RuleViolation):
            R.agree_to_min_precision(x, y, stored_precisions=(60,))                   # would need 60
        z = K(7, 60)
        self.assertGreaterEqual(R.agree_to_min_precision(z, K(7, 58), margin=0), 58)  # precision of the shorter file

    def test_cross_backend_jp_jq(self):
        K = self.K
        a = {"Jp": K(3 + 5 ** 55), "Jq": K(11)}
        b = {"Jp": K(3), "Jq": K(11 + 5 ** 57)}
        self.assertEqual(set(R.cross_backend(a, b, 5, N=50)), {"Jp", "Jq"})
        with self.assertRaises(R.RuleViolation):
            R.cross_backend(a, b, 5, N=56)                                           # Jp only to 55 digits

    def test_unit_lattice(self):
        K, p = self.K, self.p
        ref = {"Jeven": K(2 + 5), "Jodd": K(3 + 2 * 5), "J0": K(7)}
        C = K(6 + 5 ** 2)                                                            # a unit, n = 2
        n = 2
        new = {"Jeven": ref["Jeven"] * C ** (p * n), "Jodd": ref["Jodd"] * C ** n, "J0": ref["J0"] * C ** ((1 - p) * n)}
        self.assertEqual(R.unit_lattice(new, ref, p, what="lattice").valuation(), 0)
        lf_new, lf_ref = R.lift_free(new["Jeven"], new["Jodd"], new["J0"], p), R.lift_free(ref["Jeven"], ref["Jodd"], ref["J0"], p)
        self.assertEqual(set(R.cross_backend(lf_new, lf_ref, p, N=55)), {"Jp", "Jq"})   # the invariants do not move
        bad = dict(new, J0=new["J0"] * 2)
        with self.assertRaises(R.RuleViolation):
            R.unit_lattice(bad, ref, p)

    def test_epsilon_factor(self):
        K = self.K
        eps = K(2 + 5)                                                               # stand-in for a fundamental unit
        self.assertEqual(R.epsilon_factor(eps ** 24, eps, recorded=24), 24)
        self.assertEqual(R.epsilon_factor(eps ** -24, eps), -24)
        self.assertEqual(R.epsilon_factor(K(1), eps), 0)
        with self.assertRaises(R.RuleViolation):
            R.epsilon_factor(eps ** 12, eps)                                         # outside the allowed set
        with self.assertRaises(R.RuleViolation):
            R.epsilon_factor(eps ** 24, eps, recorded=-24)                           # differs from the recorded one

    def test_inversion_hecke_only(self):
        K = self.K
        x, y = K(3 + 5), 1 / K(3 + 5)
        cmp = lambda a, b: R.agree_to_min_precision(a, b)
        self.assertTrue(R.up_to_inversion(x, y, True, cmp))
        self.assertFalse(R.up_to_inversion(x, x, True, cmp))
        with self.assertRaises(R.RuleViolation):
            R.up_to_inversion(x, y, False, cmp)

    def test_floor_digits(self):
        K = self.K
        lo = K(7, 3)
        with self.assertRaises(R.RuleViolation):
            R.agree_to_min_precision(lo, K(7, 3))                                     # precision-3 pair: below the floor
        with self.assertRaises(R.RuleViolation):
            R.epsilon_factor(K(1, 3), K(2 + 5))                                       # low-precision ratio

    def test_unit_lattice_eps(self):
        K, p = self.K, self.p
        eps = K(2 + 5)
        ref = {"Jeven": K(2 + 5), "Jodd": K(3 + 2 * 5), "J0": K(7)}
        def mk(C, n=1):
            return {"Jeven": ref["Jeven"] * C ** (p * n), "Jodd": ref["Jodd"] * C ** n, "J0": ref["J0"] * C ** ((1 - p) * n)}
        R.unit_lattice(mk(eps ** 24), ref, p, eps=eps)                                # an eps^24 move is allowed
        with self.assertRaises(R.RuleViolation):
            R.unit_lattice(mk(K(6 + 5 ** 2)), ref, p, eps=eps)                        # consistent unit, not an eps power

    def test_lindep_timezone(self):
        self.assertTrue(R.lindep_exact_allowed({"commit_date": "2026-11-16T17:12:06Z"}))      # = 18:12:06 CET
        self.assertFalse(R.lindep_exact_allowed({"commit_date": "2026-11-16T17:12:05Z"}))
        self.assertTrue(R.lindep_exact_allowed({"commit_date": "2026-11-16T18:12:06"}))

    def test_lindep_provenance(self):
        self.assertFalse(R.lindep_exact_allowed(None))
        self.assertFalse(R.lindep_exact_allowed({"commit_date": "2026-11-15T10:00:00"}))
        self.assertTrue(R.lindep_exact_allowed({"commit_date": "2026-11-16T18:12:06+01:00"}))
        with self.assertRaises(R.RuleViolation):
            R.require_lindep_exact({}, "old file")


if __name__ == "__main__":
    unittest.main()
