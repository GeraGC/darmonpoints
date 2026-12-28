"""WP 2c part ii review fix: Hecke representatives and data of the Fuchsian groups over real quadratic fields, against the old classes
(no Magma), and the number-field branch of ``number_of_hecke_reps``.
"""
import unittest

import sage.all  # noqa: F401
from sage.all import set_random_seed

from darmonpoints.groups.hecke_reps import number_of_hecke_reps

from ._h2 import count, dump_counts
from .test_nf import built


def tearDownModule():
    dump_counts("test_hecke_reps_nf")


class TestNFHecke(unittest.TestCase):
    def test_reps_and_data_equal_old(self):
        pairs = built()
        self.assertGreaterEqual(len(pairs), 4)
        for lab, old, new in pairs:
            F, disc = new.F, new.order_discriminant()
            primes = F.primes_of_bounded_norm(31)
            ls = [P.gens_reduced()[0] for P in primes if not P.divides(disc) and P.norm() > 2][:2]
            self.assertEqual(len(ls), 2)
            for l in ls:
                nl = F.ideal(l).norm()
                self.assertEqual(number_of_hecke_reps(new, l), nl + 1, (lab, l))
                set_random_seed(1)
                ro = old.get_hecke_reps(l, use_magma=False)
                set_random_seed(1)
                rn = new.get_hecke_reps(l)
                self.assertEqual(len(rn), nl + 1, (lab, l))
                self.assertEqual(rn, ro, (lab, l))
                for i, x in enumerate(rn):
                    self.assertTrue(new._is_in_order(x))
                    self.assertEqual(F.ideal(x.reduced_norm()), F.ideal(l))
                    for y in rn[:i]:
                        self.assertFalse(new._is_in_order(x**-1 * y))
                d_old = old.get_hecke_data(l, hecke_reps=ro, use_magma=False)
                d_new = new.get_hecke_data(l, hecke_reps=rn)
                self.assertEqual(set(d_new), set(d_old), (lab, l))
                for k, v in d_old.items():
                    self.assertEqual(d_new[k].quaternion_rep, v.quaternion_rep, (lab, l, k))
                    count("nf_hecke.data")
                count("nf_hecke.reps")
            for P in (P for P in primes if P.divides(disc)):
                with self.assertRaises(ValueError):
                    number_of_hecke_reps(new, P.gens_reduced()[0])
                count("nf_hecke.ramified")


if __name__ == "__main__":
    unittest.main()
