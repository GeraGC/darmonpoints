"""WP 2c part ii review fix: Hecke representatives and data of the Fuchsian groups over real quadratic fields, against the old classes
(no Magma), and the number-field branch of ``number_of_hecke_reps``.
"""
import multiprocessing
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
                if P + F.ideal(new.discriminant) == F.ideal(1):  # divides the level only: U_l (author decision 12)
                    self.assertEqual(number_of_hecke_reps(new, P.gens_reduced()[0]), P.norm(), (lab, P))
                    count("nf_hecke.level")
                else:
                    with self.assertRaises(ValueError):
                        number_of_hecke_reps(new, P.gens_reduced()[0])
                    count("nf_hecke.ramified")


    def test_l_dividing_the_level(self):
        pairs = {lab: (old, new) for lab, old, new in built()}
        # the first element of norm 3 does not normalise the order: U_3, the same as the old code
        old, new = pairs["Q(sqrt5) (r,-1) N=3"]
        l = new.F.ideal(3).gens_reduced()[0]
        set_random_seed(1)
        ro = old.get_hecke_reps(l, use_magma=False)
        set_random_seed(1)
        rn = new.get_hecke_reps(l)
        self.assertEqual(len(rn), 9)
        self.assertEqual(rn, ro)
        d_old = old.get_hecke_data(l, hecke_reps=ro, use_magma=False)
        d_new = new.get_hecke_data(l, hecke_reps=rn)
        self.assertEqual(set(d_new), set(d_old))
        for k, v in d_old.items():
            self.assertEqual(d_new[k].quaternion_rep, v.quaternion_rep, k)
        count("nf_hecke.U_l")
        # here it does: one coset only, the old loop does not end (not called). In a child, so that a missing check fails.
        new = pairs["Q(sqrt2) (1+s,-1) N=(3)"][1]
        l = new.F.ideal(3).gens_reduced()[0]

        def child(q):
            try:
                new.get_hecke_reps(l)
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
            self.fail("get_hecke_reps does not end although the first element of norm l normalises the order")
        self.assertIn("normalises the order", q.get(timeout=10))
        count("nf_hecke.normalising")


if __name__ == "__main__":
    unittest.main()
