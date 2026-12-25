"""WP 2c part i: the prime named explicitly (p = 3, 5, 7; the stored levels have no other prime; p = 2 has no S-arithmetic
level: the tree is tested at p = 2 in test_bt_tree and ``from_parts`` / ``local_splitting`` refuse p = 2 in
test_bigarith_stored). Each test runs the precision-sensitive functions (``embed`` at precision 1, 2, 3, 10, 20, 60,
``edge_from_quaternion``, ``reduce_in_amalgam``) on the stored levels of that prime and compares with the old object.
The amalgam at p = 2 is not covered: no group exists there.
"""
import unittest

import sage.all  # noqa: F401

from ._helpers import PRIMES, count, dump_counts, exact_matrix, isolated, label, new_group, old_group, random_quaternions, rng, seed_of
from .test_amalgam import products


def tearDownModule():
    dump_counts("test_named_primes")


class Named:
    p = None

    def test_functions_equal_old(self):
        for level in PRIMES[self.p]:
            self.assertEqual(level[0], self.p)
            old, G = old_group(level), new_group(level)
            r = rng(seed_of("named%d" % self.p + label(level)))
            for q in random_quaternions(G, r, 60):
                for prec in (1, 2, 3, 10, 20, 60):
                    self.assertEqual(exact_matrix(G.embed(q, prec)), exact_matrix(old.embed(q, prec)), (level, q, prec))
                    count("named.embed.p%d" % self.p)
                self.assertEqual(G.edge_from_quaternion(q), old.edge_from_quaternion(q))
                count("named.edge.p%d" % self.p)
            for x in products(G, r, 60, 10):
                self.assertEqual(G.reduce_in_amalgam(x, return_word=True), old.reduce_in_amalgam(x, return_word=True))
                count("named.reduce.p%d" % self.p)
            self.assertEqual(G.BT._p, self.p)
            self.assertEqual(len(G.get_BT_reps()), self.p + 1)
            self.assertEqual(len(G.get_Up_reps()), self.p)


@isolated
class TestP3(Named, unittest.TestCase):
    p = 3


@isolated
class TestP5(Named, unittest.TestCase):
    p = 5


@isolated
class TestP7(Named, unittest.TestCase):
    p = 7


if __name__ == "__main__":
    unittest.main()
