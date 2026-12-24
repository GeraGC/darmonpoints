"""WP 2a4 (b): ``MatrixGroup`` derives from ``groups.base.ArithGroup``. The members it newly inherits (C10) against the old
``ArithGroup_rationalmatrix``, the overrides that keep the matrix behaviour, the relation lattice built once, and the
members that raise ``NotImplementedError`` (the old class gives ``AttributeError`` there).
"""
import random
import unittest
from itertools import islice

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, matrix, set_random_seed

from darmonpoints.groups.base import ArithGroup
from darmonpoints.groups.element import GroupElement

from . import _rng_guard
from ._h2 import count, dump_counts
from ._mx import fresh_pair, new_group, old_group, outcome

LEVELS = [1, 2, 5, 6, 11, 15, 55]


def setUpModule():
    _rng_guard.save('mbase')


def tearDownModule():
    _rng_guard.restore('mbase')
    dump_counts("test_matrix_base")


def random_matrix(r, denominators=True):
    ent = lambda: QQ(r.randint(-30, 30)) / (r.choice([1, 1, 2, 3, 4, 5, 6, 7, 10, 12, 25, 49]) if denominators else 1)
    return matrix(QQ, 2, 2, [ent() for _ in range(4)])


class TestClass(unittest.TestCase):
    def test_derives_from_arith_group(self):
        from darmonpoints.groups.matrix import MatrixGroup

        self.assertTrue(issubclass(MatrixGroup, ArithGroup))
        self.assertIsInstance(new_group(11), ArithGroup)
        self.assertEqual([c.__name__ for c in MatrixGroup.__mro__[:2]], ["MatrixGroup", "ArithGroup"])
        count("matrix_base.isinstance")

    def test_members_come_from_the_base(self):
        from darmonpoints.groups.matrix import MatrixGroup

        for name in ("base_ring", "base_field", "quaternion_algebra", "one", "gen", "gens", "ngens", "get_relation_words",
                     "relation_matrix", "get_relation_matrix", "relation_lattice", "check_word", "enumerate_elements",
                     "_denominator", "_denominator_valuation"):
            self.assertNotIn(name, vars(MatrixGroup), name)  # deleted: the base gives it
        for name in ("__call__", "_get_O_basis", "order_discriminant", "_is_in_order", "_quaternion_to_list", "_get_basis_invmat",
                     "_basis_order", "compute_quadratic_embedding", "element_of_norm", "non_positive_unit", "embed_order", "wp_candidates"):
            self.assertIn(name, vars(MatrixGroup), name)  # kept or new override
        self.assertNotIn("_relation_lattice", vars(MatrixGroup))


class TestInheritedMembers(unittest.TestCase):
    def test_get_O_basis_and_order_discriminant_equal_old(self):
        for N in LEVELS:
            for gt in ("SL2", "PSL2"):
                o, n = fresh_pair(N, gt)
                ob, nb = o._get_O_basis(), n._get_O_basis()
                self.assertEqual(ob, nb, (N, gt))
                self.assertEqual([m.parent() for m in ob], [m.parent() for m in nb])
                self.assertEqual(o.order_discriminant(), n.order_discriminant(), (N, gt))
                self.assertEqual(type(o.order_discriminant()), type(n.order_discriminant()))
                self.assertEqual(nb[2][1, 0] if False else nb[2].list()[2], N)  # the level sits in the lower left entry
                self.assertIsNot(n._get_O_basis(), nb)  # a new list at each call
                count("matrix_base.O_basis_levels")
        # the nebentypus form of the level
        from darmonpoints.arithgroup import ArithGroup_rationalmatrix
        from darmonpoints.groups.matrix import MatrixGroup

        o, n = ArithGroup_rationalmatrix((7, [1, 6]), grouptype="PSL2"), MatrixGroup((7, [1, 6]), grouptype="PSL2")
        self.assertEqual(o._get_O_basis(), n._get_O_basis())
        self.assertEqual(o.order_discriminant(), n.order_discriminant())
        count("matrix_base.O_basis_levels")

    def test_denominators_equal_old(self):
        r = random.Random(20261224)
        k = 0
        for N in LEVELS:
            o, n = old_group(N), new_group(N)
            for _ in range(60):
                x = random_matrix(r)
                x.set_immutable()
                self.assertEqual(o._denominator(x), n._denominator(x), (N, x))
                for l in (2, 3, 5, 7, 11):  # by name
                    self.assertEqual(o._denominator_valuation(x, l), n._denominator_valuation(x, l), (N, x, l))
                self.assertEqual(o._quaternion_to_list(x), n._quaternion_to_list(x))
                self.assertEqual(o._is_in_order(x), n._is_in_order(x))
                k += 1
        count("matrix_base.denominators", k)
        self.assertEqual(k, 60 * len(LEVELS))

    def test_denominator_values(self):
        n = new_group(1)
        x = matrix(QQ, 2, 2, [QQ(1) / 4, QQ(1) / 6, 3, QQ(5) / 9])
        self.assertEqual(n._denominator(x), 36)
        self.assertEqual(n._denominator_valuation(x, 2), 2)
        self.assertEqual(n._denominator_valuation(x, 3), 2)
        self.assertEqual(n._denominator_valuation(x, 5), 0)

    def test_not_defined_here_old_gives_attribute_error(self):
        for N in (1, 11):
            o, n = fresh_pair(N)
            for name, args in (("_get_basis_invmat", ()), ("compute_quadratic_embedding", (5,))):
                a = outcome(lambda: getattr(o, name)(*args))  # (the old class has no such attribute at all for the second)
                b = outcome(lambda: getattr(n, name)(*args))
                self.assertEqual(a, ("err", AttributeError), (name, a))  # the old class has no working version
                self.assertEqual(b, ("err", NotImplementedError), (name, b))
                with self.assertRaises(NotImplementedError) as e:
                    getattr(n, name)(*args)
                self.assertTrue(str(e.exception))
                count("matrix_base.not_implemented")
            with self.assertRaises(NotImplementedError) as e:
                n._basis_order()
            self.assertTrue(str(e.exception))
            self.assertFalse(hasattr(o, "_basis_order"))
            count("matrix_base.not_implemented")


class TestOverridesKept(unittest.TestCase):
    def test_call_semantics(self):
        o, n = fresh_pair(11, "SL2")
        g = n.gen(0)
        self.assertIs(n(g), g)  # an own element is returned as it is (the base would copy it)
        self.assertEqual(outcome(n, 0), ("err", AttributeError))
        self.assertEqual(outcome(n, 2), ("err", ValueError))
        self.assertEqual(outcome(n, ZZ(2)), ("err", ValueError))
        self.assertTrue(n(1).is_one() and n(ZZ(1)).is_one())
        self.assertEqual(n([1, 2]).word_rep, [1, 2])
        # the base class behaves differently (copy, NotImplementedError): so the override is needed
        self.assertIsNot(ArithGroup.__call__(n, g), g)
        self.assertEqual(outcome(ArithGroup.__call__, n, 0), ("err", NotImplementedError))
        count("matrix_base.call_semantics")

    def test_other_group_element_translated(self):
        A, B = new_group(11, "SL2"), new_group(55, "SL2")
        x = A([1, 1])  # the generator 1 twice: in Gamma0(11), not nec. in Gamma0(55)
        y = new_group(11, "SL2")(x)
        self.assertIs(y, x)
        self.assertIsInstance(B.gen(0), GroupElement)

    def test_is_in_order_and_quaternion_to_list_are_the_matrix_ones(self):
        n = new_group(5, "SL2")
        self.assertEqual(n._quaternion_to_list(matrix(QQ, 2, [1, 2, 3, 4])), [1, 2, 3, 4])
        self.assertTrue(n._is_in_order(matrix(QQ, 2, [1, 1, 5, 6])))
        self.assertFalse(n._is_in_order(matrix(QQ, 2, [1, 1, 1, 2])))
        self.assertFalse(n._is_in_order(matrix(QQ, 2, [QQ(1) / 2, 1, 5, 6])))


class TestRelationLattice(unittest.TestCase):
    def test_built_once_and_equal_old(self):
        for N in LEVELS:
            o, n = fresh_pair(N)
            self.assertEqual(n._lattice_builds, 0)
            m1 = n.relation_matrix()
            m2 = n.get_relation_matrix()
            L = n.relation_lattice()
            n.relation_matrix()
            n.is_trivial_in_abelianization(n.one()) if n.ngens() else None
            self.assertEqual(n._lattice_builds, 1, N)  # built exactly once
            self.assertIs(n.relation_lattice(), L)
            self.assertEqual(m1, o.get_relation_matrix(), N)
            self.assertEqual(m1, m2)
            self.assertEqual(m1.elementary_divisors(), o.get_relation_matrix().elementary_divisors())
            count("matrix_base.lattice_levels")

    def test_assigning_relation_words_resets_the_lattice(self):
        n = new_group(11).__class__(11, grouptype="PSL2")
        before = n.relation_matrix()
        self.assertEqual(n._lattice_builds, 1)
        words = n.get_relation_words()
        n._relation_words = words + [[1, 1, 1]]
        after = n.relation_matrix()  # stale if the lattice were not reset
        self.assertEqual(after.nrows(), before.nrows() + 1)
        self.assertEqual(n._lattice_builds, 2)
        n._relation_words = words
        self.assertEqual(n.relation_matrix(), before)
        count("matrix_base.lattice_reset")

    def test_relation_words_are_a_copy(self):
        n = new_group(55)
        w = n.get_relation_words()
        self.assertTrue(w)
        w[0].append(1)
        w.append([1])
        self.assertNotEqual(n.get_relation_words(), w)
        self.assertEqual(n.get_relation_words(), old_group(55).get_relation_words())
        self.assertTrue(all(type(x) is tuple for x in n._relation_words))
        count("matrix_base.words_copy")


class TestSequencesUnderSeed(unittest.TestCase):
    def test_enumerate_and_wp_candidates_equal_old(self):
        total = 0
        for N in (1, 11, 15):
            o, n = old_group(N, "PSL2"), new_group(N, "PSL2")
            for seed in (1, 2, 3):
                set_random_seed(seed)
                a = list(islice(o.enumerate_elements(random=True), 80))
                set_random_seed(seed)
                b = list(islice(n.enumerate_elements(random=True), 80))
                self.assertEqual(a, b, (N, seed))
                total += 80
            for p in (2, 3, 5):  # by name
                set_random_seed(11 * N + p)
                a = list(islice(o.generate_wp_candidates(p, p), 40))
                set_random_seed(11 * N + p)
                b = list(islice(n.wp_candidates(p, p), 40))
                self.assertEqual(a, b, (N, p))
                total += 40
        count("matrix_base.sequence_items", total)


if __name__ == "__main__":
    unittest.main()
