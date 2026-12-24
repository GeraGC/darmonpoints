"""WP 2a4 (f): every row of the ``embed_order`` error table of ``groups/README.md`` (old defect (h)), old and new.

The table lists, for each (group, D) with `p` dividing the discriminant of `K = \\QQ(\\sqrt D)` (and some rows where
`F(\\sqrt D)` does not embed in the algebra at all), ``(class, raising function, start of the message)`` of ``embed_order``.
The rows are recomputed here and compared exactly: the class alone does not tell Sage's generic ``NotImplementedError``
(raised in ``create_object``: "Extensions by general polynomials not yet supported") from the named one
(``our_sqrt``: "square roots for p = 2 ..."; ``compute_quadratic_embedding``: "Only the maximal order ...").
"""
import unittest

import sage.all  # noqa: F401

from ._embed_table import CASES, classify
from . import _rng_guard
from ._h2 import count, dump_counts
from .test_base_ii import big_subjects

TABLE = {
    ('Gn(2, 15, 1)', 2): (('AssertionError', 'our_algdep', ''), ('NotImplementedError', 'our_sqrt', 'square roots for p = 2 are imp')),
    ('Gn(2, 15, 1)', 3): (('NotImplementedError', 'create_object', 'Extensions by general polynomi'), ('NotImplementedError', 'create_object', 'Extensions by general polynomi')),
    ('Gn(2, 15, 1)', 6): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(24)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gn(2, 15, 1)', 7): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(28)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gn(2, 15, 1)', 8): (('AssertionError', 'our_algdep', ''), ('NotImplementedError', 'our_sqrt', 'square roots for p = 2 are imp')),
    ('Gn(2, 15, 1)', 10): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(40)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gn(2, 15, 1)', 11): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(44)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gn(2, 15, 1)', 12): (('NotImplementedError', 'create_object', 'Extensions by general polynomi'), ('NotImplementedError', 'create_object', 'Extensions by general polynomi')),
    ('Gn(2, 15, 1)', 14): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(56)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gn(2, 15, 1)', 15): (('NotImplementedError', 'create_object', 'Extensions by general polynomi'), ('NotImplementedError', 'create_object', 'Extensions by general polynomi')),
    ('Gn(2, 15, 1)', 24): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(24)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gn(2, 15, 1)', 60): (('NotImplementedError', 'create_object', 'Extensions by general polynomi'), ('NotImplementedError', 'create_object', 'Extensions by general polynomi')),
    ('Gpn(2, 15, 1)', 2): (('AssertionError', 'our_algdep', ''), ('NotImplementedError', 'our_sqrt', 'square roots for p = 2 are imp')),
    ('Gpn(2, 15, 1)', 3): (('NotImplementedError', 'create_object', 'Extensions by general polynomi'), ('NotImplementedError', 'create_object', 'Extensions by general polynomi')),
    ('Gpn(2, 15, 1)', 6): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(24)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gpn(2, 15, 1)', 7): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(28)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gpn(2, 15, 1)', 8): (('AssertionError', 'our_algdep', ''), ('NotImplementedError', 'our_sqrt', 'square roots for p = 2 are imp')),
    ('Gpn(2, 15, 1)', 10): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(40)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gpn(2, 15, 1)', 11): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(44)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gpn(2, 15, 1)', 12): (('NotImplementedError', 'create_object', 'Extensions by general polynomi'), ('NotImplementedError', 'create_object', 'Extensions by general polynomi')),
    ('Gpn(2, 15, 1)', 14): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(56)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gpn(2, 15, 1)', 15): (('NotImplementedError', 'create_object', 'Extensions by general polynomi'), ('NotImplementedError', 'create_object', 'Extensions by general polynomi')),
    ('Gpn(2, 15, 1)', 24): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(24)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gpn(2, 15, 1)', 60): (('NotImplementedError', 'create_object', 'Extensions by general polynomi'), ('NotImplementedError', 'create_object', 'Extensions by general polynomi')),
    ('Gn(2, 21, 1)', 2): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(8)) does not embed in t'), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gn(2, 21, 1)', 3): (('NotImplementedError', 'create_object', 'Extensions by general polynomi'), ('NotImplementedError', 'create_object', 'Extensions by general polynomi')),
    ('Gn(2, 21, 1)', 6): (('AssertionError', 'our_sqrt', ''), ('NotImplementedError', 'our_sqrt', 'square roots for p = 2 are imp')),
    ('Gn(2, 21, 1)', 7): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(28)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gn(2, 21, 1)', 8): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(8)) does not embed in t'), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gn(2, 21, 1)', 10): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(40)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gn(2, 21, 1)', 11): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(44)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gn(2, 21, 1)', 12): (('NotImplementedError', 'create_object', 'Extensions by general polynomi'), ('NotImplementedError', 'create_object', 'Extensions by general polynomi')),
    ('Gn(2, 21, 1)', 14): (('AssertionError', 'our_sqrt', ''), ('NotImplementedError', 'our_sqrt', 'square roots for p = 2 are imp')),
    ('Gn(2, 21, 1)', 15): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(60)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gn(2, 21, 1)', 24): (('AssertionError', 'our_sqrt', ''), ('NotImplementedError', 'our_sqrt', 'square roots for p = 2 are imp')),
    ('Gn(2, 21, 1)', 60): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(60)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gpn(2, 21, 1)', 2): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(8)) does not embed in t'), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gpn(2, 21, 1)', 3): (('NotImplementedError', 'create_object', 'Extensions by general polynomi'), ('NotImplementedError', 'create_object', 'Extensions by general polynomi')),
    ('Gpn(2, 21, 1)', 6): (('AssertionError', 'our_sqrt', ''), ('NotImplementedError', 'our_sqrt', 'square roots for p = 2 are imp')),
    ('Gpn(2, 21, 1)', 7): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(28)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gpn(2, 21, 1)', 8): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(8)) does not embed in t'), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gpn(2, 21, 1)', 10): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(40)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gpn(2, 21, 1)', 11): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(44)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gpn(2, 21, 1)', 12): (('NotImplementedError', 'create_object', 'Extensions by general polynomi'), ('NotImplementedError', 'create_object', 'Extensions by general polynomi')),
    ('Gpn(2, 21, 1)', 14): (('AssertionError', 'our_sqrt', ''), ('NotImplementedError', 'our_sqrt', 'square roots for p = 2 are imp')),
    ('Gpn(2, 21, 1)', 15): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(60)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gpn(2, 21, 1)', 24): (('AssertionError', 'our_sqrt', ''), ('NotImplementedError', 'our_sqrt', 'square roots for p = 2 are imp')),
    ('Gpn(2, 21, 1)', 60): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(60)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gn(3, 10, 1)', 3): (('AssertionError', 'our_algdep', ''), ('AssertionError', 'our_algdep', '')),
    ('Gn(3, 10, 1)', 6): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(24)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gn(3, 10, 1)', 12): (('AssertionError', 'our_algdep', ''), ('AssertionError', 'our_algdep', '')),
    ('Gn(3, 10, 1)', 15): (('TypeError', 'our_algdep', "'sage.rings.integer.Integer' o"), ('TypeError', 'our_algdep', "'sage.rings.integer.Integer' o")),
    ('Gn(3, 10, 1)', 21): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(21)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 1 and no')),
    ('Gn(3, 10, 1)', 24): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(24)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gn(3, 10, 1)', 30): (('AssertionError', 'our_algdep', ''), ('AssertionError', 'our_algdep', '')),
    ('Gn(3, 10, 1)', 60): (('TypeError', 'our_algdep', "'sage.rings.integer.Integer' o"), ('TypeError', 'our_algdep', "'sage.rings.integer.Integer' o")),
    ('Gpn(3, 10, 1)', 3): (('AssertionError', 'our_algdep', ''), ('AssertionError', 'our_algdep', '')),
    ('Gpn(3, 10, 1)', 6): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(24)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gpn(3, 10, 1)', 12): (('AssertionError', 'our_algdep', ''), ('AssertionError', 'our_algdep', '')),
    ('Gpn(3, 10, 1)', 15): (('AssertionError', 'our_algdep', ''), ('AssertionError', 'our_algdep', '')),
    ('Gpn(3, 10, 1)', 21): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(21)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 1 and no')),
    ('Gpn(3, 10, 1)', 24): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(24)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gpn(3, 10, 1)', 30): (('AssertionError', 'our_algdep', ''), ('AssertionError', 'our_algdep', '')),
    ('Gpn(3, 10, 1)', 60): (('AssertionError', 'our_algdep', ''), ('AssertionError', 'our_algdep', '')),
    ('Gn(5, 6, 1)', 5): (('NotImplementedError', 'create_object', 'Extensions by general polynomi'), ('NotImplementedError', 'create_object', 'Extensions by general polynomi')),
    ('Gn(5, 6, 1)', 10): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(40)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gn(5, 6, 1)', 15): (('TypeError', 'our_algdep', "'sage.rings.integer.Integer' o"), ('TypeError', 'our_algdep', "'sage.rings.integer.Integer' o")),
    ('Gn(5, 6, 1)', 20): (('NotImplementedError', 'compute_quadratic_embedding', 'Only the maximal order of Q(sq'), ('NotImplementedError', 'compute_quadratic_embedding', 'Only the maximal order of Q(sq')),
    ('Gn(5, 6, 1)', 30): (('TypeError', 'our_algdep', "'sage.rings.integer.Integer' o"), ('TypeError', 'our_algdep', "'sage.rings.integer.Integer' o")),
    ('Gn(5, 6, 1)', 35): (('TypeError', 'our_algdep', "'sage.rings.integer.Integer' o"), ('TypeError', 'our_algdep', "'sage.rings.integer.Integer' o")),
    ('Gn(5, 6, 1)', 60): (('TypeError', 'our_algdep', "'sage.rings.integer.Integer' o"), ('TypeError', 'our_algdep', "'sage.rings.integer.Integer' o")),
    ('Gpn(5, 6, 1)', 5): (('NotImplementedError', 'create_object', 'Extensions by general polynomi'), ('NotImplementedError', 'create_object', 'Extensions by general polynomi')),
    ('Gpn(5, 6, 1)', 10): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(40)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gpn(5, 6, 1)', 15): (('AssertionError', 'our_algdep', ''), ('AssertionError', 'our_algdep', '')),
    ('Gpn(5, 6, 1)', 20): (('NotImplementedError', 'compute_quadratic_embedding', 'Only the maximal order of Q(sq'), ('NotImplementedError', 'compute_quadratic_embedding', 'Only the maximal order of Q(sq')),
    ('Gpn(5, 6, 1)', 30): (('AssertionError', 'our_algdep', ''), ('AssertionError', 'our_algdep', '')),
    ('Gpn(5, 6, 1)', 35): (('AssertionError', 'our_algdep', ''), ('AssertionError', 'our_algdep', '')),
    ('Gpn(5, 6, 1)', 60): (('AssertionError', 'our_algdep', ''), ('AssertionError', 'our_algdep', '')),
    ('Gn(7, 6, 5)', 7): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(28)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gn(7, 6, 5)', 14): (('TypeError', 'our_algdep', "'sage.rings.integer.Integer' o"), ('TypeError', 'our_algdep', "'sage.rings.integer.Integer' o")),
    ('Gn(7, 6, 5)', 21): (('NotImplementedError', 'create_object', 'Extensions by general polynomi'), ('NotImplementedError', 'create_object', 'Extensions by general polynomi')),
    ('Gn(7, 6, 5)', 28): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(28)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gn(7, 6, 5)', 35): (('TypeError', 'our_algdep', "'sage.rings.integer.Integer' o"), ('TypeError', 'our_algdep', "'sage.rings.integer.Integer' o")),
    ('Gn(7, 6, 5)', 56): (('TypeError', 'our_algdep', "'sage.rings.integer.Integer' o"), ('TypeError', 'our_algdep', "'sage.rings.integer.Integer' o")),
    ('Gpn(7, 6, 5)', 7): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(28)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gpn(7, 6, 5)', 14): (('AssertionError', 'our_algdep', ''), ('AssertionError', 'our_algdep', '')),
    ('Gpn(7, 6, 5)', 21): (('NotImplementedError', 'create_object', 'Extensions by general polynomi'), ('NotImplementedError', 'create_object', 'Extensions by general polynomi')),
    ('Gpn(7, 6, 5)', 28): (('ValueError', '_element_with_minpoly_by_principalization', 'F(sqrt(28)) does not embed in '), ('NoSuchElementError', 'element_with_minpoly', 'No element with trace 0 and no')),
    ('Gpn(7, 6, 5)', 35): (('AssertionError', 'our_algdep', ''), ('AssertionError', 'our_algdep', '')),
    ('Gpn(7, 6, 5)', 56): (('AssertionError', 'our_algdep', ''), ('AssertionError', 'our_algdep', '')),
}


def setUpModule():
    _rng_guard.save('embtab')


def tearDownModule():
    _rng_guard.restore('embtab')
    dump_counts("test_embed_order_table")


def key(t):
    return (t[0],) if t[0] == "ok" else (t[0], t[1], t[2][:30])


class TestEmbedOrderErrorTable(unittest.TestCase):
    def test_every_row(self):
        seen = 0
        for label, p, old, new in big_subjects():
            for D in CASES[p]:
                eo, en = TABLE[(label, D)]
                self.assertEqual(key(classify(old, p, D)), eo, ("old", label, D))
                self.assertEqual(key(classify(new, p, D)), en, ("new", label, D))
                seen += 1
                count("embed_order_table.p%d" % p)
        self.assertEqual(seen, len(TABLE))

    def test_the_table_separates_the_error_kinds(self):
        """Pin what the README says: at p = 2 there are rows of Sage's generic ``NotImplementedError`` (``create_object``)
        and rows of the named one (``our_sqrt`` in the new code); the old code gives ``AssertionError`` where the new code
        names the limitation."""
        p2 = [(o, n) for (label, D), (o, n) in TABLE.items() if label.split("(")[1].startswith("2,")]
        self.assertTrue(any(n[:2] == ("NotImplementedError", "create_object") for o, n in p2))
        self.assertTrue(any(n[:2] == ("NotImplementedError", "our_sqrt") for o, n in p2))
        self.assertTrue(any(o[0] == "AssertionError" and n[0] == "NotImplementedError" for o, n in p2))
        count("embed_order_table.kinds")


if __name__ == "__main__":
    unittest.main()
