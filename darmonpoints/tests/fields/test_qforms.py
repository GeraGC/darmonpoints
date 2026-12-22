"""``fields.qforms`` against PARI, Sage and the class field construction."""
import random
import unittest

import sage.all  # noqa: F401
from sage.all import ZZ, pari
from sage.quadratic_forms.binary_qf import BinaryQF_reduced_representatives

from darmonpoints.fields import class_fields as cf
from darmonpoints.fields import qforms as qf


def _discriminants(rng, n):
    out = [-3, -4, -12, -16, -23, -27, -84, 5, 8, 12, 13, 20, 32, 45, 48, 125, 140, 229, 588, 392, 1452, 4332]
    while len(out) < n:
        D = rng.randint(-3000, 3000)
        if D % 4 in (0, 1) and D != 0 and not ZZ(D).is_square():
            out.append(D)
    return out


class QFormsTests(unittest.TestCase):
    def test_reduced_forms_equal_sage(self):
        for D in _discriminants(random.Random(1), 150):
            old = [tuple(f) for f in BinaryQF_reduced_representatives(D, primitive_only=True)]
            new = qf.reduced_forms(D)
            self.assertEqual(new, old, D)
            for a, b, c in new:
                self.assertEqual(b * b - 4 * a * c, D)
                self.assertEqual(ZZ(a).gcd(b).gcd(c), 1)
                if D < 0:
                    self.assertGreater(a, 0)

    def test_class_numbers(self):
        for D in _discriminants(random.Random(2), 300):
            h = qf.class_number(D)
            self.assertEqual(h, pari.qfbclassno(D), D)
            narrow = qf.narrow_class_number(D)
            self.assertEqual(narrow, len(BinaryQF_reduced_representatives(D, primitive_only=True)), D)
            if D > 0:
                self.assertEqual(narrow, cf.narrow_ring_class_number(D), D)
            inv = qf.class_group_invariants(D)
            self.assertEqual(ZZ.prod(inv), h, D)

    def test_rejects_non_discriminants(self):
        for D in (0, 1, 4, 9, 3, 2, 7, -1, -2, 36):
            for f in (qf.reduced_forms, qf.class_number, qf.narrow_class_number, qf.class_group_invariants):
                with self.assertRaises(ValueError, msg=(f.__name__, D)):
                    f(D)


if __name__ == "__main__":
    unittest.main()
