"""Parametrised copy of level-computations ``tests/test_field_convention.py`` (lc rewrite d7b458d): the tests of the
field-convention functions run against lc ``level_computations.field_convention`` (the reference) and against
``darmonpoints.padic.field_model`` (the new module).

Copied: TestConventionB1, TestLegacy, TestStoredFields (the functions of the module). Not copied:
TestInitPadicField, TestGuards and TestGapFillerField, which test lc's JComputation / JValuesDB / gap filler (they
call lc's own field_convention inside lc, so they cannot be pointed at another module without changing lc).
The square roots of ``embed_order_sqrt`` are taken with the ``our_sqrt`` of the module's side (util for lc, padic.roots
for the new module). lc is needed only for the reference run; the new-module run is self-contained.
"""
import sage.all  # noqa: F401
import os
import unittest

from sage.all import QQ, ZZ, PolynomialRing, Qp, kronecker

from darmonpoints.padic import field_model as new_fc
from darmonpoints.padic.roots import our_sqrt as new_sqrt
from darmonpoints.tests.padic._helpers import count, dump_counts
from darmonpoints.util import our_sqrt as old_sqrt

try:
    from level_computations import field_convention as lc_fc
except ImportError:
    lc_fc = None

PRIMES = (3, 5, 7, 11, 13)
x = PolynomialRing(QQ, "x").gen()


def setUpModule():
    if lc_fc is None and os.environ.get("COMPAT_REQUIRE_LC") == "1":
        raise RuntimeError("level_computations is not importable (COMPAT_REQUIRE_LC=1)")


def tearDownModule():
    dump_counts("test_field_convention_lc")


def inert_discriminants(p, bound=120):
    """Discriminants D < bound (fundamental or not, D = 0, 1 mod 4, not a square) with p inert in Q(sqrt D)."""
    return [D for D in range(5, bound) if D % 4 in (0, 1) and not ZZ(D).is_square() and kronecker(D, p) == -1]


class _Base:
    fc = None
    our_sqrt = None

    def embed_order_sqrt(self, K, D):
        """v0(sqrt D) as darmonpoints embed_order computes it when padic_field=K is given (arithgroup.py, embed_order)."""
        t = PolynomialRing(QQ, names="t").gen()
        F = QQ.extension(t * t - D, names="beta")
        tr, n = F.gen().trace(), F.gen().norm()
        return (tr + type(self).our_sqrt(K(tr * tr - 4 * n))) / 2


class ConventionB1(_Base):
    def test_least_nonresidue(self):
        fc = self.fc
        self.assertEqual([fc.least_nonresidue(p) for p in PRIMES], [2, 2, 3, 2, 2])
        with self.assertRaises(ValueError):
            fc.least_nonresidue(2)

    def test_field(self):
        fc = self.fc
        for p in PRIMES:
            K = fc.convention_field(p, 30)
            self.assertEqual(K.defining_polynomial(exact=True), x ** 2 - fc.least_nonresidue(p))
            self.assertEqual(K.precision_cap(), 30)

    def test_residue_rule(self):
        fc = self.fc
        for p in PRIMES:
            K = fc.convention_field(p, 40)
            for D in inert_discriminants(p):
                s = self.embed_order_sqrt(K, D)
                self.assertEqual(s * s, K(D), (p, D))
                coefficients = (2 * s).polynomial().list()
                self.assertTrue(coefficients[0].is_zero() or coefficients[0].valuation() >= 35, (p, D, coefficients))
                c = ZZ(coefficients[1].residue())
                self.assertTrue(1 <= c <= (p - 1) // 2, (p, D, c))
                self.assertEqual(fc.sqrt_sign(K, D), 1, (p, D))
                count("lc_residue_rule_" + self.label)

    def test_record(self):
        fc = self.fc
        K = fc.convention_field(5, 30)
        r = fc.field_record(K, [8, 12, 53, 12], "B1")
        self.assertEqual(r["padic_field_poly"], [-2, 0, 1])
        self.assertEqual([type(c) for c in r["padic_field_poly"]], [int, int, int])
        self.assertEqual(r["sqrt_convention"], "B1")
        self.assertEqual(r["delta"], 2)
        self.assertEqual(r["sqrt_signs"], {8: 1, 12: 1, 53: 1})

    def test_unknown_convention(self):
        fc = self.fc
        with self.assertRaises(ValueError):
            fc.convention_field(5, 20, "A")
        with self.assertRaises(ValueError):
            fc.convention_field(5, 20, "legacy")  # needs the cocycle discriminant


class Legacy(_Base):
    def test_legacy_models(self):
        """The models of the stored data (S1 REPORT section 3)."""
        fc = self.fc
        expected = {(7, 5): x ** 2 - x - 1, (7, 24): x ** 2 - 6, (7, 69): x ** 2 - x - 17, (5, 8): x ** 2 - 2,
                    (5, 12): x ** 2 - 3, (5, 77): x ** 2 - x - 19, (5, 92): x ** 2 - 23, (5, 53): x ** 2 - x - 13,
                    (3, 8): x ** 2 - 2, (3, 5): x ** 2 - x - 1}
        for (p, D), f in expected.items():
            self.assertEqual(fc.legacy_field(p, D, 20).defining_polynomial(exact=True), f, (p, D))
            self.assertEqual(fc.convention_field(p, 20, "legacy", cocycle_disc=D).defining_polynomial(exact=True), f)

    def test_s1_phase1(self):
        """7_6_5 (24; 5, 69): between the models of 5 and of 24, the sign of sqrt(D) flips for both 24 and 5 (the
        pair is immune) but only for 69 in the pair (24, 69) (S1 REPORT section 1)."""
        fc = self.fc
        K5, K24 = fc.legacy_field(7, 5, 30), fc.legacy_field(7, 24, 30)
        s5 = {D: fc.sqrt_sign(K5, D) for D in (5, 24, 69)}
        s24 = {D: fc.sqrt_sign(K24, D) for D in (5, 24, 69)}
        self.assertEqual(s5[24] * s5[5], s24[24] * s24[5])
        self.assertNotEqual(s5[24] * s5[69], s24[24] * s24[69])

    def test_p3_immune(self):
        """p = 3: the pair products of signs agree in every model (S1 REPORT section 5)."""
        fc = self.fc
        Ds = inert_discriminants(3, 60)
        models = [fc.legacy_field(3, D, 30) for D in (5, 8, 17, 20)] + [fc.convention_field(3, 30)]
        products = [{(a, b): fc.sqrt_sign(K, a) * fc.sqrt_sign(K, b) for a in Ds for b in Ds} for K in models]
        for pr in products[1:]:
            self.assertEqual(pr, products[0])


class StoredFields(_Base):
    def setUp(self):
        self.KA = self.fc.field_from_poly(5, [-2, 0, 1], 20)
        self.KB = self.fc.field_from_poly(5, [-3, 0, 1], 20)

    def entry(self, K):
        return {"Jeven": K(2), "Jodd": K(3), "J0": K(7), "factor": 1}

    def test_stored_field_poly(self):
        fc = self.fc
        data = {"generic_data": {}, 0: self.entry(self.KA), 1: self.entry(self.KA)}
        self.assertEqual(fc.stored_field_poly(data), (QQ(-2), QQ(0), QQ(1)))
        self.assertIsNone(fc.stored_field_poly({"generic_data": {}}))
        self.assertIsNone(fc.stored_field_poly({0: self.entry(Qp(5, 20))}))  # degree 1
        nested = {(8, 0, 53, 1): self.entry(self.KA)}  # as JValuesDB.data
        self.assertEqual(fc.stored_field_poly(nested), (QQ(-2), QQ(0), QQ(1)))
        with self.assertRaises(ValueError):
            fc.stored_field_poly({0: self.entry(self.KA), 1: self.entry(self.KB)})

    def test_field_from_poly_matches_parent(self):
        """A field rebuilt from the stored polynomial is the parent of the stored values (same construction)."""
        fc = self.fc
        K = fc.legacy_field(7, 5, 25)
        poly = fc.field_poly(K)
        self.assertIs(fc.field_from_poly(7, poly, 25), K)

    def test_check_same_field(self):
        fc = self.fc
        a = {0: self.entry(self.KA)}
        fc.check_same_field(a, {1: self.entry(fc.field_from_poly(5, [-2, 0, 1], 40))})  # other precision: same field
        fc.check_same_field({}, a)
        with self.assertRaises(fc.FieldMismatchError):
            fc.check_same_field(a, {1: self.entry(self.KB)})


class NewConventionB1(ConventionB1, unittest.TestCase):
    fc, our_sqrt, label = new_fc, staticmethod(new_sqrt), "new"


class NewLegacy(Legacy, unittest.TestCase):
    fc, our_sqrt, label = new_fc, staticmethod(new_sqrt), "new"


class NewStoredFields(StoredFields, unittest.TestCase):
    fc, our_sqrt, label = new_fc, staticmethod(new_sqrt), "new"


@unittest.skipIf(lc_fc is None, "level_computations not importable")
class LcConventionB1(ConventionB1, unittest.TestCase):
    fc, our_sqrt, label = lc_fc, staticmethod(old_sqrt), "lc"


@unittest.skipIf(lc_fc is None, "level_computations not importable")
class LcLegacy(Legacy, unittest.TestCase):
    fc, our_sqrt, label = lc_fc, staticmethod(old_sqrt), "lc"


@unittest.skipIf(lc_fc is None, "level_computations not importable")
class LcStoredFields(StoredFields, unittest.TestCase):
    fc, our_sqrt, label = lc_fc, staticmethod(old_sqrt), "lc"


if __name__ == "__main__":
    unittest.main()
