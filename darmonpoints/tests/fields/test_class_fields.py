"""``fields.class_fields`` against level-computations (``class_fields``, ``dvk_wrappers``) and the old
``darmonvonk``/``util`` functions. The sweep over all stored pairs is a separate script (WP 1c report)."""
import random
import unittest
from unittest import mock

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, NumberField, PolynomialRing, QuadraticField, pari

import darmonpoints.darmonvonk as dvk
import darmonpoints.util as util
from darmonpoints.fields import class_fields as cf
from darmonpoints.fields import qforms

from .common import lc_module, outcome

_Qx = PolynomialRing(QQ, "x")

DISCS = [3, 5, 8, 12, 13, 17, 21, 24, 28, 29, 33, 40, 53, 56, 60, 65, 76, 77, 85, 92, 101, 104, 140, 165, 229]
# 117, 189: conductor 3 where the integers prime to f give a relation in the ray class group
NONFUND = [20, 45, 48, 32, 128, 252, 125, 605, 300, 588, 392, 1452, 117, 189]
# cyclic, non-cyclic, non-fundamental, radicand and h+ = 1 pairs
PAIRS = [(5, 8), (5, 12), (8, 92), (92, 8), (53, 77), (5, 101), (3, 13), (5, 140), (8, 140), (140, 5), (60, 5),
         (5, 165), (5, 20), (92, 588), (8, 392), (53, 588), (5, 45), (13, 24), (12, 5), (8, 77)]


def _units_key(units):
    return sorted(str(u) for u in units)


class BasicTests(unittest.TestCase):
    def test_discriminant_conductor(self):
        rng = random.Random(1)
        inputs = DISCS + NONFUND + [-3, -4, -12, -27, 2, 27, 1452, 4332]
        inputs += [rng.randint(-5000, 5000) or 7 for _ in range(400)]
        lc = lc_module("level_computations.class_fields")
        for D in inputs:
            if ZZ(D).is_square():
                continue
            self.assertEqual(cf.discriminant_conductor(D), util.discriminant_conductor(D), D)
            self.assertEqual(cf.discriminant_conductor(D), lc.discriminant_conductor(D), D)

    def test_ray_class_field_polynomial(self):
        for D in [5, 3, 8, 12, -23, -4, 140, 92]:
            for c in (1, 2, 3) + ((5,) if D in (5, -4) else ()):  # degrees stay small
                K = QuadraticField(D, "a")
                # outcomes: PARI 2.17 fails on (140, 2) ("impossible inverse"), in the old function and the new one
                self.assertEqual(outcome(cf.ray_class_field_polynomial, K, c),
                                 outcome(util.ray_class_field_polynomial, K, c), (D, c))

    def test_narrow_polys_and_groups(self):
        lc = lc_module("level_computations.class_fields")
        for D in DISCS:
            self.assertEqual(cf.narrow_hcf_poly(D), lc.narrow_hcf_poly(D), D)
        for D in DISCS + NONFUND:
            self.assertEqual(cf.narrow_ring_class_number(D), lc.narrow_ring_class_number(D), D)
            (b1, H1), (b2, H2) = cf.narrow_ring_class_group(D), lc.narrow_ring_class_group(D)
            self.assertEqual(str(H1), str(H2), D)
        for D in [5, 12, 13, 24, 140] + NONFUND[:8]:
            self.assertEqual(cf.narrow_ring_class_poly(D), lc.narrow_ring_class_poly(D), D)
        for D in (588, 20):
            with self.assertRaises(ValueError):
                cf.narrow_hcf_poly(D)
            with self.assertRaises(ValueError):
                cf.NarrowHCF(D)

    def test_cyclic_and_trivial(self):
        dvkw = lc_module("dvk_wrappers")
        for D in DISCS + NONFUND:
            self.assertEqual(cf.narrow_class_group_is_cyclic(D), dvkw.narrow_class_group_is_cyclic(D), D)
        for D1, D2 in PAIRS:
            self.assertEqual(cf.trivial_subfield_poly(D1, D2), _Qx(dvkw.trivial_subfield_poly(D1, D2)), (D1, D2))


class OrderDiscriminantTests(unittest.TestCase):
    def test_conductors_multiply(self):
        cases = {(5, 1): 5, (3, 1): 3, (3, 7): 588, (12, 7): 588, (5, 3): 45, (20, 3): 180, (48, 7): 2352,
                 (8, 2): 32, (-4, 3): -36}
        for (D, e), expected in cases.items():
            self.assertEqual(cf._order_discriminant(D, e), expected, (D, e))


class BuchmannRetryTests(unittest.TestCase):
    def _flaky(self, failures, message="bug in Buchmann's algorithm, please report"):
        calls = []

        class Flaky:
            def bnfinit(self, pol, flag):
                calls.append(1)
                if len(calls) <= failures:
                    raise RuntimeError(message)
                return pari.bnfinit(pol, flag)

        return Flaky(), calls

    def test_retry(self):
        for failures, ok, n_calls in ((1, True, 2), (2, True, 3), (3, False, 3)):
            fake, calls = self._flaky(failures)
            with mock.patch.object(cf, "pari", fake), mock.patch.object(cf, "PariError", RuntimeError):
                got = outcome(cf._bnfinit, pari("y^2 - 5"))
            self.assertEqual((got[0] == "ok", len(calls)), (ok, n_calls), failures)

    def test_other_errors_not_retried(self):
        fake, calls = self._flaky(1, "not an irreducible polynomial")
        with mock.patch.object(cf, "pari", fake), mock.patch.object(cf, "PariError", RuntimeError):
            with self.assertRaises(RuntimeError):
                cf._bnfinit(pari("y^2 - 5"))
        self.assertEqual(len(calls), 1)


class ConjecturalFieldTests(unittest.TestCase):
    def test_poly_equals_production(self):
        dvkw = lc_module("dvk_wrappers")
        for D1, D2 in PAIRS:
            old = _Qx(dvkw.conjectural_field_poly(D1, D2))
            new = cf.conjectural_field_poly(D1, D2)
            self.assertEqual(new, old, (D1, D2))
            self.assertEqual(cf.conjectural_field_pari(D1, D2).defining_polynomial(),
                             dvkw.conjectural_field_pari(D1, D2).defining_polynomial())

    def test_canonical_field(self):
        dvkw = lc_module("dvk_wrappers")
        for D1, D2 in PAIRS:
            M = cf.conjectural_field(D1, D2)
            self.assertEqual(M.defining_polynomial(), dvkw.conjectural_field(D1, D2).defining_polynomial(), (D1, D2))
            self.assertEqual(M.variable_name(), "z")
            old = dvk.construct_conjectural_field(D1, D2, None, return_units=False).defining_polynomial()
            fundamental = all(cf.discriminant_conductor(D)[1] == 1 for D in (D1, D2))
            if fundamental:
                self.assertEqual(M.defining_polynomial(), old, (D1, D2))
            else:
                self.assertTrue(pari.nfisincl(M.defining_polynomial(), old), (D1, D2))

    def test_units_and_extra_conductors(self):
        for D1, D2 in [(5, 8), (5, 12), (8, 92), (3, 13), (5, 140)]:
            M, units = cf.conjectural_field(D1, D2, None, return_units=True)
            M0, units0 = dvk.construct_conjectural_field(D1, D2, None)
            self.assertEqual(M.defining_polynomial(), M0.defining_polynomial())
            self.assertEqual(_units_key(units), _units_key(units0), (D1, D2))
        # extra conductors act on the order, also for a radicand (3 * 7^2 is not a discriminant)
        self.assertEqual(cf.conjectural_field(5, 3, extra_conductor_2=7), cf.conjectural_field(5, 588))
        self.assertEqual(cf.conjectural_field(5, 12, extra_conductor_2=7), cf.conjectural_field(5, 588))
        self.assertEqual(cf.conjectural_field(12, 5, extra_conductor_1=7), cf.conjectural_field(588, 5))
        self.assertEqual(cf.conjectural_field(5, 5, extra_conductor_1=2), cf.conjectural_field(20, 5))
        # and multiply the conductor D already has: 20 = 5 * 2^2 times 3 is the order of discriminant 180
        self.assertEqual(cf.conjectural_field(20, 5, extra_conductor_1=3), cf.conjectural_field(180, 5))
        for D1, D2, c1, c2 in [(5, 8, 1, 3), (5, 12, 1, 7), (8, 5, 3, 1)]:
            M = cf.conjectural_field(D1, D2, extra_conductor_1=c1, extra_conductor_2=c2)
            old = dvk.construct_conjectural_field(D1, D2, None, c1, c2, return_units=False)
            self.assertTrue(pari.nfisincl(M.defining_polynomial(), old.defining_polynomial()), (D1, D2, c1, c2))

    def test_old_positional_calls_rejected(self):
        """The old function took ``(D1, D2, magma, extra_conductor_1, extra_conductor_2, base, return_units)``: such
        a call must not silently drop a conductor."""
        for args, kwargs in [((7,), {}), ((1,), {}), ((7, 1), {}), ((1, 1, None, False), {}),
                             ((7, 1), {"return_units": False}), ((True, 7), {}), ((False, 1, 1), {})]:
            with self.assertRaises(TypeError, msg=(args, kwargs)):
                cf.conjectural_field(5, 12, None, *args, **kwargs)

    def test_imaginary_and_relative(self):
        for D1, D2 in [(-23, 5), (-4, -3), (5, -20)]:
            M = cf.conjectural_field(D1, D2)
            old = dvk.construct_conjectural_field(D1, D2, None, return_units=False)
            if all(cf.discriminant_conductor(D)[1] == 1 for D in (D1, D2)):
                self.assertEqual(M.defining_polynomial(), old.defining_polynomial(), (D1, D2))
            else:
                self.assertTrue(pari.nfisincl(M.defining_polynomial(), old.defining_polynomial()))
        x = _Qx.gen()
        F = NumberField(x**3 - x**2 + 1, "r")
        D1, D2 = F(5), F.gen() - 2
        M, units = cf.conjectural_field(D1, D2, return_units=True)
        M0, units0 = dvk.construct_conjectural_field(D1, D2, None)
        self.assertEqual(M.defining_polynomial(), M0.defining_polynomial())
        self.assertEqual(_units_key(units), _units_key(units0))

    def test_relative_extra_conductors(self):
        x = _Qx.gen()
        F = NumberField(x**2 + 1, "r")
        D1, D2 = F(5), F.gen() - 2
        degrees = {}
        for c1, c2 in [(1, 1), (2, 1), (1, 2)]:
            M = cf.conjectural_field(D1, D2, extra_conductor_1=c1, extra_conductor_2=c2)
            old = dvk.construct_conjectural_field(D1, D2, None, c1, c2, return_units=False)
            self.assertEqual(M.defining_polynomial(), old.defining_polynomial(), (c1, c2))
            degrees[c1, c2] = M.degree()
        self.assertEqual(degrees, {(1, 1): 8, (2, 1): 16, (1, 2): 16})

    def test_overlapping_cyclic_pairs(self):
        """Cyclic pairs whose ``polcompositum`` has several factors: the first one is the stored convention.

        Narrow class numbers <= 2 only: for larger ones (seen with D = 229) PARI's ``polcompositum`` does not return
        the same unreduced polynomial on every call, in lc and here alike."""
        dvkw = lc_module("dvk_wrappers")
        for D1, D2 in [(5, 5), (12, 12), (12, 24), (24, 12), (8, 8)]:
            self.assertTrue(cf.narrow_class_group_is_cyclic(D1) and cf.narrow_class_group_is_cyclic(D2))
            self.assertGreater(len(pari.polcompositum(cf.narrow_hcf_poly(D1), cf.narrow_hcf_poly(D2))), 1)
            self.assertEqual(cf.conjectural_field_poly(D1, D2), _Qx(dvkw.conjectural_field_poly(D1, D2)), (D1, D2))

    def test_big_field(self):
        for Dlist in ([5, 12], [5, 8], [8, 92], [5, 12, 13], [12], [140, 5]):
            for rcf in (True, False):
                new = cf.big_field(Dlist, ringclassfield=rcf)
                old = dvk.construct_bigfield(Dlist, None, ringclassfield=rcf)
                self.assertEqual(new.defining_polynomial(), old.defining_polynomial(), (Dlist, rcf))
                self.assertEqual(new.variable_name(), old.variable_name())


class ArtinTests(unittest.TestCase):
    def test_narrow_hcf_equals_lc(self):
        lc = lc_module("level_computations.class_fields")
        for D in [5, 12, 24, 53, 60, 140]:
            new, old = cf.NarrowHCF(D), lc.NarrowHCF(D)
            self.assertEqual(new.H.defining_polynomial(), old.H.defining_polynomial())
            self.assertEqual(new.h, old.h)
            self.assertEqual(str(new.sqrtD), str(old.sqrtD))
            forms = [list(f) for f in __import__("darmonpoints.fields.qforms", fromlist=["x"]).reduced_forms(D)]
            forms += [[-a, b, -c] for a, b, c in forms]
            for form in forms:
                self.assertEqual(new.form_class(form), old.form_class(form), (D, form))
                self.assertEqual(str(new.artin(form).im_gens()), str(old.artin(form).im_gens()), (D, form))
            with self.assertRaises(ValueError):
                new.artin(forms[0], max_prime=3)

    def test_artin_elements_of_order_above_two(self):
        """For narrow class groups killed by 2 the Artin symbol equals its inverse, so the choice of the prime above
        ``ell`` cannot be seen: D with classes of order 3 (229) and 4 (145) are needed."""
        lc = lc_module("level_computations.class_fields")
        for D, h in ((229, 3), (145, 4)):
            new, old = cf.NarrowHCF(D), lc.NarrowHCF(D)
            self.assertEqual(new.h, h)
            forms = [list(f) for f in qforms.reduced_forms(D)]
            forms += [[-a, b, -c] for a, b, c in forms]
            images = [str(new.artin(form).im_gens()) for form in forms]
            self.assertEqual(images, [str(old.artin(form).im_gens()) for form in forms], D)
            z = new.H.gen()
            self.assertTrue(any(s(s(z)) != z for s in (new.artin(form) for form in forms)), D)

    def test_compositum_equals_lc(self):
        lc = lc_module("level_computations.class_fields")
        for D1, D2 in [(5, 8), (12, 24), (53, 77), (5, 5)]:
            new, old = cf.Compositum(D1, D2), lc.Compositum(D1, D2)
            self.assertEqual(new.L.defining_polynomial(), old.L.defining_polynomial())
            self.assertEqual(new.restrictions, old.restrictions)
            self.assertEqual(new.disjoint, old.disjoint)
            self.assertEqual([str(u) for u in new.quadratic_units()], [str(u) for u in old.quadratic_units()])
            for t1 in (None, 0, 1):
                for t2 in (None, 0, 1):
                    self.assertEqual(new.lift(t1, t2), old.lift(t1, t2))
            for k in (0, 1):
                for a, b in zip(new.fields[k].automorphisms, old.fields[k].automorphisms):
                    self.assertEqual(new.automorphism_index(k, a), old.automorphism_index(k, b))


if __name__ == "__main__":
    unittest.main()
