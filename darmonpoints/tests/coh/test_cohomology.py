"""Test 3: ``space().invariants()``, ``dimension``, every ``gen(i)``, ``vector()``, ``_div_`` = old, for trivial ``ZZ``
and ``ZZ^3`` and a nontrivial module (adjoint / Sym^2), on the 11 Fuchsian groups, ``Gn``/``Gpn`` of the 7 levels and
the D = 1 matrix groups."""
import unittest

import sage.all  # noqa: F401
from sage.all import ZZ, matrix

from darmonpoints.coh.actions import TrivialModule
from darmonpoints.coh.cohomology import CohomologyGroup

from ..groups._helpers import outcome
from ._helpers import count, d1_groups, dump_counts, exact_modules, fuchsian_groups, sarith_groups

TORSION = {}


def tearDownModule():
    dump_counts("test_cohomology")


class TestSpace(unittest.TestCase):
    def check(self, lab, name, oc, nc):
        from sage.modules.free_module_element import vector

        So, Sn = oc.space(), nc.space()
        self.assertEqual(So.invariants(), Sn.invariants(), (lab, name))
        self.assertEqual(oc.dimension(), nc.dimension(), (lab, name))
        count("space")
        ngens = len(So.invariants())
        if any(x != 0 for x in Sn.invariants()):
            TORSION[(lab, name)] = Sn.invariants()
        for i in range(ngens):
            a, b = oc.gen(i), nc.gen(i)
            self.assertEqual([tuple(v) for v in a.values()], [tuple(v) for v in b.values()], (lab, name, i))
            count("gen")
            self.assertEqual(list(a._vector_()), list(b.vector()), (lab, name, i))
            self.assertEqual(a.is_zero(), b.is_zero(), (lab, name, i))
            count("vector")
        if ngens >= 1:
            a0, b0 = oc.gen(0), nc.gen(0)
            a1, b1 = oc.gen(ngens - 1), nc.gen(ngens - 1)
            for c, d in ((2, 3), (1, -1), (0, 5), (-4, 0), (0, 0)):
                x, y = c * a0 + d * a1, c * b0 + d * b1
                self.assertEqual([tuple(v) for v in x.values()], [tuple(v) for v in y.values()])
                self.assertEqual(outcome(lambda: list(x._vector_())), outcome(lambda: list(y.vector())), (lab, name, c, d))
                self.assertEqual(x == 0, y == 0)
                z = -x - a1
                w = -y - b1
                self.assertEqual([tuple(v) for v in z.values()], [tuple(v) for v in w.values()])
                count("arithmetic")
            for u, v, uu, vv in ((a0, a1, b0, b1), (a0, a0, b0, b0), (3 * a0, a0, 3 * b0, b0), (a0, 0 * a1, b0, 0 * b1)):
                self.assertEqual(outcome(lambda: u / v)[0], outcome(lambda: uu / vv)[0], (lab, name))
                self.assertEqual(outcome(lambda: u / v), outcome(lambda: uu / vv), (lab, name))
                count("div")
        # the dispatch of __call__ (list, cocycle, constant, function, 0)
        vals = [tuple(v) for v in nc.gen(0).values()] if ngens else []
        if ngens:
            self.assertEqual(nc(nc.gen(0)), nc.gen(0))
            self.assertEqual(nc(lambda g: nc.gen(0).evaluate(g)), nc.gen(0))
        const = [1] * nc.module.rank()
        cn = nc(nc.module.coerce(const))
        self.assertEqual([tuple(v) for v in cn.values()], [tuple(const)] * len(nc.group.gens()))
        self.assertEqual(cn, nc([const] * len(nc.group.gens())))
        self.assertTrue(nc(0) == 0 and nc(0) == nc.zero())
        count("call")

    def run_groups(self, groups):
        from darmonpoints.cohomology_abstract import CohomologyGroup as OldCG

        for lab, p, old, new in groups:
            for name, V_old, V_new in exact_modules(lab, old, new):
                self.check(lab, name, OldCG(old, V_old), CohomologyGroup(new, V_new))
            # the plain old trivial module ZZ^1 (no acting_matrix): the identity fallback of the old constructor
            a, b = OldCG(old, ZZ**1), CohomologyGroup(new, TrivialModule(ZZ, 1))
            self.assertEqual(a.space().invariants(), b.space().invariants(), lab)
            for i in range(len(a.space().invariants())):
                self.assertEqual([tuple(v) for v in a.gen(i).values()], [tuple(v) for v in b.gen(i).values()], (lab, i))
                count("gen plain ZZ")

    def test_fuchsian(self):
        self.run_groups(fuchsian_groups())

    def test_sarith_p3(self):
        self.run_groups([x for x in sarith_groups() if x[1] == 3])

    def test_sarith_p5(self):
        self.run_groups([x for x in sarith_groups() if x[1] == 5])

    def test_sarith_p7(self):
        self.run_groups([x for x in sarith_groups() if x[1] == 7])

    def test_d1(self):
        self.run_groups(d1_groups())

    def test_zz_torsion_generators_are_returned_first(self):
        """``gen(i)`` for ``i < dimension()`` returns the first generators of ``space()``; with torsion these are
        torsion classes (ported as is; this test pins it)."""
        found = 0
        for lab, p, old, new in fuchsian_groups() + sarith_groups() + d1_groups():
            for name, V_old, V_new in exact_modules(lab, old, new):
                H = CohomologyGroup(new, V_new)
                inv = H.space().invariants()
                if any(x != 0 for x in inv) and H.dimension() > 0:
                    found += 1
                    self.assertNotEqual(inv[0], 0)
                    g0 = H.gen(0)
                    self.assertEqual((inv[0] * g0).vector(), H.space()(0))
                    self.assertNotEqual(g0.vector(), H.space()(0))
                    count("torsion cases")
            if found >= 3:
                break
        print("torsion cases seen:", found)


if __name__ == "__main__":
    unittest.main()
