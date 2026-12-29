"""Test 4: H_1 (invariants, ``gen``, ``(g, v)``, ``free_gens``, coordinates) and Abelianization (>= 100 elements,
``ab_to_G``) = old, for trivial ``ZZ``, ``ZZ^3`` and the nontrivial module."""
import unittest

import sage.all  # noqa: F401
from sage.all import ZZ, vector

from darmonpoints.coh.homology import Abelianization, HomologyGroup

from ..groups._helpers import outcome
from ._helpers import count, d1_groups, dump_counts, exact_modules, fuchsian_groups, random_word, rng, sarith_groups, seed_of


def tearDownModule():
    dump_counts("test_homology")


def vals(c):
    return [tuple(v) for v in c.values()]


def old_product(G, x):
    """``prod g_i^{x_i}`` of the old elements (what old ``ab_to_G`` means)."""
    ans = None
    for g, (v,) in zip(G.gens(), x.values()):
        ans = g ** ZZ(v) if ans is None else ans * g ** ZZ(v)
    return ans


class TestHomology(unittest.TestCase):
    def test_a_generator_equal_to_minus_one_has_a_nontrivial_class(self):
        """Old defect pinned: in EO_10_1 the fourth generator is -1 (trivial in PSL2), its class is not zero."""
        lab, p, old, new = fuchsian_groups()[0]
        x = new.gen(3)
        self.assertIn(x.quaternion_rep, (1, -1))
        self.assertEqual(new(x.quaternion_rep).word_rep, [])
        self.assertNotEqual(Abelianization(new)(new([4])).vector(), Abelianization(new)(new([])).vector())

    def test_coordinates_over_finite_fields(self):
        """``H(class)`` / ``H(coordinates)`` over GF(p) gives that class (before: ``TypeError`` for many classes of a
        nontrivial module)."""
        from sage.all import GF

        from darmonpoints.coh.actions import MatrixModule

        from ._helpers import nontrivial_data

        for lab, _, old, new in fuchsian_groups()[:4]:
            n, m = nontrivial_data(lab, new)
            for p in (2, 3, 5, 7):
                H = HomologyGroup(new, MatrixModule(GF(p), n, m))
                sp = H.space()
                r = rng(seed_of(lab + "gfp%d" % p))
                for _ in range(10):
                    coords = [GF(p)(r.randrange(p)) for _ in range(sp.dimension())]
                    x = sum((a * sp.gen(i) for i, a in enumerate(coords)), sp(0))
                    for arg in (x, vector(GF(p), list(x))):
                        self.assertEqual(sp(H(arg).vector()), x, (lab, p, coords))
                        count("H_1 coordinates over GF(%d)" % p)

    def run_groups(self, groups):
        from darmonpoints.homology_abstract import HomologyGroup as OldH

        for lab, p, old, new in groups:
            r = rng(seed_of(lab + "h1"))
            ng = len(new.gens())
            for name, V_old, V_new in exact_modules(lab, old, new):
                H0, H = OldH(old, V_old), HomologyGroup(new, V_new)
                S0, S = H0.space(), H.space()
                self.assertEqual(S0.invariants(), S.invariants(), (lab, name))
                self.assertEqual(H0.rank(), H.rank())
                self.assertEqual(H0.ngens(), H.ngens())
                count("H1 space")
                for i in range(H.ngens()):
                    self.assertEqual(vals(H0.gen(i)), vals(H.gen(i)), (lab, name, i))
                    self.assertEqual(list(H0.gen(i)._vector_()), list(H.gen(i).vector()), (lab, name, i))
                    self.assertEqual(H0.gen(i).order(), H.gen(i).order())
                    count("H1 gen")
                self.assertEqual([vals(x) for x in H0.free_gens()], [vals(x) for x in H.free_gens()])
                self.assertEqual([vals(x) for x in H0.gens()], [vals(x) for x in H.gens()])
                n = V_new.rank()
                for _ in range(12):
                    w = random_word(r, ng, 8)
                    v = [r.randint(-5, 5) for _ in range(n)]
                    a = H0((old(w), v))
                    b = H((new(w), v))
                    self.assertEqual(vals(a), vals(b), (lab, name, w, v))
                    self.assertEqual(vals(a), vals(H((list(w), v))))
                    self.assertEqual(outcome(lambda: list(a._vector_())), outcome(lambda: list(b.vector())), (lab, name, w))
                    count("H1 (g, v)")
                    if a.values() and len(S.invariants()):
                        coords = [r.randint(-3, 3) for _ in range(len(S.invariants()))]
                        self.assertEqual(outcome(lambda: vals(H0(S0(S0.linear_combination_of_smith_form_gens(coords))))),
                                         outcome(lambda: vals(H(S(S.linear_combination_of_smith_form_gens(coords))))), (lab, name, coords))
                        count("H1 coordinates")
                self.assertEqual(vals(H0(0)), vals(H(0)))
                self.assertTrue(H(0) == 0)
                if H.ngens():
                    a, b = H0.gen(0), H.gen(0)
                    self.assertEqual(vals(3 * a - a + (-a)), vals(3 * b - b + (-b)))
                    self.assertEqual([(g.quaternion_rep, tuple(v)) for g, v in a], [(g.quaternion_rep, tuple(v)) for g, v in b])
                    self.assertEqual(outcome(lambda: a.valuation()), outcome(lambda: b.valuation()))
                    self.assertEqual(outcome(lambda: a.valuation(3)), outcome(lambda: b.valuation(3)))

    def run_abelian(self, groups):
        for lab, p, old, new in groups:
            A0, A = old.abelianization(), Abelianization(new)
            self.assertEqual(A0.abelian_invariants(), A.abelian_invariants(), lab)
            self.assertEqual(A0.ambient(), A.ambient())
            self.assertEqual(A0.abelian_group().invariants(), A.abelian_group().invariants())
            ng = len(new.gens())
            r = rng(seed_of(lab + "ab"))
            elements = [[i] for i in range(1, ng + 1)] + [[]]
            while len(elements) < 100:
                elements.append(random_word(r, ng, 12))
            for k, w in enumerate(elements):
                a, b = A0(old(w)), A(new(w))
                self.assertEqual(vals(a), vals(b), (lab, w))
                self.assertEqual(list(a._vector_()), list(b.vector()), (lab, w))
                count("abelianization elements")
                if k % 9 == 0:
                    n = r.randint(-4, 4)
                    self.assertEqual(vals(A0((old(w), n))), vals(A((new(w), n))))
                    # old ab_to_G raises for every class (``1 * element``, old defect): the oracle is the product in the old group
                    self.assertEqual(outcome(A0.ab_to_G, a)[0], "err")
                    g = A.ab_to_G(b)
                    self.assertEqual(old_product(old, a).quaternion_rep, g.quaternion_rep, (lab, w))
                    self.assertIs(type(g), new.element_class)
                    # the word problem of g does not give the class of w: stored presentations have a generator equal to -1
                    # whose class is not trivial (old defect), so the oracle is the old class of the same quaternion
                    self.assertEqual(list(A(g).vector()), list(A0(old(g.quaternion_rep))._vector_()))
                    count("ab_to_G")
                if k % 17 == 3:
                    x = new.gen(k % ng) * new.gen((k + 1) % ng) ** -1  # the word problem
                    self.assertEqual(list(A0(old(x.quaternion_rep))._vector_()), list(A(x).vector()), (lab, k))
                    count("abelianization by word problem")
            for i in range(len(A.abelian_invariants())):
                self.assertEqual(vals(A0.gen(i)), vals(A.gen(i)))
                self.assertEqual(old_product(old, A0.gen(i)).quaternion_rep, A.ab_to_G(A.gen(i)).quaternion_rep)
                count("abelianization gen")
            self.assertTrue(A.ab_to_G(A.zero()).quaternion_rep == 1)
            self.assertEqual(A.ab_to_G(Abelianization(new).zero()).quaternion_rep, 1)
            self.assertEqual(A.ab_to_G(0), 1)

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

    def test_abelianization_fuchsian(self):
        self.run_abelian(fuchsian_groups())

    def test_abelianization_sarith(self):
        self.run_abelian(sarith_groups())

    def test_abelianization_d1(self):
        self.run_abelian(d1_groups())


if __name__ == "__main__":
    unittest.main()
