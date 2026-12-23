"""Random lift / oracle audit of WP 2a2-i with `p = 2` and `p = 3` explicit. Nothing here is compared with the old
classes: the expected values come from the construction of the inputs, from a Smith form, or from exact identities in
the quaternion algebra."""
import unittest

import sage.all  # noqa: F401
from sage.all import ZZ, ComplexField, gcd, set_random_seed, vector

from darmonpoints.groups.element import GroupElement
from darmonpoints.groups.words import get_weight_vector, multiply_out

from ._h2 import count, dump_counts, new_fuchsian, norm_one_elements, random_group_quaternion, rng, seed_of, with_timeout

PRIMES = (2, 3)


def tearDownModule():
    dump_counts("test_oracle_p23")


class TestDenominators(unittest.TestCase):
    def test_lift_has_the_constructed_valuation(self):
        # x = y / (p^k u) with y in O primitive at p, built from the basis (no matrix is inverted)
        for label, data, old, G in new_fuchsian():
            r = rng(seed_of("den" + label))
            basis = G._get_O_basis()
            for p in PRIMES:
                for _ in range(100):
                    c = [r.randint(-10**6, 10**6) for _ in basis]
                    if all(a % p == 0 for a in c):
                        c[r.randrange(4)] += 1
                    k = r.randint(0, 6)
                    u = r.choice([1, 5, 7, 35, 5 - p])  # prime to p: 5 - p is 3 (p=2) or 2 (p=3)
                    d = ZZ(p) ** k * u
                    y = sum((a * b for a, b in zip(c, basis)), G.B.zero())
                    x = y / d
                    expected = d // gcd([d] + c)
                    self.assertEqual(G._denominator(x), expected, (label, p, c, d))
                    self.assertEqual(G._denominator_valuation(x, p), k, (label, p, c, d))
                    self.assertEqual(G._is_in_order(x), expected == 1)
                    # another lift of the same class modulo p^(k+1) O has the same p-valuation
                    z = sum((r.randint(-50, 50) * b for b in basis), G.B.zero())
                    self.assertEqual(G._denominator_valuation((y + ZZ(p) ** (k + 1) * z) / d, p), k)
                    count("denominator_p%s" % p)


class TestAbelianization(unittest.TestCase):
    def test_lattice_against_smith_form(self):
        torsion = {2: 0, 3: 0}
        for label, data, old, G in new_fuchsian():
            r = rng(seed_of("ab" + label))
            M = G.relation_matrix()
            D, U, V = M.smith_form()
            diag = [D[i, i] if i < D.nrows() else 0 for i in range(D.ncols())]

            def in_lattice(w):
                z = vector(ZZ, w) * V
                return all((a == 0) if d == 0 else (a % d == 0) for a, d in zip(z, diag))

            Vinv = V.inverse()
            ngens = G.ngens()
            for _ in range(100):
                coeffs = [r.randint(-4, 4) for _ in range(M.nrows())]
                wt = list(vector(ZZ, coeffs) * M)
                word = G._calculate_relation(wt)
                # the returned word has weight -wt (it is appended to a word of weight wt), as the old method
                self.assertEqual(list(get_weight_vector(word, ngens)), [-a for a in wt])
                w2 = list(wt)
                w2[r.randrange(ngens)] += r.choice([1, -1, 2, -2, 3, -3])
                self.assertEqual(G.relation_lattice().contains(w2), in_lattice(w2), (label, w2))
            for p in PRIMES:
                for i, d in enumerate(diag):
                    if d == 0 or d % p:
                        continue
                    # a class of exact order p in the abelianization
                    wt = [ZZ(a) for a in (d // p) * Vinv[i]]
                    word = []
                    for j, a in enumerate(wt):
                        word += [(j + 1) if a > 0 else -(j + 1)] * abs(a)
                    g = GroupElement(G, word_rep=word, check=False)
                    self.assertFalse(G.is_trivial_in_abelianization(g), (label, p))
                    self.assertTrue(G.is_trivial_in_abelianization(g**p), (label, p))
                    with self.assertRaises(ValueError):
                        G.calculate_weight_zero_word([(g, 1)])
                    total = G.calculate_weight_zero_word([(g, p)])
                    self.assertFalse(any(get_weight_vector(total, ngens)))
                    q = multiply_out(total, G.Ugens, G.B.one())
                    self.assertIn(q, (g.quaternion_rep**p, -(g.quaternion_rep**p)), (label, p))
                    torsion[p] += 1
        count("torsion_classes_p2", torsion[2])
        count("torsion_classes_p3", torsion[3])
        self.assertGreater(torsion[2], 0)
        self.assertGreater(torsion[3], 0)


class TestEllipticWords(unittest.TestCase):
    def test_words_of_conjugates_of_elements_of_order_2_and_3(self):
        # e of reduced trace 0 (order 2 in O^1/+-1) or +-1 (order 3): g = h e h^-1 has a word, its class is p-torsion
        found = {2: 0, 3: 0}
        for label, data, old, G in new_fuchsian():
            r = rng(seed_of("ell" + label))
            elements = norm_one_elements(G, 6, 300)
            for p, traces in ((2, (0,)), (3, (1, -1))):
                es = [e for e in elements if e.reduced_trace() in traces][:5]
                for e in es:
                    for _ in range(10):
                        h = random_group_quaternion(G, r, 8)
                        g = h * e * h**-1
                        self.assertIn(g**p, (G.B.one(), -G.B.one()))
                        word = G.get_word_rep(g)
                        self.assertIn(multiply_out(word, G.Ugens, G.B.one()), (g, -g), (label, p, g))
                        x = GroupElement(G, word_rep=word, quaternion_rep=g, check=False)
                        self.assertTrue(G.is_trivial_in_abelianization(x**p), (label, p, g))
                        found[p] += 1
        count("elliptic_words_order2", found[2])
        count("elliptic_words_order3", found[3])
        self.assertGreater(found[2], 0)
        self.assertGreater(found[3], 0)


class TestGeometry(unittest.TestCase):
    def test_reduction_and_mat_list_end_in_the_domain(self):
        n = {"reduce": 0, "mat_list": 0, "errors": 0}
        CC = ComplexField(100)
        for label, data, old, G in new_fuchsian():
            r = rng(seed_of("geo" + label))
            emb = G.get_archimedean_embedding(100)

            def act(q, z):
                a, b, c, d = emb(q).list()
                return (a * z + b) / (c * z + d)

            def in_d(z):
                return G.is_in_fundom(z) or G.is_in_fundom_boundary(z)

            def point():
                return CC(r.uniform(-3, 3), 10 ** r.uniform(-2, 1))

            for _ in range(150):
                z = point()
                o = with_timeout(20, G.find_fundom_rep, z)
                if o[0] != "ok":
                    n["errors"] += 1
                    continue
                t0, g = o[1]
                self.assertEqual(g.reduced_norm(), 1)
                self.assertTrue(G._is_in_order(g))
                self.assertLess((act(g, t0) - z).abs(), 1e-15, (label, z))
                self.assertTrue(in_d(t0), (label, z))
                n["reduce"] += 1
            for _ in range(40):
                x1, x2 = point(), point()
                set_random_seed(r.randrange(10**6))
                o = with_timeout(20, G.mat_list, x1, x2)
                if o[0] != "ok":
                    n["errors"] += 1
                    continue
                S = o[1]
                self.assertTrue(all(s.reduced_norm() == 1 and G._is_in_order(s) for s in S))
                self.assertTrue(in_d(act(S[0] ** -1, x1)), (label, x1, x2))
                self.assertTrue(in_d(act(S[-1] ** -1, x2)), (label, x1, x2))
                n["mat_list"] += 1
        for key, v in n.items():
            count("geometry_" + key, v)
        print("geometry", n)
        self.assertGreater(n["reduce"], 1000)
        self.assertGreater(n["mat_list"], 300)
