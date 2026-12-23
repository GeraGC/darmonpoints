"""groups.relations against the methods of ArithGroup_generic (old groups as parents: stored Fuchsian, built, stub)."""
import random
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, matrix, vector

from darmonpoints.core.errors import WordCheckError
from darmonpoints.groups import relations as R
from darmonpoints.groups.element import GroupElement
from darmonpoints.groups.words import get_weight_vector, multiply_out

from ._helpers import built_groups, count, dump_counts, outcome, rng, stored_fuchsian
from .test_element import make, rand_word


def tearDownModule():
    dump_counts("test_relations")


def abelian_invariants_from(relmat):
    """Correction 12: the non-zero elementary divisors with the 1s dropped, then one 0 per free rank."""
    ngens = relmat.ncols()
    divs = [d for d in relmat.elementary_divisors() if d != 0]
    return [ZZ(d) for d in divs if d != 1] + [ZZ(0)] * (ngens - len(divs))


def all_groups():
    return [(l, G) for l, d, G in stored_fuchsian()] + built_groups()


def trivial_xlists(G, r, k):
    """Formal combinations [(element, n)] of weight in the relation lattice, in several families."""
    n = len(G.gens())
    out = []
    for _ in range(k):
        w1, w2 = rand_word(r, n, 3), rand_word(r, n, 3)
        m = r.choice([1, 2, 3, -1, -2, -3])
        fam = r.randint(0, 5)
        if fam == 0:
            out.append([(w1, m), (w1, -m)])
        elif fam == 1:
            c2 = r.choice([1, -2])
            out.append([(w1, m), (w2, c2), (w1, -m), (w2, -c2)])
        elif fam == 2 and G.get_relation_words():
            rel = r.choice(G.get_relation_words())
            out.append([(list(rel), m)])
        elif fam == 3:
            # commutator, any multiplicity
            out.append([(w1 + w2 + [-j for j in reversed(w1)] + [-j for j in reversed(w2)], m)])
        elif fam == 4:
            # the torsion multiple: smallest t with t * weight in the lattice (if any small t)
            wt = vector(ZZ, get_weight_vector(w1, n))
            t = next((t for t in range(1, 25) if R.weight_in_relation_lattice(G, [j for _ in range(t) for j in w1], n)), None)
            out.append([(w1, t if t is not None else m)])
        else:
            out.append([(w1, m), (w1, 1), (w1, -m - 1)])
    # drop zero multiplicities (a formal zero is allowed, but keep the inputs honest)
    return [[(w, c) for w, c in xl if c != 0] or [([1], 1)] for xl in out]


class TestRelationsData(unittest.TestCase):
    def test_words_matrix_invariants(self):
        k = 0
        for label, G in all_groups():
            with self.subTest(group=label):
                self.assertEqual(R.relation_words(G), G.get_relation_words())
                M = R.relation_matrix(G)
                self.assertEqual(M, G.get_relation_matrix())
                self.assertEqual(M.base_ring(), G.get_relation_matrix().base_ring())
                self.assertEqual((M.nrows(), M.ncols()), (len(G.get_relation_words()), len(G.gens())))
                self.assertEqual(R.relation_matrix(G.get_relation_words(), len(G.gens())), M)
                self.assertTrue(M.is_immutable())
                inv = abelian_invariants_from(M)
                # the old Abelianization (a Sage FGP module) lists the same invariants
                self.assertEqual(inv, [ZZ(x) for x in G.abelianization().abelian_invariants()])
                count("relations_group_matrix")
                k += 1
        self.assertGreaterEqual(k, 11 + 3)

    def test_stored_checks(self):
        for label, data, G in stored_fuchsian():
            stored = matrix(ZZ, data["checks"]["relation_matrix"])
            self.assertEqual(R.relation_matrix(G), stored, label)
            self.assertEqual(abelian_invariants_from(R.relation_matrix(G)), [ZZ(x) for x in data["checks"]["abelian_invariants"]], label)
            # and from the stored words of the data itself, independent of the rebuilt group
            self.assertEqual(R.relation_matrix([list(w) for w in data["relation_words"]], len(data["Ugens"])), stored, label)
            count("relations_stored_checks")

    def test_relation_matrix_requires_ngens(self):
        with self.assertRaises(ValueError):
            R.relation_matrix([[1, 1]])
        with self.assertRaises(ValueError):
            R.weight_in_relation_lattice([[1, 1]], [1])

    def test_lattice_membership_matches_old_abelianization(self):
        for label, G in all_groups():
            r = rng(len(label))
            n = len(G.gens())
            for _ in range(60):
                w = rand_word(r, n, 5)
                if r.random() < 0.5 and G.get_relation_words():
                    w = w + list(r.choice(G.get_relation_words()))
                o = G.element_class(G, word_rep=list(w)).is_trivial_in_abelianization()
                nw = GroupElement(G, word_rep=list(w)).is_trivial_in_abelianization()
                self.assertEqual(o, nw, (label, w))
                self.assertEqual(R.weight_in_relation_lattice(G, w), o)
                count("relations_lattice_membership")
                count("relations_lattice_membership_trivial" if o else "relations_lattice_membership_nontrivial")
            # relators themselves are trivial
            for rel in G.get_relation_words():
                self.assertTrue(GroupElement(G, word_rep=list(rel)).is_trivial_in_abelianization())


class TestCalculate(unittest.TestCase):
    def test_calculate_relation(self):
        for label, G in all_groups():
            r = rng(7 + len(label))
            n = len(G.gens())
            rels = G.get_relation_words()
            M = G.get_relation_matrix()
            ok = bad = 0
            for t in range(120):
                if rels and t % 2 == 0:
                    wt = sum((r.randint(-3, 3) * v for v in M.rows()), vector(ZZ, [0] * n))
                    wt = list(wt) if r.random() < 0.5 else vector(ZZ, wt)
                else:
                    wt = vector(ZZ, [r.randint(-2, 2) for _ in range(n)])
                for sep in (False, True):
                    o = outcome(G._calculate_relation, wt, separated=sep)
                    nw = outcome(R.calculate_relation, G, wt, separated=sep)
                    self.assertEqual(o[0], nw[0], (label, wt, sep, o, nw))
                    if o[0] == "ok":
                        self.assertEqual(o[1], nw[1])
                        self.assertEqual([type(x).__name__ for x in o[1]], [type(x).__name__ for x in nw[1]])
                        ok += 1
                    else:
                        self.assertIs(o[1], nw[1])
                        bad += 1
                    # the list form gives the same
                    nl = outcome(R.calculate_relation, rels, wt, separated=sep, ngens=n)
                    self.assertEqual(nl[0], nw[0])
                    if nl[0] == "ok":
                        self.assertEqual(nl[1], nw[1])
            count("relations_calculate_relation_ok", ok)
            count("relations_calculate_relation_err", bad)
            if rels:
                self.assertGreaterEqual(ok, 50, label)

    def test_relation_lattice_reuse_and_list_form(self):
        for label, G in all_groups():
            n = len(G.gens())
            L = R.RelationLattice(G.get_relation_words(), n)
            self.assertEqual(L.matrix, G.get_relation_matrix())
            r = rng(5 + len(label))
            rels = G.get_relation_words()
            for _ in range(25):
                w = rand_word(r, n, 5)
                if rels and r.random() < 0.5:
                    w = w + list(r.choice(rels))
                self.assertEqual(L.contains(get_weight_vector(w, n)), R.weight_in_relation_lattice(G, w))
                self.assertEqual(R.weight_in_relation_lattice(L, w), R.weight_in_relation_lattice(G, w))
                self.assertEqual(GroupElement(G, word_rep=list(w)).is_trivial_in_abelianization(lattice=L),
                                 G.element_class(G, word_rep=list(w)).is_trivial_in_abelianization())
                if rels:
                    wt = sum((r.randint(-2, 2) * v for v in G.get_relation_matrix().rows()), vector(ZZ, [0] * n))
                    for sep in (False, True):
                        self.assertEqual(R.calculate_relation(L, wt, separated=sep), G._calculate_relation(wt, separated=sep))
                        # the list form without ngens takes it from the weight vector
                        self.assertEqual(R.calculate_relation(rels, wt, separated=sep), G._calculate_relation(wt, separated=sep))
                count("relations_lattice_reuse")
            xl = [(GroupElement(G, word_rep=[1]), 2), (GroupElement(G, word_rep=[1]), -2)]
            oxl = [(G.element_class(G, word_rep=[1]), 2), (G.element_class(G, word_rep=[1]), -2)]
            self.assertEqual(R.calculate_weight_zero_word(G, xl, lattice=L), G.calculate_weight_zero_word(oxl))
            if rels:
                self.assertTrue(L.matrix.is_immutable())
                for i in range(n):
                    e = vector(ZZ, [1 if j == i else 0 for j in range(n)])
                    if not L.contains(e):
                        with self.assertRaises(ValueError):
                            L.express(e)
                        break

    def test_calculate_relation_certifies_itself(self):
        # independent of the old code: the word returned has the requested weight (when non-separated)
        for label, G in all_groups():
            rels = G.get_relation_words()
            if not rels:
                continue
            r = rng(99)
            n = len(G.gens())
            M = G.get_relation_matrix()
            for _ in range(20):
                wt = sum((r.randint(-3, 3) * v for v in M.rows()), vector(ZZ, [0] * n))
                ans = R.calculate_relation(G, wt)
                # ans is the INVERSE combination: weight(ans) = -wt
                self.assertEqual(vector(ZZ, get_weight_vector(ans, n)), -wt) if len(ans) else self.assertTrue(wt.is_zero())
                count("relations_calculate_relation_certified")

    def test_calculate_weight_zero_word(self):
        for label, G in all_groups():
            r = rng(13 + len(label))
            ok = bad = 0
            inputs = trivial_xlists(G, r, 45)
            # non-trivial in the abelianization (must raise in both): single words with non-zero weight outside the lattice
            n = len(G.gens())
            for _ in range(400):
                w = rand_word(r, n, 3)
                if not R.weight_in_relation_lattice(G, w):
                    inputs.append([(w, r.choice([1, 2, -1]))])
                if sum(1 for xl in inputs if len(xl) == 1 and not R.weight_in_relation_lattice(G, xl[0][0] * 1)) >= 12 and len(inputs) > 55:
                    break
            for xl in inputs:
                for sep in (False, True):
                    old_xl = [(G.element_class(G, word_rep=list(w)), c) for w, c in xl]
                    new_xl = [(GroupElement(G, word_rep=list(w)), c) for w, c in xl]
                    o = outcome(G.calculate_weight_zero_word, old_xl, separated=sep)
                    nw = outcome(R.calculate_weight_zero_word, G, new_xl, separated=sep)
                    self.assertEqual(o[0], nw[0], (label, xl, sep, o, nw))
                    if o[0] == "ok":
                        self.assertEqual(o[1], nw[1], (label, xl, sep))
                        self.assertEqual(repr(o[1]), repr(nw[1]))
                        ok += 1
                    else:
                        self.assertIs(o[1], nw[1], (label, xl, o, nw))
                        self.assertIs(nw[1], ValueError)
                        bad += 1
            count("relations_weight_zero_ok", ok)
            count("relations_weight_zero_raise", bad)
            self.assertGreaterEqual(ok, 50, (label, ok))
            self.assertGreaterEqual(bad, 10, (label, bad))
            # empty combination: old TypeError (vector(0)), kept
            o = outcome(G.calculate_weight_zero_word, [])
            nw = outcome(R.calculate_weight_zero_word, G, [])
            self.assertEqual((o[0], o[1]), (nw[0], nw[1]))

    def test_free_group_no_relators(self):
        from . import _stub

        G = _stub.sanov()
        n = 2
        g, h = G.gen(0), G.gen(1)
        gn, hn = GroupElement(G, word_rep=[1]), GroupElement(G, word_rep=[2])
        # trivial in the abelianization only with weight 0
        self.assertFalse(gn.is_trivial_in_abelianization())
        self.assertFalse(GroupElement(G, word_rep=[1, 2]).is_trivial_in_abelianization())
        self.assertTrue(GroupElement(G, word_rep=[1, 2, -1, -2]).is_trivial_in_abelianization())
        self.assertEqual(gn.is_trivial_in_abelianization(), g.is_trivial_in_abelianization())
        # calculate_weight_zero_word raises ValueError for non-zero weight (old and new)
        for nn in (1, 2, -3):
            self.assertIs(outcome(G.calculate_weight_zero_word, [(g, nn)])[1], ValueError)
            self.assertIs(outcome(R.calculate_weight_zero_word, G, [(gn, nn)])[1], ValueError)
        self.assertEqual(R.calculate_weight_zero_word(G, [(gn, 2), (gn, -2)]), G.calculate_weight_zero_word([(g, 2), (g, -2)]))
        # OLD DEFECT kept: with no relators calculate_relation returns [] for ANY weight vector
        for wt in ([5, -2], [0, 0], [1, 0]):
            self.assertEqual(G._calculate_relation(vector(ZZ, wt)), [])
            self.assertEqual(R.calculate_relation(G, vector(ZZ, wt)), [])
            self.assertEqual(R.calculate_relation(G, wt, separated=True), [])
        self.assertTrue(R.weight_in_relation_lattice(G, [1, -1, 2, -2]))
        self.assertFalse(R.weight_in_relation_lattice(G, [2]))
        # the lattice of a presentation with relators: Z/6 in PSL2(Z): [S] has weight [1, 0]
        P = _stub.psl2z()
        self.assertFalse(R.weight_in_relation_lattice(P, [1]))
        self.assertTrue(R.weight_in_relation_lattice(P, [1, 1]))
        self.assertFalse(GroupElement(P, word_rep=[2]).is_trivial_in_abelianization())
        count("relations_free_group")

    def test_decompose_into_commutators(self):
        for label, G in all_groups():
            r = rng(29 + len(label))
            n = len(G.gens())
            ok = fail = 0
            attempts = 0
            while ok < 10 and attempts < 200:
                attempts += 1
                w1, w2 = rand_word(r, n, 3), rand_word(r, n, 3)
                comm = w1 + w2 + [-j for j in reversed(w1)] + [-j for j in reversed(w2)]
                if r.random() < 0.5:
                    w3 = rand_word(r, n, 2)
                    comm = comm + w3 + comm + [-j for j in reversed(w3)]
                m = r.choice([1, 1, 2])
                old_g = G.element_class(G, word_rep=list(comm))
                new_g = GroupElement(G, word_rep=list(comm))
                o = outcome(G.decompose_into_commutators, old_g, m)
                nw = outcome(R.decompose_into_commutators, G, new_g, m)
                self.assertEqual(o[0], nw[0], (label, comm, m, o, nw))
                if o[0] == "ok":
                    ok += 1
                    self.assertEqual(len(o[1]), len(nw[1]))
                    for (a, b), (c, d) in zip(o[1], nw[1]):
                        self.assertIs(type(c), GroupElement)
                        self.assertIs(type(d), GroupElement)
                        self.assertEqual((a.word_rep, b.word_rep), (c.word_rep, d.word_rep))
                        self.assertEqual((a.quaternion_rep, b.quaternion_rep), (c.quaternion_rep, d.quaternion_rep))
                        self.assertEqual((st_(a), st_(b)), (st_(c), st_(d)))
                else:
                    self.assertIs(o[1], nw[1])
                    fail += 1
            # torsion/relator inputs and non-trivial weight: the same failure class
            for _ in range(12):
                w = rand_word(r, n, 3)
                o = outcome(G.decompose_into_commutators, G.element_class(G, word_rep=list(w)), 1)
                nw = outcome(R.decompose_into_commutators, G, GroupElement(G, word_rep=list(w)), 1)
                self.assertEqual(o[0], nw[0], (label, w, o, nw))
                if o[0] == "err":
                    self.assertIs(o[1], nw[1])
                    fail += 1
                else:
                    ok += 1
            count("relations_decompose_ok", ok)
            count("relations_decompose_fail", fail)
            self.assertGreaterEqual(ok, 10, (label, ok))

    def test_check_word(self):
        for label, G in all_groups():
            r = rng(41 + len(label))
            n = len(G.gens())
            Ug = [g.quaternion_rep for g in G.gens()]
            good = bad = 0
            for _ in range(60):
                w = rand_word(r, n, 5)
                delta = multiply_out(w, Ug, G.B.one())
                wd = list(w)
                self.assertIs(R.check_word(G, delta, wd), wd)
                self.assertEqual(G.check_word(delta, wd), wd)
                good += 1
            for _ in range(15):
                w = rand_word(r, n, 5)
                w2 = rand_word(r, n, 5)
                delta = multiply_out(w2, Ug, G.B.one())
                if multiply_out(w, Ug, G.B.one()) == delta:
                    continue
                o = outcome(G.check_word, delta, w)
                nw = outcome(R.check_word, G, delta, w)
                self.assertEqual((o[0], o[1]), ("err", AssertionError))
                self.assertEqual(nw[0], "err")
                self.assertTrue(issubclass(nw[1], AssertionError))
                self.assertIs(nw[1], WordCheckError)
                bad += 1
            count("relations_check_word_pass", good)
            count("relations_check_word_fail", bad)
            self.assertGreaterEqual(bad, 10, label)


def st_(x):
    return (x.has_word_rep, x.has_quaternion_rep)


if __name__ == "__main__":
    unittest.main()
