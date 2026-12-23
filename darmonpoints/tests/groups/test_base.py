"""groups.base.ArithGroup (and groups.fuchsian.FuchsianGroup as its first concrete class) against the old group
objects: the 11 stored Fuchsian groups, rebuilt without Magma by ``groups.store.import_arithgroup``.

Every comparison is old vs new on the same input: same value, same type, same exception class. The new group is the
parent of the new elements; the old group is the oracle (it is never used as a parent of a new element here).
"""
import itertools
import random
import unittest

import sage.all  # noqa: F401
from sage.all import ComplexField, Infinity, Integer, QQ, Qp, ZZ, matrix, set_random_seed, vector

from darmonpoints.arithgroup_element import ArithGroupElement
from darmonpoints.core.errors import WordCheckError
from darmonpoints.groups.base import ArithGroup
from darmonpoints.groups.element import GroupElement
from darmonpoints.groups.relations import RelationLattice
from darmonpoints.groups.words import multiply_out

from ._h2 import count, dump_counts, new_fuchsian, outcome, random_group_quaternion, rng, same_outcome, seed_of, timed


def tearDownModule():
    dump_counts("test_base")


def rand_quaternions(G, r, n):
    """Mixed inputs of the order tests: group elements, scalar multiples, 1/k multiples, random rationals."""
    B = G.B
    out = []
    for _ in range(n):
        kind = r.randrange(6)
        q = random_group_quaternion(G, r, 6)
        if kind == 1:
            q = q * r.choice([2, 3, 5, 7, QQ(1) / 2, QQ(3) / 5])
        elif kind == 2:
            q = q / r.choice([2, 3, 4, 6, 10, 30])
        elif kind == 3:
            q = B([QQ(r.randint(-30, 30)) / r.randint(1, 12) for _ in range(4)])
        elif kind == 4:
            q = B([r.randint(-5, 5) for _ in range(4)])
        elif kind == 5:
            q = G._get_O_basis()[r.randrange(4)] * r.choice([1, QQ(1) / 7])
        out.append(q)
    return out


class TestDelegates(unittest.TestCase):
    def test_order_delegates(self):
        n = 0
        for label, data, old, new in new_fuchsian():
            r = rng(seed_of("delegates" + label))
            self.assertEqual(old._get_O_basis(), new._get_O_basis())
            self.assertEqual([type(x) for x in old._get_O_basis()], [type(x) for x in new._get_O_basis()])
            self.assertIsInstance(new._get_O_basis(), list)
            self.assertEqual(old._get_basis_invmat(), new._get_basis_invmat())
            self.assertEqual(old.order_discriminant(), new.order_discriminant())
            self.assertIs(type(old.order_discriminant()), type(new.order_discriminant()))
            self.assertEqual(old.quaternion_algebra(), new.quaternion_algebra())
            self.assertEqual(old.base_field(), new.base_field())
            self.assertEqual(old.base_ring(), new.base_ring())
            self.assertEqual(old.O, new.O)
            self.assertEqual(old.gens().__len__(), new.gens().__len__())
            for q in rand_quaternions(new, r, 200):
                self.assertEqual(old._is_in_order(q), new._is_in_order(q), (label, q))
                self.assertEqual(new._order.contains(q), new._is_in_order(q))  # the qalg Order agrees
                self.assertEqual(new._order.denominator(q), new._denominator(q))
                self.assertEqual(old._denominator(q), new._denominator(q), (label, q))
                self.assertEqual(type(old._denominator(q)), type(new._denominator(q)))
                self.assertEqual(old._quaternion_to_list(q), new._quaternion_to_list(q))
                for l in (2, 3, 5, 7):
                    self.assertEqual(old._denominator_valuation(q, l), new._denominator_valuation(q, l), (label, q, l))
                n += 1
        count("delegates_quaternions", n)
        print("delegates: %d quaternions x 7 functions compared" % n)

    def test_gens_and_ngens(self):
        for label, data, old, new in new_fuchsian():
            self.assertEqual(len(old.gens()), new.ngens())
            for i, (o, n) in enumerate(zip(old.gens(), new.gens())):
                self.assertIs(type(n), GroupElement)
                self.assertEqual(o.quaternion_rep, n.quaternion_rep)
                self.assertEqual(o.word_rep, n.word_rep)
                self.assertIs(new.gen(i), n)
                self.assertIs(n.parent(), new)
            self.assertIs(new.gens(), new.gens())
            self.assertEqual(repr(old), repr(new))
            self.assertEqual(old._an_element_().quaternion_rep, new.an_element().quaternion_rep)

    def test_one(self):
        for label, data, old, new in new_fuchsian():
            o, n = old.one(), new.one()
            self.assertIs(type(n), GroupElement)
            self.assertEqual((o.word_rep, o.quaternion_rep, o.has_word_rep), (n.word_rep, n.quaternion_rep, n.has_word_rep))
            self.assertEqual(type(o.quaternion_rep), type(n.quaternion_rep))
            self.assertTrue(n.is_one())
            self.assertEqual(hash(n), hash(new.one()))


class TestCall(unittest.TestCase):
    """``G(x)`` against ``old_G(x)`` for every input type of the old ``_element_constructor_``."""

    def test_call_input_types(self):
        n = 0
        for label, data, old, new in new_fuchsian():
            r = rng(seed_of("call" + label))
            other = [x for x in new_fuchsian() if x[0] != label][0]
            oldother, newother = other[2], other[3]
            word = [1, -2, 3] if len(new.gens()) >= 3 else [1]
            q = random_group_quaternion(new, r, 8)
            inputs = [
                ("int 1", lambda G: G(1)),
                ("python int 1", lambda G: G(int(1))),
                ("Integer 1", lambda G: G(Integer(1))),
                ("int 0", lambda G: G(0)),
                ("Integer 0", lambda G: G(ZZ(0))),
                ("int 2", lambda G: G(2)),
                ("Integer -3", lambda G: G(ZZ(-3))),
                ("list", lambda G: G(list(word))),
                ("empty list", lambda G: G([])),
                ("quaternion", lambda G: G(q)),
                ("quaternion identity", lambda G: G(G.B.one())),
            ]
            for name, f in inputs:
                o, nw = outcome(f, old), outcome(f, new)
                self.assertEqual(o[0], nw[0], (label, name, o, nw))
                if o[0] == "err":
                    if name in ("int 0", "Integer 0"):  # old: AttributeError (missing zero()); new: a typed NotImplementedError
                        self.assertIs(o[1], AttributeError)
                        self.assertIs(nw[1], NotImplementedError)
                    else:
                        self.assertIs(o[1], nw[1], (label, name))
                else:
                    ov, nv = o[1], nw[1]
                    self.assertIs(type(nv), GroupElement)
                    self.assertEqual(ov.quaternion_rep if ov.has_quaternion_rep else None, nv.quaternion_rep if nv.has_quaternion_rep else None, (label, name))
                    if ov.has_word_rep:
                        self.assertEqual(ov.word_rep, nv.word_rep)
                    self.assertIs(nv.parent(), new)
                n += 1
            # element of this group, with and without word / quaternion
            for kw in ({"word_rep": word}, {"quaternion_rep": q}, {"word_rep": [1], "quaternion_rep": new.gen(0).quaternion_rep}):
                oe = old.element_class(old, **kw)
                ne = GroupElement(new, **kw)
                o, nw = old(oe), new(ne)
                self.assertIs(type(nw), GroupElement)
                self.assertEqual(o.has_word_rep, nw.has_word_rep)
                self.assertEqual(o.quaternion_rep, nw.quaternion_rep)
                if o.has_word_rep:
                    self.assertEqual(o.word_rep, nw.word_rep)
                self.assertIsNot(nw, ne)
                n += 1
            # element of another group with a word: the word problem of THIS group on the other group's generators.
            # The old word problem hangs or lies for a quaternion outside the order (defect d): the old call is made
            # only when every generator of the other group is a norm-1 element of this order; otherwise the new group
            # raises NotInOrderError (new behaviour, tested with the new function only).
            from darmonpoints.core.errors import NotInOrderError

            for lo, do, oldx, newx in new_fuchsian():
                if lo == label or newx.B != new.B:  # a quaternion of another algebra is not an input of the word problem
                    continue
                inside = all(new._is_in_order(g.quaternion_rep) and g.quaternion_rep.reduced_norm() == 1 for g in newx.gens())
                for w in ([1], [2, -1], [1, 2, 2, -1]):
                    if max(abs(i) for i in w) > len(newx.gens()):
                        continue
                    ne = GroupElement(newx, word_rep=w)
                    if inside:
                        oe = oldx.element_class(oldx, word_rep=w)
                        o = outcome(old, oe)
                        nw = outcome(new, ne)
                        self.assertEqual(o[0], nw[0], (label, lo, w, o, nw))
                        if o[0] == "ok":
                            self.assertEqual(o[1].word_rep, nw[1].word_rep, (label, lo, w))
                            self.assertEqual(o[1].quaternion_rep, nw[1].quaternion_rep)
                            count("call_other_group_inside")
                        else:
                            self.assertIs(o[1], nw[1])
                    else:
                        gq = [newx.gen(abs(i) - 1).quaternion_rep for i in w]
                        if all(new._is_in_order(q) and q.reduced_norm() == 1 for q in gq):
                            continue
                        with self.assertRaises(NotInOrderError):
                            new(ne)
                        count("call_other_group_outside")
                    n += 1
            oe = oldother.element_class(oldother, quaternion_rep=oldother.gen(0).quaternion_rep)
            ne = GroupElement(newother, quaternion_rep=newother.gen(0).quaternion_rep)
            o, nw = old(oe), new(ne)
            self.assertEqual((o.has_word_rep, o.quaternion_rep), (nw.has_word_rep, nw.quaternion_rep))
            # a matrix over QQ / a free-module element / a float
            M = matrix(QQ, 2, [1, 0, 0, 1])
            for name, x in (("matrix", M), ("free module", vector(ZZ, [1, 2])), ("float", 1.5), ("string", "a")):
                o, nw = outcome(old, x), outcome(new, x)
                self.assertEqual(o[0], nw[0], (label, name, o, nw))
                if o[0] == "err":
                    if name == "free module":  # old: AttributeError (abelianization is not defined here)
                        self.assertIs(nw[1], NotImplementedError)
                    else:
                        self.assertIs(o[1], nw[1], (label, name))
                else:
                    self.assertEqual(o[1].quaternion_rep, nw[1].quaternion_rep)
                n += 1
        count("call_inputs", n)
        print("__call__: %d inputs compared" % n)


class TestRelationState(unittest.TestCase):
    def test_lattice_built_once(self):
        # every construction of a RelationLattice anywhere is counted: the group's own methods AND the element method
        # (which builds its own lattice when its parent does not give one) must share the single one of the group
        from darmonpoints.groups import relations
        from darmonpoints.groups.fuchsian import FuchsianGroup

        built = []
        orig_init = relations.RelationLattice.__init__

        def counting_init(self_, *a, **kw):
            built.append(1)
            orig_init(self_, *a, **kw)

        relations.RelationLattice.__init__ = counting_init
        try:
            for label, data, old, new in new_fuchsian():
                G = FuchsianGroup.from_data(data, validate=False)
                self.assertEqual(G._lattice_builds, 0)
                del built[:]
                for _ in range(5):
                    G.relation_matrix()
                    G.get_relation_matrix()
                    x = G.gen(0)
                    G.is_trivial_in_abelianization(x)
                    x.is_trivial_in_abelianization()  # the element method takes the lattice of its parent
                    G.calculate_weight_zero_word([(x, 2), (x, -2)])
                    G._calculate_relation([0] * len(G.gens()))
                self.assertEqual(G._lattice_builds, 1, label)
                self.assertEqual(len(built), 1, label)
                self.assertIs(G.relation_lattice(), G.relation_lattice())
                self.assertIsInstance(G.relation_lattice(), RelationLattice)
        finally:
            relations.RelationLattice.__init__ = orig_init

    def test_relation_words_cannot_desynchronise(self):
        for label, data, old, new in new_fuchsian():
            from darmonpoints.groups.fuchsian import FuchsianGroup

            G = FuchsianGroup.from_data(data, validate=False)
            ws = G.get_relation_words()
            self.assertEqual(ws, old.get_relation_words())
            self.assertEqual(type(ws), list)
            self.assertTrue(all(type(w) is list for w in ws))
            ws[0].append(99)
            ws.append([1])
            self.assertEqual(G.get_relation_words(), old.get_relation_words())
            self.assertEqual(G.relation_matrix(), old.get_relation_matrix())
            with self.assertRaises(AttributeError):
                G._relation_words.append((1,))
            builds = G._lattice_builds
            # assigning new words rebuilds the lattice (it never disagrees with the words)
            G._relation_words = [list(w) for w in old.get_relation_words()[:-1]]
            self.assertEqual(G.relation_matrix(), old.get_relation_matrix().matrix_from_rows(range(len(old.get_relation_words()) - 1)))
            self.assertEqual(G._lattice_builds, builds + 1)

    def test_old_vs_new_methods(self):
        n = 0
        for label, data, old, new in new_fuchsian():
            r = rng(seed_of("relm" + label))
            self.assertEqual(old.get_relation_matrix(), new.get_relation_matrix())
            self.assertEqual(old.get_relation_matrix(), new.relation_matrix())
            self.assertEqual(type(old.get_relation_matrix()), type(new.get_relation_matrix()))
            self.assertEqual(old.get_relation_words(), new.get_relation_words())
            # check_word
            for _ in range(20):
                w = [r.choice([1, -1]) * r.randint(1, len(new.gens())) for _ in range(r.randint(0, 6))]
                q = multiply_out(w, new.Ugens, new.B.one())
                self.assertEqual(old.check_word(q, w), new.check_word(q, w))
                wrong = w + [1]
                o, nw = outcome(old.check_word, q, wrong), outcome(new.check_word, q, wrong)
                self.assertEqual(o[0], nw[0])
                if o[0] == "err":
                    self.assertIs(o[1], AssertionError)
                    self.assertIs(nw[1], WordCheckError)
                n += 1
            # _calculate_relation on weight vectors in the lattice
            L = new.relation_lattice()
            for _ in range(15):
                coef = [r.randint(-3, 3) for _ in range(len(new.get_relation_words()))]
                wt = vector(ZZ, coef) * new.relation_matrix()
                for sep in (False, True):
                    self.assertEqual(old._calculate_relation(wt, separated=sep), new._calculate_relation(wt, separated=sep))
                    n += 1
            wt = vector(ZZ, [1] + [0] * (len(new.gens()) - 1))
            o, nw = outcome(old._calculate_relation, wt), outcome(new._calculate_relation, wt)
            self.assertEqual(o[0], nw[0])
            if o[0] == "err":
                self.assertIs(o[1], nw[1])
        count("relation_methods", n)
        print("relation methods: %d comparisons" % n)

    def test_weight_zero_and_commutators(self):
        n = 0
        for label, data, old, new in new_fuchsian():
            r = rng(seed_of("wz" + label))
            ngens = len(new.gens())
            # every pair (g, m), (g, -m) has weight zero; so does any xlist whose abelianization sums to 0
            for it in range(12):
                w = [r.choice([1, -1]) * r.randint(1, ngens) for _ in range(r.randint(1, 5))]
                o_el = old.element_class(old, word_rep=list(w))
                n_el = GroupElement(new, word_rep=list(w))
                m = r.randint(1, 3)
                for sep in (False, True):
                    o = outcome(old.calculate_weight_zero_word, [(o_el, m), (o_el, -m)], separated=sep)
                    nw = outcome(new.calculate_weight_zero_word, [(n_el, m), (n_el, -m)], separated=sep)
                    same_outcome(self, (o[0], o[1]), (nw[0], nw[1]), (label, w, sep))
                    n += 1
                # gamma^n of weight zero: n a multiple of the order of gamma in the abelianization
                for el_o, el_n in ((o_el, n_el),):
                    for nn in (1, 2, 6, 30):
                        o = outcome(old.decompose_into_commutators, el_o, nn)
                        nw = outcome(new.decompose_into_commutators, el_n, nn)
                        self.assertEqual(o[0], nw[0], (label, w, nn, o, nw))
                        if o[0] == "ok":
                            self.assertEqual(len(o[1]), len(nw[1]))
                            for (a, b), (c, d) in zip(o[1], nw[1]):
                                self.assertIs(type(c), GroupElement)
                                self.assertIs(type(d), GroupElement)
                                self.assertEqual((a.word_rep, b.word_rep), (c.word_rep, d.word_rep))
                                self.assertEqual((a.quaternion_rep, b.quaternion_rep), (c.quaternion_rep, d.quaternion_rep))
                        else:
                            self.assertIs(o[1], nw[1])
                        n += 1
                self.assertEqual(o_el.is_trivial_in_abelianization(), new.is_trivial_in_abelianization(n_el))
            # every generator to its order in the abelianization: needs every relation word (incl. the one of -1)
            L = new.relation_lattice()
            for i in range(ngens):
                e = [0] * ngens
                for m in range(1, 13):
                    e[i] = m
                    if L.contains(e):
                        break
                else:
                    continue
                o_el = old.element_class(old, word_rep=[i + 1])
                n_el = GroupElement(new, word_rep=[i + 1])
                for sep in (False, True):
                    o = outcome(old.calculate_weight_zero_word, [(o_el, m)], separated=sep)
                    nw = outcome(new.calculate_weight_zero_word, [(n_el, m)], separated=sep)
                    same_outcome(self, o, nw, (label, i, m, sep))
                    self.assertEqual(o[0], "ok")
                    n += 1
                count("weight_zero_generator_order")
                self.assertEqual(o_el.is_trivial_in_abelianization(), n_el.is_trivial_in_abelianization())
        count("weight_zero_and_commutators", n)
        print("weight zero / commutators: %d comparisons" % n)


class TestFailedActions(unittest.TestCase):
    def test_memo_is_per_group_and_used_by_act(self):
        from darmonpoints.groups.fuchsian import FuchsianGroup

        label, data, old, _ = new_fuchsian()[0]
        A = FuchsianGroup.from_data(data, validate=False)
        B = FuchsianGroup.from_data(data, validate=False)
        self.assertIsNot(A.failed_actions, B.failed_actions)
        self.assertEqual(A.failed_actions, set())

        calls = []

        class X:
            def parent(self):
                return ZZ

            def _acted_upon_(self, g, left):
                if not left:
                    return None  # the coercion model asks first (matrix * x): refuse, so that a TypeError is raised
                calls.append(1)
                return "acted"

        a = GroupElement(A, quaternion_rep=A.gen(0).quaternion_rep)
        # the matrix action needs an embedding: give the group a trivial one (a matrix over QQ)
        A.embed = lambda q, prec: matrix(QQ, 2, [1, 0, 0, 1])
        A.embedding_precision = lambda: 5
        for _ in range(3):
            self.assertEqual(a.act(X()), "acted")
        self.assertEqual(len(A.failed_actions), 1)
        self.assertEqual(B.failed_actions, set())
        # the matrix * x multiplication is attempted exactly once per (matrix space, space) pair: count the TypeErrors
        class Counting(set):
            adds = 0

            def add(self, k):
                Counting.adds += 1
                super().add(k)

        A.failed_actions = Counting()
        b = GroupElement(A, quaternion_rep=A.gen(1).quaternion_rep)
        for _ in range(5):
            b.act(X())
        self.assertEqual(Counting.adds, 1)

    def test_old_cache_is_not_shared_between_groups(self):
        for (l1, d1, o1, n1), (l2, d2, o2, n2) in itertools.combinations(new_fuchsian()[:4], 2):
            self.assertIsNot(n1.failed_actions, n2.failed_actions)
            self.assertIsNot(n1._cache, n2._cache)
            self.assertIsNot(n1.relation_lattice(), n2.relation_lattice())


class TestEnumerateElements(unittest.TestCase):
    def test_deterministic_and_random_equal_old(self):
        n = 0
        for label, data, old, new in new_fuchsian():
            for ml in (None, 2):
                o = outcome(lambda: list(itertools.islice(old.enumerate_elements(max_length=ml), 10**4)))
                nw = outcome(lambda: list(itertools.islice(new.enumerate_elements(max_length=ml), 10**4)))
                if ml is None:
                    o = outcome(lambda: list(itertools.islice(old.enumerate_elements(), 120)))
                    nw = outcome(lambda: list(itertools.islice(new.enumerate_elements(), 120)))
                    self.assertEqual(o, nw, label)
                    self.assertEqual(len(nw[1]), 120)
                    n += 120
                else:  # the old generator ends in RuntimeError (PEP 479); the new one stops
                    self.assertEqual(o[0], "err")
                    self.assertIs(o[1], RuntimeError)
                    items = list(new.enumerate_elements(max_length=ml))
                    k = len(items)
                    first = list(itertools.islice(old.enumerate_elements(max_length=ml), k))
                    self.assertEqual(first, items, label)
                    ngens = 2 * len(new.gens()) - sum(1 for g in new.gens() if g.quaternion_rep == 1)
                    self.assertEqual(k, sum(ngens**j for j in range(3)))
                    n += k
            for seed in (1, 2, 3):
                set_random_seed(seed)
                o = list(itertools.islice(old.enumerate_elements(random=True), 60))
                set_random_seed(seed)
                nw = list(itertools.islice(new.enumerate_elements(random=True), 60))
                self.assertEqual(o, nw, (label, seed))
                n += 60
            for q in nw:
                self.assertEqual(q.parent(), new.B)
        count("enumerate_elements", n)
        print("enumerate_elements: %d items compared" % n)


class TestElementsOnNewParent(unittest.TestCase):
    """Elements (``GroupElement``) on the NEW group as parent against the same elements on the OLD group as parent
    (2a1 proved GroupElement equal to the old class on old parents, so this is old vs new through the parent)."""

    def test_operations(self):
        n = 0
        for label, data, old, new in new_fuchsian():
            r = rng(seed_of("onp" + label))
            ng = len(new.gens())
            for it in range(40):
                wa = [r.choice([1, -1]) * r.randint(1, ng) for _ in range(r.randint(1, 8))]
                wb = [r.choice([1, -1]) * r.randint(1, ng) for _ in range(r.randint(1, 8))]
                kinds = [r.choice(["word", "quat", "both"]) for _ in range(2)]

                def mk(G, w, kind):
                    q = multiply_out(w, new.Ugens, new.B.one())
                    kw = {"word": dict(word_rep=list(w)), "quat": dict(quaternion_rep=q), "both": dict(word_rep=list(w), quaternion_rep=q)}[kind]
                    return GroupElement(G, **kw)

                oa, ob = mk(old, wa, kinds[0]), mk(old, wb, kinds[1])
                na, nb = mk(new, wa, kinds[0]), mk(new, wb, kinds[1])
                st = lambda x: (x.has_word_rep, x.has_quaternion_rep)
                self.assertEqual(st(oa), st(na))
                po, pn = oa * ob, na * nb
                self.assertEqual((po.quaternion_rep, st(po)), (pn.quaternion_rep, st(pn)))
                self.assertIs(pn.parent(), new)
                self.assertEqual(po.word_rep, pn.word_rep, (label, wa, wb))  # the word problem of old vs new parent
                self.assertEqual(hash(pn), hash(GroupElement(new, quaternion_rep=po.quaternion_rep)))
                self.assertEqual(po == oa, pn == na)
                io, in_ = ~oa, ~na
                self.assertEqual((io.quaternion_rep, io.word_rep), (in_.quaternion_rep, in_.word_rep))
                for k in (-2, 0, 1, 2, 3):
                    ro, rn = oa**k, na**k
                    self.assertEqual((ro.quaternion_rep, st(ro)), (rn.quaternion_rep, st(rn)))
                    self.assertIs(type(rn), GroupElement)
                self.assertEqual(oa.is_trivial_in_abelianization(), na.is_trivial_in_abelianization())
                self.assertEqual(oa.size(), na.size())
                self.assertEqual(repr(oa), repr(na))
                w = random_group_quaternion(new, r, 5)
                co, cn = oa.conjugate_by(w), na.conjugate_by(w)
                self.assertEqual((co.quaternion_rep, st(co)), (cn.quaternion_rep, st(cn)))
                for prec in (53, 100):
                    CC = ComplexField(prec)
                    x = CC(r.uniform(-2, 2), r.uniform(0.01, 3))
                    self.assertEqual(oa.act(x), na.act(x))
                    self.assertEqual(oa.act(x).parent(), na.act(x).parent())
                n += 1
            # check=True accepts exactly the same quaternions
            for q in rand_quaternions(new, r, 40):
                o = outcome(GroupElement, old, quaternion_rep=q, check=True)
                nw = outcome(GroupElement, new, quaternion_rep=q, check=True)
                self.assertEqual(o[0], nw[0], (label, q))
                if o[0] == "err":
                    self.assertIs(o[1], nw[1])
        count("elements_on_new_parent", n)
        print("elements on the new parent: %d rounds (product, inverse, powers, word problem, action, conjugation)" % n)


if __name__ == "__main__":
    unittest.main()
