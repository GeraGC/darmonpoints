"""groups.element.GroupElement against arithgroup_element.ArithGroupElement on the SAME parent (old group objects:
the 11 stored Fuchsian groups, Magma-free built groups, stub groups; Gn and Gpn of the 7 stored S-arithmetic levels
for everything p-adic). The parent is an OLD object, so every result of the new code must be a ``GroupElement``
(exact type asserted) and nothing may come back as an old element.

Every operation compares: the representations present (``has_word_rep``, ``has_quaternion_rep``, read BEFORE the lazy
attributes are triggered) of the result and of the operands afterwards, then the values.
"""
import random
import unittest

import sage.all  # noqa: F401
from sage.all import ComplexField, Infinity, QQ, Qp, RealField, ZZ, vector

from darmonpoints.arithgroup_element import ArithGroupElement
from darmonpoints.core.errors import InconsistentElementError, MissingRepresentationError
from darmonpoints.groups.element import GroupElement
from darmonpoints.groups.words import multiply_out

from . import _stub
from ._helpers import built_groups, built_padic, count, dump_counts, outcome, rng, seed_of, stored_fuchsian, stored_sarith, timed

POWERS = [-3, -2, -1, 0, 1, 2, 5]


def tearDownModule():
    dump_counts("test_element")


def st(x):
    return (x.has_word_rep, x.has_quaternion_rep)


def rand_word(r, ngens, maxlen=6):
    w = []
    for _ in range(r.randint(1, maxlen)):
        g = r.randint(1, ngens) * r.choice([1, -1])
        if w and w[-1] == -g:
            continue
        w.append(g)
    return w


def make(G, w, kind):
    """(old, new) elements of the same value in the given representation(s)."""
    q = multiply_out(w, [g.quaternion_rep for g in G.gens()], G.B.one())
    if kind == "word":
        return G.element_class(G, word_rep=list(w)), GroupElement(G, word_rep=list(w))
    if kind == "quat":
        return G.element_class(G, quaternion_rep=q), GroupElement(G, quaternion_rep=q)
    return G.element_class(G, word_rep=list(w), quaternion_rep=q), GroupElement(G, word_rep=list(w), quaternion_rep=q)


class Engine:
    def __init__(self, tc, G, label, seed, wp_every=1, maxlen=6):
        self.tc, self.G, self.label = tc, G, label
        self.r = random.Random(seed)
        self.wp_every = wp_every
        self.maxlen = maxlen
        self.n = len(G.gens())
        self.k = 0
        self.msg = ""

    def is_new(self, x, what):
        self.tc.assertIs(type(x), GroupElement, "%s %s: result type %s" % (self.label, what, type(x)))

    def same_rep_state(self, o, n, what):
        self.tc.assertEqual(st(o), st(n), "%s %s: representations present: old %s new %s" % (self.label, what, st(o), st(n)))

    def same_value(self, o, n, what, word=True):
        self.is_new(n, what)
        self.tc.assertIsInstance(o, ArithGroupElement)
        self.tc.assertEqual(o.quaternion_rep, n.quaternion_rep, "%s %s: quaternion" % (self.label, what))
        self.tc.assertEqual(type(o.quaternion_rep), type(n.quaternion_rep))
        if word:
            self.tc.assertEqual(o.word_rep, n.word_rep, "%s %s: word" % (self.label, what))
            self.tc.assertEqual(st(o), st(n))

    def operations(self, nprod):
        G, r, tc = self.G, self.r, self.tc
        for it in range(nprod):
            wa, wb = rand_word(r, self.n, self.maxlen), rand_word(r, self.n, self.maxlen)
            ka, kb = r.choice(["word", "quat", "both"]), r.choice(["word", "quat", "both"])
            oa, na = make(G, wa, ka)
            ob, nb = make(G, wb, kb)
            do_word = it % self.wp_every == 0
            # product
            self.same_rep_state(oa, na, "init a")
            po, pn = oa * ob, na * nb
            self.same_rep_state(po, pn, "product (%s,%s)" % (ka, kb))
            self.same_rep_state(oa, na, "operand a after product")
            self.same_rep_state(ob, nb, "operand b after product")
            self.same_value(po, pn, "product", word=do_word)
            self.k += 1
            count("element_product")
            # inverse
            oa, na = make(G, wa, ka)
            io, in_ = ~oa, ~na
            self.same_rep_state(io, in_, "inverse (%s)" % ka)
            self.same_rep_state(oa, na, "operand after inverse")
            self.same_value(io, in_, "inverse", word=True if ka != "quat" else do_word)
            count("element_inverse")
            # powers, from each initial representation (fresh pair each)
            for n in POWERS:
                oa, na = make(G, wa, ka)
                for nn in (n, ZZ(n)) if n in (-3, 2) else (n,):
                    oa, na = make(G, wa, ka)
                    ro, rn = oa**nn, na**nn
                    self.same_rep_state(ro, rn, "power %s (%s)" % (nn, ka))
                    self.same_rep_state(oa, na, "operand after power %s (%s)" % (nn, ka))
                    self.same_value(ro, rn, "power %s" % nn, word=do_word and abs(n) <= 2)
                    if n == 1:
                        tc.assertIs(rn, na)
                    count("element_power")
            # equality, hash, order
            oa, na = make(G, wa, ka)
            ob, nb = make(G, wb, kb)
            for (x, y, nx, ny, what) in ((oa, ob, na, nb, "a,b"), (oa, oa, na, na, "a,a")):
                tc.assertEqual(x == y, nx == ny)
                tc.assertEqual(x != y, nx != ny)
                tc.assertEqual(hash(x) == hash(y), hash(nx) == hash(ny))
                tc.assertEqual(hash(x), hash(nx))
                for op in ("__lt__", "__le__", "__gt__", "__ge__"):
                    ro = outcome(getattr(x, op), y)
                    rn = outcome(getattr(nx, op), ny)
                    tc.assertEqual(ro, rn, "%s %s" % (op, what))
            # same value rebuilt from another representation, and the negative (projective equality)
            oc, nc = make(G, wa, "word")
            tc.assertEqual(oa == oc, na == nc)
            tc.assertTrue(na == nc)
            tc.assertEqual(hash(na), hash(nc))
            q = oa.quaternion_rep
            om, nm = G.element_class(G, quaternion_rep=-q), GroupElement(G, quaternion_rep=-q)
            tc.assertEqual(oa == om, na == nm)
            tc.assertEqual(oa != om, na != nm)
            tc.assertEqual(hash(oa) == hash(om), hash(na) == hash(nm))
            tc.assertEqual(oa < om, na < nm)
            count("element_eq_hash")
            # conjugation by a group quaternion (and by a scalar multiple of it)
            for ww in (rand_word(r, self.n, self.maxlen), rand_word(r, self.n, 2)):
                w = multiply_out(ww, [g.quaternion_rep for g in G.gens()], G.B.one())
                for mult in (1, 3):
                    wq = w * mult
                    oa, na = make(G, wa, ka)
                    ro, rn = outcome(oa.conjugate_by, wq), outcome(na.conjugate_by, wq)
                    tc.assertEqual(ro[0], rn[0], (self.label, wa, ww, mult, ro, rn))
                    if ro[0] == "ok":
                        self.same_rep_state(ro[1], rn[1], "conjugate_by (%s)" % ka)
                        self.same_rep_state(oa, na, "operand after conjugate_by")
                        self.same_value(ro[1], rn[1], "conjugate_by", word=do_word)
                    else:
                        tc.assertIs(ro[1], rn[1])
                    count("element_conjugate_by")
            # the empty word / length one words branches of conjugate_by
            for wshort in ([], [1], [-1], [self.n], [-self.n]):
                oa, na = (G.element_class(G, word_rep=list(wshort)), GroupElement(G, word_rep=list(wshort)))
                w = G.gen(0).quaternion_rep
                ro, rn = oa.conjugate_by(w), na.conjugate_by(w)
                self.same_rep_state(ro, rn, "conjugate_by short %s" % wshort)
                self.same_value(ro, rn, "conjugate_by short")
                if wshort == []:
                    tc.assertIs(rn, na)
                count("element_conjugate_by_short")
            # small attributes
            oa, na = make(G, wa, ka)
            tc.assertEqual(oa.is_one(), na.is_one())
            tc.assertEqual(oa.is_scalar(), na.is_scalar())
            tc.assertEqual(repr(oa), repr(na))
            tc.assertEqual(oa.size(), na.size())
            tc.assertEqual(oa.is_trivial_in_abelianization(), na.is_trivial_in_abelianization(), (self.label, wa))
            tc.assertEqual(list(oa.matrix()) if hasattr(G, "embed") else None, list(na.matrix()) if hasattr(G, "embed") else None)
            count("element_small")
            tc.assertIs(na.parent(), G)

    def complex_action(self, nit):
        G, r, tc = self.G, self.r, self.tc
        for prec in (53, 100):
            CC = ComplexField(prec)
            for _ in range(nit):
                oa, na = make(G, rand_word(r, self.n, self.maxlen), r.choice(["word", "quat", "both"]))
                x = CC(r.uniform(-2, 2), r.uniform(0.01, 3))
                ro = outcome(oa._act_on_, x, True)
                rn = outcome(na.act, x)
                tc.assertEqual(ro[0], rn[0])
                if ro[0] == "ok":
                    tc.assertEqual(ro[1], rn[1])
                    tc.assertEqual(ro[1].parent(), rn[1].parent())
                    tc.assertEqual(ro[1].parent().precision(), prec)
                else:
                    tc.assertIs(ro[1], rn[1])
                count("element_act_complex")
        # real number, and infinity, same value or exception class
        oa, na = make(G, rand_word(r, self.n, 2), "both")
        for x in (RealField(53)(0.7), RealField(100)(-1.3), Infinity, -Infinity, QQ(1) / 3, ZZ(2)):
            ro, rn = outcome(oa._act_on_, x, True), outcome(na.act, x)
            tc.assertEqual(ro[0], rn[0], (self.label, x, ro, rn))
            tc.assertEqual(ro[1], rn[1])
            count("element_act_special")


class TestStoredFuchsian(unittest.TestCase):
    def test_algebra_and_complex_action(self):
        for label, data, G in stored_fuchsian():
            with self.subTest(group=label):
                e = Engine(self, G, label, seed_of(label), wp_every=max(1, len(G.gens()) // 4))
                with timed("element_ops_" + label):
                    e.operations(200)
                self.assertGreaterEqual(e.k, 200)
                e.complex_action(25)
                count("element_groups_fuchsian")

    def test_stored_words_new_elements(self):
        # new elements built from stored samples: word_rep from the (old) word problem equals the stored word.
        # Delegation to the old get_word_rep only: NOT evidence for new code (S2 critique 7)
        from sage.all import QQ as Q

        for label, data, G in stored_fuchsian():
            k = 0
            for qs, w in zip(data["checks"]["samples"], data["checks"]["words"]):
                q = G.B([Q(c) for c in qs])
                x = GroupElement(G, quaternion_rep=q)
                self.assertEqual(list(x.word_rep), list(w), (label, qs))
                self.assertIs(type(x), GroupElement)
                k += 1
            self.assertGreater(k, 0)
            count("element_stored_words", k)

    def test_check_true(self):
        for label, data, G in stored_fuchsian():
            r = rng(5)
            n = len(G.gens())
            for _ in range(8):
                w = rand_word(r, n, 4)
                q = multiply_out(w, [g.quaternion_rep for g in G.gens()], G.B.one())
                # valid
                for kw in ({"quaternion_rep": q}, {"quaternion_rep": q, "word_rep": list(w)}):
                    o = outcome(G.element_class, G, check=True, **kw)
                    nw = outcome(GroupElement, G, check=True, **kw)
                    self.assertEqual(o[0], "ok")
                    self.assertEqual(nw[0], "ok")
                    self.assertEqual(o[1].quaternion_rep, nw[1].quaternion_rep)
                # not in the order, wrong norm, inconsistent
                bad = [{"quaternion_rep": q / 2}, {"quaternion_rep": 2 * q}, {"quaternion_rep": q * 3}]
                other = w[:-1] + [-w[-1]] if len(w) > 0 else [1]
                bad.append({"quaternion_rep": q, "word_rep": other})
                bad.append({"quaternion_rep": q, "word_rep": [n + 3]})
                for kw in bad:
                    o = outcome(G.element_class, G, check=True, **kw)
                    nw = outcome(GroupElement, G, check=True, **kw)
                    self.assertEqual(o[0], nw[0], (label, kw, o, nw))
                    if o[0] == "err":
                        # OLD DEFECT: an IndexError in check_consistency makes the old code raise UnboundLocalError
                        # (its message uses q1, not yet assigned); the new code raises InconsistentElementError
                        if o[1] is UnboundLocalError:
                            self.assertIs(nw[1], InconsistentElementError)
                            count("element_check_unboundlocal")
                        else:
                            self.assertTrue(issubclass(nw[1], o[1]), (o, nw))
                    count("element_check_true")
            # nothing given
            self.assertIs(outcome(G.element_class, G)[1], outcome(GroupElement, G)[1])
            self.assertIs(outcome(GroupElement, G)[1], ValueError)
        count("element_check_groups", 11)

    def test_check_true_other_norms_in_the_order(self):
        # elements of the order with reduced norm -1, 2, 3, 5, -2 (found among small integral combinations of the
        # order basis): not of norm one, so check=True must raise ValueError in both (S2 lesson: boundary inputs)
        found_total = 0
        for label, data, G in stored_fuchsian():
            r = rng(len(label) + 3)
            basis = G._get_O_basis()
            found = {}
            for _ in range(4000):
                x = sum((r.randint(-3, 3) * b for b in basis), basis[0] * 0)
                if x == 0:
                    continue
                nr = x.reduced_norm()
                if nr in (-1, 2, 3, 5, -2) and nr not in found:
                    found[nr] = x
            for nr, x in found.items():
                o = outcome(G.element_class, G, check=True, quaternion_rep=x)
                nw = outcome(GroupElement, G, check=True, quaternion_rep=x)
                self.assertEqual((o[0], o[1]), ("err", ValueError), (label, nr, o))
                self.assertEqual((nw[0], nw[1]), ("err", ValueError), (label, nr, nw))
                found_total += 1
                count("element_check_true_norm_%s" % nr)
        self.assertGreater(found_total, 5)

    def test_check_true_not_in_the_order_with_norm_one(self):
        # norm one but not in the order (conjugates of order elements by algebra elements outside the normalizer): only
        # the order test can reject them. S2 lesson: each branch of check=True needs an input that only it rejects.
        found_total = 0
        for label, data, G in stored_fuchsian():
            r = rng(len(label) + 9)
            n = len(G.gens())
            B = G.B
            found = 0
            for _ in range(300):
                w = B([QQ(r.randint(-3, 3)) / r.randint(1, 3) for _ in range(4)])
                if w == 0 or w.reduced_norm() == 0:
                    continue
                q = G.gen(r.randint(0, n - 1)).quaternion_rep
                y = w**-1 * q * w
                if y.reduced_norm() != 1 or G._is_in_order(y):
                    continue
                o = outcome(G.element_class, G, check=True, quaternion_rep=y)
                nw = outcome(GroupElement, G, check=True, quaternion_rep=y)
                self.assertEqual((o[0], o[1]), ("err", ValueError), (label, y, o))
                self.assertEqual((nw[0], nw[1]), ("err", ValueError), (label, y, nw))
                found += 1
                if found >= 3:
                    break
            found_total += found
        self.assertGreater(found_total, 10)
        count("element_check_true_not_in_order_norm_one", found_total)

    def test_check_consistency_accepts_scalar_multiples_like_old(self):
        for label, data, G in stored_fuchsian()[:3]:
            w = [1, 2]
            q = multiply_out(w, [g.quaternion_rep for g in G.gens()], G.B.one())
            for qq, ww in ((q, w), (7 * q, w), (q, [1]), (q, [1, 2, 1])):
                o = outcome(G.element_class(G, word_rep=list(w), quaternion_rep=q).check_consistency, qq, ww)
                nw = outcome(GroupElement(G, word_rep=list(w), quaternion_rep=q).check_consistency, qq, ww)
                self.assertEqual(o[0], nw[0])
                if o[0] == "err":
                    self.assertTrue(issubclass(nw[1], o[1]))
                    self.assertIs(nw[1], InconsistentElementError)
                count("element_check_consistency")


class TestBuiltGroups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = built_groups()

    def test_algebra(self):
        for label, G in self.groups:
            with self.subTest(group=label):
                e = Engine(self, G, label, 17, wp_every=3 if "QQ(i)" in label else 1, maxlen=2 if label.startswith("stub") else 6)
                try:
                    with timed("element_ops_" + label):
                        e.operations(120 if "QQ(i)" not in label else 60)
                except Exception:
                    print("FAILED GROUP", label)
                    raise
                if "QQ(i)" not in label:
                    e.complex_action(10)
                count("element_groups_built")

    def test_unit_multiples_over_number_field(self):
        # QQ(i): units 1, i, -1, -i; the projective equality must identify x and u*x for units only
        label, G = [g for g in self.groups if g[0] == "QQ(i) kleinian Gn"][0]
        F = G.F
        i = F.gen()
        n = 0
        r = rng(23)
        for _ in range(60):
            w = rand_word(r, len(G.gens()), 3)
            o, nw = make(G, w, "both")
            q = o.quaternion_rep
            for u, is_unit in ((i, True), (-1, True), (-i, True), (1 + i, False), (2, False), (QQ(1) / 2, False), (i + 2, False)):
                oo = G.element_class(G, quaternion_rep=u * q)
                nn = GroupElement(G, quaternion_rep=u * q)
                self.assertEqual(o == oo, nw == nn)
                # OLD DEFECT, ported: over a number field the scalar part of a quaternion is only found when it
                # is rational (F(x) fails for x = i), so x and i*x are not identified, only +-x (and x vs 2x is False)
                self.assertEqual(o == oo, u in (-1,), (u, w))
                self.assertEqual(o != oo, nw != nn)
                self.assertEqual(hash(o) == hash(oo), hash(nw) == hash(nn))
                if is_unit:
                    self.assertEqual(hash(nw), hash(nn))
                n += 1
                count("element_unit_multiples_nf_%s" % ("equal" if nw == nn else "different"))
        count("element_unit_multiples", n)
        # matrix parents over Z[sqrt2]: a matrix times a unit is the same element, times a non-unit it is not
        G = [g for g in self.groups if g[0].startswith("stub sl2z over")][0][1]
        F = G.F
        u = 1 + F.gen()
        for w in ([1], [1, 2], [2, -1, 2]):
            o, nw = make(G, w, "both")
            q = o.quaternion_rep
            for s, same in ((u, True), (u**-2, True), (-1, True), (2, False), (F.gen(), False), (u**3, True), (u + 1, False)):
                oo = G.element_class(G, quaternion_rep=s * q)
                nn = GroupElement(G, quaternion_rep=s * q)
                self.assertEqual(o == oo, nw == nn)
                self.assertEqual(nw == nn, same, (s, w))
                self.assertEqual(hash(nw) == hash(nn), hash(o) == hash(oo))
                count("element_unit_multiples_matrix")

    def test_check_true_built(self):
        # QQ(i) kleinian: units, non-units, not in the order; matrix groups over QQ
        label, G = [g for g in self.groups if g[0] == "QQ(i) kleinian Gn"][0]
        i = G.F.gen()
        q = G.gen(0).quaternion_rep
        for kw in ({"quaternion_rep": q}, {"quaternion_rep": i * q}, {"quaternion_rep": (1 + i) * q}, {"quaternion_rep": q / 2},
                   {"quaternion_rep": q, "word_rep": [1]}, {"quaternion_rep": q, "word_rep": [2]}):
            o = outcome(G.element_class, G, check=True, **kw)
            nw = outcome(GroupElement, G, check=True, **kw)
            self.assertEqual(o[0], nw[0], (kw, o, nw))
            if o[0] == "err":
                self.assertTrue(issubclass(nw[1], o[1]), (kw, o, nw))
            count("element_check_true_nf")
        label, G = [g for g in self.groups if g[0] == "Gamma0(11) matrices"][0]
        for g in G.gens():
            q = g.quaternion_rep
            # OLD DEFECT, ported: F(matrix) fails, so a consistent (word, matrix) pair is always rejected as inconsistent
            for kw in ({"quaternion_rep": q}, {"quaternion_rep": 2 * q}, {"quaternion_rep": q / 2}, {"quaternion_rep": q, "word_rep": [1]}):
                o = outcome(G.element_class, G, check=True, **kw)
                nw = outcome(GroupElement, G, check=True, **kw)
                self.assertEqual(o[0], nw[0], (kw, o, nw))
                if o[0] == "err":
                    self.assertTrue(issubclass(nw[1], o[1]), (kw, o, nw))
                if "word_rep" in kw:
                    self.assertEqual(o[0], "err")
                    self.assertIs(nw[1], InconsistentElementError)
                count("element_check_true_matrix")

    def test_pow_and_mul_errors(self):
        label, G = self.groups[-3]
        o, nw = make(G, [1, 2], "both")
        for e in (QQ(1) / 2, 2.0, QQ(2), "a", None, (1,)):
            ro, rn = outcome(lambda: o**e), outcome(lambda: nw**e)
            self.assertEqual(ro[0], "err")
            self.assertEqual((rn[0], rn[1]), ("err", TypeError), (e, ro, rn))
            self.assertIs(ro[1], TypeError)
        # a modulus
        self.assertIs(outcome(pow, nw, 2, 5)[1], TypeError)
        # multiplication by non-elements is not defined (open decision 3): g.act is the replacement
        for x in (1, ZZ(2), QQ(3), None, "a"):
            self.assertIs(outcome(lambda: nw * x)[1], TypeError)
        # elements of different parents are not multiplied, compared equal, or ordered
        other = self.groups[0][1]
        z = GroupElement(other, word_rep=[1])
        self.assertIs(outcome(lambda: nw * z)[1], TypeError)
        self.assertFalse(nw == z)
        self.assertTrue(nw != z)
        self.assertIs(outcome(lambda: nw < z)[1], TypeError)
        count("element_pow_mul_errors")

    def test_embed_requires_quaternion(self):
        G = self.groups[-3][1]
        x = GroupElement(G, word_rep=[1])
        with self.assertRaises(AssertionError) as cm:
            x.embed(10)
        self.assertIsInstance(cm.exception, MissingRepresentationError)
        # old behaviour: the same assertion
        o = G.element_class(G, word_rep=[1])
        self.assertIs(outcome(o.embed, 10)[1], AssertionError)


class TestPadic(unittest.TestCase):
    """embed / matrix / p-adic action on Gn and Gpn of the 7 stored levels (parents have embed and embedding_precision)."""

    def check_embed(self, p, name, G, seed):
        r = rng(seed)
        n = len(G.gens())
        for _ in range(15):
            w = rand_word(r, n, 4)
            kind = r.choice(["quat", "both"])
            for precs in ((20, 45), (30, 90)):
                oa, na = make(G, w, kind)
                for prec in precs:  # the higher one second: the cache must not cap
                    mo, mn = oa.embed(prec), na.embed(prec)
                    self.assertEqual(mo, mn)
                    self.assertEqual(mo.parent(), mn.parent())
                    self.assertEqual([x.precision_absolute() for x in mo.list()], [x.precision_absolute() for x in mn.list()])
                    self.assertEqual(mn.base_ring().precision_cap(), mo.base_ring().precision_cap())
                    self.assertEqual(list(mo.list()), list(mn.list()))
                    count("element_embed_p%d" % p)
                # same object returned the second time (cached per precision)
                self.assertIs(na.embed(precs[0]), na.embed(precs[0]))
        # element without quaternion (word only): old asserts
        w = rand_word(r, n, 3)
        o = G.element_class(G, word_rep=list(w))
        nw = GroupElement(G, word_rep=list(w))
        self.assertIs(outcome(o.embed, 20)[1], AssertionError)
        self.assertIs(outcome(nw.embed, 20)[1], MissingRepresentationError)
        count("element_embed_wordonly")

    def test_embed_two_precisions(self):
        for (p, D, N), GS in stored_sarith():
            for name, G in (("Gn", GS.Gn), ("Gpn", GS.Gpn)):
                self.check_embed(p, name, G, p * 1000 + D * 10 + N)
        for label, p, GS in built_padic():
            for name, G in (("Gn", GS.Gn), ("Gpn", GS.Gpn)):
                self.check_embed(p, label + name, G, p * 31 + len(label))

    def test_embed_high_then_low(self):
        # a lower precision asked after a higher one must not be served from the higher cache entry
        for (p, D, N), GS in stored_sarith():
            for G in (GS.Gn, GS.Gpn):
                r = rng(p + D + N)
                oa, na = make(G, rand_word(r, len(G.gens()), 4), "both")
                high = na.embed(90)
                for prec in (20, 45):
                    mo, mn = oa.embed(prec), na.embed(prec)
                    self.assertEqual(mn.base_ring().precision_cap(), mo.base_ring().precision_cap())
                    # the low precision result really is less precise than the cached high one
                    self.assertLess(min(x.precision_absolute() for x in mn.list()), min(x.precision_absolute() for x in high.list()))
                    self.assertEqual([x.precision_absolute() for x in mo.list()], [x.precision_absolute() for x in mn.list()])
                    self.assertEqual(list(mo.list()), list(mn.list()))
                    count("element_embed_high_then_low")
                self.assertIs(na.embed(90), high)

    def test_embed_and_action_random_lifts_p2_p3(self):
        # oracles independent of the old element: the embedding is multiplicative on random lifts (words), a low
        # precision asked after a high one agrees with it, and the action is the Moebius action of the matrix
        groups = [(label, p, GS) for label, p, GS in built_padic() if p in (2, 3)]
        self.assertEqual(sorted({p for _, p, _ in groups}), [2, 3])
        for label, p, GS in groups:
            K = Qp(p, 60)
            for G in (GS.Gn, GS.Gpn):
                r = rng(seed_of(label))
                n = len(G.gens())
                for _ in range(12):
                    w1, w2 = rand_word(r, n, 4), rand_word(r, n, 4)
                    g = GroupElement(G, word_rep=list(w1))
                    h = GroupElement(G, word_rep=list(w2))
                    g.quaternion_rep, h.quaternion_rep
                    gh = g * h
                    high = gh.embed(60)
                    low = gh.embed(20)
                    self.assertEqual(low.base_ring().precision_cap(), G.embed(gh.quaternion_rep, 20).base_ring().precision_cap())
                    prod_ = g.embed(60) * h.embed(60)
                    for a, b, c in zip(high.list(), prod_.list(), low.list()):
                        self.assertGreaterEqual((a - b).valuation(), 40)
                        self.assertGreaterEqual((a - c).valuation(), 15)
                        self.assertLessEqual(c.precision_absolute(), a.precision_absolute())
                    self.assertLess(min(c.precision_absolute() for c in low.list()), min(a.precision_absolute() for a in high.list()))
                    x = K(r.randint(-(10**9), 10**9)) / K(r.choice([1, p, p**3]))
                    a, b, c, d = gh.matrix().list()
                    y = gh.act(x)
                    self.assertEqual(y, (a * x + b) / (c * x + d))
                    z = g.act(h.act(x))
                    self.assertGreaterEqual(min(y.precision_relative(), z.precision_relative()), 1)
                    self.assertEqual(y, z)  # equality of p-adics: to the common precision
                    o = outcome(G.element_class(G, quaternion_rep=gh.quaternion_rep)._act_on_, x, True)
                    self.assertEqual(o, ("ok", y))
                    count("element_random_lifts_p%d" % p)

    def test_matrix_default_precision_follows_group(self):
        from darmonpoints.groups import store
        from ._helpers import STORE, require_store

        require_store()
        for p, D, N in ((3, 10, 1), (5, 6, 7), (7, 6, 5)):
            GS = store.load_group(p, D, N, [STORE])  # fresh: the precision of the embedding is changed below
            for G in (GS.Gn, GS.Gpn):
                r = rng(p + D + N)
                w = rand_word(r, len(G.gens()), 3)
                oa, na = make(G, w, "both")
                prec0 = G.embedding_precision()
                mo, mn = oa.matrix(), na.matrix()
                self.assertEqual(mo, mn)
                self.assertEqual(mo[0, 0].precision_absolute(), mn[0, 0].precision_absolute())
                self.assertEqual(list(iter(na)), list(iter(oa)))
                GS.get_embedding(prec0 + 40)  # raise the precision of the embedding
                self.assertGreater(G.embedding_precision(), prec0)
                mo2, mn2 = oa.matrix(), na.matrix()
                self.assertEqual(mo2, mn2)
                self.assertEqual(mo2[0, 0].precision_absolute(), mn2[0, 0].precision_absolute())
                self.assertGreater(mn2[0, 0].precision_absolute(), mn[0, 0].precision_absolute())  # not capped
                # explicit prec
                self.assertEqual(oa.matrix(prec0 + 5), na.matrix(prec0 + 5))
                count("element_matrix_default_prec")

    def check_action(self, p, label, G, seed):
        if True:
            if True:
                r = random.Random(seed)
                n = len(G.gens())
                K = Qp(p, 40)
                pts = [K(r.randint(1, p**5)) / K(r.randint(1, p**3)) for _ in range(6)] + [K(0), K(1), K(p), K(1) / p**2, K(r.randint(1, 10**5)) * p**3]
                pts += [Infinity, -Infinity]
                for _ in range(10):
                    w = rand_word(r, n, 4)
                    oa, na = make(G, w, r.choice(["both", "quat"]))
                    for x in pts:
                        ro, rn = outcome(oa._act_on_, x, True), outcome(na.act, x)
                        self.assertEqual(ro[0], rn[0], (label, w, x, ro, rn))
                        if ro[0] == "ok":
                            if ro[1] is None:
                                self.assertIsNone(rn[1])
                            else:
                                self.assertEqual(ro[1], rn[1])
                                self.assertEqual(type(ro[1]), type(rn[1]))
                                if hasattr(ro[1], "precision_absolute"):
                                    self.assertEqual(ro[1].precision_absolute(), rn[1].precision_absolute())
                        else:
                            self.assertIs(ro[1], rn[1])
                        count("element_act_padic_p%d" % p)
                    # vectors (the non-field branch: matrix * x), and a TypeError case
                    v = vector(K, [r.randint(1, 100), r.randint(1, 100)])
                    ro, rn = outcome(oa._act_on_, v, True), outcome(na.act, v)
                    self.assertEqual(ro[0], rn[0])
                    if ro[0] == "ok":
                        self.assertEqual(ro[1], rn[1])
                    else:
                        self.assertIs(ro[1], rn[1])
                    vq = vector(QQ, [1, 2])
                    ro, rn = outcome(oa._act_on_, vq, True), outcome(na.act, vq)
                    self.assertEqual(ro[0], rn[0])
                    if ro[0] == "ok":
                        self.assertEqual(ro[1], rn[1])
                    count("element_act_padic_vector")

    def test_padic_action(self):
        for (p, D, N), GS in stored_sarith():
            for name, G in (("Gn", GS.Gn), ("Gpn", GS.Gpn)):
                self.check_action(p, "%s_%s_%s %s" % (p, D, N, name), G, p * 77 + D + N)
        for label, p, GS in built_padic():
            for name, G in (("Gn", GS.Gn), ("Gpn", GS.Gpn)):
                self.check_action(p, label + name, G, p * 77 + len(label))

    def test_act_on_infinity_with_and_without_zero_c(self):
        # The point at infinity. Infinity of the infinity ring: old and new raise NotImplementedError (the ring has no
        # is_field); an infinite real number (RealField(prec)(oo)) reaches the branch c == 0 (fixed point) and
        # c != 0 (maps to a/c), on the matrix groups (they have upper triangular elements).
        zero_c = nonzero_c = 0
        RR53, RR100 = RealField(53), RealField(100)
        for label, p, GS in built_padic():
            if "D=1 " not in label:
                continue
            for name, G in (("Gn", GS.Gn), ("Gpn", GS.Gpn)):
                n = len(G.gens())
                words = [[i] for i in range(1, n + 1)] + [[-i] for i in range(1, n + 1)]
                words += [[i, j] for i in range(1, n + 1) for j in range(1, n + 1)] + [[i, -j] for i in range(1, n + 1) for j in range(1, n + 1)]
                for w in words:
                    oa, na = make(G, w, "both")
                    for x in (Infinity, -Infinity, RR53(Infinity), RR100(-Infinity)):
                        ro, rn = outcome(oa._act_on_, x, True), outcome(na.act, x)
                        self.assertEqual(ro[0], rn[0], (label, w, x, ro, rn))
                        if ro[0] == "ok":
                            self.assertEqual(ro[1], rn[1])
                            self.assertEqual(repr(ro[1]), repr(rn[1]))
                            self.assertEqual(type(ro[1]), type(rn[1]))
                        else:
                            self.assertIs(ro[1], rn[1])
                        if x is Infinity:
                            self.assertIs(rn[1], NotImplementedError)
                    x = RR53(Infinity)
                    c = G.get_archimedean_embedding(53)(na.quaternion_rep)[1, 0]
                    rn = outcome(na.act, x)
                    if c == 0:
                        zero_c += 1
                        self.assertTrue(rn[0] == "ok" and rn[1] is x, (label, w, rn))
                    else:
                        nonzero_c += 1
                        self.assertEqual(rn[0], "ok")
        self.assertGreater(zero_c, 0)
        self.assertGreater(nonzero_c, 0)
        count("element_act_infinity_c_zero", zero_c)
        count("element_act_infinity_c_nonzero", nonzero_c)

    def test_failed_pairs_memo_is_caller_owned(self):
        (p, D, N), GS = stored_sarith()[0]
        G = GS.Gn
        na = GroupElement(G, word_rep=[1], quaternion_rep=G.gen(0).quaternion_rep)
        # a vector over an extension field in which the p-adic matrix cannot act: TypeError path
        from sage.all import QuadraticField

        F = QuadraticField(-7, "w")
        v = vector(F, [1, F.gen()])
        failed = set()
        r1 = outcome(na.act, v, failed)
        r2 = outcome(na.act, v, failed)
        r0 = outcome(na.act, v)
        o = outcome(G.gen(0)._act_on_, v, True)
        self.assertEqual(r1[0], r2[0])
        self.assertEqual(r1[0], r0[0])
        self.assertEqual(r1[0], o[0])
        if r1[0] == "err":
            self.assertIs(r1[1], o[1])
        # nothing is stored in the module: a second call without memo behaves the same
        import darmonpoints.groups.element as E

        self.assertFalse([k for k, v_ in vars(E).items() if isinstance(v_, (set, dict, list)) and not k.startswith("__")])
        count("element_failed_memo")


if __name__ == "__main__":
    unittest.main()
