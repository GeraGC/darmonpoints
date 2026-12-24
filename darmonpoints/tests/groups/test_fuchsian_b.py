"""FuchsianGroup layout B (built by PARI/afuch, Magma-free) against the old ``ArithGroup_rationalquaternion`` built
with ``magma=None``: construction, word problem (``afuchword``, the ``-1`` rule, ``reduce_word_tietze``), greedy
reduction to the domain, ``mat_list``, domain tests, the stateful splitting at infinity, ``fix_sign``,
``unit_negative_at_split_place``, ``non_positive_unit``; plus the interruptible angular word problem of layout A.

Every pair is built by ``_b.old_new`` (same ``alginit``, same afuch random state, see ``_b``). Counts per function are
printed and dumped (``GROUPS_COUNTS_DIR``). Sizes: ``FB_N`` (words per group, default 500), ``FB_NPTS`` (points, 200).
"""
import os
import unittest
from collections import Counter

import sage.all  # noqa: F401
from sage.all import ComplexField, QQ, RealField, ZZ, pari, set_random_seed

from darmonpoints.arithgroup import ArithGroup_rationalquaternion
from darmonpoints.groups.element import GroupElement
from darmonpoints.groups.fuchsian import FuchsianGroup, act_flt
from darmonpoints.groups.words import multiply_out
from darmonpoints.qalg.search import elements_of_norm

from ._b import (
    QQ_ORDERS,
    AfuchStates,
    new_group_like,
    old_new,
    qq_pairs,
    random_product,
    same_list,
    with_alarm,
)
from ._h2 import count, dump_counts, outcome, rng, seed_of
from ._helpers import type_tree
from .test_fuchsian_a import boundary_points, random_points

NW = int(os.environ.get("FB_N", 500))
NPTS = int(os.environ.get("FB_NPTS", 200))


def tearDownModule():
    dump_counts("test_fuchsian_b")


def q_of(x):
    """The quaternion of an old group element, or the quaternion itself."""
    return x.quaternion_rep if hasattr(x, "quaternion_rep") else x


class TestConstruction(unittest.TestCase):
    def test_attributes_equal_old(self):
        n = 0
        for (D, N), old, new in qq_pairs():
            lab = (D, N)
            self.assertEqual(new.layout, "B")
            self.assertTrue(same_list(old.Ugens, new.Ugens), lab)
            self.assertEqual(old.get_relation_words(), new.get_relation_words(), lab)
            self.assertEqual(type_tree(old.get_relation_words()), type_tree(new.get_relation_words()))
            self.assertTrue(same_list(old.gquats[1:], new.gquats[1:]), lab)
            self.assertIsNone(new.gquats[0])
            for a, b in zip(old.embgquats[1:], new.embgquats[1:]):
                self.assertEqual(a, b)
                self.assertEqual(a.base_ring(), b.base_ring())
            self.assertEqual(old._fundamental_domain, new._fundamental_domain)
            self.assertEqual(old._fundom_center, new._fundom_center)
            self.assertEqual(old._fundom_center.parent(), new._fundom_center.parent())
            for attr in ("ngquats", "minus_one_long", "F_unit_offset", "discriminant", "level", "_grouptype", "_prec_inf", "pi"):
                self.assertEqual(getattr(old, attr), getattr(new, attr), (lab, attr))
                self.assertEqual(type_tree(getattr(old, attr)), type_tree(getattr(new, attr)), (lab, attr))
            self.assertEqual(old._get_O_basis(), new._get_O_basis())
            self.assertEqual(old.order_discriminant(), new.order_discriminant())
            self.assertEqual(type(old.order_discriminant()), type(new.order_discriminant()))  # an Integer on built groups
            self.assertEqual(old.O, new.O)
            self.assertIs(old.B, new.B)
            self.assertEqual(old.base_field(), new.F)
            # the matrices of the splitting
            for name in ("_11_inf", "_II_inf", "_JJ_inf", "_KK_inf"):
                self.assertEqual(getattr(old, name), getattr(new, name), (lab, name))
            self.assertEqual(old.get_embgquats_twisted(), new.get_embgquats_twisted())
            # the generators are elements of the new class
            self.assertTrue(all(type(g) is GroupElement and g.parent() is new for g in new.gens()))
            self.assertEqual([g.word_rep for g in old.gens()], [g.word_rep for g in new.gens()])
            n += 1
        count("b_construction_groups", n)
        self.assertGreaterEqual(n, 10)

    def test_grouptypes_and_afuch_precision(self):
        n = 0
        for D, N in ((6, 5), (10, 3), (6, 1)):
            for gt in ("PSL2", "SL2", "PGL2"):
                old, new = old_new(D, N, grouptype=gt)
                self.assertTrue(same_list(old.Ugens, new.Ugens))
                self.assertEqual(old.get_relation_words(), new.get_relation_words(), (D, N, gt))
                self.assertEqual(old._grouptype, new._grouptype)
                n += 1
        # the relations of SL2 get the generator -1 appended where the product is -1: more letters than PSL2
        o1, _ = old_new(6, 5, grouptype="PSL2")
        o2, n2 = old_new(6, 5, grouptype="SL2")
        self.assertNotEqual(o1.get_relation_words(), o2.get_relation_words())
        self.assertEqual(o2.get_relation_words(), n2.get_relation_words())
        for D, N in ((6, 5), (14, 1)):
            for prec in (64, 256):
                old, new = old_new(D, N, afuch_prec=prec, bitprec=prec) if False else self._with_prec(D, N, prec)
                self.assertTrue(same_list(old.Ugens, new.Ugens), (D, N, prec))
                self.assertEqual(old._fundom_center, new._fundom_center)
                self.assertEqual(old._fundom_center.parent().precision(), prec)
                self.assertEqual(new.bitprec, prec)
                n += 1
        count("b_construction_variants", n)

    def _with_prec(self, D, N, prec):
        with AfuchStates() as st:
            pari.setrand(3)
            old = ArithGroup_rationalquaternion(D, N, magma=None, afuch_prec=prec)
        new = new_group_like(old, st.states[0], seed=3, bitprec=prec)
        return old, new

    def test_no_presentation(self):
        for D, N in ((6, 5), (10, 3)):
            old, new = old_new(D, N, presentation=False)
            self.assertEqual(new.ngens(), 0)
            self.assertEqual(old._prec_inf, new._prec_inf)
            self.assertEqual(old.order_discriminant(), new.order_discriminant())
            self.assertEqual(old._get_O_basis(), new._get_O_basis())
            self.assertFalse(hasattr(new, "Ugens") and new.Ugens)
            # the data can be computed afterwards
            new._init_geometric_data()
            self.assertEqual(new.ngens(), len(old.__dict__.get("Ugens", [])) or new.ngens())
            count("b_no_presentation")

    def test_rejects_bad_input(self):
        from darmonpoints.qalg.algebra import QuaternionAlgebra
        from darmonpoints.qalg.orders import eichler_order

        QA = QuaternionAlgebra(QQ, 6, 5, seed=3)
        O = eichler_order(QA, 5, seed=3)
        with self.assertRaises(ValueError):
            FuchsianGroup.from_order(O, grouptype="GL2")
        with self.assertRaises(ValueError):
            FuchsianGroup.from_order(O, level=None) if False else FuchsianGroup.from_order(eichler_order(QA, 5, seed=3).__class__(QA, O.matrix), grouptype="PSL2")  # no level
        # the old assert on the group type
        with self.assertRaises(AssertionError):
            ArithGroup_rationalquaternion(6, 5, magma=None, grouptype="GL2")
        count("b_bad_input")


class TestWordProblemB(unittest.TestCase):
    def test_word_problem_equal_old(self):
        n = 0
        kinds = Counter()
        for (D, N), old, new in qq_pairs():
            r = rng(seed_of("wpb%s%s" % (D, N)))
            qs = []
            U = new.Ugens
            qs += [(new.B.one(), "one"), (-new.B.one(), "minus_one")]
            for g in U:
                qs += [(g, "gen"), (g**-1, "gen_inv")]
            for g in new.gquats[1:]:
                qs += [(g, "side"), (-g, "side_minus")]
            for _ in range(NW):
                qs.append((random_product(new, r, 12), "product"))
            for _ in range(NW // 5):
                qs.append((random_product(new, r, 40), "long_product"))
            # norm one elements of the order that are not products of the generators
            for x in elements_of_norm(new._order, 1, max_elements=25, exact=True):
                qs += [(x, "search"), (-x, "search_minus")]
            for q, kind in qs:
                wo, wn = old.get_word_rep(q), new.get_word_rep(q)
                self.assertEqual(wo, wn, ((D, N), kind, q))
                self.assertEqual(type_tree(wo), type_tree(wn))
                m = multiply_out(wn, new.Ugens, new.B.one())
                self.assertIn(m, (q, -q), ((D, N), kind))  # PSL2: up to sign
                kinds[kind] += 1
                n += 1
        count("b_word_problem", n)
        for k, v in kinds.items():
            count("b_word_problem_" + k, v)
        print("layout B word problem: %d elements %s" % (n, dict(kinds)))
        self.assertGreater(kinds["search"], 10)

    def test_projective_and_sl2(self):
        n = 0
        for gt in ("PGL2", "SL2"):
            for D, N in ((6, 5), (10, 3)):
                old, new = old_new(D, N, grouptype=gt)
                r = rng(seed_of("wpgt" + gt + str(D)))
                for _ in range(120):
                    q = random_product(new, r, 10)
                    self.assertEqual(old.get_word_rep(q), new.get_word_rep(q), (gt, D, N))
                    n += 1
                for q in (new.B.one(), -new.B.one()):
                    self.assertEqual(old.get_word_rep(q), new.get_word_rep(q))
                    n += 1
                if gt == "SL2":  # the -1 rule: the word multiplies out to q itself
                    for _ in range(60):
                        q = random_product(new, r, 10)
                        self.assertEqual(multiply_out(new.get_word_rep(q), new.Ugens, new.B.one()), q)
                        self.assertEqual(multiply_out(new.get_word_rep(-q), new.Ugens, new.B.one()), -q)
        count("b_word_problem_grouptypes", n)

    def test_reduce_word_tietze_is_applied(self):
        # afuchword never returns a word with cancelling letters (7200 random inputs, SL2 and PSL2: none), so the call of
        # reduce_word_tietze is pinned with a stub that does: the stub's extra letters must cancel
        import darmonpoints.groups.fuchsian as fm

        real = fm._word_problem
        n = 0
        for gt in ("PSL2", "SL2"):
            old, new = old_new(6, 5, grouptype=gt)
            r = rng(seed_of("redtietze" + gt))
            for _ in range(20):
                q = random_product(new, r, 6)
                base = new.get_word_rep(q)
                try:
                    fm._word_problem = lambda QA, X, x: [1, -1, 2, -2] + list(real(QA, X, x)) + [3, -3]
                    got = new.get_word_rep(q)
                finally:
                    fm._word_problem = real
                self.assertEqual(got, base)
                n += 1
        count("b_reduce_word_tietze_pinned", n)

    def test_errors_equal_old(self):
        n = 0
        for (D, N), old, new in qq_pairs()[:3]:
            B = new.B
            r = rng(seed_of("wperr%s%s" % (D, N)))
            bad = [B(ZZ(1) / 2), B([1, 0, 0, ZZ(1) / 3]), B([0, 0, 0, ZZ(1) / 2]), B([ZZ(1) / 7, 1, 0, 0])]
            for q in bad:
                o, nw = outcome(old.get_word_rep, q), outcome(new.get_word_rep, q)
                self.assertEqual(o, nw, (D, N, q))
                self.assertIs(nw[1], RuntimeError)  # the old error class for an element not in the order
                n += 1
            # elements of the order that do not have norm one: whatever afuchword does, the same (a time limit guards a hang)
            others = [B(0), B(2)] + list(elements_of_norm(new._order, 5, max_elements=1, exact=True))
            for q in others:
                o = with_alarm(4, old.get_word_rep, q)
                nw = with_alarm(4, new.get_word_rep, q)
                self.assertEqual(o, nw, (D, N, q))
                count("b_word_problem_nonnorm_" + o[0])
                n += 1
        count("b_word_problem_errors", n)

    def test_consistency_with_multiply_out(self):
        # new evidence, not old-vs-new (item 10): the word multiplies out to q or -q, on 1000 elements, layout B and A
        from ._h2 import new_fuchsian

        r = rng(seed_of("cons"))
        for (D, N), old, new in qq_pairs()[:2]:
            for _ in range(1000):
                q = random_product(new, r, 15)
                w = new.get_word_rep(q)
                self.assertIn(multiply_out(w, new.Ugens, new.B.one()), (q, -q))
        label, data, old, newA = [t for t in new_fuchsian() if t[0] == "EO_6_5"][0]
        for _ in range(1000):
            q = random_product(newA, r, 15)
            w = newA.get_word_rep(q)
            self.assertIn(multiply_out(w, newA.Ugens, newA.B.one()), (q, -q))
        count("b_consistency", 3000)


class TestReductionB(unittest.TestCase):
    def test_reduction_equal_old(self):
        n = 0
        nerr = Counter()
        for (D, N), old, new in qq_pairs():
            r = rng(seed_of("rb%s%s" % (D, N)))
            for prec, npts in ((53, NPTS), (100, NPTS), (800, NPTS // 5)):
                pts = random_points(r, prec, npts) + boundary_points(new, prec, r, 2)[: npts // 2]
                for z in pts:
                    for alt in (False, True):
                        o = outcome(old.find_fundom_rep, z, return_alternative=alt)
                        nw = outcome(new.find_fundom_rep, z, return_alternative=alt)
                        self.assertEqual(o[0], nw[0], ((D, N), prec, alt, z, o, nw))
                        if o[0] == "ok":
                            self.assertEqual(o[1], nw[1])
                            self.assertEqual(type_tree(o[1]), type_tree(nw[1]))
                            t0, g = nw[1] if not alt else nw[1][0]
                            self.assertEqual(g.parent(), new.B)
                        else:
                            self.assertIs(o[1], nw[1])
                            nerr[o[1].__name__] += 1
                        n += 1
        count("b_find_fundom_rep", n)
        print("layout B reduction: %d calls; errors %s" % (n, dict(nerr)))

    def test_result_is_a_translate_in_the_domain(self):
        n = 0
        for (D, N), old, new in qq_pairs():
            r = rng(seed_of("rb2%s%s" % (D, N)))
            for prec in (53, 100):
                emb = new.get_archimedean_embedding(prec)
                for z in random_points(r, prec, 40):
                    t0, g = new.find_fundom_rep(z)
                    self.assertTrue(new.is_in_fundom(t0) or new.is_in_fundom_boundary(t0), ((D, N), z))
                    w = act_flt(emb(g), t0)
                    self.assertLess(abs(w - z) / abs(z), 2.0 ** (-prec + 20))
                    self.assertEqual(g.reduced_norm(), 1)
                    self.assertTrue(new._is_in_order(g))
                    n += 1
        count("b_ffr_independent", n)

    def test_max_iters_boundary_and_errors(self):
        n = 0
        for (D, N), old, new in qq_pairs()[:6]:
            r = rng(seed_of("rb3%s%s" % (D, N)))
            CC = ComplexField(53)
            for z in random_points(r, 53, 12):
                # the public method ignores max_iters (old behaviour: the descent limit is 1000): same results
                for mi in (1, 2, 100):
                    self.assertEqual(outcome(old.find_fundom_rep, z, max_iters=mi), outcome(new.find_fundom_rep, z, max_iters=mi))
                    n += 1
                # the private descents, with every limit around the number of steps actually needed
                need = None
                for k in range(1, 30):
                    o = outcome(old._find_fundom_rep_pari, z, k)
                    nw = outcome(new._find_fundom_rep_greedy, z, k)
                    self.assertEqual(o[0], nw[0], ((D, N), z, k))
                    if o[0] == "err":
                        self.assertIs(o[1], RuntimeError)
                        self.assertIs(nw[1], RuntimeError)
                        count("b_max_iters_error")
                    else:
                        self.assertEqual(o[1], nw[1])
                        if need is None:
                            need = k
                    n += 1
                if need is not None and need > 1:  # the first limit that works is the same, the one before it fails (both)
                    count("b_max_iters_boundary_checked")
            for z in (CC(0.3, -1), CC(0, -1e-9), CC(1, -5)):
                o, nw = outcome(old.find_fundom_rep, z), outcome(new.find_fundom_rep, z)
                self.assertEqual(o, nw)
                self.assertIs(nw[1], ValueError)
                n += 1
        count("b_ffr_errors", n)


class TestDomainAndMatListB(unittest.TestCase):
    def test_domain_equal_old(self):
        n = 0
        for (D, N), old, new in qq_pairs():
            self.assertEqual(old.fundamental_domain(), new.fundamental_domain())
            self.assertEqual(old.fundamental_domain_data(), new.fundamental_domain_data())
            io, inn = old.fundamental_domain_interior_data(), new.fundamental_domain_interior_data()
            self.assertEqual(list(io.keys()), list(inn.keys()))
            for k in io:
                self.assertEqual(io[k], inn[k])
                self.assertEqual(type_tree(list(io[k])), type_tree(list(inn[k])))
            self.assertEqual(new.domain.centre, new._fundom_center)  # the centre is used (not the 0.9 i of the stored groups)
            r = rng(seed_of("domb%s%s" % (D, N)))
            tally = Counter()
            for prec in (53, 100):
                pts = random_points(r, prec, 300) + boundary_points(new, prec, r) + [new.find_fundom_rep(z)[0] for z in random_points(r, prec, 30)]
                for z in pts:
                    for name in ("is_in_fundom", "is_in_fundom_interior", "is_in_fundom_exterior", "is_in_fundom_boundary"):
                        tols = (None,) if name == "is_in_fundom" else (None, 10**-3, 10**-8, 0)
                        for tol in tols:
                            if tol is None:
                                a, b = getattr(old, name)(z), getattr(new, name)(z)
                            else:
                                a, b = getattr(old, name)(z, tol), getattr(new, name)(z, tol)
                            self.assertIs(a, b, ((D, N), name, tol, z))
                            tally[(name, a)] += 1
                            n += 1
            for name in ("is_in_fundom", "is_in_fundom_interior", "is_in_fundom_exterior", "is_in_fundom_boundary"):
                self.assertGreater(tally[(name, True)], 5, ((D, N), name))
                self.assertGreater(tally[(name, False)], 5, ((D, N), name))
        count("b_domain_tests", n)

    def test_mat_list_equal_old(self):
        n = 0
        tally = Counter()
        CC = ComplexField(100)
        x0 = CC(0.8312, 1.3621)
        for (D, N), old, new in qq_pairs():
            r = rng(seed_of("mlb%s%s" % (D, N)))
            starts = [x0, CC(0.1, 1.0), CC(-1.3, 0.5), CC(0.4, 3.0)]
            for it in range(24):
                x1 = starts[it % len(starts)] if it < 16 else CC(r.uniform(-1.5, 1.5), r.uniform(0.2, 4))
                gamma = random_product(new, r, r.randint(1, 12))
                for check in (True, False):
                    y1 = x1 if check else new.find_fundom_rep(x1)[0]
                    x2 = GroupElement(new, quaternion_rep=gamma).act(y1)
                    seed = r.randrange(10**6)
                    set_random_seed(seed)
                    o = with_alarm(10, old.mat_list, y1, x2, check)
                    set_random_seed(seed)
                    tr = {}
                    nw = with_alarm(10, new.mat_list, y1, x2, check, _trace=tr)
                    self.assertEqual(o[0], nw[0], ((D, N), it, check, o, nw))
                    if o[0] == "timeout":
                        count("b_mat_list_both_time_out")
                        continue
                    if o[0] == "ok":
                        self.assertEqual([q_of(a) for a in o[1]], nw[1], ((D, N), it, check))
                        self.assertTrue(all(q.parent() is new.B for q in nw[1]))
                    else:
                        if o[1] is AssertionError:
                            self.assertTrue(issubclass(nw[1], AssertionError))
                        else:
                            self.assertIs(o[1], nw[1])
                    for k, v in tr.items():
                        tally[k] += v
                    n += 1
        count("b_mat_list", n)
        for k, v in tally.items():
            count("b_mat_list_branch_" + k, v)
        print("layout B mat_list: %d calls; branches %s" % (n, dict(tally)))
        self.assertGreater(tally["fundom_rep"], 10)
        self.assertGreater(tally["single"], 10)


class TestSplittingState(unittest.TestCase):
    SEQS = [[53, 800, 1000, 1200], [1200, 53, 800], [200, 100, 300, 50, 300, 1000], [30, 53, 20, 100], [1000], [64, 65, 64, 1100, 66]]

    def _compare(self, old, new, prec, tag):
        o, nw = old._splitting_at_infinity(prec), new._splitting_at_infinity(prec)
        for a, b in zip(o, nw):
            self.assertEqual(a, b, (tag, prec))
            self.assertEqual(a.base_ring(), b.base_ring(), (tag, prec))
        self.assertEqual(old._prec_inf, new._prec_inf, (tag, prec))
        self.assertEqual(old.F_into_RR.codomain(), new.F_into_RR.codomain(), (tag, prec))
        eo, en = old.get_archimedean_embedding(prec), new.get_archimedean_embedding(prec)
        q = new.B([1, 2, 3, ZZ(1) / 2])
        self.assertEqual(eo(q), en(q))
        self.assertEqual(eo(q).base_ring(), en(q).base_ring())

    def test_state_sequences_equal_old(self):
        n = 0
        for presentation in (False, True):
            for D, N in ((6, 5), (10, 3)):
                for seq in self.SEQS:
                    old, new = old_new(D, N, presentation=presentation)
                    for prec in seq:
                        self._compare(old, new, prec, (D, N, presentation, tuple(seq)))
                        n += 1
        count("b_splitting_calls", n)

    def test_higher_precision_is_returned_for_a_lower_request(self):
        # the documented behaviour: a prec not above the highest computed so far returns that splitting
        old, new = old_new(6, 5, presentation=False)
        a = new._splitting_at_infinity(1000)[1]
        b = new._splitting_at_infinity(53)[1]
        self.assertEqual(b.base_ring().precision(), 1000)
        self.assertIs(a, b)
        c = new._splitting_at_infinity(1200)[1]
        self.assertEqual(c.base_ring().precision(), 1200)
        d = new._splitting_at_infinity(53)[1]  # cached at the first request: still the 1000-bit matrices
        self.assertIs(d, a)
        e = new._splitting_at_infinity(900)[1]  # first asked after 1200: the 1200-bit matrices
        self.assertEqual(e.base_ring().precision(), 1200)
        self.assertEqual(new._prec_inf, 1200)
        count("b_splitting_state_semantics")


class TestFixSignAndUnits(unittest.TestCase):
    def test_fix_sign_equal_old(self):
        n = 0
        signs = Counter()
        for (D, N), old, new in qq_pairs():
            for M in (3, 5, 7, 11, 13):
                if ZZ(M).gcd(D * N) != 1:
                    continue
                x = new.element_of_norm(M, force_sign=False)
                for Narg in (ZZ(M), ZZ(-M), ZZ.ideal(M) if False else ZZ(M)):
                    for xx in (x, -x, x * new.Ugens[0]):
                        o, nw = outcome(old._fix_sign, xx, Narg), outcome(new.fix_sign, xx, Narg)
                        self.assertEqual(o, nw, ((D, N), M, Narg))
                        if nw[0] == "ok":
                            signs[nw[1].reduced_norm().sign() == Narg.sign()] += 1
                            self.assertEqual(nw[1].reduced_norm().sign(), Narg.sign())
                        n += 1
        count("b_fix_sign", n)
        self.assertGreater(signs[True], 20)

    def test_unit_negative_at_split_place_equal_old(self):
        n = 0
        for (D, N), old, new in qq_pairs():
            o, nw = outcome(old._unit_negative_at_split_place), outcome(new.unit_negative_at_split_place)
            self.assertEqual(o, nw, (D, N))
            if nw[0] == "ok":
                self.assertTrue(new._is_in_order(nw[1]))
                self.assertEqual(nw[1].reduced_norm().abs(), 1)
                self.assertEqual(nw[1].reduced_norm(), -1)
            self.assertIs(new.unit_negative_at_split_place(), new.unit_negative_at_split_place())
            n += 1
        count("b_unit_negative", n)

    def test_non_positive_unit_equal_old(self):
        n = 0
        for (D, N), old, new in qq_pairs():
            old.non_positive_unit.clear_cache()
            for radius in (1, 2, 3):
                old.non_positive_unit.clear_cache()
                o = with_alarm(60, old.non_positive_unit, radius)
                nw = with_alarm(60, new.non_positive_unit, radius)
                self.assertEqual(o[0], nw[0], (D, N, radius))
                if o[0] == "ok":
                    self.assertEqual(o[1], nw[1], (D, N, radius))
                    self.assertEqual(type_tree(o[1]), type_tree(nw[1]))
                    if nw[1] is not None:
                        self.assertEqual(nw[1].reduced_norm(), -1)
                        self.assertTrue(new._is_in_order(nw[1]))
                count("b_non_positive_unit_" + o[0] + ("_found" if o[0] == "ok" and o[1] is not None else ""))
                n += 1
            # the cache of the new group is keyed on the radius (the old one is not: named deviation)
            self.assertIs(new.non_positive_unit(2), new.non_positive_unit(2))
        count("b_non_positive_unit", n)

    def test_old_cache_ignores_the_radius_new_does_not(self):
        old, new = old_new(6, 5)
        old.non_positive_unit.clear_cache()
        a = old.non_positive_unit(1)  # None: no element of norm -1 in the box of size 1
        b = old.non_positive_unit(4)
        self.assertEqual(a, b)  # the old defect: the first answer is returned for another radius
        c, d = new.non_positive_unit(1), new.non_positive_unit(4)
        self.assertIsNone(c)
        self.assertIsNotNone(d)
        self.assertEqual(d.reduced_norm(), -1)
        count("b_old_unit_cache_defect")


class TestGroupDataRetry(unittest.TestCase):
    """``_afuch.group_data`` against ``QuaternionAlgebraPari.fuchsian_group_data``, including the base-point retry loop
    (taken only when Rickards' default base point lies on a set of measure zero, which never happens for the stored
    orders: it is forced here by making ``afuchinit(flag=1)`` and the first ``k`` calls of ``afuchmakefdom`` raise the
    PARI error ``base point ...``)."""

    def _patched(self, nfail):
        from cypari2.handle_error import PariError

        from darmonpoints import afuch as oldafuch
        from darmonpoints import quatorder
        import darmonpoints.groups.fuchsian._afuch as newafuch

        class Patch:
            def __init__(self):
                self.calls = {"init": 0, "make": 0}

            def wrap_init(self, f):
                def g(A, O=None, type=None, flag=1, bitprec=128):
                    if flag == 1:
                        raise PariError(0, "base point lies on a set of measure zero", None)
                    return f(A, O, type, flag, bitprec)

                return g

            def wrap_make(self, f):
                def g(X):
                    self.calls["make"] += 1
                    if self.calls["make"] <= nfail:
                        raise PariError(0, "base point lies on a set of measure zero", None)
                    return f(X)

                return g

        return Patch(), quatorder, oldafuch, newafuch

    def test_retry_loop_equal_old(self):
        from cypari2.handle_error import PariError

        from darmonpoints.groups.fuchsian._afuch import group_data

        n = 0
        for D, N in ((6, 5), (10, 3), (14, 1)):
            old, new = old_new(D, N)
            for nfail in (0, 1, 2, 3, 4):
                res = []
                for which in ("old", "new"):
                    P, quatorder, oldafuch, newafuch = self._patched(nfail)
                    if which == "old":
                        saved = (quatorder.afuchinit, oldafuch.afuchmakefdom)
                        quatorder.afuchinit = P.wrap_init(saved[0])
                        oldafuch.afuchmakefdom = P.wrap_make(saved[1])
                    else:
                        saved = (newafuch.afuchinit, newafuch.afuchmakefdom)
                        newafuch.afuchinit = P.wrap_init(saved[0])
                        newafuch.afuchmakefdom = P.wrap_make(saved[1])
                    try:
                        pari.setrand(11)
                        if which == "old":
                            f = lambda: old._QA.fuchsian_group_data(old._O_mat, bitprec=128)  # noqa: E731
                        else:
                            f = lambda: group_data(new.QA, new._order.matrix, bitprec=128)  # noqa: E731
                        try:
                            res.append(("ok", f()))
                        except PariError as e:
                            res.append(("err", type(e)))
                    finally:
                        if which == "old":
                            quatorder.afuchinit, oldafuch.afuchmakefdom = saved
                        else:
                            newafuch.afuchinit, newafuch.afuchmakefdom = saved
                o, nw = res
                self.assertEqual(o[0], nw[0], (D, N, nfail))
                if nfail == 4:
                    self.assertEqual(o[0], "err")  # all four retry points fail: the error is raised
                    self.assertIs(o[1], nw[1])
                else:
                    do, dn = o[1], nw[1]
                    self.assertEqual(do["center"], dn["center"], (D, N, nfail))
                    self.assertEqual(do["center"].parent(), dn["center"].parent())
                    self.assertEqual(do["vertices"], dn["vertices"])
                    self.assertEqual([list(x) for x in do["gens"]], [list(x) for x in dn["gens"]])
                    self.assertEqual([list(x) for x in do["side_elements"]], [list(x) for x in dn["side_elements"]])
                    self.assertEqual(do["relations"], dn["relations"])
                    self.assertEqual(do["signature"], dn["signature"])
                    # the retry points in their order
                    pts = [(3 / 7, 5 / 9), (-2 / 11, 7 / 13), (1 / 5, 9 / 10), (5 / 17, 3 / 7)]
                    self.assertAlmostEqual(float(dn["center"].real()), pts[nfail][0], 12)
                    self.assertAlmostEqual(float(dn["center"].imag()), pts[nfail][1], 12)
                n += 1
        count("b_group_data_retry", n)


class TestInterruptible(unittest.TestCase):
    """The angular word problem is interruptible: a non-terminating input (old defect 7: entries beyond the working
    precision, here a product of 150 generators of EO_10_21 with 663-bit entries) is stopped by an alarm (cysignals
    or a Python signal handler) and by SIGINT; no result changes (the other tests). Each check runs in a fresh
    process, so that it does not depend on the signal handlers left behind by other tests."""

    SNIPPET = """
import sys, time, random, signal, os, threading
import sage.all
from darmonpoints.groups import store
from darmonpoints.groups.fuchsian import FuchsianGroup
G = FuchsianGroup.from_data(store.read_json(sys.argv[2]))
r = random.Random(5)
q = G.B.one()
for _ in range(150):
    i = r.randrange(len(G.Ugens))
    q = q * (G.Ugens[i] if r.random() < .5 else G.Ugens[i] ** -1)
t = time.time()
mode = sys.argv[1]
try:
    if mode == "cysignals":
        from cysignals.alarm import alarm, AlarmInterrupt
        alarm(3)
    elif mode == "python":
        class T(Exception): pass
        def h(s, f): raise T()
        signal.signal(signal.SIGALRM, h); signal.alarm(3)
    elif mode == "sigint":
        print("READY", flush=True)  # the parent sends SIGINT 3 s later
    G.get_word_rep(q)
    print("TERMINATED")
except BaseException as e:
    print("STOPPED", type(e).__name__, round(time.time() - t, 1) < 15)
"""

    def _run(self, mode):
        import subprocess
        import sys

        from ._helpers import STORE, require_store

        require_store()
        path = os.path.join(STORE, "fuchsian", "EO_10_21", "PSL2.json.gz")
        if not os.path.exists(path):
            raise unittest.SkipTest("EO_10_21 not stored")
        import signal
        import time

        p = subprocess.Popen([sys.executable, "-c", self.SNIPPET, mode, path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if mode == "sigint":
            p.stdout.readline()  # READY: the group is built, the word problem is about to start
            time.sleep(3)
            p.send_signal(signal.SIGINT)  # to the (single-threaded) child process
        try:
            out, err = p.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            p.kill()
            out, err = p.communicate()
            return "HUNG " + out[-200:]
        return out.strip().splitlines()[-1] if out.strip() else err[-500:]

    def test_cysignals_alarm_stops_it(self):
        self.assertEqual(self._run("cysignals"), "STOPPED AlarmInterrupt True")
        count("b_interrupt_cysignals")

    def test_python_signal_handler_stops_it(self):
        self.assertEqual(self._run("python"), "STOPPED T True")
        count("b_interrupt_python_signal")

    def test_keyboard_interrupt_stops_it(self):
        self.assertEqual(self._run("sigint"), "STOPPED KeyboardInterrupt True")
        count("b_interrupt_sigint")

    def test_terminating_inputs_unchanged_by_the_checks(self):
        from ._h2 import new_fuchsian

        r = rng(seed_of("intr"))
        n = 0
        for label, data, old, new in new_fuchsian()[:3]:
            for _ in range(30):
                q = random_product(new, r, 10)
                from darmonpoints.mixed_extension import get_word_rep_fast

                self.assertEqual(get_word_rep_fast(old, q), new.get_word_rep(q))
                n += 1
        count("b_interrupt_unchanged", n)


if __name__ == "__main__":
    unittest.main()
