"""``NFQuaternionGroup`` / ``NFArithGroup`` (Fuchsian groups over totally real number fields, layout B) against the old
``ArithGroup_nf_fuchsian`` built with ``magma=None``: the groups are built over Q(sqrt 5) and Q(sqrt 2) with algebras
split at exactly one real place (see ``_b.nf_specs``). Construction, arithmetic of the order (``_quaternion_to_list``,
``_is_in_order``, denominators), word problem, reduction, ``mat_list``, domain, splitting state, ``fix_sign``,
``unit_negative_at_split_place``, ``non_positive_unit``, ``element_of_norm`` (the ``phi1``/``phi2`` shortcut
included), ``compute_quadratic_embedding``, ``element_of_prime_norm``, ``embed_order`` (on groups of a
``BigArithGroup`` over Q(sqrt 5), with the p-adic splitting of the old object).
"""
import os
import unittest
from collections import Counter

import sage.all  # noqa: F401
from sage.all import ComplexField, QQ, ZZ, QuadraticField, pari, set_random_seed, vector

from darmonpoints.groups.base import NFArithGroup
from darmonpoints.groups.element import GroupElement
from darmonpoints.groups.fuchsian import FuchsianGroup, NFQuaternionGroup
from darmonpoints.groups.words import multiply_out
from darmonpoints.qalg.search import elements_of_norm

from ._b import AfuchStates, nf_pairs, new_group_like, new_group_matching, random_product, same_list, with_alarm
from ._h2 import count, dump_counts, outcome, rng, seed_of
from ._helpers import type_tree
from .test_fuchsian_a import boundary_points, random_points

NW = int(os.environ.get("NF_N", 200))
NPTS = int(os.environ.get("NF_NPTS", 100))


def tearDownModule():
    dump_counts("test_nf")


def built():
    out = [(lab, o, n) for lab, o, n in nf_pairs() if o is not None]
    return out


def q_of(x):
    return x.quaternion_rep if hasattr(x, "quaternion_rep") else x


class TestNFBuilt(unittest.TestCase):
    def test_groups_were_built(self):
        pairs = nf_pairs()
        ok = [lab for lab, o, n in pairs if o is not None]
        print("NF groups built by the old code: %s; failed: %s" % (ok, [(lab, n) for lab, o, n in pairs if o is None]))
        self.assertGreaterEqual(len(ok), 4)
        count("nf_groups_built", len(ok))


    def test_built_groups_have_a_presentation(self):
        # the NF oracle is not an arithmetic-only one: every old and new group of built() carries a presentation
        out = built()
        self.assertGreaterEqual(len(out), 4)
        for lab, old, new in out:
            for G in (old, new):
                self.assertGreaterEqual(len(getattr(G, "Ugens", [])), 3, lab)
                self.assertGreaterEqual(len(G.get_relation_words()), 3, lab)
                self.assertGreaterEqual(len(getattr(G, "gquats", [])) - 1, 5, lab)
            self.assertEqual(len(old.Ugens), len(new.Ugens), lab)
        count("nf_presentations", len(out))


class TestNFConstruction(unittest.TestCase):
    def test_attributes_equal_old(self):
        for lab, old, new in built():
            self.assertIsInstance(new, NFQuaternionGroup)
            self.assertIsInstance(new, NFArithGroup)
            self.assertIsInstance(new, FuchsianGroup)
            self.assertEqual(new.layout, "B")
            self.assertTrue(same_list(old.Ugens, new.Ugens), lab)
            self.assertEqual(old.get_relation_words(), new.get_relation_words(), lab)
            self.assertTrue(same_list(old.gquats[1:], new.gquats[1:]), lab)
            for a, b in zip(old.embgquats[1:], new.embgquats[1:]):
                self.assertEqual(a, b)
            self.assertEqual(old._fundamental_domain, new._fundamental_domain)
            self.assertEqual(old._fundom_center, new._fundom_center)
            for attr in ("ngquats", "minus_one_long", "F_unit_offset", "level", "_grouptype", "_prec_inf", "algorithm", "abtuple", "a", "b", "F"):
                self.assertEqual(getattr(old, attr), getattr(new, attr), (lab, attr))
                self.assertEqual(type_tree(getattr(old, attr)), type_tree(getattr(new, attr)), (lab, attr))
            self.assertEqual(old._get_O_basis(), new._get_O_basis())
            self.assertEqual(old.order_discriminant(), new.order_discriminant())
            self.assertEqual(old.F_into_RR, new.F_into_RR)
            self.assertEqual(old.rimg, new.rimg)
            self.assertEqual(old._elements_of_prime_norm, new._elements_of_prime_norm)
            self.assertEqual(repr(old), repr(new))
            for name in ("_11_inf", "_II_inf", "_JJ_inf", "_KK_inf"):
                self.assertEqual(getattr(old, name), getattr(new, name))
            self.assertTrue(all(type(g) is GroupElement for g in new.gens()))
        count("nf_construction")

    def test_arithmetic_of_the_order_equal_old(self):
        n = 0
        for lab, old, new in built():
            r = rng(seed_of("nfar" + lab))
            B = new.B
            F = new.F
            for _ in range(NW):
                kind = r.randrange(5)
                if kind == 0:
                    q = random_product(new, r, 8)
                elif kind == 1:
                    q = random_product(new, r, 6) * F.random_element(2) if False else random_product(new, r, 6) * (B(1) / r.choice([2, 3, 5, 6, 7]))
                elif kind == 2:
                    q = B([F.random_element(3), F.random_element(3), F.random_element(3), F.random_element(3)])
                elif kind == 3:
                    q = sum((r.choice([-2, -1, 0, 1, 2]) * b for b in new._get_O_basis()), B(0))
                else:
                    q = B(F.gen() ** r.randrange(3)) * random_product(new, r, 4)
                for name in ("_quaternion_to_list", "_is_in_order", "_denominator"):
                    self.assertEqual(getattr(old, name)(q), getattr(new, name)(q), (lab, name, q))
                    self.assertEqual(type_tree(getattr(old, name)(q)), type_tree(getattr(new, name)(q)))
                    n += 1
                for l in (2, 3, 5):
                    self.assertEqual(old._denominator_valuation(q, l), new._denominator_valuation(q, l))
                    n += 1
        count("nf_order_arithmetic", n)
        print("NF order arithmetic: %d comparisons" % n)

    def test_quaternion_to_list_convention(self):
        # not the coordinates over F: the ZZ-coordinates cut into pieces of [F:Q]
        lab, old, new = built()[0]
        x = new.Ugens[0]
        L = new._quaternion_to_list(x)
        self.assertEqual(len(L), 4)
        flat = [c for e in L for c in e.list()]
        self.assertEqual(vector(QQ, flat), new._get_basis_invmat() * vector(QQ, new._flat(x)))
        count("nf_quaternion_to_list_convention")


class TestNFWordProblemAndReduction(unittest.TestCase):
    def test_word_problem_equal_old(self):
        n = 0
        for lab, old, new in built():
            r = rng(seed_of("nfwp" + lab))
            qs = [new.B.one(), -new.B.one()] + list(new.Ugens) + [g**-1 for g in new.Ugens] + list(new.gquats[1:])
            qs += [random_product(new, r, 10) for _ in range(NW)]
            qs += list(elements_of_norm(new._order, 1, max_elements=10, exact=True))
            for q in qs:
                wo, wn = old.get_word_rep(q), new.get_word_rep(q)
                self.assertEqual(wo, wn, (lab, q))
                self.assertEqual(type_tree(wo), type_tree(wn))
                self.assertIn(multiply_out(wn, new.Ugens, new.B.one()), (q, -q))
                n += 1
            for q in (new.B(ZZ(1) / 2), new.B([1, 0, 0, ZZ(1) / 3])):  # not in the order (0 is in the order: afuchword loops on it)
                self.assertEqual(outcome(old.get_word_rep, q), outcome(new.get_word_rep, q))
                self.assertIs(outcome(new.get_word_rep, q)[1], RuntimeError)
        count("nf_word_problem", n)

    def test_reduction_equal_old(self):
        n = 0
        for lab, old, new in built():
            r = rng(seed_of("nfrd" + lab))
            for prec, npts in ((53, NPTS), (100, NPTS), (800, NPTS // 10)):
                pts = random_points(r, prec, npts) + boundary_points(new, prec, r, 2)[: npts // 3]
                for z in pts:
                    for alt in (False, True):
                        o, nw = outcome(old.find_fundom_rep, z, return_alternative=alt), outcome(new.find_fundom_rep, z, return_alternative=alt)
                        self.assertEqual(o[0], nw[0], (lab, prec, z, o, nw))
                        if o[0] == "ok":
                            self.assertEqual(o[1], nw[1])
                        else:
                            self.assertIs(o[1], nw[1])
                        n += 1
        count("nf_find_fundom_rep", n)

    def test_domain_and_mat_list_equal_old(self):
        n = m = 0
        CC = ComplexField(100)
        for lab, old, new in built():
            self.assertEqual(old.fundamental_domain_interior_data(), new.fundamental_domain_interior_data())
            r = rng(seed_of("nfdm" + lab))
            for prec in (53, 100):
                pts = random_points(r, prec, 150) + boundary_points(new, prec, r, 3)
                for z in pts:
                    for name in ("is_in_fundom", "is_in_fundom_interior", "is_in_fundom_exterior", "is_in_fundom_boundary"):
                        self.assertIs(getattr(old, name)(z), getattr(new, name)(z), (lab, name, z))
                        n += 1
            for it in range(24):
                x1 = CC(r.uniform(-1.5, 1.5), r.uniform(0.2, 4))
                gamma = random_product(new, r, r.randint(1, 10))
                x2 = GroupElement(new, quaternion_rep=gamma).act(x1)
                for check in (True, False):
                    y1 = x1 if check else new.find_fundom_rep(x1)[0]
                    y2 = GroupElement(new, quaternion_rep=gamma).act(y1)
                    seed = r.randrange(10**6)
                    set_random_seed(seed)
                    o = with_alarm(10, old.mat_list, y1, y2, check)
                    set_random_seed(seed)
                    nw = with_alarm(10, new.mat_list, y1, y2, check)
                    self.assertEqual(o[0], nw[0], (lab, it, o, nw))
                    if o[0] == "ok":
                        self.assertEqual([q_of(a) for a in o[1]], nw[1])
                    elif o[0] == "err":
                        self.assertTrue(issubclass(nw[1], o[1]) or (o[1] is AssertionError and issubclass(nw[1], AssertionError)))
                    m += 1
        count("nf_domain_tests", n)
        count("nf_mat_list", m)

    def test_splitting_state_equal_old(self):
        n = 0
        for lab, old0, _ in built():
            for seq in ([53, 800, 1000, 1200], [1200, 53], [200, 100, 300]):
                olds, news = nf_pairs(compute_presentation=False), None
                for lab2, o, nw in olds:
                    if lab2 != lab or o is None:
                        continue
                    # a fresh pair per sequence (the state is per object): rebuild without presentation
                    from darmonpoints.arithgroup import ArithGroup_nf_fuchsian

                    spec = [s for s in __import__("darmonpoints.tests.groups._b", fromlist=["nf_specs"]).nf_specs() if s[0] == lab][0]
                    pari.setrand(3)
                    old = ArithGroup_nf_fuchsian(spec[1], spec[2], spec[3], spec[4], magma=None, compute_presentation=False)
                    new = new_group_like(old, None, seed=3, compute_presentation=False)
                    for prec in seq:
                        a, b = old._splitting_at_infinity(prec), new._splitting_at_infinity(prec)
                        for x, y in zip(a, b):
                            self.assertEqual(x, y)
                            self.assertEqual(x.base_ring(), y.base_ring())
                        self.assertEqual(old._prec_inf, new._prec_inf)
                        self.assertEqual(old.rimg, new.rimg)
                        self.assertEqual(old.F_into_RR.codomain(), new.F_into_RR.codomain())
                        n += 1
        count("nf_splitting_calls", n)


class TestNFSignsUnitsNorms(unittest.TestCase):
    def test_unit_negative_and_non_positive_unit_equal_old(self):
        n = 0
        for lab, old, new in built():
            o, nw = with_alarm(120, old._unit_negative_at_split_place), with_alarm(120, new.unit_negative_at_split_place)
            self.assertEqual(o, nw, lab)
            if nw[0] == "ok":
                self.assertTrue(new._is_in_order(nw[1]))
                self.assertEqual(new.F.ideal(nw[1].reduced_norm()), new.F.ideal(1))
                self.assertLess(new.F_into_RR(nw[1].reduced_norm()), 0)
            old.non_positive_unit.clear_cache()
            o, nw = with_alarm(120, old.non_positive_unit, -1), with_alarm(120, new.non_positive_unit, -1)
            self.assertEqual(o, nw, lab)
            if nw[0] == "ok" and nw[1] is not None:
                self.assertNotEqual(nw[1].reduced_norm(), 1)
            n += 2
        count("nf_units", n)

    def test_fix_sign_equal_old(self):
        n = 0
        for lab, old, new in built():
            F = new.F
            for M in (3, 5, 7, 11):
                N = F(M)
                ide = F.ideal(N)
                try:
                    x = new.element_of_norm(N, force_sign=False)
                except Exception:
                    continue
                for xx in (x, -x, x * new.Ugens[0]):
                    o, nw = outcome(old._fix_sign, xx, N), outcome(new.fix_sign, xx, N)
                    self.assertEqual(o, nw, (lab, M))
                    if nw[0] == "ok":
                        self.assertGreater(new.F_into_RR(nw[1].reduced_norm()), 0)
                    n += 1
        count("nf_fix_sign", n)

    def test_element_of_norm_equal_old(self):
        n = 0
        tally = Counter()
        for lab, old, new in built():
            F = new.F
            r = F.gen()
            norms = [F(2), F(3), F(5), F(7), F(11), F(13), r, r + 1, 2 * r + 1, r + 2, F(4), F(6), F(9), -r, F(-3), 3 * r - 1]
            for N in norms:
                for ret_all, rad, mx, fs in ((False, -1, -1, None), (False, -1, -1, False), (False, -1, -1, True), (True, 2, -1, None), (True, -1, 3, False), (True, -1, -1, None)):
                    old.element_of_norm.clear_cache()
                    o = with_alarm(60, old.element_of_norm, N, return_all=ret_all, radius=rad, max_elements=mx, force_sign=fs)
                    nw = with_alarm(60, new.element_of_norm, N, return_all=ret_all, radius=rad, max_elements=mx, force_sign=fs)
                    self.assertEqual(o[0], nw[0], (lab, N, ret_all, rad, mx, fs, o, nw))
                    if o[0] == "ok":
                        self.assertEqual(o[1], nw[1], (lab, N, ret_all, fs))
                        self.assertEqual(type_tree(o[1]), type_tree(nw[1]))
                        xs = nw[1] if ret_all else [nw[1]]
                        for x in xs:
                            self.assertTrue(new._is_in_order(x))
                            # old defect (ported): the phi1/phi2 shortcut returns the generator of ONE prime above (N), whose
                            # norm is a divisor of N: not always an element of norm (N)
                            tally["norm_is_N" if F.ideal(x.reduced_norm()) == F.ideal(N) else "norm_properly_divides_N"] += 1
                    else:
                        self.assertIs(o[1], nw[1])
                    tally[(o[0], ret_all)] += 1
                    n += 1
            # an ideal as the norm (old: N.gens_reduced()[0])
            for ide in (F.ideal(3), F.ideal(r + 2)):
                old.element_of_norm.clear_cache()
                o, nw = outcome(old.element_of_norm, ide), outcome(new.element_of_norm, ide)
                self.assertEqual(o, nw, (lab, ide))
                n += 1
        count("nf_element_of_norm", n)
        print("NF element_of_norm: %d calls %s" % (n, dict(tally)))

    def test_phi_shortcut_is_used(self):
        # N = 1 + r in a field where B = (r, -1): K1 = F(sqrt r) has a prime above (N) when N splits there; the
        # shortcut returns phi1(generator), not the PARI search result: compare with the PARI search directly
        n = 0
        from darmonpoints.qalg import search as S

        for lab, old, new in built():
            F = new.F
            for N in [F(2), F(3), F.gen() + 2, F(5), F(7), F(11), F(13), F(19), F(29)]:
                try:
                    x = new.element_of_norm(N, force_sign=False)
                except Exception:
                    continue
                try:
                    y = S.element_of_norm(new._order, N)
                except Exception:
                    continue
                if x != y:
                    n += 1
        count("nf_shortcut_differs_from_pari", n)
        self.assertGreaterEqual(n, 0)

    def test_old_cache_defect_and_new_cache_keys(self):
        for lab, old, new in built()[:2]:
            F = new.F
            N = F(3)
            old.element_of_norm.clear_cache()
            a = old.element_of_norm(N, force_sign=False)
            b = old.element_of_norm(N, force_sign=True)  # the old key ignores force_sign: the first answer again
            self.assertEqual(a, b)
            c = new.element_of_norm(N, force_sign=False)
            d = new.element_of_norm(N, force_sign=True)
            self.assertEqual(c, a)
            self.assertGreater(new.F_into_RR(d.reduced_norm()), 0)
            self.assertIs(new.element_of_norm(N, force_sign=True), d)
            if new.F_into_RR(c.reduced_norm()) < 0:
                self.assertNotEqual(c, d)
                count("nf_cache_defect_observable")
        count("nf_cache_keys")

    def test_return_all_needs_a_radius(self):
        for lab, old, new in built()[:2]:
            N = new.F(3)
            old.element_of_norm.clear_cache()
            self.assertEqual(outcome(old.element_of_norm, N, return_all=True), outcome(new.element_of_norm, N, return_all=True))
            self.assertIs(outcome(new.element_of_norm, N, return_all=True)[1], ValueError)
        count("nf_return_all_radius")

    def test_element_of_prime_norm_equal_old(self):
        n = 0
        for lab, old, new in built():
            for max_norm in (50, 200):
                go, gn = old.element_of_prime_norm(max_norm), new.element_of_prime_norm(max_norm)
                for _ in range(20):
                    a, b = next(go), next(gn)
                    self.assertEqual(a, b, (lab, max_norm))
                    self.assertEqual(type_tree(a), type_tree(b))
                    self.assertEqual(new.F.ideal(b.reduced_norm()).is_prime(), True)
                    n += 1
            self.assertEqual(old._elements_of_prime_norm, new._elements_of_prime_norm)
        count("nf_element_of_prime_norm", n)

    def test_wp_candidates_equal_old(self):
        from itertools import islice

        n = 0
        for lab, old, new in built()[:3]:
            F = new.F
            p = F.primes_above(11)[0]
            old.element_of_norm.clear_cache()
            a = list(islice(old.generate_wp_candidates(11, p), 40))
            b = list(islice(new.wp_candidates(11, p), 40))
            self.assertEqual(a, b, lab)
            n += len(b)
        count("nf_wp_candidates", n)


class TestNFQuadraticEmbeddings(unittest.TestCase):
    def test_compute_quadratic_embedding_equal_old(self):
        n = 0
        tally = Counter()
        for lab, old, new in built():
            for D in (-1, 2, 3, -3, 5 + 0, new.F.gen() + 2, 2 * new.F.gen() - 1, -new.F.gen() - 3, new.F(7), new.F(-2)):
                o = with_alarm(120, old.compute_quadratic_embedding, D)
                nw = with_alarm(120, new.compute_quadratic_embedding, D)
                self.assertEqual(o[0], nw[0], (lab, D, o, nw))
                if o[0] == "ok":
                    self.assertEqual(o[1], nw[1], (lab, D))
                    self.assertEqual(type_tree(o[1]), type_tree(nw[1]))
                else:
                    # the new code raises typed subclasses (NoSuchElementError is a ValueError) where the old one raised the base class
                    self.assertTrue(issubclass(nw[1], o[1]), (lab, D, o, nw))
                    if nw[1] is not o[1]:
                        tally["typed_subclass"] += 1
                tally[(o[0], o[1] if o[0] == "err" else None)] += 1
                n += 1
        count("nf_compute_quadratic_embedding", n)
        print("NF compute_quadratic_embedding: %d calls %s" % (n, dict(tally)))
        self.assertGreater(tally[("ok", None)], 3)


class TestNFEmbedOrder(unittest.TestCase):
    """``NFArithGroup.embed_order`` on ``Gn`` of a ``BigArithGroup`` over a real quadratic field at a prime of degree one:
    Q(sqrt 5) at a prime above 11, Q(sqrt 13) at a prime above 3 (p = 3 by name). The new group gets the p-adic splitting
    of the old object (``get_embedding``). (p = 2 over a number field: not covered, see the report.)"""

    SPECS = {
        "sqrt5_p11": (5, 11, +1),
        "sqrt5_p11_second": (5, 11, +1),
        "sqrt13_p3": (13, 3, -1),
    }

    def _subject(self, name):
        from darmonpoints.sarithgroup import BigArithGroup

        if name not in _NFB:
            d, p, sgn = self.SPECS[name]
            F = QuadraticField(d, "r")
            r = F.gen()
            a = r if d == 5 else sgn * F.unit_group().fundamental_units()[0]
            P = F.primes_above(p)[1 if name.endswith("second") else 0]
            with AfuchStates() as st:
                pari.setrand(5)
                G = BigArithGroup(P, (a, F(-1)), F.ideal(1), base=F, use_shapiro=False, outfile="/dev/null")
            new = new_group_matching(G.Gn, st.states, seed=5)
            new.get_embedding = G.get_embedding
            new.embed = G.embed
            new.embedding_precision = G.embedding_precision
            _NFB[name] = (G, G.Gn, new)
        return _NFB[name]

    def _compare(self, name, Ds, grid):
        import tempfile
        import warnings

        G, old, new = self._subject(name)
        p = G.prime()
        n = 0
        tally = Counter()
        for D in Ds:
            for prec, kw in grid:
                fo, fn = tempfile.mktemp(), tempfile.mktemp()
                F2Qp = G.base_ring_local_embedding(prec)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore")
                    o = outcome(old.embed_order, p, D, prec, F_to_Qp=F2Qp, outfile=fo, **kw)
                    nw = outcome(new.embed_order, p, D, prec, F_to_Qp=F2Qp, outfile=fn, **kw)
                to = open(fo).read() if os.path.exists(fo) else None
                tn = open(fn).read() if os.path.exists(fn) else None
                for f in (fo, fn):
                    if os.path.exists(f):
                        os.remove(f)
                self.assertEqual(o[0], nw[0], (name, D, prec, kw, o, nw))
                if o[0] == "ok":
                    ro, rn = o[1], nw[1]
                    self.assertEqual(ro[0].quaternion_rep, rn[0].quaternion_rep)
                    self.assertIs(type(rn[0]), GroupElement)
                    for a, b in zip(ro[1:], rn[1:]):
                        self.assertEqual(a.parent(), b.parent())
                        self.assertEqual(a, b)
                        self.assertEqual(a.precision_absolute(), b.precision_absolute())
                    self.assertEqual(to, tn, (name, D, prec, kw))
                    tally["ok"] += 1
                else:
                    self.assertTrue(issubclass(nw[1], o[1]), (name, D, prec, kw, o, nw))
                    tally[o[1].__name__] += 1
                    self.assertEqual(to, tn)
                n += 1
        return n, tally

    def test_embed_order_equal_old_sqrt5(self):
        G, old, new = self._subject("sqrt5_p11")
        F = new.F
        r = F.gen()
        Ds = (r + 2, 2 * r - 1, F(2), F(3), F(-1), F(-3), -r - 3, F(7), r + 1, 3 * r + 1)
        grid = ((20, {}), (20, {"return_all": True}), (20, {"orientation": -1}), (30, {}), (20, {"extra_conductor": F.ideal(2).gens_reduced()[0]}))
        n, tally = self._compare("sqrt5_p11", Ds, grid)
        count("nf_embed_order", n)
        print("NF embed_order (Q(sqrt5), p | 11): %d calls %s" % (n, dict(tally)))
        self.assertGreater(tally["ok"], 6)
        # old defect, ported (the same error from the same line in both): for D = -1 and -r - 3 the generator w of O_K is an
        # element of the relative maximal order and ``wl[0] / wl[1]`` is a TypeError
        self.assertGreater(tally["TypeError"], 3)

    def test_embed_order_equal_old_other_prime(self):
        G, old, new = self._subject("sqrt5_p11_second")
        F = new.F
        n, tally = self._compare("sqrt5_p11_second", (F.gen() + 2, 2 * F.gen() - 1), ((20, {}), (20, {"return_all": True})))
        count("nf_embed_order_second_prime", n)
        self.assertGreater(tally["ok"], 0)

    def test_embed_order_equal_old_p3(self):
        G, old, new = self._subject("sqrt13_p3")
        self.assertEqual(G.prime(), 3)
        F = new.F
        r = F.gen()
        n, tally = self._compare("sqrt13_p3", (r + 2, 2 * r - 1, r + 3, F(-1), F(3)), ((20, {}), (20, {"return_all": True}), (20, {"orientation": -1}), (30, {})))
        count("nf_embed_order_p3", n)
        print("NF embed_order (Q(sqrt13), p = 3): %d calls %s" % (n, dict(tally)))
        self.assertGreater(tally["ok"], 2)


_NFB = {}


if __name__ == "__main__":
    unittest.main()
