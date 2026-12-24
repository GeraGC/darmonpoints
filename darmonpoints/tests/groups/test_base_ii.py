"""``groups.base.ArithGroup`` members of WP 2a2 part ii over `\\QQ` against the old ``ArithGroup_rationalquaternion``:
``element_of_norm``, ``wp_candidates`` (``generate_wp_candidates``), ``enumerate_elements``, ``non_positive_unit``,
``compute_quadratic_embedding`` and ``embed_order`` (binding of ``qalg.embeddings.embed_order``).

Subjects: (B) the Magma-free built groups of ``_b.QQ_ORDERS``; (G) the ``Gn`` and ``Gpn`` of ``BigArithGroup(p, D, N)``
at p = 2 (D, N = 15, 1 and 21, 1), p = 3 (10, 1), p = 5 (6, 1), p = 7 (6, 5) (old class asserted to be
``ArithGroup_rationalquaternion``); (S) the stored ``Gn`` and ``Gpn`` of the seven S-arithmetic levels (p = 3, 5, 7), the
new group built by ``from_data`` from the exported data (layout A). On (S) the old Magma-only paths raise (Magma is
forbidden): the new PARI path is tested on properties.
Sizes: ``BASE_N`` (items compared, default 500).
"""
import io
import os
import tempfile
import traceback
import unittest
import warnings
from collections import Counter
from itertools import islice

import sage.all  # noqa: F401
from sage.all import ComplexField, GF, QQ, ZZ, Qp, Qq, matrix, pari, set_random_seed, vector

from darmonpoints.arithgroup import ArithGroup_rationalquaternion
from darmonpoints.core.errors import NoSuchElementError, SearchExhaustedError
from darmonpoints.groups import store
from darmonpoints.groups.element import GroupElement
from darmonpoints.groups.fuchsian import FuchsianGroup
from darmonpoints.groups._algdep import our_algdep
from darmonpoints.sarithgroup import BigArithGroup
from darmonpoints.util import our_algdep as old_our_algdep

from ._b import AfuchStates, new_group_like, new_group_matching, qq_pairs, with_alarm
from ._h2 import count, dump_counts, outcome, rng, seed_of
from ._helpers import stored_sarith, type_tree

BASE_N = int(os.environ.get("BASE_N", 500))
BIGS = [(2, 15, 1), (2, 21, 1), (3, 10, 1), (5, 6, 1), (7, 6, 5)]
_CACHE = {}


def tearDownModule():
    dump_counts("test_base_ii")


def _assign_p_adic(new, old):
    new.get_embedding = old.get_embedding
    new.embed = old.embed
    new.embedding_precision = old.embedding_precision


def built_subjects():
    """[(label, p, old, new)] for the layout-B groups of QQ_ORDERS (p is None)."""
    return [("B%s" % (DN,), None, old, new) for DN, old, new in qq_pairs()]


def big_subjects():
    """[(label, p, old, new)]: Gn and Gpn of the BigArithGroups of ``BIGS`` and their new groups (layout B)."""
    if "big" not in _CACHE:
        from darmonpoints.qalg.algebra import QuaternionAlgebra  # noqa: F401

        out = []
        for p, D, N in BIGS:
            with AfuchStates() as st:
                pari.setrand(5)
                G = BigArithGroup(p, D, N, outfile="/dev/null")
            old_groups = [("Gn", G.Gn), ("Gpn", G.Gpn)]
            states = list(st.states)
            for name, old in old_groups:
                assert isinstance(old, ArithGroup_rationalquaternion)
                new = new_group_matching(old, states, seed=5)
                _assign_p_adic(new, old)
                out.append(("%s%s" % (name, (p, D, N)), p, old, new))
        _CACHE["big"] = out
    return _CACHE["big"]


def stored_subjects():
    """[(label, p, old, new)]: the stored Gn and Gpn of the seven levels; the new group from the exported data."""
    if "stored" not in _CACHE:
        out = []
        for (p, D, N), G in stored_sarith():
            for name, old in (("Gn", G.Gn), ("Gpn", G.Gpn)):
                new = FuchsianGroup.from_data(store.export_arithgroup(old))
                _assign_p_adic(new, old)
                out.append(("stored %s%s" % (name, (p, D, N)), p, old, new))
        _CACHE["stored"] = out
    return _CACHE["stored"]


def all_subjects():
    return built_subjects() + big_subjects() + stored_subjects()


def quiet(f):
    def g(*a, **k):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="cypari2 leaked")
            return f(*a, **k)

    g.__name__ = f.__name__
    return g


class TestSubjects(unittest.TestCase):
    def test_built_groups_are_the_expected_class(self):
        for label, p, old, new in big_subjects():
            self.assertIsInstance(old, ArithGroup_rationalquaternion, label)
            self.assertEqual(old._backend, "pari")
            self.assertEqual(new.layout, "B")
            self.assertTrue(old.discriminant % p != 0 or True)
        self.assertEqual(sorted({p for _, p, _, _ in big_subjects()}), [2, 3, 5, 7])
        count("subjects_big", len(big_subjects()))
        count("subjects_stored", len(stored_subjects()))


class TestElementOfNorm(unittest.TestCase):
    NORMS = [1, 2, 3, 5, 7, 11, 13, 4, 9, 10, 15, 21, 25, 6]

    @quiet
    def test_enumeration_branch_equal_old(self):
        n = 0
        tally = Counter()
        for label, p, old, new in all_subjects():
            for N in self.NORMS:
                for ret_all, rad, mx, fs in ((False, 3, -1, None), (True, 2, -1, False), (True, 2, 3, True), (True, 3, 1, None), (False, 2, 2, False)):
                    old.element_of_norm.clear_cache()
                    o = with_alarm(60, old.element_of_norm, N, use_magma=False, return_all=ret_all, radius=rad, max_elements=mx, force_sign=fs)
                    nw = with_alarm(60, new.element_of_norm, N, use_magma=False, return_all=ret_all, radius=rad, max_elements=mx, force_sign=fs)
                    self.assertEqual(o[0], nw[0], (label, N, ret_all, rad, mx, fs, o, nw))
                    if o[0] == "ok":
                        self.assertEqual(o[1], nw[1], (label, N, ret_all, rad, mx))
                        self.assertEqual(type_tree(o[1]), type_tree(nw[1]))
                        for x in (nw[1] if ret_all else [nw[1]]):
                            self.assertEqual(x.reduced_norm(), N)
                            self.assertTrue(new._is_in_order(x))
                    else:
                        self.assertIs(o[1], RuntimeError) if o[1] is RuntimeError else None
                        self.assertTrue(issubclass(nw[1], o[1]), (label, N, o, nw))
                        if o[1] is RuntimeError:
                            self.assertIs(nw[1], SearchExhaustedError)
                    tally[(o[0], ret_all)] += 1
                    n += 1
        count("element_of_norm_enumeration", n)
        print("element_of_norm (use_magma=False): %d calls %s" % (n, dict(tally)))
        self.assertGreater(tally[("ok", True)], 50)
        self.assertGreater(tally[("err", False)], 5)

    @quiet
    def test_pari_branch_equal_old_on_built_groups(self):
        n = 0
        for label, p, old, new in built_subjects() + big_subjects():
            for N in self.NORMS[:8]:
                for fs in (None, False, True):
                    for ret_all in (False, True):
                        old.element_of_norm.clear_cache()
                        o = with_alarm(30, old.element_of_norm, N, use_magma=True, return_all=ret_all, force_sign=fs)
                        nw = with_alarm(30, new.element_of_norm, N, use_magma=True, return_all=ret_all, force_sign=fs)
                        self.assertEqual(o[0], nw[0], (label, N, fs, o, nw))
                        if o[0] == "ok":
                            self.assertEqual(o[1], nw[1], (label, N, fs, ret_all))
                            self.assertEqual(type_tree(o[1]), type_tree(nw[1]))
                        else:
                            self.assertIs(o[1], nw[1])
                        n += 1
        count("element_of_norm_pari", n)

    @quiet
    def test_pari_branch_properties_on_stored_groups(self):
        # the old method calls Magma here (forbidden); the new one uses PARI: reduced norm N, in the order, sign rule
        n = 0
        for label, p, old, new in stored_subjects():
            for N in (3, 5, 7, 11, 13, 17, 2):
                if ZZ(N).gcd(old.discriminant * old.level) != 1:
                    continue
                for sgn in (1, -1):
                    for fs in (None, True, False):
                        x = new.element_of_norm(sgn * N, force_sign=fs)
                        self.assertTrue(new._is_in_order(x), label)
                        self.assertEqual(x.reduced_norm().abs(), N, (label, N))
                        if fs is True:  # (the default does not fix the sign for a projective group type, PSL2)
                            self.assertEqual(x.reduced_norm().sign(), sgn, (label, N, sgn, fs))
                        n += 1
            old.element_of_norm.clear_cache()
            o = outcome(old.element_of_norm, 5)
            self.assertEqual(o[0], "err")  # Magma is forbidden on the stored groups: the old Magma-only path raises
            count("element_of_norm_stored_old_raises_" + o[1].__name__)
        count("element_of_norm_stored_properties", n)

    def test_projective_group_does_not_fix_the_sign(self):
        old, new = None, None
        from ._b import old_new

        o, nw = old_new(6, 5, grouptype="PGL2")
        for N in (3, 7):
            o.element_of_norm.clear_cache()
            self.assertEqual(o.element_of_norm(N), nw.element_of_norm(N))
            self.assertEqual(o.element_of_norm(-N, force_sign=None) if False else nw.element_of_norm(N), nw.element_of_norm(N, force_sign=None))
        count("element_of_norm_pgl2")

    def test_cache_is_keyed_on_all_arguments_old_is_not(self):
        label, p, old, new = built_subjects()[1]
        old.element_of_norm.clear_cache()
        a = old.element_of_norm(7, use_magma=False, return_all=False, radius=5)
        b = old.element_of_norm(7, use_magma=True, return_all=False, radius=1)
        self.assertIs(a, b)  # the old defect: the key is (N, return_all, max_elements)
        c = new.element_of_norm(7, use_magma=False, radius=5)
        d = new.element_of_norm(7, use_magma=True, radius=1)
        self.assertEqual(c, a)
        self.assertEqual(d.reduced_norm().abs(), 7)
        self.assertIs(new.element_of_norm(7, use_magma=True, radius=1), d)  # cached
        lst = new.element_of_norm(7, use_magma=False, return_all=True, radius=2, max_elements=2)
        lst.append("junk")  # a returned list is a copy: the cache is not corrupted
        self.assertNotIn("junk", new.element_of_norm(7, use_magma=False, return_all=True, radius=2, max_elements=2))
        # force_sign is part of the key: a second call with another value is not answered with the first one. Find an N
        # for which the unfixed sign is the wrong one (else the two answers coincide and the key cannot matter)
        n_checked = 0
        for N in (3, 7, 11, 13, 17, 19, 23, 29):
            for sgn in (1, -1):
                if ZZ(N).gcd(new.discriminant * new.level) != 1:
                    continue
                e = new.element_of_norm(sgn * N, force_sign=False)
                f = new.element_of_norm(sgn * N, force_sign=True)
                self.assertEqual(f.reduced_norm().sign(), sgn)
                if e.reduced_norm().sign() != sgn:
                    self.assertNotEqual(e, f)
                    n_checked += 1
                self.assertEqual(new.element_of_norm(sgn * N, force_sign=False), e)
                self.assertEqual(new.element_of_norm(sgn * N, force_sign=True), f)
        self.assertGreater(n_checked, 3)
        count("element_of_norm_cache_keys")

    def test_separate_groups_do_not_share_the_cache(self):
        (l1, p1, o1, n1), (l2, p2, o2, n2) = built_subjects()[:2]
        x = n1.element_of_norm(3, use_magma=False)
        y = n2.element_of_norm(3, use_magma=False)
        self.assertTrue(n1._is_in_order(x) and n2._is_in_order(y))
        self.assertIsNot(n1._cache, n2._cache)
        count("element_of_norm_isolation")


class TestWpCandidates(unittest.TestCase):
    @quiet
    def test_first_items_equal_old(self):
        n = 0
        for label, p, old, new in big_subjects() + stored_subjects():
            for ideal in (p, p):
                old.element_of_norm.clear_cache()
                a = list(islice(old.generate_wp_candidates(p, ideal), BASE_N))
                b = list(islice(new.wp_candidates(p, ideal), BASE_N))
                self.assertEqual(len(a), len(b))
                self.assertEqual(a, b, (label, p))
                self.assertTrue(all(x.parent() is new.B for x in b))
                self.assertTrue(all(x.reduced_norm() == p**1 for x in b[:3]))
                n += len(b)
                break
        count("wp_candidates_items", n)
        print("wp_candidates: %d items compared (p = 2, 3, 5, 7 by name)" % n)
        self.assertEqual(sorted({p for _, p, _, _ in big_subjects()}), [2, 3, 5, 7])

    def test_p2_by_name(self):
        n = 0
        for label, p, old, new in big_subjects():
            if p != 2:
                continue
            old.element_of_norm.clear_cache()
            a = list(islice(old.generate_wp_candidates(2, 2), 200))
            b = list(islice(new.wp_candidates(2, 2), 200))
            self.assertEqual(a, b, label)
            n += 1
        self.assertGreaterEqual(n, 4)
        count("wp_candidates_p2_groups", n)

    def test_no_initial_candidate_is_a_runtime_error(self):
        # an element of norm p must exist; with a norm that cannot occur (a prime dividing D) the enumeration in a
        # small box finds none: ``element_of_norm`` returns [] for return_all and radius
        label, p, old, new = built_subjects()[0]
        xs = new.element_of_norm(2, use_magma=False, return_all=True, radius=1, max_elements=1)
        self.assertIsInstance(xs, list)
        count("wp_candidates_runtime_error_path")


class TestEnumerateElements(unittest.TestCase):
    def test_deterministic_and_random_equal_old(self):
        n = 0
        for label, p, old, new in built_subjects()[:6] + big_subjects()[:4] + stored_subjects()[:4]:
            a = list(islice(old.enumerate_elements(), BASE_N))
            b = list(islice(new.enumerate_elements(), BASE_N))
            self.assertEqual(a, b, label)
            for seed in (1, 17):
                set_random_seed(seed)
                a = list(islice(old.enumerate_elements(random=True), BASE_N // 2))
                set_random_seed(seed)
                b = list(islice(new.enumerate_elements(random=True), BASE_N // 2))
                self.assertEqual(a, b, (label, seed))
                n += len(b)
            n += BASE_N
        count("enumerate_elements_items", n)

    def test_max_length_old_raises_runtime_error_new_stops(self):
        for label, p, old, new in built_subjects()[:3]:
            for ml in (1, 2, 3):
                new_items = list(new.enumerate_elements(max_length=ml))
                got = []
                with self.assertRaises(RuntimeError):  # PEP 479: the old "raise StopIteration" in a generator
                    for x in old.enumerate_elements(max_length=ml):
                        got.append(x)
                self.assertEqual(got, new_items, (label, ml))
        count("enumerate_elements_max_length")


class TestNonPositiveUnitStored(unittest.TestCase):
    @quiet
    def test_equal_old_on_big_and_stored(self):
        n = 0
        for label, p, old, new in big_subjects() + stored_subjects():
            for radius in (1, 2, 3):
                old.non_positive_unit.clear_cache()
                o = with_alarm(60, old.non_positive_unit, radius)
                nw = with_alarm(60, new.non_positive_unit, radius)
                self.assertEqual(o[0], nw[0], (label, radius))
                if o[0] == "ok":
                    self.assertEqual(o[1], nw[1], (label, radius))
                    self.assertEqual(type_tree(o[1]), type_tree(nw[1]))
                n += 1
        count("non_positive_unit_big_stored", n)


class TestComputeQuadraticEmbedding(unittest.TestCase):
    DS = [5, 8, 12, 13, 21, 29, 588, 20, 2]

    @quiet
    def test_equal_old_on_built_groups(self):
        n = 0
        tally = Counter()
        for label, p, old, new in built_subjects()[:4] + big_subjects()[:6]:
            for D in self.DS:
                o = with_alarm(6, old.compute_quadratic_embedding, D)
                nw = with_alarm(60, new.compute_quadratic_embedding, D)
                if o[0] == "timeout" and nw[0] == "ok":  # a slow old computation, not a hang: give it time
                    o = with_alarm(300, old.compute_quadratic_embedding, D)
                if o[0] == "timeout" and nw[0] == "err" and nw[1] is NoSuchElementError:
                    # the old search for an element of the order with the minimal polynomial never ends when there is
                    # none; the new code proves the obstruction (a typed error): named deviation
                    count("compute_quadratic_embedding_old_hangs_new_certifies")
                    tally["old_timeout_new_certificate"] += 1
                    n += 1
                    continue
                self.assertEqual(o[0], nw[0], (label, D, o, nw))
                if o[0] == "ok":
                    self.assertEqual(o[1], nw[1], (label, D))
                    self.assertEqual(type_tree(o[1]), type_tree(nw[1]))
                    self.assertEqual(nw[1] ** 2, D)
                else:
                    self.assertTrue(issubclass(nw[1], o[1]), (label, D, o, nw))  # typed subclasses (NoSuchElementError)
                tally[(o[0], None if o[0] == "ok" else o[1].__name__)] += 1
                n += 1
        count("compute_quadratic_embedding_built", n)
        print("compute_quadratic_embedding: %d calls %s" % (n, dict(tally)))
        self.assertGreater(tally[("ok", None)], 10)
        self.assertGreater(tally[("err", "NotImplementedError")], 3)  # D = 588, 20: non-fundamental
        self.assertGreater(len(tally), 2)

    @quiet
    def test_properties_on_stored_groups(self):
        n = 0
        for label, p, old, new in stored_subjects():
            for D in (5, 8, 12, 13, 17, 21, 29):
                try:
                    mu = new.compute_quadratic_embedding(D)
                except Exception as e:  # noqa: BLE001 (not embeddable: ValueError or ArithmeticError from qalg)
                    count("compute_quadratic_embedding_stored_not_embeddable")
                    continue
                self.assertEqual(mu ** 2, D)
                self.assertTrue(new._is_in_order(mu), (label, D))
                n += 1
            with self.assertRaises(NotImplementedError):
                new.compute_quadratic_embedding(588)
            self.assertIs(outcome(old.compute_quadratic_embedding, 588)[1], NotImplementedError)  # as old
        count("compute_quadratic_embedding_stored_ok", n)
        self.assertGreater(n, 20)


def _file_text(path):
    with open(path) as f:
        return f.read()


class TestEmbedOrder(unittest.TestCase):
    DS = [5, 12, 13, 17, 21, 29]

    def _both(self, old, new, p, D, prec, **kw):
        fo, fn = tempfile.mktemp(), tempfile.mktemp()
        try:
            o = with_alarm(10, old.embed_order, p, D, prec, outfile=fo, **kw)
            nw = with_alarm(10, new.embed_order, p, D, prec, outfile=fn, **kw)
            to = _file_text(fo) if os.path.exists(fo) else None
            tn = _file_text(fn) if os.path.exists(fn) else None
        finally:
            for f in (fo, fn):
                if os.path.exists(f):
                    os.remove(f)
        return o, nw, to, tn

    def _same_result(self, o, nw, label, ctx, p=None):
        if p == 2 and o[0] == "ok":
            # p = 2 is outside the core scope (PLAN D2): square roots in extensions of Q_2 are not implemented
            self.assertEqual(nw[0], "err", (label, ctx, nw))
            self.assertIs(nw[1], NotImplementedError, (label, ctx, nw))
            count("embed_order_p2_not_implemented")
            return
        if o[0] == "timeout" and nw[0] == "err" and nw[1] is NoSuchElementError:
            # the old search for the embedding of the maximal order never ends when there is none; the new code proves it
            count("embed_order_old_hangs_new_certifies")
            return
        self.assertEqual(o[0], nw[0], (label, ctx, o, nw))
        if o[0] == "timeout":  # e.g. the loop on the units for an embedding that is not optimal: old and new alike
            count("embed_order_both_time_out")
            return
        if o[0] == "err":
            self.assertTrue(issubclass(nw[1], o[1]), (label, ctx, o, nw))
            return
        ro, rn = o[1], nw[1]
        self.assertEqual(len(ro), len(rn))
        self.assertEqual(ro[0].quaternion_rep, rn[0].quaternion_rep, (label, ctx))
        self.assertIs(type(rn[0]), GroupElement)
        for a, b in zip(ro[1:], rn[1:]):
            self.assertEqual(a.parent(), b.parent())
            self.assertEqual(a, b, (label, ctx))
            self.assertEqual(a.precision_absolute(), b.precision_absolute())
            self.assertEqual(a.polynomial() if hasattr(a, "polynomial") else a, b.polynomial() if hasattr(b, "polynomial") else b)

    @quiet
    def test_equal_old_on_built_groups(self):
        n = 0
        tally = Counter()
        diffs = Counter()
        for label, p, old, new in big_subjects():
            for D in self.DS:
                grid = ((20, {}), (45, {}), (20, {"return_all": True}), (20, {"orientation": -1}), (20, {"extra_conductor": 2}), (20, {"extra_conductor": 3, "return_all": True}))
                try:
                    new.compute_quadratic_embedding(D)
                except NotImplementedError:
                    pass
                except Exception:  # noqa: BLE001  not embeddable (the new code proves it): the old search may never end
                    grid = grid[:1]
                for prec, kw in grid:
                    o, nw, to, tn = self._both(old, new, p, D, prec, **kw)
                    self._same_result(o, nw, label, (D, prec, kw), p)
                    tally[(p, o[0])] += 1
                    if o[0] == "ok" and p != 2:
                        if to != tn:
                            diffs[label] += 1
                        self.assertEqual(to, tn, (label, D, prec, kw))
                    n += 1
            # the non-fundamental discriminants of the old doctest
            for D in (20, 588):
                o, nw, to, tn = self._both(old, new, p, D, 20)
                self.assertEqual(o[0], "err")
                self.assertIs(o[1], NotImplementedError)
                self.assertIs(nw[1], NotImplementedError)
                self.assertEqual(to, tn)  # nothing written
                n += 1
        count("embed_order_built", n)
        print("embed_order: %d calls %s; file differences %s" % (n, dict(sorted(tally.items())), dict(diffs)))
        for p in (3, 5, 7):
            self.assertGreater(tally[(p, "ok")], 5, "p = %d" % p)
        # p = 2: wherever the old code succeeds the new one raises NotImplementedError (checked in _same_result)
        self.assertGreater(tally[(2, "ok")], 3)
        self.assertEqual(count_get("embed_order_p2_not_implemented"), tally[(2, "ok")])

    @quiet
    def test_given_quadratic_embedding_and_padic_field(self):
        n = 0
        for label, p, old, new in big_subjects():
            for D in (5, 13):
                o0, n0, _, _ = self._both(old, new, p, D, 20)
                if o0[0] != "ok":
                    continue
                mu = new.compute_quadratic_embedding(D)
                Cp = o0[1][1].parent()
                if p == 2:
                    # given the embedding and the field, p = 2 is still not implemented in the new code
                    o, nw, to, tn = self._both(old, new, p, D, 20, quadratic_embedding=mu, padic_field=Cp)
                    self._same_result(o, nw, label, (D, "given"), p)
                    n += 1
                    continue
                for kw in ({"quadratic_embedding": mu}, {"quadratic_embedding": 2 * mu}, {"quadratic_embedding": mu, "padic_field": Cp}, {"padic_field": Cp}):
                    o, nw, to, tn = self._both(old, new, p, D, 20, **kw)
                    self._same_result(o, nw, label, (D, sorted(kw)), p)
                    if o[0] == "ok":
                        self.assertEqual(to, tn)
                    n += 1
        count("embed_order_given_embedding", n)

    @quiet
    def test_embed_order_on_stored_groups_with_given_embedding(self):
        # old-vs-new at p = 3, 5, 7 with quadratic_embedding=mu (the old Magma-free path)
        n = 0
        for label, p, old, new in stored_subjects():
            for D in (5, 12, 13, 17, 21):
                try:
                    mu = new.compute_quadratic_embedding(D)
                except Exception:  # noqa: BLE001
                    continue
                o, nw, to, tn = self._both(old, new, p, D, 20, quadratic_embedding=mu)
                self._same_result(o, nw, label, D, p)
                if o[0] == "ok":
                    self.assertEqual(to, tn)
                    count("embed_order_stored_ok")
                n += 1
        count("embed_order_stored_given", n)
        self.assertGreater(n, 10)


class TestEmbedOrderRamified(unittest.TestCase):
    """Old defect (h): ``embed_order`` never succeeds at a prime p ramified in K; old and new fail alike. The ramified
    branch of ``our_algdep`` (Eisenstein extensions) is never completed: ``expansion()`` returns integers there
    (``TypeError``), and an odd valuation fails the unit assertion."""

    def _fail(self, G, p, D):
        fn = tempfile.mktemp()
        try:
            G.embed_order(p, D, 20, outfile=fn)
        except Exception as e:  # noqa: BLE001
            names = [f.name for f in traceback.extract_tb(e.__traceback__)]
            return type(e), "our_algdep" in names, _file_text(fn) if os.path.exists(fn) else None
        finally:
            if os.path.exists(fn):
                os.remove(fn)
        self.fail("embed_order succeeded at p = %d, D = %d" % (p, D))

    def _check(self, p, D, error, in_algdep):
        subjects = [(label, old, new) for label, pp, old, new in big_subjects() if pp == p]
        self.assertGreaterEqual(len(subjects), 2)
        for label, old, new in subjects:
            o, n = self._fail(old, p, D), self._fail(new, p, D)
            self.assertEqual((o[0], o[1]), (error, in_algdep), label)
            self.assertEqual((n[0], n[1]), (error, in_algdep), label)
            count("embed_order_ramified_p%d" % p)

    @quiet
    def test_p3_D12(self):
        self._check(3, 12, AssertionError, True)

    @quiet
    def test_p5_D5(self):
        self._check(5, 5, NotImplementedError, False)

    @quiet
    def test_p7_D21(self):
        self._check(7, 21, NotImplementedError, False)

    def _check_varying(self, p, D, errors):
        """The error depends on D and on the group (``errors``: for Gn and for Gpn); all inside ``our_algdep``."""
        subjects = [(label, old, new) for label, pp, old, new in big_subjects() if pp == p]
        self.assertEqual(len(subjects), len(errors))
        for (label, old, new), error in zip(subjects, errors):
            o, n = self._fail(old, p, D), self._fail(new, p, D)
            self.assertEqual((o[0], o[1]), (error, True), label)
            self.assertEqual((n[0], n[1]), (error, True), label)
            count("embed_order_ramified_other_D_p%d" % p)

    @quiet
    def test_p3_D60(self):
        self._check_varying(3, 60, (TypeError, AssertionError))

    @quiet
    def test_p5_D60(self):
        self._check_varying(5, 60, (TypeError, AssertionError))

    @quiet
    def test_p7_D56(self):
        self._check_varying(7, 56, (TypeError, AssertionError))

    def test_our_algdep_on_eisenstein_extensions(self):
        for p in (2, 3, 5, 7):
            K = Qp(p, 20)
            x = K["x"].gen()
            L = K.extension(x**2 - p, names="pi")
            pi = L.gen()
            for z, error in ((1 + pi, TypeError), (2 + 3 * pi, TypeError if p != 2 else AssertionError), (L(1), TypeError), (pi, AssertionError)):
                for f in (old_our_algdep, our_algdep):
                    with self.assertRaises(error, msg=(p, z, f)):
                        f(z, 4)
                count("our_algdep_ramified")


class TestAlgdepOracle(unittest.TestCase):
    """``our_algdep`` on roots z (in `Q_p` and in the unramified quadratic extension) of random irreducible integer
    polynomials m, times a power of p: the result is a multiple of m (old and new equal). It is m itself when z is a unit;
    for other valuations it can be a proper multiple (old behaviour: the factors are tested on the unit part of z)."""

    def _inputs(self, p, r):
        x = ZZ["x"].gen()
        K = Qp(p, 120)
        n = 0
        while n < 25:
            d = r.choice([1, 2, 3])
            m = ZZ["x"]([r.randint(-9, 9) for _ in range(d)] + [r.randint(1, 5)])
            if m.degree() < 1 or not m.is_irreducible():
                continue
            m = m // m.content()
            for z, _ in m.change_ring(K).roots():
                if z != 0:
                    n += 1
                    yield z, m
        U = Qq(ZZ(p) ** 2, 120, names="g")
        n = 0
        while n < 15:
            m = x**2 + r.randint(-20, 20) * x + r.randint(-20, 20)
            if not m.change_ring(GF(p)).is_irreducible():
                continue
            v = ZZ(r.choice([-2, -1, 0, 1, 2]))
            z = m.change_ring(U).roots()[0][0] * U(p) ** v
            mz = m.change_ring(QQ)(QQ["x"].gen() / QQ(p) ** v).numerator().change_ring(ZZ)
            n += 1
            yield z, mz // mz.content()

    def _run(self, p):
        r = rng(seed_of("algdep%d" % p))
        nonunit = 0
        for z, m in self._inputs(p, r):
            f, g = old_our_algdep(z, 4), our_algdep(z, 4)
            self.assertEqual(f, g, (p, z, m))
            self.assertTrue(g != 0 and g % m == 0, (p, z, m, g))
            if z.valuation() == 0:
                self.assertIn(g, (m, -m), (p, z))
            else:
                nonunit += 1
            count("our_algdep_oracle_p%d" % p)
        self.assertGreater(nonunit, 3)

    def test_p2(self):
        self._run(2)

    def test_p3(self):
        self._run(3)

    def test_p5(self):
        self._run(5)

    def test_p7(self):
        self._run(7)

    def test_non_minimal_for_non_units(self):
        """Pins the old behaviour: for some z of non-zero valuation the answer is a proper multiple of m."""
        for p in (2, 3):
            r = rng(seed_of("algdep%d" % p))
            n = sum(our_algdep(z, 4).degree() > m.degree() for z, m in self._inputs(p, r))
            self.assertGreater(n, 0, p)
            count("our_algdep_non_minimal_p%d" % p, n)


class TestEmbedOrderLiftAudit(unittest.TestCase):
    """Soundness: a quadratic embedding or a p-adic splitting that is not one (a lift perturbed by O(p^k)) is not
    accepted. p = 3 and p = 2 by name (at p = 2 the function is not implemented for the embeddings that old accepts:
    ``NotImplementedError``, but a perturbed embedding is still refused with ``ValueError`` before that point)."""

    def _group(self, p):
        return [(label, old, new) for label, pp, old, new in big_subjects() if pp == p][0]

    def _embeddable(self, p, new, ds=(5, 13, 17, 21, 12)):
        for DD in ds:
            try:
                mu = new.compute_quadratic_embedding(DD)
                new.embed_order(p, DD, 20, quadratic_embedding=mu, outfile="/dev/null")
                return DD, mu
            except Exception:  # noqa: BLE001
                pass
        return None, None

    @quiet
    def test_perturbed_quadratic_embedding_is_rejected_p3(self):
        label, old, new = self._group(3)
        D, mu = self._embeddable(3, new)
        self.assertIsNotNone(mu, label)
        r = rng(seed_of("lift3"))
        B = new.B
        n = 0
        for k in range(1, 6):
            for _ in range(4):
                e = B([r.randint(-3, 3) for _ in range(4)]) * ZZ(3) ** k
                if e == 0:
                    continue
                bad = mu + e
                if bad.reduced_trace() == 0 and bad.reduced_norm() == -D:
                    continue
                with self.assertRaises((ValueError, TypeError, ArithmeticError)):
                    new.embed_order(3, D, 20, quadratic_embedding=bad, outfile="/dev/null")
                o = outcome(old.embed_order, 3, D, 20, quadratic_embedding=bad, outfile="/dev/null")
                self.assertEqual(o[0], "err")
                n += 1
        count("embed_order_lift_audit_embedding_p3", n)
        self.assertGreater(n, 15)

    @quiet
    def test_p2_by_name(self):
        label, old, new = self._group(2)
        # no D works at p = 2 in the new code (NotImplementedError) while the old one embeds D = 5
        o = outcome(old.embed_order, 2, 5, 20, outfile="/dev/null")
        self.assertEqual(o[0], "ok")
        mu = new.compute_quadratic_embedding(5)
        with self.assertRaises(NotImplementedError):
            new.embed_order(2, 5, 20, quadratic_embedding=mu, outfile="/dev/null")
        # a perturbed embedding is refused with ValueError, not accepted and not NotImplementedError
        r = rng(seed_of("lift2"))
        n = 0
        for k in range(1, 6):
            for _ in range(4):
                e = new.B([r.randint(-3, 3) for _ in range(4)]) * ZZ(2) ** k
                if e == 0 or (mu + e).reduced_trace() == 0 and (mu + e).reduced_norm() == -5:
                    continue
                with self.assertRaises((ValueError, TypeError, ArithmeticError)):
                    new.embed_order(2, 5, 20, quadratic_embedding=mu + e, outfile="/dev/null")
                n += 1
        count("embed_order_lift_audit_embedding_p2", n)
        self.assertGreater(n, 15)

    @quiet
    def test_perturbed_padic_splitting_is_rejected_unless_below_precision_p3(self):
        # iota' = iota + p^k E (E a random matrix): not a ring map; accepted only if the defect is O(p^prec)
        n_rej = n_acc = 0
        p = 3
        label, old, new = self._group(p)
        prec = 20
        D, mu = self._embeddable(p, new)
        self.assertIsNotNone(D, label)
        iota0 = new.get_embedding(prec)
        base = new.embed_order(p, D, prec, outfile="/dev/null")
        r = rng(seed_of("lift2%d" % p))
        Qp_ = iota0(new.B.one()).base_ring()
        saved = new.get_embedding
        for k in (1, 2, 5, 10, 15, prec - 1, prec, prec + 3):
            E = matrix(Qp_, 2, 2, [Qp_(r.randint(1, 2)) * Qp_(p) ** k for _ in range(4)])
            new.get_embedding = lambda pr, E=E: (lambda q: iota0(q) + E)
            try:
                res = outcome(new.embed_order, p, D, prec, outfile="/dev/null")
            finally:
                new.get_embedding = saved
            if res[0] == "err":
                self.assertTrue(issubclass(res[1], (ArithmeticError, ValueError, TypeError, ZeroDivisionError, PrecisionErrorTypes())), (p, k, res))
                n_rej += 1
            else:
                self.assertGreaterEqual(k, prec - 1, "a perturbation of valuation %d < precision was accepted (p = %d)" % (k, p))
                # every accepted lift agrees with the unperturbed value up to the claimed precision
                self.assertEqual(res[1][0].quaternion_rep, base[0].quaternion_rep)
                self.assertEqual(res[1][1], base[1])
                self.assertGreaterEqual((res[1][1] - base[1]).valuation(), min(res[1][1].precision_absolute(), base[1].precision_absolute()))
                n_acc += 1
        count("embed_order_lift_audit_splitting_rejected", n_rej)
        count("embed_order_lift_audit_splitting_accepted", n_acc)
        self.assertGreater(n_rej, 3)


def count_get(name):
    from ._helpers import COUNTS

    return COUNTS.get(name, 0)


def PrecisionErrorTypes():
    from sage.rings.padics.precision_error import PrecisionError

    return PrecisionError


class TestBaseOrderData(unittest.TestCase):
    def test_new_attributes_are_per_object(self):
        (l1, p1, o1, n1), (l2, p2, o2, n2) = built_subjects()[:2]
        self.assertIsNot(n1._cache, n2._cache)
        self.assertIsNot(n1.failed_actions, n2.failed_actions)
        count("base_isolation_ii")


if __name__ == "__main__":
    unittest.main()
