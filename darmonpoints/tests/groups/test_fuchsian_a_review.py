"""Tests added after the review of WP 2a2-i: ``mat_list`` crossing a vertex after a non-trivial prefix,
``word_prec``, ``get_embgquats_twisted`` for base points other than the default, the check of ``grouptype``, the
deferred export of the new object, and the element tests of 2a1 with the new group as the parent of the new elements.
"""
import copy
import unittest
from unittest import mock

import sage.all  # noqa: F401
from sage.all import ComplexField, Infinity, RealField, set_random_seed

import darmonpoints.groups.fuchsian as fmod
from darmonpoints.core.errors import PrecisionError, StoredGroupMismatch
from darmonpoints.groups import store
from darmonpoints.groups.hyperbolic import geodesic_circle

from . import test_element
from ._h2 import count, dump_counts, new_fuchsian, old_view, outcome, random_group_quaternion, rng, seed_of, with_timeout
from ._helpers import type_tree


def tearDownModule():
    dump_counts("test_fuchsian_a_review")


def vertex_geodesics(G, r, per_vertex):
    """(x1, x2): x1 in the domain near a vertex v, x2 past v on (nearly) the geodesic from x1 through v."""
    CC = ComplexField(100)
    for v in G.fundamental_domain():
        v = CC(v)
        for _ in range(per_vertex):
            x1 = v + CC(r.uniform(-1, 1), r.uniform(-1, 1)) * 10**-2 * v.imag() ** 2
            if x1.imag() <= 0 or not G.is_in_fundom(x1):
                continue
            c, r2 = geodesic_circle(x1, v, False)
            if r2 is Infinity:
                x2 = v + (v - x1)
            else:
                rad = r2.sqrt()
                a1, a0 = (x1 - c).arg(), (v - c).arg()
                th = RealField(100)(a0 + (a0 - a1) * r.uniform(0.5, 3))
                x2 = CC(c + rad * th.cos(), rad * th.sin())
            if x2.imag() <= 0:
                continue
            x2 = x2 + CC(r.choice([0, 0, 10**-9, -(10**-9), 10**-6, -(10**-6)]), 0)
            if x2.imag() > 0:
                yield x1, x2


class TestMatListPrefix(unittest.TestCase):
    def test_vertex_crossing_after_a_nontrivial_prefix(self):
        # translated vertex geodesics with check_fundom=True: the list starts with g != 1 and then crosses a vertex
        n = 0
        hits = 0
        for label, data, old, new in new_fuchsian():
            r = rng(seed_of("mlp" + label))
            emb = new.get_archimedean_embedding(100)
            for x1, x2 in vertex_geodesics(new, r, 8):
                h = random_group_quaternion(new, r, 4)
                if h in (1, -1):
                    continue
                y1, y2 = fmod.act_flt(emb(h), x1), fmod.act_flt(emb(h), x2)
                seed = r.randrange(10**6)
                set_random_seed(seed)
                o = with_timeout(20, old.mat_list, y1, y2, True)
                set_random_seed(seed)
                tr = {}
                nw = with_timeout(20, new.mat_list, y1, y2, True, _trace=tr)
                self.assertEqual(o[0], nw[0], (label, y1, y2, o, nw))
                if o[0] == "ok":
                    self.assertEqual(o[1], nw[1], (label, y1, y2))
                    if tr.get("vertex", 0) and nw[1][0] not in (1, -1):
                        hits += 1
                elif o[0] == "err":
                    self.assertTrue(issubclass(nw[1], o[1]))
                n += 1
        count("mat_list_prefix_inputs", n)
        count("mat_list_prefix_vertex_hits", hits)
        print("mat_list with prefix: %d inputs, %d vertex crossings after a non-trivial prefix" % (n, hits))
        self.assertGreater(hits, 5)


class TestWordPrecision(unittest.TestCase):
    def test_word_prec_is_used_by_the_word_problem(self):
        label, data, old, new = new_fuchsian()[7]
        G = fmod.FuchsianGroup.from_data(data, validate=False, word_prec=300)
        seen = {}
        real = fmod.word_rep_angular

        def spy(*args, **kwargs):
            seen["args"], seen["kwargs"] = args, kwargs
            return real(*args, **kwargs)

        delta = G.Ugens[0] * G.Ugens[1]
        with mock.patch.object(fmod, "word_rep_angular", spy):
            word = G.get_word_rep(delta)
        self.assertEqual(word, old.get_word_rep(delta))
        self.assertEqual(seen["kwargs"]["realprec"], 300)
        self.assertEqual(seen["kwargs"]["P"].prec(), 300)
        self.assertEqual(seen["args"][9], G.get_embgquats_twisted(ComplexField(300)(0, 0.9)))

    def test_word_prec_above_the_stored_precision_raises(self):
        label, data, old, new = new_fuchsian()[7]
        G = fmod.FuchsianGroup.from_data(data, validate=False, word_prec=1001)
        with self.assertRaises(PrecisionError):
            G.get_word_rep(G.Ugens[0])


class TestTwistedBasePoint(unittest.TestCase):
    def test_equal_old_for_other_base_points(self):
        n = 0
        for label, data, _, _ in new_fuchsian():
            # empty caches on both sides: the old @cached_method and the new cache must answer the same call sequence
            old = store.import_arithgroup(data)
            G = fmod.FuchsianGroup.from_data(data, validate=False)
            C800, C100 = ComplexField(800), ComplexField(100)
            # the default, other values, and C100(0, 1) == C800(0, 1) (one entry, by value, on both sides)
            for P in (C800(0, 1), None, C800(0.25, 1.5), C100(0, 1), None, C100(0.5, 1.25), C800(0.25, 1.5)):
                o, nw = old.get_embgquats_twisted(P), G.get_embgquats_twisted(P)
                self.assertEqual(o, nw, (label, P))
                self.assertEqual(
                    [x.parent() for t in o[1:] for x in t], [x.parent() for t in nw[1:] for x in t], (label, P)
                )
                self.assertEqual(type_tree(o), type_tree(nw))
                self.assertIs(G.get_embgquats_twisted(P), nw)
                n += 1
        count("twisted_base_points", n)


class TestGrouptype(unittest.TestCase):
    def test_unknown_grouptype_is_refused(self):
        label, data, old, new = new_fuchsian()[7]
        d = copy.deepcopy(data)
        d["grouptype"] = "BOGUS"
        self.assertEqual(outcome(store.import_arithgroup, d), ("err", AssertionError))
        for validate in (True, False):
            with self.assertRaises(StoredGroupMismatch):
                fmod.FuchsianGroup.from_data(d, validate=validate)
        for grouptype in ("SL2", "PSL2", "PGL2"):
            d["grouptype"] = grouptype
            self.assertEqual(fmod.FuchsianGroup.from_data(d, validate=False)._grouptype, grouptype)


class TestExportRoundTrip(unittest.TestCase):
    """WP 2a4 (replaces ``TestExportDeferred``): ``store.export_arithgroup`` takes the new layout-A object and gives the
    stored payload (the deferral of WP 2a2 is lifted)."""

    def test_store_export_takes_the_new_object(self):
        n = 0
        for label, data, old, new in new_fuchsian():
            exported = store.export_arithgroup(new)
            self.assertEqual(store.payload(exported), store.payload(data), label)
            self.assertEqual(store.payload(exported), store.payload(store.export_arithgroup(old)), label)
            n += 1
        count("export_round_trip_here", n)
        self.assertEqual(n, 11)


class TestElementsOnNewParent(test_element.TestStoredFuchsian):
    """The element tests of 2a1 on stored groups, unchanged: old elements on the OLD parent against new elements on the
    NEW parent (includes ``check=True`` and ``check_consistency``)."""

    def setUp(self):
        groups = [(label, data, old_view(new, old)) for label, data, old, new in new_fuchsian()]
        patcher = mock.patch.object(test_element, "stored_fuchsian", lambda: groups)
        patcher.start()
        self.addCleanup(patcher.stop)
