"""WP 2a4 (a): the new classes reached through the store (opt-in): ``import_arithgroup(group_class="new")``,
``FuchsianGroup.from_store``, ``export_arithgroup`` of a new group, ``Store.load_fuchsian`` and ``Store.load_parts``.

Oracle: the OLD group rebuilt by ``import_arithgroup(data)`` from the same file (all 11 files of ``arith_groups_v2/fuchsian``,
the schema-1 Fuchsian files of ``arith_groups``, and ``Gn`` / ``Gpn`` of the 7 S-arithmetic levels, which load the same
Fuchsian files: they add the splitting / level coverage, not 14 further groups) and the recorded ``checks``.
"""
import copy
import glob
import gzip
import json
import os
import random
import shutil
import tempfile
import unittest
from unittest import mock

import sage.all  # noqa: F401
from sage.all import QQ, ZZ

from darmonpoints.arithgroup import ArithGroup_rationalquaternion
from darmonpoints.core.errors import StoredGroupMismatch
from darmonpoints.groups import schema, store
from darmonpoints.groups.fuchsian import FuchsianGroup, NFQuaternionGroup
from darmonpoints.groups.schema import FuchsianRecord, SArithRecord, read_record
from darmonpoints.groups.words import multiply_out
from darmonpoints.mixed_extension import get_word_rep_fast

from ._h2 import count, dump_counts, new_fuchsian, rng, seed_of
from ._helpers import DATASETS, SARITH_LEVELS, STORE, fuchsian_paths, require_store, stored_fuchsian, stored_sarith, type_tree
from .test_schema import tampers

NRANDOM = int(os.environ.get("SW_N", 200))


def tearDownModule():
    dump_counts("test_store_wiring")


def v1_fuchsian_paths():
    return sorted(glob.glob(os.path.join(DATASETS, "arith_groups", "fuchsian", "*", "PSL2.json.gz")))


def label_of(path):
    return os.path.basename(os.path.dirname(path))


def is_legacy(x):
    """The old class (Sage's parent machinery makes the exact type ``..._with_category``)."""
    return isinstance(x, ArithGroup_rationalquaternion) and not isinstance(x, FuchsianGroup)


def unrestricted_roots():
    require_store()
    return [STORE]


ATTRS = ("abtuple", "discriminant", "level", "_grouptype", "Ugens", "Uside", "F_unit_offset", "ngquats", "gquats", "findex", "fdargs",
         "minus_one_long", "translate", "translate_inv", "_prec_inf", "_II_inf", "_JJ_inf", "_KK_inf", "_fundamental_domain",
         "_stored_O_basis", "_stored_Omax_basis")


def assert_same_group(tc, label, old, new, check_words=True):
    """The data of the new group equals the data of the old one: values, types, reals bit for bit."""
    for attr in ATTRS:
        o, n = getattr(old, attr), getattr(new, attr)
        tc.assertEqual(o, n, (label, attr))
        tc.assertEqual(type_tree(o), type_tree(n), (label, attr))
        count("store_wiring.attributes")
    tc.assertEqual(old._relation_words, new.get_relation_words(), label)
    tc.assertEqual(old.get_relation_matrix(), new.get_relation_matrix(), label)
    tc.assertEqual(old._get_O_basis(), new._get_O_basis(), label)
    tc.assertEqual(old.order_discriminant(), new.order_discriminant(), label)
    tc.assertEqual(old.O, new.O, label)
    tc.assertEqual(new.layout, "A")
    tc.assertEqual(old.level, new.level)
    for a, b in zip(old.fdargs, new.fdargs):
        tc.assertEqual((a.prec(), a.sign_mantissa_exponent()), (b.prec(), b.sign_mantissa_exponent()), label)
    for a, b in zip(old._fundamental_domain, new._fundamental_domain):
        tc.assertEqual((a.prec(), a.real().sign_mantissa_exponent(), a.imag().sign_mantissa_exponent()),
                       (b.prec(), b.real().sign_mantissa_exponent(), b.imag().sign_mantissa_exponent()), label)
    for prec in (53, 800, old._prec_inf):
        so, sn = old._splitting_at_infinity(prec), new._splitting_at_infinity(prec)
        tc.assertEqual(so[1:], sn[1:], (label, prec))
        tc.assertEqual([m.base_ring().prec() for m in so[1:]], [m.base_ring().prec() for m in sn[1:]], (label, prec))
    tc.assertTrue(all(type(w) is tuple for w in new._relation_words), label)  # the relation words of the base are tuples
    count("store_wiring.groups_compared")


def assert_same_words(tc, label, data, old, new, n=NRANDOM):
    """``get_word_rep`` of the new group = ``get_word_rep_fast`` of the old one on the generators, side pairings, the stored
    samples and ``n`` seeded random products; inputs beyond the working precision are skipped and counted."""
    from darmonpoints.groups.fuchsian._codec import decode_quaternion

    one = new.B.one()
    inputs = []
    for g in new.Ugens:
        inputs += [g, g**-1]
    for g in new.gquats[1:]:
        inputs += [g, g**-1]
    chk = data.get("checks")
    if chk:
        inputs += [decode_quaternion(new.B, s) for s in chk["samples"]]
    r = rng(seed_of("sw" + label))
    for _ in range(n):
        q = one
        for _ in range(r.randint(1, 30)):
            i = r.randrange(len(new.Ugens))
            q = q * (new.Ugens[i] if r.random() < 0.5 else new.Ugens[i] ** -1)
        inputs.append(q)
    nrandom = 0  # random products compared (skipped ones are not counted)
    for pos, q in enumerate(inputs):
        tr = {}
        try:
            wn = new.get_word_rep(q, _trace=tr, _max_steps=20000)
        except RuntimeError:
            count("store_wiring.word_skipped_beyond_precision")
            continue
        if tr.get("rare_skip", 0):
            count("store_wiring.word_skipped_old_hangs")
            continue
        wo = get_word_rep_fast(old, q)
        tc.assertEqual(wo, wn, (label, q))
        tc.assertIn(multiply_out(wn, new.Ugens, one), (q, -q))
        count("store_wiring.words")
        nrandom += pos >= len(inputs) - n
    if chk:
        for s, w in zip(chk["samples"], chk["words"]):
            tc.assertEqual(new.get_word_rep(decode_quaternion(new.B, s)), [int(i) for i in w], label)
            count("store_wiring.recorded_words")
    return nrandom


class TestImportNew(unittest.TestCase):
    def test_default_is_the_old_class_and_new_is_opt_in(self):
        for label, data, old in stored_fuchsian()[:3]:
            self.assertTrue(is_legacy(old))
            self.assertTrue(is_legacy(store.import_arithgroup(data)))
            self.assertTrue(is_legacy(store.import_arithgroup(data, group_class="legacy")))
            self.assertIs(type(store.import_arithgroup(data, group_class="new")), FuchsianGroup)
            count("store_wiring.type_checks", 3)
        label, data, old = stored_fuchsian()[0]
        for bad in ("old", "NEW", None, "", 1):
            with self.assertRaises(ValueError):
                store.import_arithgroup(data, group_class=bad)
            count("store_wiring.bad_group_class")
        # magma is accepted and ignored by the new path (and a session object is not touched)
        G = store.import_arithgroup(data, magma=object(), group_class="new")
        self.assertIs(type(G), FuchsianGroup)
        # a wrong kind is refused as before
        with self.assertRaises(StoredGroupMismatch):
            store.import_arithgroup({"kind": "wrong"}, group_class="new")

    def test_all_stored_files_equal_old(self):
        n = 0
        for label, data, old in stored_fuchsian():
            for new in (store.import_arithgroup(data, group_class="new"), FuchsianGroup.from_store(data),
                        FuchsianGroup.from_store(read_record(data)), FuchsianGroup.from_data(data)):
                self.assertIs(type(new), FuchsianGroup)
                assert_same_group(self, label, old, new)
            n += 1
        self.assertEqual(n, 11)
        count("store_wiring.v2_files", n)

    def test_word_problem_equal_old(self):
        n = 0
        for label, data, old in stored_fuchsian():
            new = store.import_arithgroup(data, group_class="new")
            assert_same_words(self, label, data, old, new)
            n += 1
        self.assertEqual(n, 11)

    def test_invariants_equal_old_and_stored_checks(self):
        for label, data, old in stored_fuchsian():
            new = store.import_arithgroup(data, group_class="new")
            inv_new = schema.fuchsian_invariants(new)
            self.assertEqual(inv_new, store.arithgroup_invariants(old), label)
            self.assertEqual(inv_new, data["checks"], label)
            FuchsianGroup.from_store(data, check_invariants=True)
            FuchsianGroup.from_store(data, validate=False, check_invariants=True)
            count("store_wiring.invariants")

    def test_schema1_files(self):
        paths = v1_fuchsian_paths()
        if not paths:
            raise unittest.SkipTest("no schema 1 store")
        n = 0
        for path in paths:
            data = store.read_json(path)
            self.assertEqual(data["schema_version"], 1)
            old = store.import_arithgroup(data)
            new = store.import_arithgroup(data, group_class="new")
            assert_same_group(self, "v1:" + label_of(path), old, new)
            self.assertGreaterEqual(assert_same_words(self, "v1:" + label_of(path), data, old, new), 200)
            self.assertEqual(store.payload(store.export_arithgroup(new)), store.payload(store.export_arithgroup(old)))
            n += 1
        self.assertEqual(n, 11)
        count("store_wiring.v1_files", n)


class TestExport(unittest.TestCase):
    def test_payload_round_trip(self):
        n = 0
        for label, data, old in stored_fuchsian():
            new = store.import_arithgroup(data, group_class="new")
            exported = store.export_arithgroup(new)
            for X, Y in ((store.payload(exported), store.payload(data)),
                         (store._with_lattices(store.payload(exported)), store._with_lattices(store.payload(data)))):
                self.assertIsNone(store.first_difference(X, Y), label)
            self.assertEqual(store.payload(exported), store.payload(store.export_arithgroup(old)), label)
            self.assertEqual(exported["kind"], store.FUCHSIAN_KIND)
            self.assertEqual(exported["schema_version"], 2)
            # and the exported data builds the same group again
            again = store.import_arithgroup(exported, group_class="new")
            assert_same_group(self, label, old, again)
            n += 1
        self.assertEqual(n, 11)
        count("store_wiring.exports", n)

    def test_seed_is_recorded(self):
        label, data, old = stored_fuchsian()[0]
        new = store.import_arithgroup(data, group_class="new")
        self.assertEqual(store.export_arithgroup(new, seed=12345)["header"]["seed"], 12345)
        self.assertEqual(store.export_arithgroup(old, seed=12345)["header"]["seed"], 12345)
        self.assertIsNone(store.export_arithgroup(new)["header"]["seed"])
        count("store_wiring.seed", 3)

    def test_not_exportable(self):
        label, data, old = stored_fuchsian()[0]
        for bad in (FuchsianGroup(), object(), None, "x"):
            with self.assertRaises(NotImplementedError):
                store.export_arithgroup(bad)
        # layout B, NFQuaternionGroup, MatrixGroup, KleinianGroup
        from darmonpoints.groups.matrix import MatrixGroup
        from darmonpoints.qalg.algebra import QuaternionAlgebra as QA
        from darmonpoints.qalg.orders import maximal_order

        with self.assertRaises(NotImplementedError):
            store.export_arithgroup(MatrixGroup(5, grouptype="PSL2"))
        G = FuchsianGroup.from_order(maximal_order(QA(QQ, -1, 3)))
        self.assertEqual(G.layout, "B")
        with self.assertRaises(NotImplementedError):
            store.export_arithgroup(G)
        N = NFQuaternionGroup()
        self.assertIsInstance(N, FuchsianGroup)
        N.layout = "A"  # a layout-A flag does not make it exportable: the class is over a number field
        with self.assertRaises(NotImplementedError):
            store.export_arithgroup(N)
        count("store_wiring.not_exportable", 6)


class TestFromStore(unittest.TestCase):
    def setUp(self):
        self.label, self.data, self.old = stored_fuchsian()[7]

    def test_record_input_equals_dict_input(self):
        rec = read_record(self.data)
        self.assertIsInstance(rec, FuchsianRecord)
        a, b = FuchsianGroup.from_store(rec), FuchsianGroup.from_store(self.data)
        assert_same_group(self, self.label, self.old, a)
        assert_same_group(self, self.label, self.old, b)

    def test_word_prec_is_honoured(self):
        from darmonpoints.groups import fuchsian

        self.assertEqual(FuchsianGroup.from_store(self.data).word_prec, 800)
        G = FuchsianGroup.from_store(self.data, word_prec=300)
        self.assertEqual(G.word_prec, 300)
        seen = []

        def spy(*args, **kwds):
            seen.append(kwds["realprec"])
            return real(*args, **kwds)

        real = fuchsian.word_rep_angular
        with mock.patch.object(fuchsian, "word_rep_angular", spy):
            G.get_word_rep(G.Ugens[0])
        self.assertEqual(seen, [300])
        count("store_wiring.word_prec", 3)

    def test_wrong_kind_and_non_data(self):
        with self.assertRaises(StoredGroupMismatch):
            FuchsianGroup.from_store({"kind": "sarithmetic_rational_quaternion"})
        with self.assertRaises(StoredGroupMismatch):
            FuchsianGroup.from_store({})

    def test_validation_flag(self):
        d = copy.deepcopy(self.data)
        d["relation_words"][0] = d["relation_words"][0] + [1]  # a relation that does not hold
        for kw in ({}, {"validate": True}):
            with self.assertRaises(StoredGroupMismatch):
                FuchsianGroup.from_store(d, **kw)
        G = FuchsianGroup.from_store(d, validate=False)  # validate=False is not ignored
        self.assertIs(type(G), FuchsianGroup)
        with self.assertRaises(StoredGroupMismatch):
            schema.validate_fuchsian(G)
        # through import_arithgroup
        with self.assertRaises(StoredGroupMismatch):
            store.import_arithgroup(d, group_class="new")
        self.assertIs(type(store.import_arithgroup(d, validate=False, group_class="new")), FuchsianGroup)
        with self.assertRaises(StoredGroupMismatch):
            store.import_arithgroup(d, group_class="legacy")
        count("store_wiring.validate_flag", 5)

    def test_expected_order_basis_is_never_dropped(self):
        rec = read_record(self.data)
        # another order of the same algebra: any other stored file of the same discriminant
        other = [read_record(d).O_basis for l, d, g in stored_fuchsian()
                 if d["discriminant"] == self.data["discriminant"] and d["level"] != self.data["level"]]
        self.assertTrue(other)
        for validate in (True, False):  # (open decision 8: the full validation runs)
            FuchsianGroup.from_store(self.data, validate=validate, expected_order_basis=rec.O_basis)
            for ob in other:
                with self.assertRaises(StoredGroupMismatch):
                    FuchsianGroup.from_store(self.data, validate=validate, expected_order_basis=ob)
                count("store_wiring.expected_order_rejected")
        # the same through the full validation of the old function
        for ob in other:
            with self.assertRaises(StoredGroupMismatch):
                store.validate_arithgroup(self.old, expected_order_basis=ob)

    def test_check_invariants_independent_of_validate(self):
        d = copy.deepcopy(self.data)
        d["checks"]["words"][0] = d["checks"]["words"][0] + [1, -1, 1]  # a word that differs from the rebuilt one
        for validate in (True, False):
            FuchsianGroup.from_store(d, validate=validate)  # not asked: accepted
            with self.assertRaises(StoredGroupMismatch):
                FuchsianGroup.from_store(d, validate=validate, check_invariants=True)
        d2 = copy.deepcopy(self.data)
        d2["checks"]["relation_matrix"][0][0] += 1
        with self.assertRaises(StoredGroupMismatch):
            FuchsianGroup.from_store(d2, check_invariants=True)
        d3 = copy.deepcopy(self.data)
        d3["checks"]["abelian_invariants"] = d3["checks"]["abelian_invariants"][:-1]
        with self.assertRaises(StoredGroupMismatch):
            FuchsianGroup.from_store(d3, check_invariants=True)
        d4 = copy.deepcopy(self.data)
        del d4["checks"]  # missing checks are a mismatch
        FuchsianGroup.from_store(d4)
        for validate in (True, False):
            with self.assertRaises(StoredGroupMismatch):
                FuchsianGroup.from_store(d4, validate=validate, check_invariants=True)
        count("store_wiring.check_invariants_cases", 8)


class TestTamper(unittest.TestCase):
    def test_tamperings_rejected_by_both_paths(self):
        total = 0
        names = set()
        for label in ("EO_6_5", "EO_10_1", "EO_14_3"):
            path = [p for p in fuchsian_paths() if "/%s/" % label in p][0]
            d0 = store.read_json(path)
            G0 = store.import_arithgroup(d0, validate=False)
            for name, dfn, ofn in tampers(d0, G0):
                names.add(name)
                d = copy.deepcopy(d0)
                dfn(d)
                # the field "discriminant" is not read on import (old: the algebra's own discriminant is used): such a
                # tampering is accepted by both paths
                if name == "discriminant + 1":
                    store.import_arithgroup(d, group_class="legacy")
                    store.import_arithgroup(d, group_class="new")
                    count("store_wiring.tamperings_unread_field")
                    continue
                with self.assertRaises(StoredGroupMismatch, msg=("legacy", label, name)):
                    store.import_arithgroup(d, group_class="legacy")
                with self.assertRaises(StoredGroupMismatch, msg=("new", label, name)):
                    store.import_arithgroup(d, group_class="new")
                with self.assertRaises(StoredGroupMismatch, msg=("from_store", label, name)):
                    FuchsianGroup.from_store(d)
                total += 1
                count("store_wiring.tamperings")
        self.assertGreaterEqual(len(names), 12)
        self.assertGreaterEqual(total, 36)

    def test_tampered_object_is_a_group_with_tuple_relation_words(self):
        label, d0, G0 = stored_fuchsian()[7]
        d = copy.deepcopy(d0)
        d["relation_words"][0] = d["relation_words"][0] + [1]
        G = FuchsianGroup.from_store(d, validate=False)
        self.assertTrue(all(type(w) is tuple for w in G._relation_words))
        self.assertEqual(G.get_relation_words()[0], d["relation_words"][0])


class TestStoreObject(unittest.TestCase):
    def test_load_fuchsian_equals_old(self):
        S = store.Store(unrestricted_roots())
        n = 0
        for label, data, old in stored_fuchsian():
            D, M = (int(x) for x in label.split("_")[1:])
            new = S.load_fuchsian(D, M)
            self.assertIs(type(new), FuchsianGroup)
            assert_same_group(self, label, old, new)
            n += 1
        self.assertEqual(n, 11)
        self.assertIsNone(S.load_fuchsian(6, 11))
        self.assertIsNone(store.Store([]).load_fuchsian(6, 1))
        count("store_wiring.load_fuchsian", n)

    def test_load_fuchsian_order_check(self):
        label, data, old = [x for x in stored_fuchsian() if x[0] == "EO_6_5"][0]
        good = read_record(data).O_basis
        bad = [read_record(d).O_basis for l, d, g in stored_fuchsian() if d["discriminant"] == data["discriminant"] and l != "EO_6_5"][0]
        calls = []

        def cb(D, M, which):
            calls.append((int(D), int(M)))
            return which

        S_good = store.Store(unrestricted_roots(), order_basis=lambda D, M: cb(D, M, good))
        S_bad = store.Store(unrestricted_roots(), order_basis=lambda D, M: cb(D, M, bad))
        G = S_good.load_fuchsian(6, 5)
        self.assertIs(type(G), FuchsianGroup)
        self.assertEqual(calls, [(6, 5)])
        with self.assertRaises(StoredGroupMismatch) as e:
            S_bad.load_fuchsian(6, 5)
        self.assertIn("PSL2.json.gz", str(e.exception))
        S_bad.load_fuchsian(6, 5, check_orders=False)  # skipped
        # and the old function gives the same verdicts
        with self.assertRaises(StoredGroupMismatch):
            store.load_group(7, 6, 5, unrestricted_roots(), order_basis=lambda D, M: bad)
        count("store_wiring.load_fuchsian_order_checks", 3)

    def test_load_parts_equal_old(self):
        S = store.Store(unrestricted_roots())
        olds = dict(stored_sarith())
        for (p, D, N) in SARITH_LEVELS:
            parts = S.load_parts(p, D, N)
            self.assertIsNotNone(parts)
            record, Gn, Gpn = parts
            self.assertIsInstance(record, SArithRecord)
            old = olds[(p, D, N)]
            self.assertIs(type(Gn), FuchsianGroup)
            self.assertIs(type(Gpn), FuchsianGroup)
            self.assertEqual((Gn.level, Gpn.level), (N, p * N))
            self.assertEqual((record.p, record.discriminant, record.level), (p, D, N))
            assert_same_group(self, "sarith %s Gn" % ((p, D, N),), old.large_group(), Gn)
            assert_same_group(self, "sarith %s Gpn" % ((p, D, N),), old.small_group(), Gpn)
            # the record is the stored S-arithmetic data
            self.assertEqual(record.to_data(), store.read_json(store.find(store.sarith_relpath(p, D, N), [STORE])))
            for name, H, K in (("Gn", old.large_group(), Gn), ("Gpn", old.small_group(), Gpn)):
                self.assertGreaterEqual(assert_same_words(self, "sarith %s %s" % ((p, D, N), name), H._stored_data, H, K), 200)
            count("store_wiring.load_parts_levels")
        self.assertIsNone(S.load_parts(7, 6, 11))
        self.assertIsNone(store.Store([]).load_parts(7, 6, 5))

    def test_load_parts_takes_gpn_of_level_pn(self):
        # a swap of Gn and Gpn would show here: the levels differ
        S = store.Store(unrestricted_roots())
        record, Gn, Gpn = S.load_parts(7, 6, 5)
        self.assertEqual(int(Gn.level), 5)
        self.assertEqual(int(Gpn.level), 35)
        self.assertNotEqual(Gn.level, Gpn.level)

    def test_load_parts_rejects_inconsistent_record(self):
        """A record that disagrees with the request or with the two groups is refused by ``load_parts`` as by
        ``load_group``, with or without the order callback."""
        src = store.find(store.sarith_relpath(7, 6, 5), unrestricted_roots())
        good = store.read_json(src)
        other = store.read_json(store.find(store.sarith_relpath(5, 6, 1), [STORE]))

        def setk(key, value):
            return lambda d: d.__setitem__(key, value)

        def files(gn, gpn):
            def f(d):
                d["files"] = {"Gn": good["files"][gn], "Gpn": good["files"][gpn]}

            return f

        def gpn_is_gn(d):  # file and order agree with each other: only the level tells
            files("Gn", "Gn")(d)
            d["Gpn_O_basis"] = good["Gn_O_basis"]

        cases = [
            ("p", setk("p", 11), "the stored p is 11"),
            ("level", setk("level", 35), "the stored level is 35"),
            ("discriminant", setk("discriminant", 10), "the stored discriminant is 10"),
            ("abtuple", setk("abtuple", ["10", "13"]), "not in the quaternion algebra"),
            ("Gn_O_basis", setk("Gn_O_basis", good["Gpn_O_basis"]), "order of Gn is not the stored one"),
            ("Gpn_O_basis", setk("Gpn_O_basis", good["Gn_O_basis"]), "order of Gpn is not the stored one"),
            ("Gn_O_basis not an order", setk("Gn_O_basis", good["Gn_O_basis"][:2]), "is not an order"),
            ("files swapped", files("Gpn", "Gn"), "Gn has discriminant 6 and level 35"),
            ("Gpn is the file of Gn", files("Gn", "Gn"), "Gpn has discriminant 6 and level 5"),
            ("Gpn is Gn, order too", gpn_is_gn, "Gpn has discriminant 6 and level 5"),
            ("Gpn of another level", lambda d: d["files"].__setitem__("Gpn", other["files"]["Gpn"]), "Gpn has discriminant 6 and level 5"),
        ]
        for name, tamper, message in cases:
            d = copy.deepcopy(good)
            tamper(d)
            tmp = tempfile.mkdtemp()
            try:
                os.makedirs(os.path.join(tmp, "sarith", "7_6_5"))
                with gzip.open(os.path.join(tmp, "sarith", "7_6_5", "PSL2.json.gz"), "wt") as fh:
                    json.dump(d, fh)
                S = store.Store([tmp, STORE])
                with self.assertRaises(StoredGroupMismatch, msg=name) as e:
                    S.load_parts(7, 6, 5)
                self.assertIn(message, str(e.exception), name)
                self.assertIn("PSL2.json.gz", str(e.exception), name)
                with self.assertRaises(StoredGroupMismatch, msg=name):
                    S.load_parts(7, 6, 5, check_orders=False)
                # the old function refuses it too (a basis of the wrong length: Sage's ValueError)
                old_error = ValueError if name == "Gn_O_basis not an order" else StoredGroupMismatch
                with self.assertRaises(old_error, msg=("old", name)):
                    store.load_group(7, 6, 5, [tmp, STORE])
            finally:
                shutil.rmtree(tmp)
            count("store_wiring.load_parts_inconsistent")

    def test_load_parts_order_check_and_missing_file(self):
        S0 = store.Store(unrestricted_roots())
        record, Gn, Gpn = S0.load_parts(7, 6, 5)
        calls = []

        def ob(D, M):
            calls.append((int(D), int(M)))
            return (Gn if int(M) == 5 else Gpn)._get_O_basis()

        S = store.Store(unrestricted_roots(), order_basis=ob)
        S.load_parts(7, 6, 5)
        self.assertEqual(calls, [(6, 5), (6, 35)])
        wrong = lambda D, M: Gn._get_O_basis() if int(M) != 5 else Gpn._get_O_basis()  # Gn and Gpn swapped
        with self.assertRaises(StoredGroupMismatch):
            store.Store(unrestricted_roots(), order_basis=wrong).load_parts(7, 6, 5)
        calls[:] = []
        S.load_parts(7, 6, 5, check_orders=False)
        self.assertEqual(calls, [])
        # a missing Gn / Gpn file: the same error as load_group
        tmp = tempfile.mkdtemp()
        try:
            os.makedirs(os.path.join(tmp, "sarith", "7_6_5"))
            src = store.find(store.sarith_relpath(7, 6, 5), [STORE])
            shutil.copy(src, os.path.join(tmp, "sarith", "7_6_5", "PSL2.json.gz"))
            with self.assertRaises(StoredGroupMismatch) as e_new:
                store.Store([tmp]).load_parts(7, 6, 5)
            with self.assertRaises(StoredGroupMismatch) as e_old:
                store.load_group(7, 6, 5, [tmp])
            self.assertEqual(str(e_new.exception), str(e_old.exception))
            self.assertIn("is missing", str(e_new.exception))
        finally:
            shutil.rmtree(tmp)
        count("store_wiring.load_parts_checks", 5)

    def test_old_entry_points_unchanged(self):
        S = store.Store(unrestricted_roots())
        G = S.load(7, 6, 5)
        self.assertTrue(is_legacy(G.large_group()))
        G2 = store.load_group(7, 6, 5, unrestricted_roots())
        self.assertTrue(is_legacy(G2.small_group()))


if __name__ == "__main__":
    unittest.main()
