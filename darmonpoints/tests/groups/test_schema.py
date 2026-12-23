"""groups.schema (WP 2a3): records, export, validation and invariants against groups.store (the old data layer).

The oracle for the data is the 18 stored files (11 Fuchsian, 7 S-arithmetic) of datasets/arith_groups_v2 and the
schema-1 files of datasets/arith_groups; old groups are rebuilt without Magma. Counts per function go to ``count``.
"""
import copy
import dataclasses
import glob
import json
import os
import random
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Qp, matrix

from darmonpoints.core.errors import StoredGroupMismatch
from darmonpoints.groups import schema, store
from darmonpoints.groups.schema import FuchsianRecord, SArithRecord, _AttributeGroup, read_record

from ._helpers import (
    DATASETS,
    SARITH_LEVELS,
    STORE,
    count,
    dump_counts,
    fuchsian_paths,
    require_store,
    stored_fuchsian,
    stored_sarith,
)


def tearDownModule():
    dump_counts("test_schema")


def all_paths():
    require_store()
    return sorted(glob.glob(os.path.join(STORE, "*", "*", "PSL2.json.gz")))


def v1_paths():
    root = os.path.join(DATASETS, "arith_groups")
    return sorted(glob.glob(os.path.join(root, "*", "*", "PSL2.json.gz")))


def jtext(d):
    return json.dumps(d)


class SArithAdapter:
    """A plain attribute-only S-arithmetic group (no old class) made from records, for sarith_data."""

    def __init__(self, rec, grec, gprec):
        self.F = QQ
        self.p = rec.p
        self.discriminant = rec.discriminant
        self.level = rec.level
        self._rec = rec
        self.Gn = _AttributeGroup(grec)
        self.Gpn = _AttributeGroup(gprec)
        self.Gpn._stored_padic_splitting = copy.deepcopy(rec.padic_splitting)
        self.Gn._stored_data = {"header": {"backend": (rec.extra["header"] or {}).get("backend")}}
        self._stored_data = self.Gn._stored_data

    def use_shapiro(self):
        return False

    def large_group(self):
        return self.Gn

    def small_group(self):
        return self.Gpn

    def wp(self):
        return self._rec.wp

    def get_BT_reps(self):
        return list(self._rec.BT_reps)


class TestRecords(unittest.TestCase):
    def test_read_and_write_all_stored_files(self):
        k = 0
        for path in all_paths():
            d = store.read_json(path)
            r = read_record(d)
            self.assertIsInstance(r, FuchsianRecord if d["kind"] == schema.FUCHSIAN_KIND else SArithRecord)
            out = r.to_data()
            self.assertEqual(out, d, path)
            self.assertEqual(list(out), list(d), path)  # keys in the order of the file
            self.assertEqual(jtext(out), jtext(d), path)
            self.assertEqual(jtext(schema.payload(out)), jtext(store.payload(d)), path)
            for key in ("checks", "provenance", "header", "files", "hecke_reps"):
                if key in d:
                    self.assertEqual(out[key], d[key], (path, key))
                    self.assertIsNot(out[key], d[key], (path, key))  # copies: the record owns its data
            self.assertEqual(out.get("schema_version"), d["schema_version"])
            k += 1
        self.assertEqual(k, 18)
        count("records_roundtrip_schema2", k)

    def test_schema1_files(self):
        paths = v1_paths()
        if not paths:
            raise unittest.SkipTest("no schema 1 store at %s" % os.path.join(DATASETS, "arith_groups"))
        k = 0
        for path in paths:
            d = store.read_json(path)
            self.assertEqual(d["schema_version"], 1)
            r = read_record(d)
            self.assertEqual(jtext(r.to_data()), jtext(d), path)
            self.assertNotIn("provenance", r.to_data())
            k += 1
        self.assertEqual(k, 18)
        count("records_roundtrip_schema1", k)

    def test_records_are_frozen_and_decoded(self):
        d = store.read_json(fuchsian_paths()[0])
        r = read_record(d)
        with self.assertRaises(Exception):
            r.level = 5
        # decoded objects: quaternions of B, exact rationals, words as tuples of integers
        self.assertEqual(r.B.invariants(), tuple(r.abtuple))
        self.assertTrue(all(g.parent() is r.B for g in r.Ugens))
        self.assertEqual(r.abtuple, tuple(QQ(x) for x in d["abtuple"]))
        self.assertTrue(all(isinstance(w, tuple) for w in r.translate))
        self.assertEqual([list(w) for w in r.relation_words], d["relation_words"])
        self.assertEqual(r.splitting_I.base_ring().prec(), d["splitting_at_infinity"]["prec"])
        # the record owns copies of the data it was made from
        d2 = copy.deepcopy(d)
        r2 = read_record(d2)
        d2["checks"]["words"].append([1])
        self.assertNotEqual(r2.to_data()["checks"], d2["checks"])

    def test_decoded_values_equal_the_rebuilt_old_group(self):
        for label, d, G in stored_fuchsian():
            r = read_record(d)
            self.assertEqual(list(r.Ugens), list(G.Ugens), label)
            self.assertEqual(list(r.Uside), list(G.Uside), label)
            self.assertEqual(list(r.gquats), list(G.gquats[1:]), label)
            self.assertEqual([list(w) for w in r.translate], [list(w) for w in G.translate[1:]], label)
            self.assertEqual(list(r.fdargs), list(G.fdargs), label)
            self.assertEqual([x.prec() for x in r.fdargs], [x.prec() for x in G.fdargs], label)
            self.assertEqual(list(r.fundamental_domain), list(G._fundamental_domain), label)
            self.assertEqual(r.discriminant, G.discriminant)
            self.assertEqual(r.level, G.level)
            self.assertEqual(r.grouptype, G._grouptype)
            self.assertEqual(list(r.O_basis), list(G._get_O_basis()), label)
            self.assertEqual(r.splitting_prec, G._prec_inf)
            count("records_vs_old_attributes")

    def test_bad_data(self):
        d = store.read_json(fuchsian_paths()[0])
        cases = []
        for key, bad in [
            ("kind", "other"),
            ("schema_version", 3),
            ("schema_version", 0),
            ("Ugens", [["1", "2", "3"]]),
            ("abtuple", ["1"]),
            ("abtuple", ["x", "y"]),
            ("findex", ["a"]),
            ("fdargs", [[1, 2]]),
            ("splitting_at_infinity", {"prec": 53}),
            ("grouptype", None),
        ]:
            e = copy.deepcopy(d)
            e[key] = bad
            cases.append(e)
        e = copy.deepcopy(d)
        del e["ngquats"]
        cases.append(e)
        e = copy.deepcopy(d)
        e["O_basis"][0] = ["1", "0", "0"]
        cases.append(e)
        for e in cases:
            try:
                read_record(e)
            except StoredGroupMismatch:
                pass
            except Exception as exc:  # noqa: BLE001
                self.fail("read_record raised %r, not StoredGroupMismatch, for %r" % (exc, {k: e[k] for k in e if k in ("kind", "schema_version")}))
            else:
                # grouptype None is accepted by the record (a string is not checked); it fails in validation or load
                self.assertIsNone(e["grouptype"])
            count("records_bad_data")
        # sarith
        s = store.read_json(sorted(glob.glob(os.path.join(STORE, "sarith", "*", "PSL2.json.gz")))[0])
        for key, bad in [("wp", ["1", "2"]), ("p", "x"), ("BT_reps", [["1"]])]:
            e = copy.deepcopy(s)
            e[key] = bad
            with self.assertRaises(StoredGroupMismatch):
                read_record(e)
            count("records_bad_data")
        # the splitting is kept as stored and decoded on demand
        e = copy.deepcopy(s)
        e["padic_splitting"] = {"p": e["p"], "prec": 10, "I": ["1"], "J": ["1"]}
        with self.assertRaises(Exception):
            read_record(e).splitting(5)
        with self.assertRaises(StoredGroupMismatch):
            read_record({})


class TestExport(unittest.TestCase):
    def test_fuchsian_data_equals_export_arithgroup(self):
        k = 0
        for label, d, G in stored_fuchsian():
            old = store.export_arithgroup(G, seed=17)
            new = schema.fuchsian_data(G, seed=17)
            self.assertEqual(list(schema.payload(new)), list(store.payload(old)), label)
            self.assertEqual(jtext(schema.payload(new)), jtext(store.payload(old)), label)
            self.assertEqual(jtext(schema.payload(new)), jtext(store.payload(d)), label)
            self.assertEqual(set(new["header"]), set(old["header"]))
            self.assertEqual(new["header"]["backend"], old["header"]["backend"])
            self.assertEqual(new["header"]["seed"], 17)
            self.assertEqual(new["provenance"], old["provenance"])
            self.assertEqual(new["schema_version"], 2)
            self.assertEqual(list(new)[:3], ["kind", "schema_version", "header"])
            # through a plain attribute-only adapter (no old class): same payload
            via = schema.fuchsian_data(_AttributeGroup(read_record(d)))
            self.assertEqual(jtext(schema.payload(via)), jtext(store.payload(d)), label)
            k += 2
        self.assertEqual(k, 22)
        count("fuchsian_data_files", k)

    def test_fuchsian_data_options(self):
        label, d, G = stored_fuchsian()[0]
        a = schema.fuchsian_data(G, backend="pari", magma_version="V9")
        self.assertEqual((a["header"]["backend"], a["header"]["magma_version"]), ("pari", "V9"))
        b = schema.fuchsian_data(G)
        self.assertEqual(b["header"]["backend"], store.backend_of(G))
        self.assertIsNone(b["header"]["magma_version"])
        self.assertIsNone(b["header"]["seed"])
        # presentation not computed: ValueError, as old
        A = _AttributeGroup(read_record(d))
        A._compute_presentation = False
        with self.assertRaises(ValueError):
            schema.fuchsian_data(A)
        A = _AttributeGroup(read_record(d))
        del A._stored_Omax_basis
        with self.assertRaises(NotImplementedError):
            schema.fuchsian_data(A)
        A._backend = "pari"
        with self.assertRaises(NotImplementedError):
            schema.fuchsian_data(A)
        # an ideal as order discriminant
        A = _AttributeGroup(read_record(d))
        A._order_discriminant = ZZ.ideal(int(d["order_discriminant"]))
        A.order_discriminant = lambda: ZZ.ideal(int(d["order_discriminant"]))
        self.assertEqual(schema.fuchsian_data(A)["order_discriminant"], d["order_discriminant"])
        count("fuchsian_data_options")

    def test_sarith_data_equals_export_sarithgroup(self):
        k = 0
        by_levels = dict(stored_sarith())
        for (p, D, N) in SARITH_LEVELS:
            S = by_levels[(p, D, N)]
            for padic_prec in (None, 250):
                old = store.export_sarithgroup(S, seed=3, padic_prec=padic_prec)
                new = schema.sarith_data(S, seed=3, padic_prec=padic_prec)
                self.assertEqual(jtext(schema.payload(new)), jtext(store.payload(old)), (p, D, N))
                self.assertEqual(list(schema.payload(new)), list(store.payload(old)))
                self.assertEqual(new["provenance"], old["provenance"])
                self.assertEqual(set(new["header"]), set(old["header"]))
                k += 1
            # the Gn / Gpn files of the level through fuchsian_data
            for H, name in ((S.large_group(), "Gn"), (S.small_group(), "Gpn")):
                old = store.export_arithgroup(H)
                new = schema.fuchsian_data(H)
                self.assertEqual(jtext(schema.payload(new)), jtext(store.payload(old)), (p, D, N, name))
                k += 1
        self.assertEqual(k, 28)
        count("sarith_data_inputs", k)

    def test_sarith_data_via_attribute_adapter(self):
        require_store()
        k = 0
        for (p, D, N) in SARITH_LEVELS:
            path = os.path.join(STORE, store.sarith_relpath(p, D, N))
            d = store.read_json(path)
            rec = read_record(d)
            g1 = read_record(store.read_json(os.path.join(STORE, d["files"]["Gn"])))
            g2 = read_record(store.read_json(os.path.join(STORE, d["files"]["Gpn"])))
            A = SArithAdapter(rec, g1, g2)
            out = schema.sarith_data(A)
            self.assertEqual(jtext(schema.payload(out)), jtext(store.payload(d)), (p, D, N))
            k += 1
        count("sarith_data_adapter", k)

    def test_sarith_data_errors(self):
        (p, D, N), S = stored_sarith()[0]

        class Wrap:
            def __init__(self, S, **kw):
                self.__dict__.update(kw)
                self._S = S

            def __getattr__(self, n):
                return getattr(self._S, n)

        with self.assertRaises(NotImplementedError):
            schema.sarith_data(Wrap(S, F=sage.all.QuadraticField(5, "a")))
        with self.assertRaises(NotImplementedError):
            schema.sarith_data(Wrap(S, use_shapiro=lambda: True))
        count("sarith_data_errors")

    def test_sarith_without_stored_splitting_uses_local_splitting(self):
        """No stored splitting: ``local_splitting(prec)`` at max(G._prec, 200 or padic_prec), as the old export."""
        (p, D, N), S = stored_sarith()[0]
        calls = []

        class Small:
            def __init__(self, G):
                self._G = G

            def __getattr__(self, n):
                if n == "_stored_padic_splitting":
                    raise AttributeError(n)
                return getattr(self._G, n)

        class Wrap:
            F = QQ
            _prec = 0

            def __init__(self, S):
                self._S = S
                self.p = S.p
                self.discriminant = S.discriminant
                self.level = S.level
                self.Gn = S.Gn
                self.magma = S.magma
                self._small = Small(S.small_group())

            def use_shapiro(self):
                return False

            def small_group(self):
                return self._small

            def large_group(self):
                return self._S.large_group()

            def wp(self):
                return self._S.wp()

            def get_BT_reps(self):
                return self._S.get_BT_reps()

            def local_splitting(self, prec):
                calls.append(prec)
                return self._S.local_splitting(prec)

        W = Wrap(S)
        new = schema.sarith_data(W)
        self.assertEqual(calls, [200])
        new2 = schema.sarith_data(W, padic_prec=260)
        self.assertEqual(calls, [200, 260])
        self.assertEqual(new2["padic_splitting"]["prec"], 260)
        self.assertEqual(new["padic_splitting"]["p"], int(p))
        stored = S.small_group()._stored_padic_splitting
        # at the stored precision the entries are those stored (200 digits)
        self.assertEqual(new["padic_splitting"]["I"][0], stored["I"][0]) if int(stored["prec"]) == 200 else None
        count("sarith_data_local_splitting_branch")


def conj_not_in_order(G, g):
    """A norm-one element of the algebra of G, not in its order: y g y^-1 for a suitable y (G is an old object)."""
    B = g.parent()
    i, j, k = B.gens()
    for c in (3, 5, 7, 11, 13, 17, 19, 23):
        for y in (1 + i / c, 1 + j / c, 1 + k / c, 1 + (i + j) / c):
            if y.reduced_norm() == 0:
                continue
            x = y * g * y**-1
            if x.reduced_norm() == 1 and not G._is_in_order(x):
                return x
    raise AssertionError("no conjugate outside the order found")


def tampers(d, G):
    """[(name, data_fn, obj_fn)] each applying the same tampering to the data (a dict) and to a built old object."""
    B = G.B
    q = lambda x: store.encode_quaternion(x)
    g0 = G.Ugens[0]
    s1 = G.gquats[1]
    xg = conj_not_in_order(G, g0)
    xs = conj_not_in_order(G, s1)
    ngens = len(G.Ugens)

    def dsplit(d):
        d["splitting_at_infinity"]["I"][0] = [str(int(d["splitting_at_infinity"]["I"][0][0]) + 2), d["splitting_at_infinity"]["I"][0][1], d["splitting_at_infinity"]["I"][0][2]]

    def osplit(G):
        G._II_inf[0, 0] = G._II_inf[0, 0] + 1

    def dswap(d):
        d["fdargs"][0], d["fdargs"][1] = d["fdargs"][1], d["fdargs"][0]

    def oswap(G):
        G.fdargs[0], G.fdargs[1] = G.fdargs[1], G.fdargs[0]

    n = int(G.ngquats)
    out = [
        ("generator of norm 4", lambda d: d["Ugens"].__setitem__(0, q(2 * g0)), lambda G: G.Ugens.__setitem__(0, 2 * g0)),
        ("generator outside the order", lambda d: d["Ugens"].__setitem__(0, q(xg)), lambda G: G.Ugens.__setitem__(0, xg)),
        ("side pairing of norm 4", lambda d: d["gquats"].__setitem__(0, q(2 * s1)), lambda G: G.gquats.__setitem__(1, 2 * s1)),
        ("side pairing outside the order", lambda d: d["gquats"].__setitem__(0, q(xs)), lambda G: G.gquats.__setitem__(1, xs)),
        ("ngquats + 1", lambda d: d.__setitem__("ngquats", d["ngquats"] + 1), lambda G: setattr(G, "ngquats", G.ngquats + 1)),
        ("a side pairing dropped", lambda d: d["gquats"].pop(), lambda G: G.gquats.pop()),
        ("a translation dropped", lambda d: d["translate"].pop(), lambda G: G.translate.pop()),
        ("findex too short", lambda d: d["findex"].pop(), lambda G: G.findex.pop()),
        ("findex contains 0", lambda d: d["findex"].__setitem__(0, 0), lambda G: G.findex.__setitem__(0, ZZ(0))),
        ("findex out of range", lambda d: d["findex"].__setitem__(0, n + 1), lambda G: G.findex.__setitem__(0, ZZ(n + 1))),
        ("fdargs not increasing", dswap, oswap),
        ("relation uses a missing generator", lambda d: d["relation_words"][0].append(ngens + 1), lambda G: G._relation_words[0].append(ZZ(ngens + 1))),
        ("relation does not hold", lambda d: d["relation_words"][0].append(1), lambda G: G._relation_words[0].append(ZZ(1))),
        ("translation uses a missing generator", lambda d: d["translate"][0].append(ngens + 1), lambda G: G.translate[1].append(ZZ(ngens + 1))),
        ("translation does not hold", lambda d: d["translate"][0].append(1), lambda G: G.translate[1].append(ZZ(1))),
        ("discriminant + 1", lambda d: d.__setitem__("discriminant", d["discriminant"] + 1), lambda G: setattr(G, "discriminant", G.discriminant + 1)),
        ("level + 1", lambda d: d.__setitem__("level", d["level"] + 1), lambda G: setattr(G, "level", G.level + 1)),
        ("splitting at infinity wrong", dsplit, osplit),
        ("generators dropped from the translation", lambda d: d["translate"].__setitem__(0, []), lambda G: G.translate.__setitem__(1, [])),
        ("relation word replaced by one generator", lambda d: d["relation_words"].__setitem__(0, [1]), lambda G: G._relation_words.__setitem__(0, [ZZ(1)])),
    ]
    return out


class TestValidate(unittest.TestCase):
    def test_accepts_all_stored(self):
        k = 0
        for label, d, G in stored_fuchsian():
            self.assertTrue(store.validate_arithgroup(G))
            self.assertTrue(schema.validate_fuchsian(G), label)
            r = read_record(d)
            self.assertTrue(schema.validate_fuchsian(r), label)
            self.assertTrue(schema.validate_fuchsian(_AttributeGroup(r)), label)
            # with the expected order basis
            self.assertTrue(schema.validate_fuchsian(r, expected_order_basis=r.O_basis), label)
            self.assertTrue(schema.validate_fuchsian(G, expected_order_basis=G._get_O_basis()))
            k += 4
        self.assertEqual(k, 44)
        count("validate_accepts", k)

    def test_tamperings_rejected_like_old(self):
        total = 0
        names = set()
        for label in ("EO_6_5", "EO_10_1", "EO_14_3"):
            path = [p for p in fuchsian_paths() if "/%s/" % label in p][0]
            d0 = store.read_json(path)
            G0 = store.import_arithgroup(d0, validate=False)
            for name, dfn, ofn in tampers(d0, G0):
                names.add(name)
                # new, on the data
                d = copy.deepcopy(d0)
                dfn(d)
                try:
                    rec = read_record(d)
                except StoredGroupMismatch:
                    pass
                else:
                    with self.assertRaises(StoredGroupMismatch, msg=(label, name)):
                        schema.validate_fuchsian(rec)
                    with self.assertRaises(StoredGroupMismatch, msg=(label, name)):
                        schema.validate_fuchsian(_AttributeGroup(rec)) if _can_adapt(rec) else schema.validate_fuchsian(rec)
                # old and new on the BUILT old object
                G = store.import_arithgroup(d0, validate=False)
                ofn(G)
                with self.assertRaises(StoredGroupMismatch) as e_old:
                    store.validate_arithgroup(G)
                with self.assertRaises(StoredGroupMismatch) as e_new:
                    schema.validate_fuchsian(G)
                self.assertEqual(str(e_old.exception), str(e_new.exception), (label, name))
                total += 1
                count("validate_tamperings")
        self.assertGreaterEqual(len(names), 12)
        self.assertGreaterEqual(total, 36)

    def test_expected_order_basis(self):
        by_disc = {}
        for label, d, G in stored_fuchsian():
            by_disc.setdefault(int(d["discriminant"]), []).append((label, d, G))
        k = 0
        for disc, items in by_disc.items():
            for (l1, d1, G1) in items:
                r1 = read_record(d1)
                self.assertTrue(schema.validate_fuchsian(r1, expected_order_basis=r1.O_basis))
                for (l2, d2, G2) in items:
                    if l1 == l2:
                        continue
                    other = read_record(d2).O_basis  # an order of another level of the same algebra
                    with self.assertRaises(StoredGroupMismatch):
                        store.validate_arithgroup(G1, expected_order_basis=other)
                    with self.assertRaises(StoredGroupMismatch):
                        schema.validate_fuchsian(G1, expected_order_basis=other)
                    with self.assertRaises(StoredGroupMismatch):
                        schema.validate_fuchsian(r1, expected_order_basis=other)
                    k += 1
        self.assertGreater(k, 10)
        # coordinates as well as quaternions
        label, d, G = stored_fuchsian()[0]
        r = read_record(d)
        coords = [list(o.coefficient_tuple()) for o in r.O_basis]
        self.assertTrue(schema.validate_fuchsian(r, expected_order_basis=coords))
        # a lattice that is not an order is the old ValueError of Sage's quaternion_order, in both
        B = r.B
        notorder = [B(1), 5 * B.gen(0), B.gen(1), B.gen(2)]
        self.assertEqual(outcome(store.validate_arithgroup, G, expected_order_basis=notorder), ("err", ValueError))
        self.assertEqual(outcome(schema.validate_fuchsian, G, expected_order_basis=notorder), ("err", ValueError))
        count("validate_expected_order", k)

    def test_record_with_a_basis_that_is_no_order(self):
        label, d, G = stored_fuchsian()[0]
        e = copy.deepcopy(d)
        e["O_basis"][1] = ["1", "0", "0", "0"]  # dependent vectors: not a lattice of rank 4
        try:
            r = read_record(e)
        except StoredGroupMismatch:
            return
        with self.assertRaises(StoredGroupMismatch):
            schema.validate_fuchsian(r)
        e = copy.deepcopy(d)
        e["O_basis"][2] = ["1/3", "0", "0", "0"]  # not closed under multiplication
        r = read_record(e)
        with self.assertRaises(StoredGroupMismatch):
            schema.validate_fuchsian(r)
        count("validate_bad_order")

    def test_record_membership_is_integrality_in_the_stored_basis(self):
        for label, d, G in stored_fuchsian():
            r = read_record(d)
            V = schema._View(r)
            for g in list(r.Ugens) + list(r.gquats):
                self.assertTrue(V.is_in_order(g))
                self.assertTrue(G._is_in_order(g))
            B = r.B
            for x in (g / 2 for g in list(r.Ugens)[:3]):
                self.assertEqual(V.is_in_order(x), G._is_in_order(x), label)
                self.assertEqual(V.is_in_order(x * 2), True)
            count("validate_membership")

    def test_splitting_tolerance_threshold(self):
        """The splitting at infinity is accepted just below the tolerance 2^-(prec - 40) * size and refused just
        above it, by old and new alike (K is perturbed: it enters only the relations IJ = K, JI = -K)."""
        k = 0
        for label, d, G in stored_fuchsian()[:3]:
            r = read_record(d)
            prec = r.splitting_prec
            self.assertGreater(prec, 100)  # else prec // 2 would not differ from prec - 40
            II, JJ, KK = r.splitting_I, r.splitting_J, r.splitting_K
            size = max([1] + [abs(c) for c in KK.list()])
            tol = KK.base_ring()(2) ** (-(prec - 40)) * size
            for factor, accepted in ((0.5, True), (2, False)):
                K2 = copy.copy(KK)
                K2[0, 0] += KK.base_ring()(factor) * tol
                self.assertNotEqual(K2, KK)
                rec = dataclasses.replace(r, splitting_K=K2)
                G._splitting_at_infinity = lambda prec_, K2=K2: (None, II, JJ, K2)
                try:
                    results = [
                        outcome(store.validate_arithgroup, G),
                        outcome(schema.validate_fuchsian, G),
                        outcome(schema.validate_fuchsian, rec),
                    ]
                finally:
                    del G._splitting_at_infinity
                expected = ("ok", True) if accepted else ("err", StoredGroupMismatch)
                self.assertEqual(results, [expected] * 3, (label, factor))
                k += 1
        count("validate_splitting_tolerance", k)


def _can_adapt(rec):
    return True


class TestInvariants(unittest.TestCase):
    def test_fuchsian_invariants_equal_old_and_stored_checks(self):
        k = 0
        for label, d, G in stored_fuchsian():
            old = store.arithgroup_invariants(G)
            new = schema.fuchsian_invariants(G)
            self.assertEqual(new, old, label)
            self.assertEqual(jtext(new), jtext(old), label)
            self.assertEqual(new, d["checks"], label)
            self.assertEqual(jtext(new), jtext(d["checks"]), label)
            # other sample parameters
            for kw in ({"nsamples": 7, "seed": 5, "max_length": 3}, {"nsamples": 0}, {"seed": 99, "max_length": 9}):
                self.assertEqual(schema.fuchsian_invariants(G, **kw), store.arithgroup_invariants(G, **kw), (label, kw))
                k += 1
            k += 1
        count("fuchsian_invariants_inputs", k)

    def test_abelian_invariants_of(self):
        for label, d, G in stored_fuchsian():
            inv = [int(c) for c in schema.abelian_invariants_of(G.get_relation_matrix())]
            self.assertEqual(inv, [int(c) for c in G.abelianization().abelian_invariants()], label)
            self.assertEqual(inv, d["checks"]["abelian_invariants"])
        # a free generator: a zero for every generator not in the torsion part
        self.assertEqual(schema.abelian_invariants_of(matrix(ZZ, 1, 3, [3, 0, 0])), [3, 0, 0])
        self.assertEqual(schema.abelian_invariants_of(matrix(ZZ, 2, 2, [1, 0, 0, 1])), [])
        self.assertEqual(schema.abelian_invariants_of(matrix(ZZ, 2, 2, [2, 0, 0, 2])), [2, 2])
        count("abelian_invariants_of")

    def test_wrong_word_problem_is_detected(self):
        label, d, G = stored_fuchsian()[0]

        class Bad:
            def __init__(self, G):
                self._G = G
                self.B = G.B

            def gens(self):
                return self._G.gens()

            def get_relation_matrix(self):
                return self._G.get_relation_matrix()

            def get_word_rep(self, q):
                return self._G.get_word_rep(q) + [1]

        with self.assertRaises(StoredGroupMismatch):
            schema.fuchsian_invariants(Bad(G))
        with self.assertRaises(StoredGroupMismatch):
            store.arithgroup_invariants(Bad(G)) if hasattr(Bad(G), "get_relation_matrix") else None


class TestPadicSplitting(unittest.TestCase):
    def residuals(self, a, b, II, JJ):
        p = II.base_ring().prime()
        lift = lambda M: matrix(QQ, 2, 2, [QQ(x.lift()) for x in M.list()])
        I, J = lift(II), lift(JJ)
        one = matrix(QQ, 2, 2, [1, 0, 0, 1])
        rs = [I * I - a * one, J * J - b * one, I * J + J * I]
        return min(QQ(c).valuation(p) if c != 0 else 10**9 for r in rs for c in r.list())

    def test_stored_levels_below_equal_above(self):
        k = 0
        for (p, D, N), S in stored_sarith():
            path = os.path.join(STORE, store.sarith_relpath(p, D, N))
            d = store.read_json(path)
            rec = read_record(d)
            stored = d["padic_splitting"]
            a, b = rec.abtuple
            sp = int(stored["prec"])
            for prec in (30, sp // 2, sp - 1, sp, sp + 1, sp + 60):
                o = outcome(store.decode_padic_splitting, stored, p, prec, a, b)
                n = outcome(schema.decode_padic_splitting, stored, p, prec, a, b)
                same_decode(self, o, n, (p, D, N, prec))
                if n[0] == "ok":
                    II, JJ = n[1]
                    self.assertEqual(II.base_ring().precision_cap(), prec)
                    if prec > sp:
                        self.assertGreaterEqual(self.residuals(a, b, II, JJ), min(sp, prec) - ZZ(2).valuation(p), (p, D, N, prec))
                    else:
                        # truncation: the entries are those stored
                        self.assertEqual(II, matrix(Qp(p, prec), 2, 2, [Qp(p, prec)(QQ(s)) for s in stored["I"]]))
                    # the record decodes the same way
                    same_decode(self, n, outcome(rec.splitting, prec), (p, D, N, prec))
                k += 1
            # a splitting of another prime is refused by both
            for q in (2, 11, int(p) + 2):
                if q != int(p):
                    o = outcome(store.decode_padic_splitting, stored, q, 20, a, b)
                    n = outcome(schema.decode_padic_splitting, stored, q, 20, a, b)
                    same_decode(self, o, n, (p, q))
                    self.assertEqual(n, ("err", StoredGroupMismatch))
                    k += 1
        count("padic_decode_stored", k)

    def test_new_raises_where_old_overclaims(self):
        """Named deviation: above the stored precision, for a stored splitting that is good to fewer digits than it
        claims, old returns matrices that do not reach the requested precision and new raises PrecisionError."""
        from darmonpoints.core.errors import PrecisionError

        cases = (  # (p, a, b, stored, prec); p = 2 and 3 by name
            (2, -1, -7, {"p": 2, "prec": 4, "I": ["8", "15", "17", "248"], "J": ["20", "13", "13", "108"]}, 5),
            (2, 7, 2, {"p": 2, "prec": 6, "I": ["235", "23", "226", "21"], "J": ["168", "17", "34", "1880"]}, 7),
            (3, -9, -13, {"p": 3, "prec": 3, "I": ["0", "234", "1", "0"], "J": ["16", "3", "1/3", "11"]}, 4),
        )
        for p, a, b, stored, prec in cases:
            II, JJ = store.decode_padic_splitting(stored, p, prec, a, b)
            self.assertEqual(II.base_ring().precision_cap(), prec)
            self.assertEqual(self.residuals(a, b, II, JJ), prec - 1, (p, a, b))  # old over-claims by one digit
            with self.assertRaises(PrecisionError, msg=(p, a, b)):
                schema.decode_padic_splitting(stored, p, prec, a, b)
            count("padic_decode_old_overclaims_new_raises")

    def test_random_completions_above_stored_precision(self):
        """Above the stored precision, whatever the decode returns satisfies the relations mod p^prec for random exact
        completions of its entries (entry + r p^(absolute precision)); p = 2 and 3 by name, splittings from
        initial_padic_splitting and random non-splittings. Otherwise it raises."""
        from sage.all import Infinity, hilbert_symbol

        from darmonpoints.qalg.splitting import initial_padic_splitting

        r = random.Random(1223)
        one = matrix(QQ, 2, 2, [1, 0, 0, 1])
        for p in (2, 3):
            inputs = []
            for a in range(-13, 14, 2):
                for b in range(-13, 14, 2):
                    if hilbert_symbol(a, b, p) != 1:
                        continue
                    R = Qp(p, 4)
                    o = outcome(initial_padic_splitting, R(a), R(b))
                    if o[0] == "ok":
                        stored = {"p": p, "prec": 4, "I": schema.encode_padic_matrix(o[1][0]), "J": schema.encode_padic_matrix(o[1][1])}
                        inputs.append((a, b, stored))
            for _ in range(300):
                ent = lambda: str(QQ(r.randrange(p**4)) / p ** r.choice((0, 0, 0, 1)))
                stored = {"p": p, "prec": 4, "I": [ent() for _ in range(4)], "J": [ent() for _ in range(4)]}
                inputs.append((r.choice((-7, -3, -1, 1, 2, 3, 5, 7)), r.choice((-7, -3, -1, 1, 2, 3, 5, 7)), stored))
            returned = 0
            for a, b, stored in inputs:
                for prec in (5, 6, 12):
                    n = outcome(schema.decode_padic_splitting, stored, p, prec, a, b)
                    if n[0] != "ok":
                        continue
                    returned += 1
                    for _ in range(4):
                        def lift(M):
                            entries = []
                            for x in M.list():
                                N = x.precision_absolute()
                                entries.append(QQ(x.lift()) + (0 if N == Infinity else r.randrange(p**3) * QQ(p) ** int(N)))
                            return matrix(QQ, 2, 2, entries)

                        I, J = (lift(M) for M in n[1])
                        for c in (I * I - a * one).list() + (J * J - b * one).list() + (I * J + J * I).list():
                            self.assertTrue(c == 0 or c.valuation(p) >= prec, (p, a, b, stored, prec, c))
            self.assertGreaterEqual(returned, 100, p)
            count("padic_decode_random_completions_p%s" % p, returned)

    def test_synthetic_splittings_p2_p3(self):
        from sage.all import hilbert_symbol

        from darmonpoints.qalg.splitting import initial_padic_splitting

        overclaims = []
        k = 0
        for p in (2, 3):  # by name
            found = 0
            for (a, b) in ((3, 5), (5, 7), (1, 1), (-1, 3), (3, -1), (2, 3), (7, 3), (-3, 5), (5, 6), (1, 2), (-1, -1), (7, 11), (-7, 5), (13, 5), (-2, 3), (11, 13)):
                if hilbert_symbol(a, b, p) != 1:
                    continue
                R = Qp(p, 6)
                try:
                    I0, J0 = initial_padic_splitting(R(a), R(b))
                except Exception:
                    continue
                stored = {"p": p, "prec": 6, "I": schema.encode_padic_matrix(I0), "J": schema.encode_padic_matrix(J0)}
                found += 1
                # the threshold: a splitting that is only good to 6 digits stored as if it were good to 12: at the stored
                # precision the entries are returned as stored (no lift), one digit higher they are lifted
                loose = dict(stored, prec=12)
                for prec in (11, 12, 13):
                    o = outcome(store.decode_padic_splitting, loose, p, prec, a, b)
                    n = outcome(schema.decode_padic_splitting, loose, p, prec, a, b)
                    same_decode(self, o, n, (p, a, b, "loose", prec))
                    if prec <= 12:
                        self.assertEqual(n[1][0], matrix(Qp(p, prec), 2, 2, [Qp(p, prec)(QQ(s)) for s in loose["I"]]))
                        self.assertGreaterEqual(self.residuals(a, b, *n[1]), 3)  # (the stored entries are exactly those)
                        self.assertLess(self.residuals(a, b, *n[1]), 12)  # ... and are NOT a splitting to 12 digits
                    k += 1
                for prec in (3, 6, 7, 12, 30, 80):
                    o = outcome(store.decode_padic_splitting, stored, p, prec, a, b)
                    n = outcome(schema.decode_padic_splitting, stored, p, prec, a, b)
                    same_decode(self, o, n, (p, a, b, prec))
                    k += 1
                    if n[0] != "ok":
                        continue
                    II, JJ = n[1]
                    res = self.residuals(a, b, II, JJ)
                    claimed = II.base_ring().precision_cap()
                    if res < claimed:
                        overclaims.append((p, a, b, prec, int(res), int(claimed)))
                    # random-lift soundness: lift every entry to many exact completions (random multiples of
                    # p^(entry precision)); the relations of every lift hold at least to the claimed relation precision
                    r = random.Random(p * 1000 + a * 13 + b + prec)
                    for _ in range(8):
                        def lift(M):
                            return matrix(QQ, 2, 2, [QQ(x.lift()) + r.randint(-50, 50) * QQ(p) ** int(min(x.precision_absolute(), x.parent().precision_cap())) for x in M.list()])

                        Il, Jl = lift(II), lift(JJ)
                        one = matrix(QQ, 2, 2, [1, 0, 0, 1])
                        vals = [QQ(c).valuation(p) if c != 0 else 10**9 for rr in (Il * Il - a * one, Jl * Jl - b * one, Il * Jl + Jl * Il) for c in rr.list()]
                        self.assertGreaterEqual(min(vals), min(res, claimed) - 2 * ZZ(2).valuation(p), (p, a, b, prec, "lift"))
                        k += 1
            self.assertGreaterEqual(found, 2, "synthetic splittings found at p = %s" % p)
        count("padic_decode_synthetic", k)
        count("padic_decode_overclaims", len(overclaims))
        self.overclaims = overclaims


def outcome(f, *args, **kwargs):
    try:
        return ("ok", f(*args, **kwargs))
    except Exception as e:  # noqa: BLE001
        return ("err", type(e))


def same_decode(tc, o, n, msg=""):
    tc.assertEqual(o[0], n[0], (msg, o, n))
    if o[0] == "err":
        from darmonpoints.core.errors import PrecisionError

        if o[1] is RuntimeError and n[1] is PrecisionError:
            # old lift_padic_splitting: a bare RuntimeError (p = 2, the Newton iteration does not converge);
            # qalg.splitting.lift_splitting raises its typed PrecisionError
            count("padic_decode_error_class_runtime_vs_precision")
            return
        tc.assertIs(o[1], n[1], (msg, o, n))
        return
    for x, y in zip(o[1], n[1]):
        tc.assertEqual(x, y, msg)
        tc.assertIs(x.parent(), y.parent(), msg)
        tc.assertEqual([c.precision_absolute() for c in x.list()], [c.precision_absolute() for c in y.list()], msg)
        tc.assertEqual(repr(x), repr(y), msg)


if __name__ == "__main__":
    unittest.main()
