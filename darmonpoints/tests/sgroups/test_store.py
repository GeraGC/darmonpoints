"""WP 2c part iii: ``sgroups.store`` on the 7 stored levels (p = 3, 5, 7) against ``groups.store`` and the old object:
load, invariants, verify, save (round trip of the stored payload), the ``Store`` class, the failure paths of ``save``."""
import json
import os
import tempfile
import unittest
from unittest import mock

import sage.all  # noqa: F401
from sage.all import QQ, ZZ

from darmonpoints.core.errors import StoredGroupMismatch
from darmonpoints.groups import store as gstore
from darmonpoints.sgroups import store as S
from darmonpoints.sgroups.bigarith import BigArithGroup

from . import _store_helpers as sh
from ._helpers import SARITH_LEVELS, STORE, count, dump_counts, isolated, old_group, require_store


def tearDownModule():
    dump_counts("test_store")


def loaded(level):
    require_store()
    return S.load(*level, [STORE])


def fuchsian_only(tmp, D, *Ms):
    for M in Ms:
        rel = gstore.fuchsian_relpath(D, M)
        sh.write(tmp, rel, sh.read(rel))


@isolated
class TestLoad(unittest.TestCase):
    def test_load_and_invariants_equal_the_old_ones(self):
        for level in SARITH_LEVELS:
            G = loaded(level)
            self.assertIs(type(G), BigArithGroup)
            old = old_group(level)
            inv = S.sarithgroup_invariants(G)
            self.assertEqual(inv, gstore.sarithgroup_invariants(old), level)
            self.assertEqual(inv, sh.sarith_data(level)["checks"], level)
            self.assertIs(S.invariants, S.sarithgroup_invariants)
            self.assertEqual((G.p, G.discriminant, G.level), level)
            self.assertIs(S.validate_sarithgroup(G), True)
            count("load.levels")

    def test_invariants_do_not_depend_on_the_current_precision(self):
        for level in ((5, 6, 1), (7, 6, 5), (3, 10, 1)):
            G = loaded(level)
            want = sh.sarith_data(level)["checks"]
            G.get_embedding(300)
            G.local_splitting(300)
            self.assertEqual(S.sarithgroup_invariants(G), want, level)
            self.assertIs(S.validate_sarithgroup(G), True)
            count("invariants.after_raise")

    def test_stored_hecke_reps_are_installed(self):
        G = loaded((5, 6, 1))
        entries = sh.sarith_data((5, 6, 1))["hecke_reps"]
        self.assertEqual(len(entries), 22)
        for ls, entry in entries.items():
            with mock.patch("darmonpoints.groups.hecke_reps.hecke_reps", side_effect=AssertionError("searched")):
                reps = G.Gn.get_hecke_reps(ZZ(ls))
            self.assertEqual([[str(c) for c in r.coefficient_tuple()] for r in reps], entry["reps"], ls)
            self.assertIn(ZZ(ls), G.Gpn._stored_hecke_g0_hints)
            count("load.hecke_reps")

    def test_missing_level_and_store_class(self):
        require_store()
        self.assertIsNone(S.load(5, 6, 11, [STORE]))
        st = S.Store([STORE])
        self.assertIsNone(st.load_sarith(5, 6, 11))
        G = st.load_sarith(3, 10, 7)
        self.assertIs(type(G), BigArithGroup)
        # the base class is unchanged: the old object
        self.assertEqual(type(st.load(3, 10, 7)).__name__, "BigArithGroup_class")
        self.assertEqual(st.verify.__func__, gstore.Store.verify)
        count("store_class")

    def test_order_basis_callback(self):
        data = sh.sarith_data((3, 10, 7))
        basis = {7: data["Gn_O_basis"], 21: data["Gpn_O_basis"]}

        def good(D, M):
            return [[QQ(c) for c in v] for v in basis[M]]

        self.assertIsNotNone(S.Store([STORE], order_basis=good).load_sarith(3, 10, 7))
        bad = S.Store([STORE], order_basis=lambda D, M: good(D, 7))
        with self.assertRaises(StoredGroupMismatch):
            bad.load_sarith(3, 10, 7)
        self.assertIsNotNone(bad.load_sarith(3, 10, 7, check_orders=False))
        count("order_basis")


@isolated
class TestVerify(unittest.TestCase):
    def test_verify_every_level(self):
        for level in SARITH_LEVELS:
            G = loaded(level)
            ref = os.path.join(STORE, sh.sarith_rel(level))
            done = S.verify(G, reference_path=ref)
            self.assertEqual(len(done), 5, done)
            self.assertEqual(S.verify(G), done[:-1])
            count("verify.levels")

    def test_verify_reports_the_fuchsian_files_it_could_not_compare(self):
        require_store()
        rec, Gn, Gpn = gstore.Store([STORE]).load_parts(5, 6, 1)
        done = S.verify(BigArithGroup.from_parts(rec, Gn, Gpn))
        self.assertEqual(done[:2], ["validate_sarithgroup", "S-arithmetic data round trip"])
        self.assertEqual([d.split(",")[0] for d in done[2:]], ["Gn: skipped", "Gpn: skipped"], done)
        count("verify.skipped")

    def test_verify_fails_on_each_part(self):
        level = (5, 6, 1)
        # reference of a conjugate embedding
        G = loaded(level)
        data = sh.sarith_data(level)
        data["padic_splitting"] = sh.conjugated(data["padic_splitting"], [1, 0, 0, 2])
        with tempfile.TemporaryDirectory() as tmp:
            path = sh.write(tmp, "ref.json.gz", data)
            with self.assertRaises(StoredGroupMismatch) as cm:
                S.verify(G, reference_path=path)
            self.assertIn("not congruent", str(cm.exception))
        # the Fuchsian files: checks, then payload
        for key, fn in (
            ("Gn", lambda d: d["checks"]["relation_matrix"][0].__setitem__(0, d["checks"]["relation_matrix"][0][0] + 1)),
            ("Gpn", lambda d: d["checks"]["words"][0].append(1)),
            ("Gn", lambda d: d["Omax_basis"].reverse()),
        ):
            G = loaded(level)
            with tempfile.TemporaryDirectory() as tmp:
                fd = sh.read(data["files"][key])
                fn(fd)
                G._files = dict(G._files, **{key: sh.write(tmp, data["files"][key], fd)})
                with self.assertRaises(StoredGroupMismatch) as cm:
                    S.verify(G)
                self.assertTrue(str(cm.exception).startswith(key + ":"), str(cm.exception))
            count("verify.tampered_fuchsian")
        # no recorded invariants
        G = loaded(level)
        del G._record.extra["checks"]
        with self.assertRaises(StoredGroupMismatch) as cm:
            S.verify(G)
        self.assertIn("no recorded invariants", str(cm.exception))


@isolated
class TestSave(unittest.TestCase):
    def test_round_trip_of_the_stored_payload(self):
        for level in SARITH_LEVELS:
            G = loaded(level)
            with tempfile.TemporaryDirectory() as tmp:
                H = S.save(G, tmp)
                self.assertIs(type(H), BigArithGroup)
                files = gstore.stored_files(tmp)
                self.assertEqual(len(files), 3, files)
                for rel in files:
                    a, b = gstore.read_json(os.path.join(tmp, rel)), sh.read(rel)
                    self.assertEqual(gstore.payload(a), gstore.payload(b), (level, rel))
                    self.assertEqual(a["checks"], b["checks"], (level, rel))
                    self.assertEqual(a["header"]["backend"], b["header"]["backend"])
                    if rel.startswith("sarith"):
                        self.assertEqual(a["files"], b["files"])
                    count("save.files")
                # the old loader reads what was written
                old = gstore.load_group(*level, [tmp])
                self.assertEqual(gstore.sarithgroup_invariants(old), sh.sarith_data(level)["checks"])
            count("save.levels")

    def test_the_stored_splitting_is_written_after_the_precision_was_raised(self):
        for level in ((5, 6, 1), (7, 6, 5)):
            G = loaded(level)
            G.get_embedding(300)
            with tempfile.TemporaryDirectory() as tmp:
                S.save(G, tmp)
                a = gstore.read_json(os.path.join(tmp, sh.sarith_rel(level)))
            self.assertEqual(a["padic_splitting"], sh.sarith_data(level)["padic_splitting"])
            self.assertEqual(a["checks"], sh.sarith_data(level)["checks"])
            count("save.after_raise")

    def test_existing_entry_is_not_written_again(self):
        G = loaded((5, 6, 1))
        with tempfile.TemporaryDirectory() as tmp:
            H = S.save(G, tmp, roots=[STORE])
            self.assertEqual(gstore.stored_files(tmp), [])
            self.assertEqual(H.wp(), G.wp())
        count("save.existing")

    def test_hecke_reps_are_stored(self):
        G = loaded((3, 10, 1))
        reps = G.Gn.get_hecke_reps(7)
        with tempfile.TemporaryDirectory() as tmp:
            H = S.save(G, tmp, hecke_reps={7: gstore.hecke_reps_entry(reps, "pari")})
            self.assertEqual(H.Gn.get_hecke_reps(7), reps)
            self.assertIn("hecke_reps", gstore.read_json(os.path.join(tmp, sh.sarith_rel((3, 10, 1)))))
        # a wrong entry: the files written are removed
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(StoredGroupMismatch):
                S.save(G, tmp, hecke_reps={7: gstore.hecke_reps_entry(reps[:3], "pari")})
            self.assertEqual(gstore.stored_files(tmp), [])
        count("save.hecke_reps")

    def test_failed_verification_removes_the_files_written_and_only_those(self):
        G = loaded((3, 10, 1))
        with tempfile.TemporaryDirectory() as tmp:
            fuchsian_only(tmp, 10, 1)
            with mock.patch.object(S, "verify_stored_group", side_effect=StoredGroupMismatch("boom")):
                with self.assertRaises(StoredGroupMismatch):
                    S.save(G, tmp)
            self.assertEqual(gstore.stored_files(tmp), [gstore.fuchsian_relpath(10, 1)])
            with mock.patch.object(S, "verify_stored_group", side_effect=StoredGroupMismatch("boom")):
                S.save(G, tmp, verify=False)
            self.assertEqual(len(gstore.stored_files(tmp)), 3)
        count("save.failed_verification")

    def test_from_scratch_with_stored_fuchsian_groups(self):
        for level in ((5, 6, 1), (3, 10, 1), (5, 6, 7), (3, 14, 5)):
            p, D, N = level
            require_store()
            st = gstore.Store([STORE])
            Gn, Gpn = st.load_fuchsian(D, N), st.load_fuchsian(D, p * N)
            Gpn.B = Gn.B
            G = BigArithGroup.from_orders(p, D, N, Gn=Gn, Gpn=Gpn, seed=1)
            with tempfile.TemporaryDirectory() as tmp:
                H = S.save(G, tmp)
                self.assertEqual(len(gstore.stored_files(tmp)), 3)
                self.assertEqual(H.wp(), G.wp())
                self.assertEqual(H.get_BT_reps(), G.get_BT_reps())
                self.assertEqual(S.sarithgroup_invariants(H), S.sarithgroup_invariants(G, prec=200))
                data = gstore.read_json(os.path.join(tmp, sh.sarith_rel(level)))
                self.assertEqual((data["header"]["backend"], data["padic_splitting"]["prec"]), ("pari", 200))
                self.assertEqual(S.check_stored_splitting(data).relations, "ok")
                self.assertEqual(S.verify(H)[0], "validate_sarithgroup")
            self.assertEqual(S.verify(G), ["validate_sarithgroup"])
            with self.assertRaises(ValueError):
                S.verify(G, reference_path=os.path.join(STORE, sh.sarith_rel(level)))
            count("save.from_scratch")

    def test_from_scratch_groups_of_layout_b(self):
        require_store()
        G = BigArithGroup.from_orders(5, 6, 1, seed=1)
        with self.assertRaises(NotImplementedError) as cm:
            S.export(G)
        self.assertIn("EO_6_5", str(cm.exception))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(NotImplementedError):
                S.save(G, tmp)
            self.assertEqual(gstore.stored_files(tmp), [])
            # on stored Fuchsian files of another presentation: rejected, the entry written is removed
            fuchsian_only(tmp, 6, 1, 5)
            with self.assertRaises(StoredGroupMismatch):
                S.save(G, tmp)
            self.assertEqual(gstore.stored_files(tmp), [gstore.fuchsian_relpath(6, 1), gstore.fuchsian_relpath(6, 5)])
            data = S.export(G, roots=[tmp])
            self.assertEqual(data["p"], 5)
        count("save.layout_b")

    def test_not_storable(self):
        for G in (BigArithGroup.from_orders(5, 1, 11, seed=1), BigArithGroup.from_orders(5, 6, 1, use_shapiro=True, seed=1)):
            with tempfile.TemporaryDirectory() as tmp:
                for call in (lambda: S.export(G), lambda: S.save(G, tmp)):
                    with self.assertRaises(NotImplementedError):
                        call()
                self.assertEqual(os.listdir(tmp), [])
        with self.assertRaises(NotImplementedError):
            S.sarithgroup_invariants(BigArithGroup.from_orders(5, 1, 11, seed=1))
        count("save.not_storable")

    def test_export_equals_the_old_export(self):
        for level in SARITH_LEVELS:
            G = loaded(level)
            self.assertEqual(gstore.payload(S.export(G)), gstore.payload(gstore.export_sarithgroup(old_group(level))), level)
            count("export.levels")


class TestNames(unittest.TestCase):
    def test_aliases_and_private_copies(self):
        from darmonpoints.sgroups import _validate

        self.assertIs(S.validate, S.validate_sarithgroup)
        self.assertIs(S.export_sarithgroup, S.export)
        self.assertIs(S.save_group, S.save)
        self.assertIs(S.verify_stored_group, S.verify)
        for D, M, g in ((6, 1, "PSL2"), (14, 15, "SL2")):
            self.assertEqual(_validate.fuchsian_relpath(D, M, g), gstore.fuchsian_relpath(D, M, g))
        for a, b in (({"a": [1]}, {"a": [2]}), ([1], [1, 2]), (1, "1"), ({"a": 1}, {"b": 1}), ([1], [1])):
            self.assertEqual(_validate.first_difference(a, b), gstore.first_difference(a, b))
        with self.assertRaises(TypeError):
            S.validate_sarithgroup(object())
        count("names")


if __name__ == "__main__":
    unittest.main()
