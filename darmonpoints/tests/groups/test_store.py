"""groups.store.Store (WP 2a3) and the cases of level_computations' test_arith_group_store / test_store_v2 that do not
need lc data, run on temporary copies of the stored files of datasets/arith_groups_v2 (never written).

The level (p, D, N) = (5, 6, 1) is the one of lc's fixture; the Store is also checked on all 7 stored levels.
"""
import copy
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import sage.all  # noqa: F401
from sage.all import QQ, ZZ

from darmonpoints.core.errors import StoredGroupMismatch
from darmonpoints.groups import schema, store
from darmonpoints.groups.store import NoMagma, Store

from ._helpers import SARITH_LEVELS, STORE, count, dump_counts, require_store, stored_sarith

P, D, N = 5, 6, 1


def tearDownModule():
    dump_counts("test_store")


def copy_level(dst, p, d, n, files=None):
    """Copy the three files of the level (p, d, n) of the stored data into ``dst`` (the same relative paths)."""
    rels = [store.sarith_relpath(p, d, n), store.fuchsian_relpath(d, n), store.fuchsian_relpath(d, p * n)]
    for rel in rels:
        src = Path(STORE) / rel
        tgt = Path(dst) / rel
        tgt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, tgt)
    return rels


class TestStoreReadOnly(unittest.TestCase):
    def test_every_level_loads_and_verifies(self):
        require_store()
        S = Store([STORE])
        k = 0
        for (p, d, n) in SARITH_LEVELS:
            with store.magma_forbidden_block():
                G = S.load(p, d, n, check_orders=False)
                self.assertFalse(G.magma.started())
                done = S.verify(G)
            self.assertGreaterEqual(len(done), 3)
            ref = store.load_group(p, d, n, [STORE])
            self.assertEqual(store.sarithgroup_invariants(G), store.sarithgroup_invariants(ref))
            self.assertEqual(store.arithgroup_invariants(G.large_group()), store.arithgroup_invariants(ref.large_group()))
            self.assertIs(type(G), type(ref))
            k += 1
        self.assertEqual(k, 7)
        count("store_levels_load_verify", k)

    def test_order_basis_callback(self):
        require_store()
        # the callback gives the order of each EO_<D>_<M>: the stored ones are accepted, another one is refused
        def stored_basis(d, m):
            rec = schema.read_record(store.read_json(Path(STORE) / store.fuchsian_relpath(d, m)))
            return list(rec.O_basis)

        S = Store([STORE], order_basis=stored_basis)
        for (p, d, n) in SARITH_LEVELS:
            self.assertIsNotNone(S.load(p, d, n))
        def wrong(d, m):
            return stored_basis(d, 1 if m != 1 else 5) if False else stored_basis(d, 5 if d == 6 and m != 5 else 1)

        S2 = Store([STORE], order_basis=wrong)
        with self.assertRaises(StoredGroupMismatch) as cm:
            S2.load(5, 6, 1)
        self.assertIn("PSL2.json.gz", str(cm.exception))  # the message carries the file
        # check_orders=False ignores the callback
        self.assertIsNotNone(S2.load(5, 6, 1, check_orders=False))
        # no callback: nothing is checked
        self.assertIsNotNone(Store([STORE]).load(5, 6, 1))
        count("store_order_basis")

    def test_find_and_missing(self):
        require_store()
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            copy_level(t2, P, D, N)
            S = Store([t1, t2])
            rel = store.sarith_relpath(P, D, N)
            self.assertEqual(S.find(rel), Path(t2) / rel)
            self.assertIsNone(S.find("sarith/9_9_9/PSL2.json.gz"))
            # the first root wins
            copy_level(t1, P, D, N)
            self.assertEqual(S.find(rel), Path(t1) / rel)
            # a level that is not stored
            self.assertIsNone(S.load(7, 6, 1))
            # PGL grouptype is not stored
            self.assertIsNone(S.load(P, D, N, grouptype="SL2"))
            # roots are read in order: Gn missing from the file's root is an error naming the file
            os.remove(Path(t1) / store.fuchsian_relpath(D, N))
            os.remove(Path(t2) / store.fuchsian_relpath(D, N))
            with self.assertRaises(StoredGroupMismatch) as cm:
                S.load(P, D, N)
            self.assertIn("is missing", str(cm.exception))
        self.assertIs(Store.first_difference, store.first_difference)
        self.assertIsNone(Store.first_difference({"a": [1, 2]}, {"a": [1, 2]}))
        self.assertEqual(Store.first_difference({"a": [1, 2]}, {"a": [1, 3]}), "a.1: 2 != 3")
        count("store_find_missing")

    def test_constructor_defaults(self):
        S = Store(["a", Path("b")])
        self.assertEqual(S.roots, [Path("a"), Path("b")])
        self.assertIsNone(S.write_root)
        self.assertIsNone(S.order_basis)
        S = Store(["a"], write_root="w", order_basis=len)
        self.assertEqual(S.write_root, Path("w"))
        self.assertIs(S.order_basis, len)
        with self.assertRaises(ValueError):
            Store(["a"]).save(None, 6)
        count("store_constructor")


class TestStoreTemporaryCopy(unittest.TestCase):
    def setUp(self):
        require_store()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "arith_groups"
        copy_level(self.root, P, D, N)
        self.S = Store([self.root])

    def load(self):
        return self.S.load(P, D, N, check_orders=False)

    def tamper(self, relpath, change):
        path = self.root / relpath
        data = store.read_json(path)
        change(data)
        path.unlink()
        store.write_json_once(path, data)

    def test_rebuilds_without_magma_and_reproduces_the_stored_data(self):
        with store.magma_forbidden_block():
            G = self.load()
            self.assertFalse(G.magma.started())
            done = self.S.verify(G)
            self.assertGreaterEqual(len(done), 3)
            self.assertFalse(G.magma.started())

    def test_word_problem_works_after_reload(self):
        from darmonpoints.groups.words import multiply_out

        Gn = self.load().large_group()
        x = Gn.gen(1).quaternion_rep * Gn.gen(2).quaternion_rep ** -1
        word = Gn.get_word_rep(x)
        Ugens = [g.quaternion_rep for g in Gn.gens()]
        self.assertIn(multiply_out(word, Ugens, Gn.B.one()), (x, -x))

    def test_padic_splitting_is_hensel_lifted_without_magma(self):
        G = self.load()
        _, II, JJ, KK = G.local_splitting(400)
        a, b = G.Gn.B.invariants()
        one = II.parent()(1)
        self.assertEqual(II.base_ring().precision_cap(), 400)
        self.assertEqual(II * II, a * one)
        self.assertEqual(JJ * JJ, b * one)
        self.assertFalse(G.magma.started())

    def test_changed_generator_is_detected(self):
        self.tamper(store.fuchsian_relpath(D, N), lambda d: d["Ugens"].__setitem__(0, ["1", "1", "0", "0"]))
        with self.assertRaises(StoredGroupMismatch):
            self.load()

    def test_changed_translation_word_is_detected(self):
        self.tamper(store.fuchsian_relpath(D, P * N), lambda d: d["translate"][0].append(1))
        with self.assertRaises(StoredGroupMismatch):
            self.load()

    def test_changed_recorded_invariants_are_detected(self):
        self.tamper(store.fuchsian_relpath(D, N), lambda d: d["checks"]["words"].__setitem__(0, d["checks"]["words"][0] + [1, -1]))
        G = self.load()
        with self.assertRaises(StoredGroupMismatch):
            self.S.verify(G)

    def test_wrong_wp_is_detected(self):
        self.tamper(store.sarith_relpath(P, D, N), lambda d: d.__setitem__("wp", ["1", "0", "0", "0"]))
        with self.assertRaises(TypeError):  # BigArithGroup_class.set_wp rejects it
            self.load()

    def test_other_order_is_detected(self):
        G = self.load()
        B = G.Gn.B
        other = [B(1), 5 * B.gen(0), B.gen(1), B.gen(2)]
        with self.assertRaises((StoredGroupMismatch, ValueError)):
            store.validate_arithgroup(G.large_group(), expected_order_basis=other)

    def test_files_are_never_overwritten(self):
        path = self.root / store.sarith_relpath(P, D, N)
        before = path.read_bytes()
        self.assertFalse(store.write_json_once(path, {"something": "else"}))
        self.assertEqual(path.read_bytes(), before)

    def test_export_of_rebuilt_group_is_the_stored_data(self):
        G = self.load()
        stored = store.read_json(self.root / store.fuchsian_relpath(D, N))
        self.assertEqual(store.payload(store.export_arithgroup(G.large_group())), store.payload(stored))
        self.assertEqual(store.payload(schema.fuchsian_data(G.large_group())), store.payload(stored))
        stored = store.read_json(self.root / store.sarith_relpath(P, D, N))
        self.assertEqual(store.payload(store.export_sarithgroup(G)), store.payload(stored))
        self.assertEqual(store.payload(schema.sarith_data(G)), store.payload(stored))
        count("store_ported_lc_cases", 11)


class TestStoreSave(unittest.TestCase):
    def setUp(self):
        require_store()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "src"
        self.dst = Path(tmp.name) / "dst"
        copy_level(self.src, P, D, N)
        self.dst.mkdir()
        self.G = Store([self.src]).load(P, D, N, check_orders=False)

    def files(self, root):
        return sorted(str(p.relative_to(root)) for p in Path(root).rglob("*.json.gz"))

    def test_save_writes_three_verified_files_and_returns_the_rebuilt_group(self):
        S = Store([self.dst], write_root=self.dst)
        with store.magma_forbidden_block():
            H = S.save(self.G, D, seed=11)
        self.assertEqual(
            self.files(self.dst),
            sorted([store.sarith_relpath(P, D, N), store.fuchsian_relpath(D, N), store.fuchsian_relpath(D, P * N)]),
        )
        # what was written is what the group exports (and the stored data of the source: it was rebuilt from it)
        for rel in self.files(self.dst):
            new = store.read_json(self.dst / rel)
            old = store.read_json(self.src / rel)
            self.assertEqual(store.payload(new), store.payload(old), rel)
            self.assertEqual(new["schema_version"], 2)
            self.assertIn("checks", new)
            self.assertEqual(new["header"]["seed"], 11)
        sd = store.read_json(self.dst / store.sarith_relpath(P, D, N))
        self.assertEqual(sd["files"], {"Gn": store.fuchsian_relpath(D, N), "Gpn": store.fuchsian_relpath(D, P * N)})
        self.assertEqual(store.sarithgroup_invariants(H), store.sarithgroup_invariants(self.G))
        count("store_save")

    def test_first_writer_wins(self):
        S = Store([self.dst], write_root=self.dst)
        S.save(self.G, D, seed=1)
        before = {f: (self.dst / f).read_bytes() for f in self.files(self.dst)}
        H = S.save(self.G, D, seed=2)
        after = {f: (self.dst / f).read_bytes() for f in self.files(self.dst)}
        self.assertEqual(before, after)
        self.assertIsNotNone(H)
        self.assertEqual(store.read_json(self.dst / store.sarith_relpath(P, D, N))["header"]["seed"], 1)
        # another root that already has the files: nothing is written to the write root
        dst2 = self.dst.parent / "dst2"
        dst2.mkdir()
        S2 = Store([self.src], write_root=dst2)
        S2.save(self.G, D)
        self.assertEqual(self.files(dst2), [])
        # a Fuchsian file already present is reused, only the missing ones are written
        dst3 = self.dst.parent / "dst3"
        shutil.copytree(self.dst, dst3)
        os.remove(dst3 / store.sarith_relpath(P, D, N))
        before_f = {f: (dst3 / f).read_bytes() for f in self.files(dst3)}
        Store([dst3], write_root=dst3).save(self.G, D, seed=5)
        self.assertEqual(len(self.files(dst3)), 3)
        for f, b in before_f.items():
            self.assertEqual((dst3 / f).read_bytes(), b)
        count("store_first_writer")

    def test_explicit_root_argument(self):
        S = Store([])  # no write_root
        with self.assertRaises(ValueError):
            S.save(self.G, D)
        S.save(self.G, D, root=self.dst)
        self.assertEqual(len(self.files(self.dst)), 3)

    def test_failed_verification_removes_the_written_files(self):
        Gn = self.G.large_group()
        g0 = Gn.Ugens[0]
        Gn.Ugens[0] = 2 * g0  # the exported data is now inconsistent: loading it back fails
        S = Store([self.dst], write_root=self.dst)
        with self.assertRaises(StoredGroupMismatch):
            S.save(self.G, D)
        self.assertEqual(self.files(self.dst), [])
        count("store_failed_verification_cleanup")

    def test_failed_verification_without_verify_keeps_nothing_inconsistent_unchecked(self):
        # verify=False skips verify_stored_group but the reload still validates the data: an inconsistent group fails
        Gn = self.G.large_group()
        Gn.Ugens[0] = 2 * Gn.Ugens[0]
        S = Store([self.dst], write_root=self.dst)
        with self.assertRaises(StoredGroupMismatch):
            S.save(self.G, D, verify=False)
        self.assertEqual(self.files(self.dst), [])

    def test_pari_group_with_missing_fuchsian_files_writes_nothing(self):
        # a group computed with PARI whose Fuchsian groups are not stored: NotImplementedError, nothing written
        self.G.large_group().__dict__["_stored_data"]["header"]["backend"] = "pari"
        S = Store([self.dst], write_root=self.dst)
        with self.assertRaises(NotImplementedError):
            S.save(self.G, D)
        self.assertEqual(self.files(self.dst), [])

    def test_hecke_reps_are_stored(self):
        Gn = self.G.large_group()
        reps = Gn.get_hecke_reps(7, use_magma=False)
        entry = store.hecke_reps_entry(reps, "pari", note="test")
        S = Store([self.dst], write_root=self.dst)
        H = S.save(self.G, D, hecke_reps={7: entry})
        d = store.read_json(self.dst / store.sarith_relpath(P, D, N))
        self.assertEqual(list(d["hecke_reps"]), ["7"])
        self.assertEqual(d["hecke_reps"]["7"]["reps"], entry["reps"])
        self.assertEqual(store.stored_hecke_reps_entry(H, 7)["reps"], entry["reps"])
        count("store_hecke_reps")


if __name__ == "__main__":
    unittest.main()
