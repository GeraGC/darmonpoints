"""Compat smoke tests of the lc <-> darmonpoints interface (INTERFACE_FREEZE.md of the rewrite, WP 0g).

They import every symbol that level-computations, the investigations, the exporter and PhD_tests import from
darmonpoints (census of 2026-12-22), check the signatures against ``frozen_interface.json`` (recorded on the baseline
5557b08) and the bit-for-bit conventions against ``goldens.json``:

    C1   our_sqrt / our_nroot root order           C10-C11  embedding order and labels (needs lc, GP, datasets)
    C12  Je/Jo code naming (J-value layout)        C13      lift-free formulas Jp, Jq, Jn
    C14  integer precision in file names (needs lc)

Run (Sage environment; lc worktree/clone on PYTHONPATH for the lc parts, which are skipped without it, or fail with COMPAT_REQUIRE_LC=1):

    sage -python -m unittest darmonpoints.tests.compat.test_interface_freeze

No Magma is used. A signature change is a deliberate interface change: update INTERFACE_FREEZE.md, regenerate with
``gen_goldens.py`` only on the reference tree.
"""
import sage.all  # noqa: F401  (load Sage before darmonpoints)
import importlib
import inspect
import json
import os
import unittest

from sage.all import GF, QQ, ZZ, PolynomialRing, Qp

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = json.load(open(os.path.join(HERE, "frozen_interface.json")))
GOLD = json.load(open(os.path.join(HERE, "goldens.json")))


def _sig(obj):
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return None


def _compatible(actual, frozen):
    """Same signature, or ``frozen`` plus trailing parameters that all have defaults (backward compatible)."""
    if actual == frozen:
        return True
    if actual is None or frozen is None or not frozen.endswith(")") or not actual.startswith(frozen[:-1]):
        return False
    extra = actual[len(frozen) - 1:-1]
    if frozen == "()":
        return False
    parts = [x.strip() for x in extra.lstrip(", ").split(",") if x.strip()]
    return extra.startswith(",") and all("=" in x or x.startswith("*") for x in parts)


def _skip_or_fail(case, msg):
    """Skip when lc / the datasets are missing, unless COMPAT_REQUIRE_LC=1 (Stage 1 CI), where a missing prerequisite fails."""
    if os.environ.get("COMPAT_REQUIRE_LC") == "1":
        case.fail("COMPAT_REQUIRE_LC=1 but a prerequisite is missing: " + msg)
    case.skipTest(msg)


def _try_import(name):
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


class TestFrozenSymbols(unittest.TestCase):
    def test_every_symbol_imports_with_its_signature(self):
        bad = []
        for full, rec in FROZEN["symbols"].items():
            mod, name = full.rsplit(".", 1)
            if rec["kind"] == "missing_in_baseline":
                continue  # a census use of a name the baseline does not define (stale script)
            try:
                obj = getattr(importlib.import_module(mod), name)
            except (ImportError, AttributeError) as e:
                bad.append((full, "missing", repr(e)))
                continue
            if rec["kind"] in ("class", "callable") and rec["signature"] is not None:
                if not _compatible(_sig(obj), rec["signature"]):
                    bad.append((full, "signature", _sig(obj), rec["signature"]))
        self.assertEqual(bad, [])

    def test_member_signatures(self):
        bad = []
        for full, rec in FROZEN["members"].items():
            cls, n = full.rsplit(".", 1)
            mod, cn = cls.rsplit(".", 1)
            C = getattr(importlib.import_module(mod), cn)
            m = inspect.getattr_static(C, n, None)
            if rec is None:
                continue
            if m is None:
                bad.append((full, "missing"))
                continue
            cm = type(m).__name__ == "CachedMethod"
            f = getattr(C, n).f if cm else getattr(m, "__func__", m)
            if not _compatible(_sig(f), rec["signature"]) or cm != rec["cached_method"]:
                bad.append((full, _sig(f), rec["signature"]))
        self.assertEqual(bad, [])

    def test_bigarithgroup_basis_kwargs(self):
        """GnBasis/GpnBasis are renamed to O_magma by BigArithGroup_class, Omax_magma is read by ArithGroup_rationalquaternion."""
        from darmonpoints import arithgroup, sarithgroup
        src = inspect.getsource(sarithgroup.BigArithGroup_class.__init__)
        self.assertIn('kwargs.pop("GnBasis", None)', src)
        self.assertIn('kwargs.pop("GpnBasis", None)', src)
        self.assertIn('kwargs.get("Omax_magma", None)', inspect.getsource(arithgroup))
        self.assertIn("**kwargs", _sig(sarithgroup.BigArithGroup))

    def test_hecke_reps_cache_hook(self):
        """lc seeds Gn.get_hecke_reps with ``set_cache(value, ell, True, None, False)`` (hecke_killers.install_hecke_reps)."""
        from darmonpoints.arithgroup_generic import ArithGroup_generic
        c = ArithGroup_generic.get_hecke_reps
        self.assertEqual(type(c).__name__, "CachedMethodCaller")
        self.assertEqual(list(inspect.signature(c.f).parameters), ["self", "l", "use_magma", "g0", "progress"])
        self.assertTrue(callable(c.set_cache))

    def test_arithgroup_io_readers_and_magma_seam(self):
        from darmonpoints import arithgroup_io as gio
        for n in ("import_arithgroup", "import_sarithgroup", "export_arithgroup", "export_sarithgroup",
                  "validate_arithgroup", "LazyMagma", "as_lazy_magma", "MagmaForbiddenError", "StoredGroupMismatch",
                  "FORBID_MAGMA_ENV", "encode_real", "decode_real", "encode_quaternion", "decode_quaternion"):
            self.assertTrue(hasattr(gio, n), n)
        self.assertEqual(gio.FORBID_MAGMA_ENV, "DARMONPOINTS_FORBID_MAGMA")
        # store contract after WP 0c: writers produce schema 2, readers accept 1 and 2 forever
        self.assertEqual(gio.SCHEMA_VERSION, 2)
        self.assertIn(1, gio.READABLE_SCHEMA_VERSIONS)
        self.assertIn(2, gio.READABLE_SCHEMA_VERSIONS)
        self.assertFalse(issubclass(gio.MagmaForbiddenError, ImportError))


def _b1_field(p, prec=30):
    delta = next(a for a in range(2, p) if not GF(p)(a).is_square())
    x = PolynomialRing(QQ, "x").gen()
    Q = Qp(p, prec)
    return Qp(p, prec).extension((x * x - delta).change_ring(Q), names="g"), delta


def _coords(s):
    return [str(c.add_bigoh(12)) for c in s.polynomial().list()]


class TestC1RootOrder(unittest.TestCase):
    """C1: our_sqrt returns the first root in the enumeration order; the sign of sqrt(4D) fixes the B1 embedding."""

    def test_our_sqrt_order(self):
        from darmonpoints.util import our_sqrt
        for p_str, rec in GOLD["C1"].items():
            K, delta = _b1_field(int(p_str))
            self.assertEqual(delta, rec["delta"])
            for D in (5, 8, 53, 77, 12, 21):
                try:
                    r = our_sqrt(K(4 * D), return_all=True)
                except ValueError:
                    r = []
                self.assertEqual([_coords(s) for s in r], rec[f"sqrt4D_{D}"], (p_str, D))
            self.assertEqual([_coords(s) for s in our_sqrt(K(delta), return_all=True)], rec["sqrt_delta"])
            self.assertEqual(_coords(our_sqrt(K(delta))), rec["first_sqrt_delta"])
            self.assertEqual(_coords(our_sqrt(K(delta))), rec["sqrt_delta"][0])

    def test_our_nroot_order(self):
        from darmonpoints.util import our_nroot
        for p_str, rec in GOLD["C1"].items():
            K, _ = _b1_field(int(p_str))
            try:
                r = our_nroot(K(1), 3, return_all=True)
            except ValueError:
                r = []
            self.assertEqual([_coords(s) for s in r], rec["cuberoots_of_1"], p_str)


class TestC12C13JValueFormulas(unittest.TestCase):
    """C12 (code naming: Je = Jeven*J0, Jo = Jodd) and C13 (multiplicative lift-free formulas), on rationals."""

    def setUp(self):
        self.dvkw = _try_import("dvk_wrappers")
        if self.dvkw is None:
            _skip_or_fail(self, "level-computations not on PYTHONPATH")

    def test_parity_naming_layout(self):
        Jeven, Jodd, J0 = QQ(2), QQ(3), QQ(5)
        Jp, Jm, Je, Jo = self.dvkw.dvk_J_values_mult((Jeven, Jodd, J0, 1))
        self.assertEqual((Jp, Jm, Je, Jo), (QQ(10) / 3, QQ(30), QQ(10), QQ(3)))

    def test_lift_free(self):
        from level_computations import lift_free
        Jeven, Jodd, J0, p = QQ(2), QQ(3), QQ(5), 7
        Jp, Jq = self.dvkw.dvk_J_lift_free((Jeven, Jodd, J0, 1), p)
        self.assertEqual((Jp, Jq), (Jeven * J0 / Jodd, Jeven / Jodd ** p))
        self.assertEqual(lift_free.lift_free_components({"Jeven": Jeven, "Jodd": Jodd, "J0": J0}, p), {"Jp": Jp, "Jq": Jq})
        self.assertEqual(lift_free.LIFT_FREE_PARITIES, ("Jp", "Jq"))
        Jn = self.dvkw.dvk_J_n((Jeven, Jodd, J0, 1), p)
        self.assertEqual(Jn, (Jeven * Jodd) ** 3 * J0 ** 4)
        self.assertEqual(Jn, Jp ** 4 / Jq)  # Jn = Jp^((p+1)/2) / Jq

    def test_field_convention_B1(self):
        from level_computations import field_convention as fc
        self.assertEqual(fc.CONVENTION, "B1")
        self.assertEqual([fc.least_nonresidue(p) for p in (3, 5, 7, 11, 13)], [2, 2, 3, 2, 2])
        K = fc.convention_field(7, 30)
        self.assertEqual(fc.field_poly(K), (QQ(-3), QQ(0), QQ(1)))
        # sqrt(4D) sign relative to B1 is computed with our_sqrt (C1)
        self.assertIn(fc.sqrt_sign(K, 12), (1, -1))


class TestC10C11C14Labels(unittest.TestCase):
    def setUp(self):
        self.el = _try_import("level_computations.embedding_labels")
        if self.el is None or GOLD.get("lc") is None:
            _skip_or_fail(self, "level-computations or the lc goldens are not available")
        try:
            self.data = self.el.precomputed_data()
        except Exception as e:  # datasets not mounted
            _skip_or_fail(self, f"datasets not available: {e!r}")

    def test_precomputed_files_unchanged(self):
        self.assertEqual(self.data["sha256"], GOLD["lc"]["precomputed_sha256"])

    def test_labels_and_embedding_order(self):
        import hashlib
        gp = self.el.gp_session()
        for key, rec in GOLD["lc"]["tables"].items():
            _, B, N, D = key.split("_")
            t = self.el.embedding_table(int(B), int(N), int(D), gp=gp, data=self.data)
            self.assertEqual([[list(S), c] for S, c in t["labels"]], rec["labels"], key)
            self.assertEqual(hashlib.sha256(json.dumps(t["embeddings"]).encode()).hexdigest(), rec["embeddings_sha256"], key)

    def test_precision_in_file_names(self):
        """C14: integer digits (P200/P500/P700 are 200/500/700) in ``<emb>_<precision>_<session>.sobj``."""
        from db_handlers.jvalues_db import JValuesDB
        path = JValuesDB.file_path(7, 6, 5, 5, 77, 3, 700, "261118_101010", database_path="/x")
        self.assertEqual(str(path), "/x/7_6_5/5/77/3_700_261118_101010.sobj")
        self.assertEqual(JValuesDB._parse_filename(path.name), (3, 700, "261118_101010"))


if __name__ == "__main__":
    unittest.main()
