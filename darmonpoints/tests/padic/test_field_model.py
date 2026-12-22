"""Equivalence tests of darmonpoints.padic.field_model against level-computations (field_convention.py,
lift_free.embed_sqrt, util.padic_field_maps / field_automorphisms, class_fields.padic_embeddings / embed), bit for bit.

Inputs: every (p, field modulus, precision cap, D) of the stored J-value files (datasets/json/J_values, the fields
table of each file and D = Dco, Dcy from its name, parsed with the 0d file-name parser), and seeded random (p, D).
Needs lc on PYTHONPATH and the datasets (DARMON_DATASETS or DATASETS, default ~/DarmonVonk/datasets): skipped
without them, failure with COMPAT_REQUIRE_LC=1 when the default location is missing (an explicit location without
datasets skips).
"""
import glob
import gzip
import json
import os
import re
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, NumberField, PolynomialRing, kronecker

from darmonpoints.core.errors import FieldMismatchError
from darmonpoints.padic import field_model as fm
from darmonpoints.tests.padic._helpers import PRIMES, count, dump_counts, fingerprint, random_integral, run, seeded

REQUIRE = os.environ.get("COMPAT_REQUIRE_LC") == "1"
# DARMON_DATASETS (the name the core tests use) or DATASETS overrides the location; a location given explicitly that
# holds no datasets skips the stored-data tests, the default location missing fails under COMPAT_REQUIRE_LC=1
DATASETS_ENV = os.environ.get("DARMON_DATASETS") or os.environ.get("DATASETS")
DATASETS = DATASETS_ENV or os.path.expanduser("~/DarmonVonk/datasets")

try:
    from level_computations import class_fields as lc_cf
    from level_computations import field_convention as lc_fc
    from level_computations import lift_free as lc_lf
    from level_computations import util as lc_util
    from level_computations.data_json import parse_relpath
except ImportError:  # lc not on the path: skipped (or failed under COMPAT_REQUIRE_LC=1, see setUpModule)
    lc_fc = None


def setUpModule():
    if lc_fc is None and REQUIRE:
        raise RuntimeError("level_computations is not importable (COMPAT_REQUIRE_LC=1)")


def tearDownModule():
    dump_counts("test_field_model")


_FIELDS_RE = re.compile(rb'"fields":(\{.*?\}\}),"data"')


def stored_cases():
    """{(p, modulus tuple, cap): set of D} over the stored J-value files, and the number of files read."""
    root = os.path.join(DATASETS, "json")
    files = sorted(glob.glob(os.path.join(root, "J_values", "*", "*", "*", "*", "*.json.gz")))
    cases = {}
    for path in files:
        rel = os.path.relpath(path, root)[: -len(".json.gz")] + ".sobj"
        name = parse_relpath(rel)
        with gzip.open(path, "rb") as f:
            head = f.read(1 << 16)
        m = _FIELDS_RE.search(head)
        if m is None:
            raise AssertionError("no fields table in the head of %s" % path)
        for fd in json.loads(m.group(1)).values():
            if int(fd["p"]) != name["p"]:
                raise AssertionError(path)
            key = (int(fd["p"]), tuple(QQ(c) for c in fd["modulus"]), int(fd["cap"]))
            cases.setdefault(key, set()).update((name["Dco"], name["Dcy"]))
    return cases, len(files)


@unittest.skipIf(lc_fc is None, "level_computations not importable")
class TestStoredData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isdir(os.path.join(DATASETS, "json", "J_values")):
            if REQUIRE and not DATASETS_ENV:
                raise RuntimeError("datasets not found")
            raise unittest.SkipTest("datasets not found at %s" % DATASETS)
        cls.cases, cls.nfiles = stored_cases()

    def test_stored_fields(self):
        self.assertGreater(self.nfiles, 2000)
        count("stored_files", self.nfiles)
        bad = []
        for (p, modulus, cap), Ds in sorted(self.cases.items()):
            Kold = lc_fc.field_from_poly(p, list(modulus), cap)
            Knew = fm.field_from_poly(p, list(modulus), cap)
            self.assertIs(Knew, Kold)
            self.assertEqual(fm.field_poly(Knew), lc_fc.field_poly(Kold))
            self.assertEqual(fm.least_nonresidue(p), lc_fc.least_nonresidue(p))
            self.assertIs(fm.convention_field(p, cap), lc_fc.convention_field(p, cap))
            count("stored_fields")
            for D in sorted(Ds):
                o, oe = run(lc_lf.embed_sqrt, Kold, D)
                w, we = run(fm.embed_sqrt, Knew, D)
                if oe != we or (oe is None and fingerprint(o) != fingerprint(w)):
                    bad.append(("embed_sqrt", p, modulus, cap, D, o, w, oe, we))
                o, oe = run(lc_fc.sqrt_sign, Kold, D)
                w, we = run(fm.sqrt_sign, Knew, D)
                if oe != we or o != w:
                    bad.append(("sqrt_sign", p, modulus, cap, D, o, w, oe, we))
                self.assertIs(fm.legacy_field(p, D, cap), lc_fc.legacy_field(p, D, cap))
                count("stored_p_D")
            for conv in ("B1", "legacy", "given"):
                o, oe = run(lc_fc.field_record, Kold, sorted(Ds), conv)
                w, we = run(fm.field_record, Knew, sorted(Ds), conv)
                if oe != we or o != w:
                    bad.append(("field_record", p, modulus, cap, conv, o, w))
                count("field_record")
        self.assertEqual(bad[:5], [])

    def test_maps_and_embeddings(self):
        rng = seeded(2001)
        by_p = {}
        for (p, modulus, cap), Ds in self.cases.items():
            if cap <= 200:
                by_p.setdefault((p, cap), []).append((fm.field_from_poly(p, list(modulus), cap), Ds))
        bad = []
        for (p, cap), fields in sorted(by_p.items(), key=lambda o: o[0]):
            for K1, Ds in fields:
                for K2, _ in fields:
                    elts = [random_integral(K1, rng) for _ in range(3)]
                    o = [[str(f(a)) for a in elts] for f in lc_util.padic_field_maps(K1, K2)]
                    w = [[str(f(a)) for a in elts] for f in fm.field_maps(K1, K2)]
                    if o != w:
                        bad.append(("field_maps", K1, K2))
                    count("field_maps")
                o = [[str(f(a)) for a in elts] for f in lc_util.field_automorphisms(K1)]
                w = [[str(f(a)) for a in elts] for f in fm.automorphisms(K1)]
                if o != w:
                    bad.append(("automorphisms", K1))
                count("automorphisms")
                for D in sorted(Ds):
                    L = NumberField(PolynomialRing(QQ, "t")([-D, 0, 1]), "w")
                    ro, rw = lc_cf.padic_embeddings(L, K1), fm.padic_embeddings(L, K1)
                    if fingerprint(ro) != fingerprint(rw):
                        bad.append(("padic_embeddings", K1, D))
                    alpha = L([rng.randrange(-20, 20), rng.randrange(-20, 20)])
                    if [str(lc_cf.embed(alpha, r)) for r in ro] != [str(fm.embed(alpha, r)) for r in rw]:
                        bad.append(("embed", K1, D))
                    count("padic_embeddings")
        self.assertEqual(bad[:5], [])


@unittest.skipIf(lc_fc is None, "level_computations not importable")
class TestRandom(unittest.TestCase):
    def test_random_p_D(self):
        rng = seeded(2002)
        bad = []
        for _ in range(400):
            p = rng.choice(PRIMES)
            cap = rng.choice((20, 60, 150))
            D = rng.randrange(5, 400)
            if D % 4 not in (0, 1) or ZZ(D).is_square():
                continue
            conv = rng.choice(("B1", "legacy"))
            Kold, oe = run(lc_fc.convention_field, p, cap, conv, cocycle_disc=D)
            Knew, we = run(fm.convention_field, p, cap, conv, cocycle_disc=D)
            self.assertEqual(oe, we)
            count("random_convention_field")
            if oe is not None:  # p split or ramified in Q(sqrt D): no legacy model (same error)
                continue
            self.assertIs(Kold, Knew)
            if Knew.absolute_e() != 1:
                continue
            for D2 in (D, rng.randrange(5, 400)):
                o, oe = run(lc_lf.embed_sqrt, Kold, D2)
                w, we = run(fm.embed_sqrt, Knew, D2)
                if oe != we or (oe is None and fingerprint(o) != fingerprint(w)):
                    bad.append(("embed_sqrt", p, cap, conv, D, D2))
                o, oe = run(lc_fc.sqrt_sign, Kold, D2)
                w, we = run(fm.sqrt_sign, Knew, D2)
                if oe != we or o != w:
                    bad.append(("sqrt_sign", p, cap, conv, D, D2, o, w, oe, we))
                count("random_p_D")
                if oe is None and kronecker(D2, p) == -1 and conv == "B1":
                    self.assertEqual(w, 1)  # the B1 residue rule
        self.assertEqual(bad[:5], [])

    def test_errors_and_guards(self):
        KA = fm.field_from_poly(5, [-2, 0, 1], 20)
        KB = fm.field_from_poly(5, [-3, 0, 1], 20)
        with self.assertRaises(FieldMismatchError):
            fm.check_same_field({0: {"Jeven": KA(1)}}, {1: {"Jeven": KB(1)}})
        self.assertTrue(issubclass(fm.FieldMismatchError, ValueError))
        self.assertIs(fm.FieldMismatchError, FieldMismatchError)
        for a, b in (({0: {"J0": KA(1)}}, {1: {"J0": KB(1)}}), ({}, {0: {"J0": KA(1)}})):
            o, oe = run(lc_fc.check_same_field, a, b)
            w, we = run(fm.check_same_field, a, b)
            self.assertEqual(oe is None, we is None)
        count("check_same_field", 2)


if __name__ == "__main__":
    unittest.main()
