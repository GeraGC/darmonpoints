"""``coh`` imports only Sage and the new packages, and starts no Magma."""
import json
import os
import subprocess
import sys
import unittest

import sage.all  # noqa: F401

import darmonpoints

PKG = os.path.dirname(darmonpoints.__file__)
# ``moments`` is the compiled kernel that ``padic.integers`` imports (Stage 1)
ALLOWED = {"core", "padic", "fields", "qalg", "groups", "coh", "moments"}
MODULES = ["darmonpoints.coh", "darmonpoints.coh.actions", "darmonpoints.coh.cocycle", "darmonpoints.coh.cohomology", "darmonpoints.coh.homology", "darmonpoints.coh.divisors", "darmonpoints.coh.chains"]

CODE = r"""
import sys, types, json
import sage.all
base = set(sys.modules)
pkg = types.ModuleType("darmonpoints"); pkg.__path__ = [%(path)r]; sys.modules["darmonpoints"] = pkg
import importlib
for m in %(mods)r:
    importlib.import_module(m)
new = set(sys.modules) - base
old = sorted(m for m in new if m.startswith("darmonpoints.") and m.split(".")[1] not in %(allowed)r)
old += sorted(m for m in new if m.startswith("darmonpoints.groups.") and m.split(".")[2] == "store")
bad = sorted(m for m in new if "interfaces.gp" in m or "interfaces.magma" in m)
print(json.dumps({"old": old, "bad": bad, "loaded": sorted(m for m in new if m.startswith("darmonpoints."))}))
"""


class TestIndependence(unittest.TestCase):
    def test_import_with_a_stub_package(self):
        code = CODE % {"path": PKG, "mods": MODULES, "allowed": sorted(ALLOWED)}
        out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=600)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        res = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertEqual((res["old"], res["bad"]), ([], []), res)
        self.assertIn("darmonpoints.coh.homology", res["loaded"])
        self.assertIn("darmonpoints.coh.chains", res["loaded"])

    def test_no_magma(self):
        from sage.interfaces.magma import magma

        from darmonpoints.coh.homology import Abelianization

        from ._helpers import level_pair

        self.assertEqual(os.environ.get("DARMONPOINTS_FORBID_MAGMA"), "1")
        lab, p, old, new = level_pair((5, 6, 1))[0]
        Abelianization(new).abelian_invariants()
        self.assertIsNone(magma._expect)


if __name__ == "__main__":
    unittest.main()
