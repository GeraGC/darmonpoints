"""The new modules of WP 2a2 import nothing old (``util``, ``arithgroup*``, ``homology*``, ``sarithgroup``, ...) and no
``sage.interfaces.gp`` based module of this package: checked in a fresh interpreter with a stub ``darmonpoints``
package (only ``__path__``), because ``darmonpoints/__init__`` imports the old modules. Plus an AST scan for imports
inside functions (the only one allowed: the lazy import of ``groups.store`` for ``from_data(validate=True)``).
"""
import ast
import os
import subprocess
import sys
import unittest

import sage.all  # noqa: F401

import darmonpoints

PKG = os.path.dirname(darmonpoints.__file__)
NEW_PACKAGES = {"core", "padic", "fields", "qalg", "groups", "qquadratic"}
MODULES = ["darmonpoints.groups.base", "darmonpoints.groups.fuchsian", "darmonpoints.groups.fuchsian.domain",
           "darmonpoints.groups.fuchsian._codec", "darmonpoints.groups.fuchsian._worda", "darmonpoints.groups.fuchsian._afuch",
           "darmonpoints.groups._algdep"]
FILES = ["groups/base.py", "groups/fuchsian/__init__.py", "groups/fuchsian/domain.py", "groups/fuchsian/_codec.py", "groups/_algdep.py"]

CODE = r"""
import sys, types, json
import sage.all
base = set(sys.modules)
pkg = types.ModuleType("darmonpoints"); pkg.__path__ = [%(path)r]; sys.modules["darmonpoints"] = pkg
import importlib
for m in %(mods)r:
    importlib.import_module(m)
new = set(sys.modules) - base
old = sorted(m for m in new if m.startswith("darmonpoints.") and m.split(".")[1] not in %(newpk)r)
old += sorted(m for m in new if m.startswith("darmonpoints.groups.") and m.split(".")[2] in ("store", "element_old"))
gp = sorted(m for m in new if "interfaces.gp" in m or "interfaces.magma" in m)
print(json.dumps({"old": old, "gp": gp, "loaded": sorted(m for m in new if m.startswith("darmonpoints."))}))
"""


class TestIndependence(unittest.TestCase):
    def test_import_in_a_fresh_interpreter_with_a_stub_package(self):
        import json

        code = CODE % {"path": PKG, "mods": MODULES, "newpk": sorted(NEW_PACKAGES)}
        env = dict(os.environ)
        env.pop("PYTHONSTARTUP", None)
        out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, env=env, timeout=600)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        res = json.loads(out.stdout.strip().splitlines()[-1])
        # ``darmonpoints.moments`` (old Cython module) is imported by padic/integers.py (WP 1b1) and reaches us through
        # groups.element -> padic.points: not ours, reported in REPORT.md
        self.assertEqual([m for m in res["old"] if m != "darmonpoints.moments"], [], res["loaded"])
        self.assertEqual(sorted(set(res["old"]) & {"darmonpoints.moments"}), ["darmonpoints.moments"], "the known 1b1 import changed: update this test")
        self.assertEqual(res["gp"], [])
        self.assertIn("darmonpoints.groups.fuchsian._worda", res["loaded"])

    def test_the_check_detects_an_old_import(self):
        # the same code, with an old module added to the list: it must be reported
        import json

        code = CODE % {"path": PKG, "mods": MODULES + ["darmonpoints.util"], "newpk": sorted(NEW_PACKAGES)}
        out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=600)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        res = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertIn("darmonpoints.util", res["old"])

    def test_no_imports_inside_functions_except_the_lazy_store(self):
        found = []
        for f in FILES:
            with open(os.path.join(PKG, f)) as fh:
                tree = ast.parse(fh.read())
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for sub in ast.walk(node):
                        if isinstance(sub, (ast.Import, ast.ImportFrom)) and sub is not node:
                            found.append((f, node.name, ast.unparse(sub)))
        self.assertEqual(found, [("groups/fuchsian/__init__.py", "from_data", "from ..store import validate_arithgroup")])
        # and no star imports, no gp interface, no magma
        for f in FILES + ["groups/fuchsian/_afuch.pyx", "groups/fuchsian/_worda.pyx"]:
            with open(os.path.join(PKG, f)) as fh:
                src = fh.read()
            self.assertNotIn("import *", src, f)
            self.assertNotIn("interfaces.gp", src, f)
            self.assertNotIn("interfaces.magma", src, f)
            self.assertNotIn("from sage.all", src, f)


if __name__ == "__main__":
    unittest.main()
