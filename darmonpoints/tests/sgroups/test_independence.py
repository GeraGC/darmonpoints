"""WP 2c: the new ``sgroups`` modules import nothing old and start no Magma (S2_COMMON, 2c critique C8).

* Independence: in a fresh interpreter with a stub ``darmonpoints`` package (only ``__path__``, because ``darmonpoints/__init__``
  imports the old modules), import every ``sgroups`` module and check the modules loaded after ``import sage.all``: no old
  module, no ``darmonpoints.groups.store``, no ``sage.interfaces.gp``, no ``sage.interfaces.magma`` (the delta after
  ``sage.all``; ``sage.all`` itself loads the latter), no ``sage.modular.btquotients``.
* No Magma: ``DARMONPOINTS_FORBID_MAGMA=1`` is set, no ``magma`` process is a child of the test process after building every
  stored level, and the Sage Magma interface has no live session.
"""
import ast
import json
import os
import subprocess
import sys
import unittest

import sage.all  # noqa: F401

import darmonpoints

from ._helpers import SARITH_LEVELS, count, dump_counts, new_group

PKG = os.path.dirname(darmonpoints.__file__)
NEW_PACKAGES = {"core", "padic", "fields", "qalg", "groups", "qquadratic", "sgroups"}
MODULES = ["darmonpoints.sgroups", "darmonpoints.sgroups._local", "darmonpoints.sgroups.bt_tree", "darmonpoints.sgroups.amalgam",
           "darmonpoints.sgroups.hecke", "darmonpoints.sgroups.bigarith", "darmonpoints.sgroups._validate", "darmonpoints.groups.hecke_reps"]
FILES = ["sgroups/__init__.py", "sgroups/_local.py", "sgroups/bt_tree.py", "sgroups/amalgam.py", "sgroups/hecke.py", "sgroups/bigarith.py", "sgroups/_validate.py", "groups/hecke_reps.py"]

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
bad = sorted(m for m in new if "interfaces.gp" in m or "interfaces.magma" in m or "btquotients" in m)
print(json.dumps({"old": old, "bad": bad, "loaded": sorted(m for m in new if m.startswith("darmonpoints."))}))
"""


def tearDownModule():
    dump_counts("test_independence")


def run(mods):
    code = CODE % {"path": PKG, "mods": mods, "newpk": sorted(NEW_PACKAGES)}
    env = dict(os.environ)
    env.pop("PYTHONSTARTUP", None)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, env=env, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


class TestIndependence(unittest.TestCase):
    def test_import_in_a_fresh_interpreter_with_a_stub_package(self):
        res = run(MODULES)
        # ``darmonpoints.moments`` (old Cython module) is imported by padic/integers.py (WP 1b1) and reaches us through
        # groups.element -> padic.points: not ours (see the 2a2 test of the same name)
        self.assertEqual([m for m in res["old"] if m != "darmonpoints.moments"], [], res["loaded"])
        self.assertEqual(res["bad"], [])
        for m in MODULES[1:]:
            self.assertIn(m, res["loaded"])
        count("independence.modules", len(MODULES))

    def test_the_check_detects_an_old_import(self):
        res = run(MODULES + ["darmonpoints.util"])
        self.assertIn("darmonpoints.util", res["old"])
        res = run(["darmonpoints.groups.store"])
        self.assertIn("darmonpoints.groups.store", res["old"])

    def test_no_imports_inside_functions_no_star_no_gp(self):
        found = []
        for f in FILES:
            with open(os.path.join(PKG, f)) as fh:
                src = fh.read()
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for sub in ast.walk(node):
                        if isinstance(sub, (ast.Import, ast.ImportFrom)) and sub is not node:
                            found.append((f, node.name, ast.unparse(sub)))
                if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
                    found.append((f, "star", ast.unparse(node)))
            self.assertNotIn("interfaces.gp", src)
            self.assertNotIn("sage.interfaces.magma", src)
            for node in ast.walk(tree):
                mod = node.module if isinstance(node, ast.ImportFrom) else None
                names = [a.name for a in node.names] if isinstance(node, (ast.Import, ast.ImportFrom)) else []
                for name in ([mod] if mod else []) + names:
                    self.assertNotIn("btquotients", name or "", f)
                    self.assertNotIn("interfaces", name or "", f)
        # the only imports inside functions are the lazy fwrite of ``_write_header`` (core.logging, a new package)
        self.assertEqual([x for x in found if x[1] != "_write_header"], [])


class TestStoreImports(unittest.TestCase):
    def test_the_store_brings_only_what_groups_store_brings(self):
        # ``sgroups.store`` extends ``groups.store.Store``, so it imports ``groups.store`` (and through it the old ``util``);
        # it must not bring in anything old beyond that
        base = run(["darmonpoints.groups.store"])
        res = run(["darmonpoints.sgroups.store"])
        self.assertIn("darmonpoints.sgroups.store", res["loaded"])
        # ``darmonpoints.moments``: the old Cython module reached through groups.element (see above)
        self.assertEqual(sorted(set(res["old"]) - set(base["old"]) - {"darmonpoints.moments"}), [])
        self.assertEqual(sorted(set(res["bad"]) - set(base["bad"])), [])
        with open(os.path.join(PKG, "sgroups/store.py")) as fh:
            tree = ast.parse(fh.read())
        inner = [ast.unparse(s) for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
                 for s in ast.walk(f) if isinstance(s, (ast.Import, ast.ImportFrom))]
        self.assertEqual(inner, [])
        count("independence.store")


class TestNoMagma(unittest.TestCase):
    def test_flag_set_and_no_magma_child_process(self):
        self.assertEqual(os.environ.get("DARMONPOINTS_FORBID_MAGMA"), "1", "run with DARMONPOINTS_FORBID_MAGMA=1")

        def magma_children():
            me = os.getpid()
            out = []
            for pid in os.listdir("/proc"):
                if not pid.isdigit():
                    continue
                try:
                    with open("/proc/%s/stat" % pid) as f:
                        stat = f.read()
                    ppid = int(stat.rsplit(")", 1)[1].split()[1])
                    if ppid != me:
                        continue
                    with open("/proc/%s/cmdline" % pid, "rb") as f:
                        cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
                except (OSError, ValueError, IndexError):
                    continue
                if "magma" in cmd.lower():
                    out.append(cmd)
            return out

        before = magma_children()
        for level in SARITH_LEVELS:
            G = new_group(level, fresh=True)
            G.reduce_in_amalgam(G.get_BT_reps()[1] * G.get_BT_reps_twisted()[1])
            G.get_covering(1)
        after = magma_children()
        self.assertEqual(before, [])
        self.assertEqual(after, [])
        import sage.interfaces.magma as m

        self.assertIsNone(getattr(m.magma, "_expect", None), "a Magma session was started")
        count("magma.levels_built", len(SARITH_LEVELS))

    def test_no_magma_for_groups_built_from_scratch_and_hecke_reps(self):
        # part ii: from_orders, the searches (wp, BT reps), the Hecke representatives and the normalizer search (a forked child) start no Magma
        from darmonpoints.sgroups.bigarith import BigArithGroup

        self.assertEqual(os.environ.get("DARMONPOINTS_FORBID_MAGMA"), "1")
        me = os.getpid()

        def children():
            out = []
            for pid in os.listdir("/proc"):
                if not pid.isdigit():
                    continue
                try:
                    with open("/proc/%s/stat" % pid) as f:
                        ppid = int(f.read().rsplit(")", 1)[1].split()[1])
                    if ppid != me:
                        continue
                    with open("/proc/%s/cmdline" % pid, "rb") as f:
                        out.append(f.read().replace(b"\0", b" ").decode(errors="replace"))
                except (OSError, ValueError, IndexError):
                    continue
            return out

        for p, D, N, sh in ((5, 6, 1, False), (3, 10, 1, True), (5, 1, 11, False)):
            G = BigArithGroup.from_orders(p, D, N, use_shapiro=sh, seed=2)
            G.Gn.get_hecke_reps(7)
            G.get_Up_reps()
            self.assertFalse([c for c in children() if "magma" in c.lower()], (p, D, N))
        import sage.interfaces.magma as m

        self.assertIsNone(getattr(m.magma, "_expect", None), "a Magma session was started")
        count("magma.scratch_cases", 3)


if __name__ == "__main__":
    unittest.main()
