"""Packaging checks on the source tree: every package is packaged, every Cython module is compiled and required."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import darmonpoints

ROOT = Path(darmonpoints.__file__).resolve().parent.parent
PKG = ROOT / "darmonpoints"


class TestPackaging(unittest.TestCase):
    def test_every_package_is_packaged(self):
        from setuptools import find_packages

        try:
            import tomllib
        except ImportError:
            self.skipTest("needs Python >= 3.11")
        if not (ROOT / "pyproject.toml").exists():
            self.skipTest("not a source tree")
        with open(ROOT / "pyproject.toml", "rb") as f:
            find = tomllib.load(f)["tool"]["setuptools"]["packages"]["find"]
        self.assertFalse(find["namespaces"])
        packaged = set(find_packages(str(ROOT), include=find["include"]))
        expected = {".".join(p.parent.relative_to(ROOT).parts) for p in PKG.rglob("__init__.py")}
        self.assertEqual(expected - packaged, set())
        self.assertIn("darmonpoints.tests.packaging", packaged)  # find_packages skips children of non-packages

    def test_every_pyx_is_compiled(self):
        self.assertTrue(list(PKG.rglob("*.pyx")))
        self.assertEqual(darmonpoints._missing_extensions(str(PKG)), [])

    def test_missing_extension_in_subpackage_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "sub")
            os.mkdir(sub)
            for name in ["__init__.py", "kernel.pyx"]:
                open(os.path.join(sub, name), "w").close()
            self.assertEqual(darmonpoints._missing_extensions(d), [os.path.join("sub", "kernel.pyx")])

    def test_python_file_is_not_an_extension(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ["kernel.pyx", "kernel.py"]:
                open(os.path.join(d, name), "w").close()
            self.assertEqual(darmonpoints._missing_extensions(d), ["kernel.pyx"])

    def test_import_raises_when_an_extension_is_missing(self):
        # Import, in a new process, a copy of __init__.py next to a .pyx that was not built
        code = (
            "import importlib.util as u, sys\n"
            "s = u.spec_from_file_location('darmonpoints', sys.argv[1] + '/__init__.py',"
            " submodule_search_locations=[sys.argv[1]])\n"
            "m = u.module_from_spec(s)\n"
            "sys.modules['darmonpoints'] = m\n"
            "s.loader.exec_module(m)\n"
        )
        with tempfile.TemporaryDirectory() as d:
            shutil.copy(PKG / "__init__.py", d)
            open(os.path.join(d, "kernel.pyx"), "w").close()
            run = subprocess.run([sys.executable, "-c", code, d], capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("ImportError: darmonpoints: compiled extensions missing for kernel.pyx", run.stderr)


if __name__ == "__main__":
    unittest.main()
