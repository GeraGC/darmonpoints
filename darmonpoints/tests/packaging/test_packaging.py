"""Packaging checks on the source tree: every package is packaged, every Cython module is compiled and required."""
import os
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


if __name__ == "__main__":
    unittest.main()
