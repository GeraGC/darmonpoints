import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import sage.all  # noqa: F401

import darmonpoints
from darmonpoints.core import provenance
from darmonpoints.groups import store


class TestProvenance(unittest.TestCase):
    def test_commit(self):
        commit = provenance.git_commit()
        self.assertRegex(commit, "^[0-9a-f]{40}$")
        if shutil.which("git"):
            self.assertEqual(commit, store._git_commit())
            root = Path(darmonpoints.__file__).parent
            out = subprocess.run(["git", "-C", str(root), "branch", "--show-current"], capture_output=True, text=True)
            self.assertEqual(provenance.checkout()["branch"], out.stdout.strip() or None)

    def test_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            git = Path(d) / ".git"
            (git / "refs/heads").mkdir(parents=True)
            (git / "HEAD").write_text("ref: refs/heads/main\n")
            (git / "refs/heads/main").write_text("a" * 40 + "\n")
            snapshot = provenance.CodeSnapshot(d)
            (git / "refs/heads/main").write_text("b" * 40 + "\n")  # a commit made while the job runs
            self.assertEqual(snapshot.code_version("x")["commit"], "a" * 40)
            self.assertEqual(provenance.make_header(snapshot=snapshot)["darmonpoints_commit"], "a" * 40)
            self.assertEqual(provenance.code_version(d, "x")["commit"], "b" * 40)

    def test_header(self):
        old, new = store.make_header(seed=5, backend="pari"), provenance.make_header(seed=5, backend="pari")
        self.assertEqual(list(old), list(new))
        for key in ("sage_version", "magma_version", "seed", "backend"):
            self.assertEqual(old[key], new[key])
        if shutil.which("git"):
            self.assertEqual(old["darmonpoints_commit"], new["darmonpoints_commit"])
        self.assertEqual(provenance.read_header(old), old)

    def test_code_version_lc(self):
        try:
            from level_computations import provenance as lc
        except ImportError:
            if os.environ.get("COMPAT_REQUIRE_LC") == "1":
                raise
            self.skipTest("no level-computations")
        roots = [lc._ROOT, Path(darmonpoints.__file__).resolve().parents[1]]
        for root in roots:
            a, b = lc.code_version(root), provenance.code_version(root, lc.REPOSITORY)
            a.pop("written")
            b.pop("written")
            self.assertEqual(a, b)
        print("\ncode_version: %d checkouts, equal to level_computations.provenance" % len(roots))
