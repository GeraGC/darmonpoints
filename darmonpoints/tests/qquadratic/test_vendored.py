"""The vendored sources are the pinned upstream ones, up to the documented change."""
import hashlib
import json
import os
import re
import unittest
from pathlib import Path

from darmonpoints import qquadratic

from .sessions import require

HERE = Path(qquadratic.__file__).resolve().parent
UPSTREAM_GP = "56fd2a1b604e9a6e66d16705dd102fef525d7f9461ecac8436f33ed48a23b140"
UPSTREAM_LINE = ('qquad_library = strprintf("./libqquadratic-%d-%d-%d.so", parigp_version[1], parigp_version[2], '
                 'parigp_version[3]);\r\n')


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def patches():
    path = HERE / "patches.json"
    return json.loads(path.read_text()) if path.exists() else []


def unpatched(name, data):
    """The bytes of vendor/``name`` with the patches of patches.json undone (they must apply exactly once)."""
    text = data.decode()
    for patch in reversed([p for p in patches() if p["file"] == "vendor/" + name]):
        assert text.count(patch["new"]) == 1, (name, patch["id"])
        text = text.replace(patch["new"], patch["old"])
    return text.encode()


def table(text):
    return {m.group(2): m.group(1) for m in re.finditer(r"^\s*([0-9a-f]{64})\s+(\S+)$", text, re.M)}


class TestVendored(unittest.TestCase):
    def test_manifest(self):
        manifest = table((HERE / "vendored.sha256").read_text())
        files = {"vendor/" + p.name for p in (HERE / "vendor").iterdir() if p.suffix != ".o"} | {"embedding_labels.gp"}
        self.assertEqual(set(manifest), files)
        for name, digest in manifest.items():
            self.assertEqual(sha256((HERE / name).read_bytes()), digest, name)

    def test_upstream(self):
        upstream = table((HERE / "VENDORED.md").read_text())
        self.assertEqual(len(upstream), 12)
        for name, digest in upstream.items():
            if name != "qquadratic.gp":
                self.assertEqual(sha256(unpatched(name, (HERE / "vendor" / name).read_bytes())), digest, name)
        self.assertEqual(upstream["qquadratic.gp"], UPSTREAM_GP)
        text = (HERE / "vendor" / "qquadratic.gp").read_bytes().decode()
        start = text.index("\\\\ darmonpoints patch")
        end = text.index("\n", text.index('if(type(getenv("DARMONPOINTS_QQUADRATIC_PARI"))')) + 1
        self.assertEqual(sha256((text[:start] + UPSTREAM_LINE + text[end:]).encode()), UPSTREAM_GP)

    def test_patches_are_documented(self):
        documented = (HERE / "VENDORED.md").read_text()
        for patch in patches():
            self.assertIn("`%s`" % patch["id"], documented)
            self.assertTrue(patch["reason"])

    def test_no_absolute_paths(self):
        for path in [*(HERE / "vendor").iterdir(), HERE / "embedding_labels.gp", HERE / "__init__.py"]:
            if path.suffix != ".o":
                self.assertNotRegex(path.read_text(errors="replace"), r"/home/|miniforge", path.name)

    def test_portable_build(self):
        setup = HERE.parent.parent / "setup.py"
        if not setup.exists():
            self.skipTest("not a source tree")
        self.assertNotIn("march", setup.read_text())

    def test_embedding_labels_is_the_lc_one(self):
        lc = os.environ.get("GOLDEN_LC_TREE", "")
        source = os.path.join(lc, "level_computations", "embedding_labels.gp")
        require(self, lc and os.path.isfile(source), "GOLDEN_LC_TREE has no embedding_labels.gp")
        self.assertEqual((HERE / "embedding_labels.gp").read_bytes(), Path(source).read_bytes())


if __name__ == "__main__":
    unittest.main()
