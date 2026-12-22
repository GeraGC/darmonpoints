"""The loader: files, environment, override, errors, and loading into gp and cypari2."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import sage.all  # noqa: F401
from sage.interfaces.gp import Gp
from sage.libs.pari import pari

from darmonpoints import qquadratic as qq

NUMEMB = "qa_numemb(qa_init_primes([2,3]), qa_maximalorder(qa_init_primes([2,3])), 5)[1]"


class TestLoader(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.dict(os.environ)
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop(qq.ENV_OVERRIDE, None)

    def bundled_copy(self, library=True):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        p = qq.paths()
        shutil.copy(p.gp, d)
        if library:
            v = tuple(int(a) for a in pari.version())[:3]
            shutil.copy(p.library, os.path.join(d, "libqquadratic-%d-%d-%d.so" % v))
        return d

    def test_paths(self):
        os.environ[qq.ENV_LIBRARY] = "/nonexistent/stale.so"
        p = qq.paths()
        here = os.path.dirname(qq.__file__)
        self.assertEqual(p.gp, os.path.join(here, "vendor", "qquadratic.gp"))
        self.assertEqual(os.path.dirname(p.library), here)
        self.assertEqual(os.environ[qq.ENV_LIBRARY], p.library)
        self.assertEqual(os.environ[qq.ENV_PARI], "%d.%d.%d" % tuple(int(a) for a in pari.version())[:3])

    def test_missing_library(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(qq, "_here", return_value=d):
            with self.assertRaises(ImportError):
                qq.paths()

    def test_override(self):
        d = self.bundled_copy()
        for value in [d, os.path.join(d, "qquadratic.gp"), os.path.relpath(d)]:
            os.environ[qq.ENV_OVERRIDE] = value
            p = qq.paths()
            self.assertEqual(p.gp, os.path.join(d, "qquadratic.gp"))
            self.assertEqual(os.path.dirname(p.library), d)
            self.assertEqual(os.environ[qq.ENV_LIBRARY], p.library)
            self.assertEqual(os.path.dirname(p.embedding_labels), os.path.dirname(qq.__file__))
        g = Gp()
        g.eval("\\r " + p.gp)
        self.assertEqual(g.eval("print(qquad_library)").strip(), p.library)

    def test_override_without_library_and_bad_override(self):
        d = self.bundled_copy(library=False)
        os.environ[qq.ENV_LIBRARY] = "/stale.so"
        os.environ[qq.ENV_OVERRIDE] = d
        self.assertIsNone(qq.paths().library)
        self.assertNotIn(qq.ENV_LIBRARY, os.environ)
        for bad in [os.path.join(d, "nothing"), tempfile.gettempdir() + "/no_such_dir"]:
            os.environ[qq.ENV_OVERRIDE] = bad
            with self.assertRaises(FileNotFoundError):
                qq.paths()

    def test_read_from_another_directory(self):
        # what level-computations does: \r paths().gp in a gp started after paths(), with any working directory
        p = qq.paths()
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(tempfile.gettempdir())
        g = Gp()
        g.eval("\\r " + p.gp)
        self.assertEqual(g.eval("print(%s)" % NUMEMB).strip(), "4")

    def test_install_into_session_started_before(self):
        os.environ.pop(qq.ENV_LIBRARY, None)
        g = Gp()
        g.eval("1")  # spawned without the variable
        qq.install_into_gp(g, embedding_labels=True)
        self.assertEqual(g.eval("print(%s)" % NUMEMB).strip(), "4")
        self.assertIn("bqf_isequiv", g.eval("print(el_classpos)"))

    def test_other_pari_version(self):
        p = qq.paths()
        g = Gp()
        g.eval("1")
        with mock.patch.object(qq, "_pari_version", return_value=(2, 99, 0)), \
                mock.patch.object(qq, "paths", return_value=p):
            with self.assertRaisesRegex(RuntimeError, "2.99.0"):
                qq.install_into_gp(g)
        # the check inside the gp file, for a session that only reads it
        os.environ[qq.ENV_PARI] = "2.99.0"
        g = Gp()
        self.assertIn("another version", g.eval("\\r " + p.gp))

    def test_other_pari_version_installs_nothing(self):
        # GP goes on reading a file after an error: the functions must not be defined anyway
        p = qq.paths()
        os.environ[qq.ENV_PARI] = "2.99.0"
        g = Gp()
        g.eval("\\r " + p.gp)
        out = g.eval("print(%s)" % NUMEMB)
        self.assertTrue(qq.gp_error(out), out)
        self.assertNotEqual(out.split()[-1], "4")

    def test_override_of_unpatched_upstream_is_refused(self):
        d = self.bundled_copy()
        with open(os.path.join(d, "qquadratic.gp"), "wb") as f:
            f.write(b'parigp_version = version();\r\nqquad_library = strprintf("./libqquadratic-%d-%d-%d.so", '
                    b'parigp_version[1], parigp_version[2], parigp_version[3]);\r\n')
        os.environ[qq.ENV_OVERRIDE] = d
        with self.assertRaisesRegex(ValueError, "relative to the working directory"):
            qq.paths()

    def test_without_loader_variable(self):
        p = qq.paths()
        del os.environ[qq.ENV_LIBRARY]
        g = Gp()
        self.assertIn("qquad_library is not set", g.eval("\\r " + p.gp))

    def test_cypari2_in_new_process(self):
        code = ("from darmonpoints import qquadratic as q; from sage.libs.pari import pari; "
                "q.install_into_pari(embedding_labels=True); print(pari('%s'))" % NUMEMB)
        env = {k: v for k, v in os.environ.items() if not k.startswith("DARMONPOINTS_QQUADRATIC")}
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.split()[-1], "4")


if __name__ == "__main__":
    unittest.main()
