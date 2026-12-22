"""The external gp is the one of the Sage environment, not the first ``gp`` on PATH; lc ``init_gp`` raises on errors."""
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import sage.all  # noqa: F401

from darmonpoints import qquadratic as qq

from .sessions import require

NUMEMB = "qa_numemb(qa_init_primes([2,3]), qa_maximalorder(qa_init_primes([2,3])), 5)[1]"


class TestGpSelection(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.dict(os.environ)
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop(qq.ENV_OVERRIDE, None)
        try:
            import data_management
        except ImportError as e:
            require(self, False, "no level-computations: %s" % e)
        self.dm = data_management

    def stub_gp_first_on_path(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        stub = os.path.join(d, "gp")
        with open(stub, "w") as f:
            f.write("#!/bin/sh\necho 'GP/PARI CALCULATOR Version 2.99.0 (stub)'\nexit 1\n")
        os.chmod(stub, 0o755)
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
        self.assertEqual(shutil.which("gp"), stub)

    def test_gp_executable(self):
        self.stub_gp_first_on_path()
        self.assertEqual(qq.gp_executable(), os.path.join(sys.prefix, "bin", "gp"))

    def test_init_gp_with_another_gp_on_path(self):
        self.stub_gp_first_on_path()
        gp = self.dm.init_gp(seed=1)
        self.addCleanup(gp.quit)
        self.assertEqual(gp.eval("print(%s)" % NUMEMB).strip(), "4")

    def test_init_gp_raises_on_pari_version_mismatch(self):
        with mock.patch.object(qq, "_pari_version", return_value=(2, 99, 0)), \
                self.assertRaisesRegex(RuntimeError, "another version"):
            self.dm.init_gp(seed=1)

    def test_init_gp_after_the_environment_changed(self):
        # the variables exported when data_management was imported are gone
        os.environ.pop(qq.ENV_LIBRARY, None)
        gp = self.dm.init_gp(seed=1)
        self.addCleanup(gp.quit)
        self.assertEqual(gp.eval("print(%s)" % NUMEMB).strip(), "4")


if __name__ == "__main__":
    unittest.main()
