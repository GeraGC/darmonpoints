"""WP 3b: the ``series`` modules import nothing old and start no Magma (S2_COMMON "Wave 5 ownership", 2c critique C8).

In a fresh interpreter with a stub ``darmonpoints`` package (only ``__path__``: ``darmonpoints/__init__`` imports the old
modules), import every ``series`` module, exercise it, and list the modules loaded after ``import sage.all``: no old
module (except ``darmonpoints.moments``, the old compiled kernels, which ``padic.integers`` (WP 1b1) imports: not ours,
as in the 2a2 / 2c tests), no ``sage.interfaces.gp`` / ``sage.interfaces.magma`` (the delta after ``sage.all``), no
``sage.modular.pollack_stevens``; no Magma process is a child of the test process.
"""
import json
import os
import subprocess
import sys
import unittest

import sage.all  # noqa: F401

import darmonpoints

from ._helpers import count, dump_counts

PKG = os.path.dirname(darmonpoints.__file__)
NEW_PACKAGES = {"core", "padic", "fields", "qalg", "groups", "sgroups", "series"}
MODULES = ["darmonpoints.series", "darmonpoints.series.buffers", "darmonpoints.series.charts",
           "darmonpoints.series.module", "darmonpoints.series.moments", "darmonpoints.series.mer"]  # mer: part ii

CODE = r"""
import sys, types, json
import sage.all
base = set(sys.modules)
pkg = types.ModuleType("darmonpoints"); pkg.__path__ = [%(path)r]; sys.modules["darmonpoints"] = pkg
import importlib
for m in %(mods)r:
    importlib.import_module(m)
# exercise the code paths (lazy imports inside functions)
from sage.all import ZZ, Matrix, Qp
from darmonpoints.series.moments import MomentModule, accumulate_scaled_products, sigma0_action
from darmonpoints.series.buffers import KernelLayout, to_point_buffer, series_to_coefficient_buffer, moment_column
from darmonpoints.series.charts import standard_charts
from darmonpoints.padic.truncated import TruncatedSeries
V = MomentModule(5, 4); g = Matrix(ZZ, 2, 2, [1, 2, 5, 3]); v = V([1, 2, 3, 4]); v.act(g); V.unscaled_action_matrices([g])
V.to_work(v); V.from_work(V.reduce_work(V.act_work(g, V.to_work(v)))); v.evaluate_at_poly(ZZ['x']([1, 2])); v.moments()
sigma0_action(g, 5); U = Matrix(ZZ, 4, 4); accumulate_scaled_products(U, [(5, 1, 5, 2, [(0, 0, 1)])], 5, 3, 4)
K = Qp(5, 10); L = KernelLayout(K); to_point_buffer([K(1)], 3, L); series_to_coefficient_buffer(TruncatedSeries(K, [1, 2]), 3, L)
moment_column(v, 5, 3); standard_charts(K, 5)["ebar"].contains(K(1))
# part ii: the kinds mer, log, dlog and the integer backend
from darmonpoints.series.module import SeriesModule
from darmonpoints.series.mer import IntegerBackend, ml_integrality_check
for kind in ("mer", "log", "dlog"):
    M = SeriesModule(K, 5, 4, kind); F = M.from_divisor([(K(1)/5, 1), (K(2)/25, -1)]); G = F.act(g); G.evaluate_at_point(K(1))
    F.combine(G); F.power(3); F.inverse()
M = SeriesModule(K, 5, 4, "mer"); F = M.from_divisor([(K(1)/5, 1)]); F.eval_dlog(K(1)); F.evaluate_derivative(K(1))
I = IntegerBackend(M); I.to_series(I.inverse(I.from_series(F))); ml_integrality_check(F)
new = set(sys.modules) - base
old = sorted(m for m in new if m.startswith("darmonpoints.") and m.split(".")[1] not in %(newpk)r)
bad = sorted(m for m in new if "interfaces.gp" in m or "interfaces.magma" in m or "pollack_stevens" in m)
print(json.dumps({"old": old, "bad": bad, "loaded": sorted(m for m in new if m.startswith("darmonpoints."))}))
"""


def tearDownModule():
    dump_counts("test_independence")


def run(mods):
    code = CODE % {"path": PKG, "mods": mods, "newpk": sorted(NEW_PACKAGES)}
    env = dict(os.environ)
    env.pop("PYTHONSTARTUP", None)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=900)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


class TestIndependence(unittest.TestCase):
    def test_import_in_a_fresh_interpreter_with_a_stub_package(self):
        res = run(MODULES)
        self.assertEqual([m for m in res["old"] if m != "darmonpoints.moments"], [], res["loaded"])
        self.assertEqual(res["bad"], [])
        for m in MODULES:
            self.assertIn(m, res["loaded"])
        count("independence.modules", len(MODULES))

    def test_the_check_detects_an_old_import(self):
        res = run(MODULES + ["darmonpoints.ocmodule"])
        self.assertIn("darmonpoints.ocmodule", res["old"])

    def test_sources_import_nothing_forbidden(self):
        # sage.all itself loads sage.modular.pollack_stevens, so the module delta cannot see it: check the sources
        import ast

        forbidden = ("pollack_stevens", "sage.interfaces", "darmonpoints.util", "darmonpoints.ocmodule",
                     "darmonpoints.moments", "darmonpoints.meromorphic", "darmonpoints.divisors",
                     "darmonpoints.integrals", "darmonpoints.cohomology", "darmonpoints.homology",
                     "darmonpoints.arithgroup", "darmonpoints.sarithgroup", "darmonpoints.theta", "darmonpoints.coh")
        for name in MODULES[1:]:
            path = os.path.join(PKG, "series", name.split(".")[-1] + ".py")
            tree = ast.parse(open(path).read())
            for node in ast.walk(tree):
                mods = []
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    mods = [node.module or ""]
                    if node.level:
                        mods = ["darmonpoints.series." + (node.module or "")]
                    self.assertNotIn("*", [a.name for a in node.names], path)
                for m in mods:
                    self.assertFalse(any(m.startswith(f) for f in forbidden), (path, m))
            count("independence.sources_checked")

    def test_no_magma_child(self):
        import psutil  # noqa: F401  (if available)

        me = psutil.Process()
        self.assertFalse([c for c in me.children(recursive=True) if "magma" in c.name().lower()])
        self.assertEqual(os.environ.get("DARMONPOINTS_FORBID_MAGMA"), "1")


if __name__ == "__main__":
    unittest.main()
