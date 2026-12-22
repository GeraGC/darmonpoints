"""Permanent mutation tests of the golden harness itself (cheap; the reviewer's mutations of references and runner).

A corrupted reference or a broken runner must turn the item red: sign flip, last-digit change and lowered reference
precision of a DP point, a failing unittest (status fail, with the message), a hung item that spawned a grandchild.
"""
import os
import subprocess
import time
import unittest

from sage.all import EllipticCurve, Qp

from darmonpoints.tests.golden import cases, harness
from darmonpoints.tests.golden.rules import RuleViolation


def _pt(J):
    return {"1": {"53": {"0": {"J": cases.padic_json(J)}}}}


class TestDpMutations(unittest.TestCase):
    def setUp(self):
        self.K = Qp(3, 100)
        self.J = self.K(7 + 3 ** 5 + 2 * 3 ** 40)
        self.curve = "30a1"
        self.exp = {"t|30a1|s1|d53|e0": cases.classify_dp_point(self.J, self.J, EllipticCurve("30a1"), min_digits=20)}

    def _cmp(self, new_J, ref_J, **kw):
        return cases.compare_dp_points(_pt(new_J), {"1": {"points": _pt(ref_J)["1"]}}, self.curve, 3, tag="t",
                                       expected=self.exp, min_digits=20, **kw)

    def test_baseline_passes(self):
        self.assertEqual(self._cmp(self.J, self.J)["classes"], {"exact": 1})

    def test_sign_flip_caught(self):                 # -J is a root of unity of order 2: allowed class, but not the frozen one
        with self.assertRaises(AssertionError):
            self._cmp(-self.J, self.J)

    def test_last_digits_caught(self):
        with self.assertRaises(AssertionError):
            self._cmp(self.J + self.K(3 ** 99, 100), self.J)

    def test_lowered_reference_precision_caught(self):
        with self.assertRaises((AssertionError, RuleViolation)):
            self._cmp(self.J, self.J.add_bigoh(5))


class TestHarnessMutations(unittest.TestCase):
    def test_unittest_failure_is_fail_with_message(self):
        item = {"id": "probe", "kind": "unittest", "lc_modules": [], "dp_modules": ["darmonpoints.tests.golden.probe_checks.ProbeFailing"]}
        r = harness.run_item_inprocess(item)
        self.assertEqual(r["status"], "fail", r)
        self.assertIn("deliberate failure", r["detail"])

    def test_timeout_kills_process_group(self):
        marker = "golden_probe_%d" % os.getpid()
        item = {"id": "hang", "kind": "check", "func": "darmonpoints.tests.golden.probe_checks:hang", "params": {"marker": marker}}
        t0 = time.time()
        r = harness.run_item_watchdog(item, 4)
        self.assertEqual(r["status"], "timeout")
        self.assertLess(time.time() - t0, 30)
        time.sleep(0.5)
        alive = subprocess.run(["pgrep", "-f", "sleep 777 " + marker], capture_output=True, text=True).stdout.strip()
        self.assertEqual(alive, "", "grandchild survived the timeout")


if __name__ == "__main__":
    unittest.main()
