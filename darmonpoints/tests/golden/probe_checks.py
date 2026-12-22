"""Probes used by test_mutations.py (a failing unittest, a hanging check that leaves a grandchild)."""
import subprocess
import time
import unittest


class ProbeFailing(unittest.TestCase):
    def test_fails(self):
        self.fail("deliberate failure")


def hang(marker):
    subprocess.Popen(["sleep", "777", marker])
    time.sleep(1000)
