"""CI entry point: tier T0 of the golden corpus (Magma forbidden, no datasets, < 2 min without Sage start-up).

    DARMONPOINTS_FORBID_MAGMA=1 GOLDEN_LC_TREE=<level-computations checkout> sage -python -m unittest darmonpoints.tests.golden.test_golden_t0
"""
import os
import signal
import unittest

os.environ.setdefault("DARMONPOINTS_FORBID_MAGMA", "1")

from darmonpoints.tests.golden import harness  # noqa: E402


class TestGoldenT0(unittest.TestCase):
    def test_corpus(self):
        corpus = harness.load_corpus("T0")
        self.assertGreaterEqual(len(corpus), 20)
        results = []
        for item in corpus:
            with self.subTest(item=item["id"], title=item["title"]):
                # T0 runs in process: a hung item must fail, not hang CI (SIGALRM, default 300 s per item)
                def _timeout(signum, frame, _id=item["id"]):
                    raise TimeoutError(f"{_id} exceeded its T0 timeout")
                signal.signal(signal.SIGALRM, _timeout)
                signal.alarm(int(item.get("timeout_s", 300)))
                try:
                    r = harness.run_item_inprocess(item)
                finally:
                    signal.alarm(0)
                results.append(r)
                self.assertEqual(r["status"], "pass", r.get("detail", r))
        print("T0 total %.1f s" % sum(r["seconds"] for r in results))


if __name__ == "__main__":
    unittest.main()
