"""``_b.with_alarm``: a call that times out is interrupted only in a child process (an interrupted PARI computation can
leave PARI in a state in which a later, unrelated ``qfminim`` segfaults)."""
import os
import tempfile
import unittest

import sage.all  # noqa: F401

from . import _b
from ._b import with_alarm


def record(path, seconds_of_work, outfile=None):
    """Append the pid to ``path`` (and a line to ``outfile``), then work in Python for ``seconds_of_work``."""
    import time

    with open(path, "a") as f:
        f.write("%d\n" % os.getpid())
    if outfile is not None:
        with open(outfile, "a") as f:
            f.write("line\n")
    end = time.time() + seconds_of_work
    while time.time() < end:
        sum(range(1000))
    return 7


def fail(path):
    record(path, 0)
    raise KeyError("x")


def die_in_child(parent):
    if os.getpid() != parent:
        os._exit(3)


def die_after_the_alarm(parent):
    import signal
    import time

    if os.getpid() != parent:
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
        time.sleep(1.5)
        os._exit(3)


def hang_after_the_alarm(parent):
    import signal
    import time

    if os.getpid() != parent:
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
        time.sleep(30)


def use_gp(path):
    """A call through Sage's pexpect ``gp`` (as the old code does); records the pid of the gp process used."""
    from sage.interfaces.gp import gp

    v = gp("21 * 2")
    with open(path, "a") as f:
        f.write("%d\n" % gp.pid())
    return int(str(v))


class TestWithAlarm(unittest.TestCase):
    def setUp(self):
        self.files = []

    def tearDown(self):
        for p in self.files:
            if os.path.exists(p):
                os.remove(p)

    def path(self):
        fd, p = tempfile.mkstemp()
        os.close(fd)
        self.files.append(p)
        return p

    def pids(self, path):
        with open(path) as f:
            return [int(l) for l in f.read().split()]

    def test_a_call_that_times_out_never_runs_here(self):
        p = self.path()
        self.assertEqual(with_alarm(1, record, p, 30), ("timeout", None))
        self.assertEqual(len(self.pids(p)), 1)
        self.assertNotIn(os.getpid(), self.pids(p))

    def test_a_call_that_finishes_is_repeated_here(self):
        p, out = self.path(), self.path()
        self.assertEqual(with_alarm(5, record, p, 0, outfile=out), ("ok", 7))
        self.assertEqual(self.pids(p)[-1], os.getpid())
        with open(out) as f:
            self.assertEqual(f.read(), "line\n")  # the trial does not write to the caller's file

    def test_errors(self):
        p = self.path()
        self.assertEqual(with_alarm(5, fail, p), ("err", KeyError))

    def test_a_dying_trial_is_reported(self):
        with self.assertRaises(AssertionError):
            with_alarm(5, die_in_child, os.getpid())

    def test_a_trial_crashed_by_the_interrupt_is_a_timeout(self):
        self.assertEqual(with_alarm(1, die_after_the_alarm, os.getpid()), ("timeout", None))

    def test_a_hung_trial_is_killed(self):
        import time

        grace, _b.TRIAL_GRACE = _b.TRIAL_GRACE, 1
        try:
            start = time.monotonic()
            self.assertEqual(with_alarm(1, hang_after_the_alarm, os.getpid()), ("timeout", None))
            self.assertLess(time.monotonic() - start, 15)
        finally:
            _b.TRIAL_GRACE = grace

    def test_the_trial_does_not_share_the_pexpect_interfaces(self):
        from sage.interfaces.gp import gp

        x = gp("5")  # a variable of the parent's session
        keep = [gp(i) for i in range(1100)]  # past the initial length of gp's variable vector
        p, pid = self.path(), gp.pid()
        self.assertEqual(with_alarm(20, use_gp, p), ("ok", 42))
        trial, here = self.pids(p)
        self.assertNotEqual(trial, here)
        self.assertEqual((here, gp.pid()), (pid, pid))  # the parent's gp was neither used up nor killed
        self.assertEqual(int(str(keep[-1])), 1099)
        self.assertEqual(int(str(x + 1)), 6)  # the parent's session and its variables are intact


if __name__ == "__main__":
    unittest.main()
