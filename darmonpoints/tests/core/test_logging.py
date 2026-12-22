import io
import os
import random
import tempfile
import unittest
from contextlib import redirect_stdout

import sage.all  # noqa: F401
from sage.all import ZZ

from darmonpoints import util
from darmonpoints.core.logging import Log, fwrite


def out(f, *args, **kwds):
    buf = io.StringIO()
    with redirect_stdout(buf):
        f(*args, **kwds)
    return buf.getvalue()


class TestLogging(unittest.TestCase):
    def test_update_progress(self):
        rng = random.Random(2)
        log = Log()
        inputs = [0, 1, -1, 0.0, 1.0, 2.5, -0.1, "x", None, ZZ(1)]
        inputs += [rng.uniform(-0.5, 1.5) for _ in range(500)]
        for progress in inputs:
            msg = rng.choice(["", "Working (1/3)"])
            length = rng.choice([1, 20, 33])
            self.assertEqual(out(log.update_progress, progress, msg, length),
                             out(util.update_progress, progress, msg, length))
        print("\nupdate_progress: %d inputs, same output" % len(inputs))

    def test_progress_bar(self):
        rng = random.Random(3)
        def run(bar, k, steps):
            for _ in range(steps):
                bar.step(k)
            bar.done()
        for _ in range(200):
            total, k, show = rng.randrange(0, 250), rng.randrange(1, 5), rng.random() < 0.8
            steps = total // k
            old = out(lambda: run(util._ProgressBar(total, "m", show=show), k, steps))
            new = out(lambda: run(Log().progress_bar(total, "m", show=show), k, steps))
            self.assertEqual(old, new)
        print("\nProgressBar: 200 loops, same output")

    def test_fwrite(self):
        rng = random.Random(4)
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a"), os.path.join(d, "b")
            for _ in range(200):
                s = "".join(rng.choice("ab \n%é") for _ in range(rng.randrange(20)))
                nl = rng.random() < 0.5
                util.fwrite(s, a, nl)
                fwrite(s, b, nl)
                self.assertEqual(out(util.fwrite, s, None, nl), out(fwrite, s, None, nl))
            with open(a, "rb") as f, open(b, "rb") as g:
                self.assertEqual(f.read(), g.read())
        print("\nfwrite: 200 strings, same file and stdout bytes")

    def test_muted(self):
        log = Log(verbosity=5)

        @log.muted
        def f(x):
            log.verbose("no")
            log.update_progress(0.5)
            if x:
                raise KeyError(x)
            return 3

        self.assertEqual(out(f, 0), "")
        self.assertRaises(KeyError, f, 1)
        self.assertFalse(log.is_muted)
        self.assertEqual(f.__name__, "f")
        self.assertEqual(out(Log(progress=False).update_progress, 0.5), "")
        stream = io.StringIO()
        Log(verbosity=1, stream=stream).verbose("a")
        self.assertEqual(stream.getvalue(), "a\n")
