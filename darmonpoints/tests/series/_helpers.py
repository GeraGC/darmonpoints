"""Shared helpers of the ``series`` tests (WP 3b): seeds, counts, fields, random matrices and moment vectors, the
stored levels.

Counts: every test calls ``count(name, n)``; at the end of a module the counts are written to
``$SERIES_COUNTS_DIR/<module>.json`` (and printed as ``SERIES-COUNT <module> <name> <n>`` on stderr). Lift tests
record ``<name>.answered``, ``.raised``, ``.checked``, ``.unsound`` (and ``.old_unsound`` for the old functions).

Datasets: the rule of ``tests/groups/_helpers.py`` (``DARMON_DATASETS``; a missing store skips, or fails under
``COMPAT_REQUIRE_LC=1`` unless ``DARMON_DATASETS`` names a path whose first component does not exist). Tests that
build OLD groups run in a forked child (``tests/sgroups/_helpers.isolated``). The parent process must never start a FLINT
thread pool (a kernel call with more than one thread, or an old ``darmonpoints.moments`` threaded kernel): a forked child
inherits the pool without its threads and deadlocks in ``flint_set_num_threads`` (seen 2026-12-29 on a01). Tests that
use threads are therefore ``isolated`` too, and the others pass ``KernelContext(1)``.
"""
import functools
import json
import os
import random
import sys
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Infinity, Matrix, Qp, set_random_seed

from ..groups._helpers import STORE, require_store  # noqa: F401
from ..padic._helpers import field, least_nonresidue  # noqa: F401
from ..sgroups._helpers import PRIMES as LEVELS_BY_PRIME  # noqa: F401
from ..sgroups._helpers import label, old_group  # noqa: F401

COUNTS = {}
SARITH_LEVELS = [(3, 10, 1), (3, 10, 7), (3, 14, 5), (5, 14, 3), (5, 6, 1), (5, 6, 7), (7, 6, 5)]


def count(name, n=1):
    COUNTS[name] = COUNTS.get(name, 0) + n


def dump_counts(module):
    for k in sorted(COUNTS):
        print("SERIES-COUNT %s %s %s" % (module, k, COUNTS[k]), file=sys.stderr)
    d = os.environ.get("SERIES_COUNTS_DIR")
    if d:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, module + ".json"), "w") as f:
            json.dump(COUNTS, f, indent=1, sort_keys=True, default=str)
    COUNTS.clear()


def seeded(name):
    """A ``random.Random`` seeded from ``SERIES_SEED`` (default 20261229) and ``name``; Sage's global seed too. The seed
    is printed (stderr)."""
    base = int(os.environ.get("SERIES_SEED", "20261229"))
    seed = (base * 1000003 + sum(ord(c) * 31**i for i, c in enumerate(name))) % (2**61)
    print("SERIES-SEED %s %s" % (name, seed), file=sys.stderr)
    set_random_seed(seed)
    return random.Random(seed)


def scaled(n):
    """``n`` scaled by ``SERIES_SCALE`` (default 1; the mutation runs use a smaller scale), at least 1."""
    return max(1, int(round(n * float(os.environ.get("SERIES_SCALE", "1")))))


def new_sgroup(level):
    """The NEW stored S-arithmetic group of ``level`` (``sgroups.store.load``, no Magma)."""
    from darmonpoints.sgroups.store import load

    require_store()
    G = load(*level, [STORE])
    if G is None:
        raise RuntimeError("level %s not stored" % (level,))
    return G


# -- random matrices --------------------------------------------------------------------------------------------------


def rand_unit(rng, p, N):
    while True:
        x = rng.randrange(N)
        if x % p:
            return ZZ(x)


def rand_admissible(rng, p, n, kind="int", det_p=None):
    """A random admissible matrix (``d`` a unit, ``p | c``, ``det != 0``); ``det_p``: force the determinant to be a unit
    (False), divisible by p exactly once (True) or either (None). ``kind``: "int" (integers, sometimes negative or
    larger than p^n), "padic" (entries of Q_p known to exactly n digits or more), "rational" (p-unit denominators)."""
    N = p ** max(n, 1)
    while True:
        d = rand_unit(rng, p, N)
        c = p * ZZ(rng.randrange(N))
        if det_p is True:
            a = p * ZZ(rng.randrange(N))
            b = rand_unit(rng, p, N)
        elif det_p is False:
            a = rand_unit(rng, p, N)
            b = ZZ(rng.randrange(N))
        else:
            a = ZZ(rng.randrange(N))
            b = ZZ(rng.randrange(N))
        if rng.random() < 0.2:
            a, b, c, d = a - 3 * N, b + 5 * N, c - p * N, d + 2 * N
        if a * d - b * c == 0:
            continue
        break
    if kind == "int":
        return Matrix(ZZ, 2, 2, [a, b, c, d])
    if kind == "padic":
        K = Qp(p, n + 10)
        entries = [K(x).add_bigoh(n + rng.randrange(3)) for x in (a, b, c, d)]
        return Matrix(K, 2, 2, entries)
    if kind == "rational":
        u = rand_unit(rng, p, 50) if p != 2 else 3
        return Matrix(QQ, 2, 2, [a / u, b, c, d / u])
    raise ValueError(kind)


def adj(g):
    a, b, c, d = g.list()
    return Matrix(g.base_ring(), 2, 2, [d, -b, -c, a])


def random_moments(rng, p, n, full=True):
    """A random list of n + 1 integer moments and the precisions (full filtration, or random lower ones)."""
    N = p**n
    reps = [ZZ(rng.randrange(N)) for _ in range(n + 1)]
    if full:
        precs = [n - m for m in range(n + 1)]
    else:
        precs = [rng.randint(0, n - m) for m in range(n + 1)]
    return reps, precs


def moments_input(p, n, reps, precs):
    """The input list for ``MomentModule.__call__`` that gives these representatives and precisions (p-adic entries
    with the given absolute precision where it is below the filtration)."""
    K = Qp(p, n + 5)
    out = []
    for m, (r, A) in enumerate(zip(reps, precs)):
        out.append(r if A >= n - m else K(r).add_bigoh(A))
    return out


def isolated(cls):
    """Class decorator: run every ``test_*`` method in a forked child process (the pattern of
    ``tests/sgroups/_helpers.isolated``; the child's counts are merged into this module's ``COUNTS``)."""

    def wrap(fn):
        @functools.wraps(fn)
        def runner(self):
            import multiprocessing
            import traceback

            mp = multiprocessing.get_context("fork")
            recv, send = mp.Pipe(duplex=False)

            def child():
                try:
                    fn(self)
                    msg = ("ok", dict(COUNTS))
                except unittest.SkipTest as e:
                    msg = ("skip", str(e))
                except BaseException:  # noqa: BLE001
                    msg = ("fail", traceback.format_exc())
                try:
                    send.send(msg)
                finally:
                    send.close()
                    os._exit(0)

            proc = mp.Process(target=child)
            proc.start()
            send.close()
            try:
                msg = recv.recv()
            except EOFError:
                proc.join()
                self.fail("the test process died (exit code %s)" % proc.exitcode)
            proc.join()
            kind, payload = msg
            if kind == "ok":
                for k, v in payload.items():
                    COUNTS[k] = max(COUNTS.get(k, 0), v)
            elif kind == "skip":
                self.skipTest(payload)
            else:
                self.fail("in the forked test process:\n" + payload)

        return runner

    for name in list(vars(cls)):
        if name.startswith("test_") and callable(getattr(cls, name)):
            setattr(cls, name, wrap(getattr(cls, name)))
    return cls
