"""Shared helpers of the kernel tests (WP 1b2): strict comparison, seeded generators, counters.

Counts: every test calls ``count(name, n)``; at the end of a module the counts are printed as lines
``KERNELS-COUNT <module> <name> <n>`` (stderr) and, if ``KERNELS_COUNTS_DIR`` is set, written to
``<dir>/<module>.json``. ``KERNELS_CASES`` (default 1000) is the number of random cases per kernel.
"""
import json
import os
import random
import sys

import sage.all  # noqa: F401
from sage.matrix.matrix_integer_dense import Matrix_integer_dense

# p = 2 and p = 3 are always among the primes (wave-2 lesson); the prompt's primes are 3, 5, 7, 11
PRIMES = (2, 3, 5, 7, 11)
PRECS = (20, 100, 700)
CASES = int(os.environ.get("KERNELS_CASES", "1000"))
COUNTS = {}


def count(name, n=1):
    COUNTS[name] = COUNTS.get(name, 0) + n


def dump_counts(module):
    for k in sorted(COUNTS):
        print("KERNELS-COUNT %s %s %s" % (module, k, COUNTS[k]), file=sys.stderr)
    d = os.environ.get("KERNELS_COUNTS_DIR")
    if d:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, module + ".json"), "w") as f:
            json.dump(COUNTS, f, indent=1, sort_keys=True)
    COUNTS.clear()


def same(a, b):
    """Strict equality: same types (list vs tuple, Integer vs int), same values, recursively."""
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, Matrix_integer_dense):
        return a.dimensions() == b.dimensions() and a == b
    return a == b


def outcome(f, *args, **kw):
    """('ok', result) or ('exc', type name, message)."""
    try:
        return ("ok", f(*args, **kw))
    except Exception as e:  # compared between the old and the new kernel
        return ("exc", type(e).__name__, str(e))


def same_outcome(o1, o2, messages=True):
    if o1[0] != o2[0]:
        return False
    if o1[0] == "ok":
        return same(o1[1], o2[1])
    return o1[1] == o2[1] and (not messages or o1[2] == o2[2])


def rng_for(name, i):
    return random.Random("%s-%d" % (name, i))


def prime_prec(rng, i, big=0.05):
    """(p, prec): p cycles through PRIMES (2 and 3 explicit); prec 700 with probability ``big``."""
    p = PRIMES[i % len(PRIMES)]
    prec = 700 if rng.random() < big else rng.choice((20, 100))
    return p, prec


def unit(rng, p, N):
    while True:
        x = rng.randrange(N)
        if x % p:
            return x


def quad(rng, p):
    """(t0, t1) of a quadratic order Z[g]/(g^2 - t1 g - t0): irreducible mod p (unramified) or random."""
    if rng.random() < 0.8:
        while True:
            t0, t1 = rng.randrange(-30, 30), rng.randrange(-30, 30)
            if all((x * x - t1 * x - t0) % p for x in range(p)):
                return t0, t1
    return rng.randrange(-30, 30), rng.randrange(-30, 30)


def zmat(rng, nrows, ncols, bound):
    from sage.all import ZZ, matrix
    return matrix(ZZ, nrows, ncols, [rng.randrange(-bound, bound) for _ in range(nrows * ncols)])
