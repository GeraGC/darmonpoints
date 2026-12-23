"""Shared helpers of the ``test_kleinian_*`` tests (WP 2b): the Magma-free cases, the old oracle, the old-side cache.

Cases are named; ``FAST`` are built in the default tier, ``SLOW`` only with ``DARMON_SLOW_TESTS=1``. Every case, old and
new, gets a finite timeout. The old group is built by ``ArithGroup_nf_kleinian`` itself (the oracle); the random seed of
``kleinian.normalized_basis`` is fixed by patching ``sage.misc.prandom.getrandbits`` (the old group does not expose
``seed``); the new side receives the same ``seed=``.
"""
import contextlib
import hashlib
import os
import pickle
import time
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ, NumberField, polygen

SLOW = os.environ.get("DARMON_SLOW_TESTS") == "1"
CACHE_DIR = os.environ.get(
    "KLEINIAN_OLD_CACHE", "/home/ggonzalo/DarmonVonk/darmonpoints_rework_plan/stage2/2b/cache"
)
COUNTS = {}
SEED = 20261223
TIMEOUT = 3600  # finite, large enough not to fire in the named cases


def count(name, k=1):
    COUNTS[name] = COUNTS.get(name, 0) + k


def dump_counts(module):
    import json

    out = os.environ.get("GROUPS_COUNTS_DIR")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, module + ".json"), "w") as f:
            json.dump({"counts": COUNTS}, f, indent=1, sort_keys=True, default=str)


# name: (defining polynomial coefficients (low to high), (a, b) as polynomials in the generator or None for M_2,
#        level as generator polynomial or None, grouptype, tier)
# The M_2 cases use polynomials with Z[gen] = O_F (binding correction 1): x^2+1, x^2-x+1, x^2+2, x^3-2.
CASES = {
    "qi_l1": dict(poly=[1, 0, 1], ab=None, level=None, gt="PSL2", tier="fast"),
    "qi_l3": dict(poly=[1, 0, 1], ab=None, level=[3], gt="PSL2", tier="fast"),
    "qi_l2pi": dict(poly=[1, 0, 1], ab=None, level=[2, 1], gt="PSL2", tier="fast"),  # (2+i), above 5
    "qi_l1pi": dict(poly=[1, 0, 1], ab=None, level=[1, 1], gt="PSL2", tier="fast"),  # (1+i), above 2
    "q3_l1": dict(poly=[1, -1, 1], ab=None, level=None, gt="PSL2", tier="fast"),
    "q3_lsq": dict(poly=[1, -1, 1], ab=None, level=[-1, 2], gt="PSL2", tier="fast"),  # (2w-1), above 3
    "q2_l3": dict(poly=[2, 0, 1], ab=None, level=[1, 1], gt="PSL2", tier="fast"),  # (1+w), above 3
    "d7": dict(poly=[2, -1, 1], ab=([-1, -4], [-33, 12]), level=None, gt="PSL2", tier="fast"),
    "d7_eich3": dict(poly=[2, -1, 1], ab=([-1, -4], [-33, 12]), level=[3], gt="PSL2", tier="fast"),  # non-maximal
    "cubic": dict(poly=[-2, 0, 0, 1], ab=([-1], [1, -2]), level=None, gt="PSL2", tier="slow"),
    "qi_sl2": dict(poly=[1, 0, 1], ab=None, level=None, gt="SL2", tier="fast"),
    "qi_gl2": dict(poly=[1, 0, 1], ab=None, level=None, gt="GL2", tier="fast"),
    "qi_pgl2": dict(poly=[1, 0, 1], ab=None, level=None, gt="PGL2", tier="fast"),
}


def field(case):
    x = polygen(QQ, "x")
    c = CASES[case]
    p = sum(co * x**i for i, co in enumerate(c["poly"]))
    return NumberField(p, "w")


def case_data(case):
    """(F, a, b, level ideal)"""
    c = CASES[case]
    F = field(case)
    w = F.gen()
    if c["ab"] is None:
        a = b = F(1)
    else:
        a, b = (F(sum(co * w**i for i, co in enumerate(p))) for p in c["ab"])
    lev = F.ideal(1) if c["level"] is None else F.ideal(F(sum(co * w**i for i, co in enumerate(c["level"]))))
    return F, a, b, lev


def want_case(case):
    if CASES[case]["tier"] == "slow" and not SLOW:
        raise unittest.SkipTest("slow case %s (DARMON_SLOW_TESTS=1)" % case)


@contextlib.contextmanager
def fixed_seed(seed=SEED):
    """Make ``sage.misc.prandom.getrandbits`` return ``seed`` (what the old ``normalized_basis`` reads when called
    with ``seed=None``)."""
    import sage.misc.prandom as pr

    old = pr.getrandbits
    pr.getrandbits = lambda k: seed
    try:
        yield
    finally:
        pr.getrandbits = old


def build_old(case, seed=SEED, timeout=TIMEOUT, **kw):
    """The old ``ArithGroup_nf_kleinian`` of a case (no Magma)."""
    from darmonpoints.arithgroup import ArithGroup_nf_kleinian

    F, a, b, lev = case_data(case)
    with fixed_seed(seed):
        return ArithGroup_nf_kleinian(
            F, a, b, lev, grouptype=CASES[case]["gt"], magma=None, timeout=timeout, **kw
        )


_OLD = {}


def old_group(case, seed=SEED):
    """Cached per process."""
    if (case, seed) not in _OLD:
        t = time.time()
        G = build_old(case, seed)
        G._build_seconds = time.time() - t
        _OLD[(case, seed)] = G
    return _OLD[(case, seed)]


def file_hash(*paths):
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]
