"""Helpers of the WP 2a4 part ii tests (``groups.matrix_nf``): the Bianchi cases, the OLD group ``ArithGroup_nf_matrix`` (the
oracle, built without Magma) next to the NEW ``BianchiMatrixGroup``, and the old ``P1NFList`` next to the new ``P1NF``.

The old group is built as ``_kleinian_helpers.build_old`` does (``compute_presentation=False`` and a call of
``_init_geometric_data(timeout=...)``, because the old constructor drops ``timeout``) under ``fixed_seed(SEED)``, the new
one with ``seed=SEED``. Defining polynomials give ``Z[w] = O_F`` (Kleinian defect 3).
"""
import contextlib
import time

import gmpy2
import sage.all  # noqa: F401
from sage.all import QQ, NumberField, polygen

from ._kleinian_helpers import COUNTS, SEED, SLOW, TIMEOUT, count, dump_counts, fixed_seed  # noqa: F401

x = polygen(QQ, "x")

# field name -> (defining polynomial, generator name)
FIELDS = {
    "qi": x**2 + 1,
    "q2": x**2 + 2,
    "q3": x**2 + x + 1,
    "q7": x**2 - x + 2,
    "q5": x**2 + 5,  # class number 2
}

# case name -> (field, level as a function of (F, w) -> ideal or element, grouptype, tier)
CASES = {
    "qi_1": ("qi", lambda F, w: F.ideal(1), "PSL2", "fast"),
    "qi_p2": ("qi", lambda F, w: F.ideal(1 + w), "PSL2", "fast"),  # the prime above 2
    "qi_inert3": ("qi", lambda F, w: F.ideal(3), "PSL2", "fast"),  # 3 is inert: the prime above 3 is (3)
    "qi_p5": ("qi", lambda F, w: F.ideal(2 + w), "PSL2", "fast"),
    "qi_comp": ("qi", lambda F, w: F.ideal(1 + 3 * w), "PSL2", "fast"),  # (1+i)(2+i), norm 10: two distinct primes
    "q2_1": ("q2", lambda F, w: F.ideal(1), "PSL2", "fast"),
    "q2_p2": ("q2", lambda F, w: F.ideal(w), "PSL2", "fast"),  # above 2
    "q2_p3": ("q2", lambda F, w: F.ideal(1 + w), "PSL2", "fast"),  # above 3
    "q3_1": ("q3", lambda F, w: F.ideal(1), "PSL2", "fast"),
    "q3_p3": ("q3", lambda F, w: F.ideal(1 - w), "PSL2", "fast"),  # the ramified prime above 3
    "q3_comp": ("q3", lambda F, w: F.ideal(2) * F.ideal(1 - w), "PSL2", "fast"),  # (2)(1-w), norm 12
    "q3_inert2": ("q3", lambda F, w: F.ideal(2), "PSL2", "fast"),  # 2 is inert
    "q7_1": ("q7", lambda F, w: F.ideal(1), "PSL2", "fast"),
    "q7_p2": ("q7", lambda F, w: F.ideal(w), "PSL2", "fast"),
    "q7_2": ("q7", lambda F, w: F.ideal(2), "PSL2", "fast"),  # (2) = P P', norm 4: composite, not a prime power ideal
    "qi_p13": ("qi", lambda F, w: F.ideal(3 + 2 * w), "PSL2", "fast"),
    "qi_gl2": ("qi", lambda F, w: F.ideal(1), "GL2", "fast"),
    "q2_gl2": ("q2", lambda F, w: F.ideal(1), "GL2", "fast"),
    "q7_inert3": ("q7", lambda F, w: F.ideal(3), "PSL2", "slow"),
    "qi_sl2": ("qi", lambda F, w: F.ideal(2 + w), "SL2", "fast"),
    "q5_1": ("q5", lambda F, w: F.ideal(1), "PSL2", "fast"),  # class number 2
    "q5_3": ("q5", lambda F, w: F.ideal(3), "PSL2", "fast"),  # principal, (3) = P P'
    "q5_np": ("q5", lambda F, w: F.ideal(2, 1 + w), "PSL2", "fast"),  # a non-principal prime
}

_CACHE = {}


def want(case):
    import unittest

    if CASES[case][3] == "slow" and not SLOW:
        raise unittest.SkipTest("slow case %s (DARMON_SLOW_TESTS=1)" % case)


def active_cases():
    import os

    only = os.environ.get("MNF_CASES")  # (mutation runs: a few cases are enough for the test that is named)
    if only:
        return [c for c in only.split(",") if c in CASES]
    return [c for c in CASES if CASES[c][3] == "fast" or SLOW]


def field_of(case):
    name = CASES[case][0]
    F = NumberField(FIELDS[name], "w")
    return F, F.gen()


def level_of(case):
    F, w = field_of(case)
    return CASES[case][1](F, w)


def outcome(fn, *a, **k):
    """('ok', value) or ('err', class, message)."""
    try:
        return ("ok", fn(*a, **k))
    except BaseException as e:  # noqa: BLE001
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        return ("err", type(e), str(e))


def build_old(case, timeout=TIMEOUT):
    from darmonpoints.arithgroup import ArithGroup_nf_matrix

    F, w = field_of(case)
    lev = level_of(case)
    saved = gmpy2.get_context().precision
    try:
        with fixed_seed(SEED):
            G = ArithGroup_nf_matrix(F, F(1), F(1), lev, grouptype=CASES[case][2], magma=None, compute_presentation=False)
            G._init_geometric_data(timeout=timeout)
        return G
    finally:
        gmpy2.get_context().precision = saved


def build_new(case, timeout=TIMEOUT):
    from darmonpoints.groups.matrix_nf.group import BianchiMatrixGroup

    F, w = field_of(case)
    lev = level_of(case)
    saved = gmpy2.get_context().precision
    try:
        with fixed_seed(SEED):
            return BianchiMatrixGroup(F, lev, grouptype=CASES[case][2], seed=SEED, timeout=timeout)
    finally:
        gmpy2.get_context().precision = saved


def pair(case):
    """(F, w, old, new), built once per process (``prime`` builds them in the parent so that forked tests inherit them)."""
    if case not in _CACHE:
        t = time.time()
        try:
            old = ("ok", build_old(case))
        except BaseException as e:  # noqa: BLE001
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            old = ("err", type(e), str(e))
        t1 = time.time()
        try:
            new = ("ok", build_new(case))
        except BaseException as e:  # noqa: BLE001
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            new = ("err", type(e), str(e))
        F, w = field_of(case)
        _CACHE[case] = (F, w, old, new, (t1 - t, time.time() - t1))
    return _CACHE[case]


def good_cases():
    """The cases whose old group builds."""
    return [c for c in active_cases() if pair(c)[2][0] == "ok"]


def prime(cases=None):
    for c in cases or active_cases():
        pair(c)
    gmpy2.get_context().precision = 53
