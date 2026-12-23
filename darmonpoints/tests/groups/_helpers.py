"""Shared helpers of the ``groups`` tests: the stored groups (datasets/arith_groups_v2), the old oracle, counts.

Datasets location: DARMON_DATASETS (as the core, padic and qalg tests), else ~/DarmonVonk/datasets. Missing store: the
stored-data tests are skipped, or fail under COMPAT_REQUIRE_LC=1 unless DARMON_DATASETS points to a path whose first
component does not exist (the documented "no datasets" run, rule of tests/qalg/_helpers.py).

Old groups are rebuilt without Magma (DARMONPOINTS_FORBID_MAGMA=1): ``groups.store.import_arithgroup`` for the
Fuchsian ones, ``groups.store.load_group`` for the S-arithmetic ones. They are cached per process (building takes
seconds; the groups are not modified by the tests).
"""
import glob
import gzip
import json
import os
import random
import time
import unittest
import zlib

import sage.all  # noqa: F401
from sage.all import QQ, ZZ

DATASETS_ENV = os.environ.get("DARMON_DATASETS")
DATASETS = DATASETS_ENV or os.path.expanduser("~/DarmonVonk/datasets")
STORE = os.path.join(DATASETS, "arith_groups_v2")
REQUIRE = os.environ.get("COMPAT_REQUIRE_LC") == "1"
COUNTS = {}
TIMINGS = {}


def count(name, k=1):
    COUNTS[name] = COUNTS.get(name, 0) + k


def dump_counts(module):
    out = os.environ.get("GROUPS_COUNTS_DIR")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, module + ".json"), "w") as f:
            json.dump({"counts": COUNTS, "timings": TIMINGS}, f, indent=1, sort_keys=True, default=str)


def _declared_absent(path):
    parts = [c for c in os.path.abspath(path).split(os.sep) if c]
    return bool(parts) and not os.path.exists(os.sep + parts[0])


def require_store():
    if os.path.isdir(os.path.join(STORE, "fuchsian")):
        return
    if not REQUIRE or (DATASETS_ENV and _declared_absent(DATASETS)):
        raise unittest.SkipTest("group store not found at %s" % STORE)
    raise RuntimeError("group store not found at %s (COMPAT_REQUIRE_LC=1)" % STORE)


def fuchsian_paths():
    require_store()
    return sorted(glob.glob(os.path.join(STORE, "fuchsian", "*", "PSL2.json.gz")))


_CACHE = {}


def stored_fuchsian():
    """[(label, data dict, old group)] for the 11 stored Fuchsian groups (rebuilt, cached)."""
    from darmonpoints.groups import store

    if "fuchsian" not in _CACHE:
        out = []
        for path in fuchsian_paths():
            data = store.read_json(path)
            G = store.import_arithgroup(data)
            out.append((os.path.basename(os.path.dirname(path)), data, G))
        _CACHE["fuchsian"] = out
    return _CACHE["fuchsian"]


SARITH_LEVELS = [(3, 10, 1), (3, 10, 7), (3, 14, 5), (5, 14, 3), (5, 6, 1), (5, 6, 7), (7, 6, 5)]


def stored_sarith():
    """[((p, D, N), BigArithGroup)] for the 7 stored S-arithmetic levels (rebuilt without Magma, cached)."""
    from darmonpoints.groups import store

    require_store()
    if "sarith" not in _CACHE:
        out = []
        for p, D, N in SARITH_LEVELS:
            G = store.load_group(p, D, N, [STORE])
            if G is None:
                raise RuntimeError("level %s not stored" % ((p, D, N),))
            out.append(((p, D, N), G))
        _CACHE["sarith"] = out
    return _CACHE["sarith"]


class timed:
    def __init__(self, key):
        self.key = key

    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.time() - self.t
        TIMINGS.setdefault(self.key, []).append(round(self.elapsed, 4))
        return False


def outcome(f, *args, **kwargs):
    """('ok', value) or ('err', exception class): what a call does, for exact old/new comparison."""
    try:
        return ("ok", f(*args, **kwargs))
    except Exception as e:  # noqa: BLE001
        return ("err", type(e))


def same_outcome(tc, old, new, msg=""):
    """Assert two outcomes are equal: same exception class, or equal values of the same (recursive) type."""
    tc.assertEqual(old[0], new[0], msg)
    if old[0] == "err":
        tc.assertIs(old[1], new[1], msg)
    else:
        tc.assertEqual(old[1], new[1], msg)
        tc.assertEqual(type_tree(old[1]), type_tree(new[1]), msg)


def type_tree(x):
    if isinstance(x, (list, tuple)):
        return (type(x).__name__, [type_tree(y) for y in x])
    return type(x).__name__


def rng(seed):
    return random.Random(seed)


def seed_of(label):
    """A seed that is the same in every process (str hashes are randomized per process)."""
    return zlib.crc32(label.encode())


def built_groups():
    """[(label, old group)]: Magma-free built groups (matrix groups Gamma0(11), Gamma0(55); a Kleinian group over QQ(i)
    with units of order 4; ArithGroup(QQ, 6, None, 5)) and the stub groups of ``_stub`` (a free group, PSL2(Z), a
    projective matrix group over Z[sqrt 2])."""
    if "built" not in _CACHE:
        from sage.all import QuadraticField

        from darmonpoints.sarithgroup import ArithGroup, BigArithGroup

        from . import _stub

        out = []
        GS = BigArithGroup(5, 1, 11, base=QQ, grouptype="PSL2", use_shapiro=False, outfile="/tmp/darmonpoints_2a1.tmp")
        out.append(("Gamma0(11) matrices", GS.Gn))
        out.append(("Gamma0(55) matrices", GS.Gpn))
        F = QuadraticField(-1, "i")
        G2 = BigArithGroup(F.ideal(2 + F.gen()), (F(1), F(1)), F.ideal(3), base=F, use_shapiro=False, outfile="/tmp/darmonpoints_2a1.tmp")
        out.append(("QQ(i) kleinian Gn", G2.Gn))
        out.append(("QQ(i) kleinian Gpn", G2.Gpn))
        out.append(("ArithGroup(QQ,6,5)", ArithGroup(QQ, 6, None, 5)))
        out.append(("stub sanov", _stub.sanov()))
        out.append(("stub psl2z", _stub.psl2z()))
        out.append(("stub sl2z over Z[sqrt2]", _stub.sl2z_quad()))
        _CACHE["built"] = out
    return _CACHE["built"]


def built_padic():
    """[(label, p, BigArithGroup)] built Magma-free for NAMED primes, p = 2 included (the stored levels have p = 3, 5, 7)."""
    if "built_padic" not in _CACHE:
        from darmonpoints.sarithgroup import BigArithGroup

        out = []
        for p, D, N in ((2, 1, 11), (2, 15, 1), (2, 21, 1), (3, 1, 11), (5, 1, 11), (7, 1, 11)):
            GS = BigArithGroup(p, D, N, base=QQ, grouptype="PSL2", use_shapiro=False, outfile="/tmp/darmonpoints_2a1.tmp")
            out.append(("built p=%d D=%d N=%d" % (p, D, N), p, GS))
        _CACHE["built_padic"] = out
    return _CACHE["built_padic"]
