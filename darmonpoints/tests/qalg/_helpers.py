"""Shared helpers of the ``qalg`` tests: the stored groups (datasets/arith_groups_v2) and the old oracle.

Datasets location: DARMON_DATASETS (as the core and padic tests), else ~/DarmonVonk/datasets. Missing store: the
stored-data tests are skipped, or fail under COMPAT_REQUIRE_LC=1 unless DARMON_DATASETS points to a path whose first
component does not exist (the documented "no datasets" run, rule of tests/padic/test_field_model.py).
"""
import glob
import gzip
import json
import os
import time
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ

DATASETS_ENV = os.environ.get("DARMON_DATASETS")
DATASETS = DATASETS_ENV or os.path.expanduser("~/DarmonVonk/datasets")
STORE = os.path.join(DATASETS, "arith_groups_v2")
REQUIRE = os.environ.get("COMPAT_REQUIRE_LC") == "1"
COUNTS = {}
TIMINGS = {}

# the three composite levels of WP 0f (D, N, a, b)
COMPOSITE = [(6, 385, 6, 5), (10, 231, 10, 13), (14, 165, 14, 5)]


def count(name, k=1):
    COUNTS[name] = COUNTS.get(name, 0) + k


def dump_counts(module):
    out = os.environ.get("QALG_COUNTS_DIR")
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


def _load(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def stored_levels():
    """The 11 stored Fuchsian groups: dicts with label, D, N, a, b and the stored (Magma) order basis (1ijk)."""
    require_store()
    out = []
    for path in sorted(glob.glob(os.path.join(STORE, "fuchsian", "*", "PSL2.json.gz"))):
        d = _load(path)
        out.append(
            {
                "label": os.path.basename(os.path.dirname(path)),
                "D": ZZ(d["discriminant"]),
                "N": ZZ(d["level"]),
                "a": QQ(d["abtuple"][0]),
                "b": QQ(d["abtuple"][1]),
                "O_basis": [[QQ(c) for c in v] for v in d["O_basis"]],
            }
        )
    return out


def stored_sarith():
    """The 7 stored S-arithmetic groups: label, p, D, N, a, b, Gn / Gpn bases and the stored p-adic splitting."""
    require_store()
    out = []
    for path in sorted(glob.glob(os.path.join(STORE, "sarith", "*", "PSL2.json.gz"))):
        d = _load(path)
        out.append(
            {
                "label": os.path.basename(os.path.dirname(path)),
                "p": ZZ(d["p"]),
                "D": ZZ(d["discriminant"]),
                "N": ZZ(d["level"]),
                "a": QQ(d["abtuple"][0]),
                "b": QQ(d["abtuple"][1]),
                "Gn": [[QQ(c) for c in v] for v in d["Gn_O_basis"]],
                "Gpn": [[QQ(c) for c in v] for v in d["Gpn_O_basis"]],
                "splitting": d["padic_splitting"],
            }
        )
    return out


def pair(F, a, b, seed=1):
    """(new, old) algebra objects for (a, b) over F, from the same PARI random state: alginit makes random choices
    (the maximal order basis depends on the generator), so the old object is built right after setrand(seed)."""
    from sage.all import pari

    from darmonpoints.qalg.algebra import QuaternionAlgebra
    from darmonpoints.quatorder import QuaternionAlgebraPari

    pari.setrand(seed)
    old = QuaternionAlgebraPari(F, a, b)
    return QuaternionAlgebra(F, a, b, seed=seed), old


def algebras(a, b):
    """(new, old) algebra objects for (a, b) over QQ (see :func:`pair`)."""
    return pair(QQ, a, b)


def stored_orders(level):
    """(new Order, old matrix) of the stored order basis of a level dict."""
    from darmonpoints.qalg.orders import order_from_basis

    QA, QO = algebras(level["a"], level["b"])
    basis = [QA.B(v) for v in level["O_basis"]]
    O = order_from_basis(QA, basis)
    M = QO.order_matrix_from_basis([QO.B(v) for v in level["O_basis"]])
    return QA, QO, O, M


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
