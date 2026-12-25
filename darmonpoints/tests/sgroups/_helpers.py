"""Shared helpers of the ``sgroups`` tests (WP 2c): the stored S-arithmetic levels, the old oracle, the new group, counts.

The data location rule is that of ``tests/groups/_helpers.py`` (``DARMON_DATASETS``; missing store: skip, or fail under
``COMPAT_REQUIRE_LC=1`` unless the documented "no datasets" run). Old groups are rebuilt without Magma
(``DARMONPOINTS_FORBID_MAGMA=1``) by ``groups.store.load_group``; the new ones by ``Store.load_parts`` +
``BigArithGroup.from_parts``. Tests that build an old group run in a forked child (``isolated``): old groups consume
PARI's shared random generator and the old code leaks C-level memory (WP 2b / 2a4 findings).
"""
import functools
import json
import os
import random
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, ZZ

from ..groups._helpers import DATASETS, SARITH_LEVELS, STORE, require_store, rng, seed_of  # noqa: F401

COUNTS = {}
PRIMES = {3: [(3, 10, 1), (3, 10, 7), (3, 14, 5)], 5: [(5, 14, 3), (5, 6, 1), (5, 6, 7)], 7: [(7, 6, 5)]}


def count(name, k=1):
    COUNTS[name] = COUNTS.get(name, 0) + k


def dump_counts(module):
    out = os.environ.get("SGROUPS_COUNTS_DIR")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, module + ".json"), "w") as f:
            json.dump({"counts": COUNTS}, f, indent=1, sort_keys=True, default=str)


def label(level):
    return "%s_%s_%s" % level


_CACHE = {}


def old_group(level):
    """The OLD S-arithmetic group of the stored level (rebuilt without Magma), cached per process."""
    from darmonpoints.groups import store

    require_store()
    key = ("old", level)
    if key not in _CACHE:
        G = store.load_group(*level, [STORE])
        if G is None:
            raise RuntimeError("level %s not stored" % (level,))
        _CACHE[key] = G
    return _CACHE[key]


def parts(level):
    """``(record, Gn, Gpn)`` of the stored level, new Fuchsian class, cached per process."""
    from darmonpoints.groups.store import Store

    require_store()
    key = ("parts", level)
    if key not in _CACHE:
        _CACHE[key] = Store([STORE]).load_parts(*level)
    return _CACHE[key]


def new_group(level, fresh=False, **kw):
    """A NEW ``BigArithGroup`` of the stored level (``fresh``: a new object on freshly loaded parts)."""
    from darmonpoints.groups.store import Store
    from darmonpoints.sgroups.bigarith import BigArithGroup

    require_store()
    if fresh or kw:
        rec, Gn, Gpn = Store([STORE]).load_parts(*level)
        return BigArithGroup.from_parts(rec, Gn, Gpn, **kw)
    key = ("new", level)
    if key not in _CACHE:
        rec, Gn, Gpn = parts(level)
        _CACHE[key] = BigArithGroup.from_parts(rec, Gn, Gpn)
    return _CACHE[key]


def read_checks(level):
    from darmonpoints.groups import store

    require_store()
    return store.read_json(store.find(store.sarith_relpath(*level), [STORE]))


def isolated(cls):
    """Class decorator: run every ``test_*`` method of the class in a forked child process (see the module docstring).
    Failures, errors and skips are reported by the parent as the child raised them; the child's counts are merged."""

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

            p = mp.Process(target=child)
            p.start()
            send.close()
            try:
                msg = recv.recv()
            except EOFError:
                p.join()
                self.fail("the test process died (exit code %s)" % p.exitcode)
            p.join()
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


def exact_matrix(M):
    """A comparable record of a p-adic matrix that includes the precision of every entry (``==`` on p-adics compares
    up to the lower precision only, so it cannot see a lost digit)."""
    return tuple((x.valuation(), x.precision_absolute(), x.lift()) for x in M.list())


def random_quaternions(G, r, n, kinds=("gens", "reps", "products", "fractions")):
    """``n`` seeded quaternions of the algebra of ``G`` (a new ``BigArithGroup``): group elements, BT reps, products,
    and non-integral elements (arbitrary rational coordinates, with and without ``p`` in the denominators)."""
    B = G.Gn.B
    gens = [g.quaternion_rep for g in G.Gn.gens()] + [g.quaternion_rep for g in G.Gpn.gens()]
    reps = G.get_BT_reps()
    out = []
    while len(out) < n:
        kind = kinds[len(out) % len(kinds)]
        if kind == "gens":
            q = r.choice(gens)
            q = q if r.random() < 0.5 else q**-1
        elif kind == "reps":
            q = r.choice(reps)
        elif kind == "products":
            q = B.one()
            for _ in range(r.randint(1, 8)):
                g = r.choice(gens + reps)
                q = q * (g if r.random() < 0.5 else g**-1)
        else:
            den = r.choice([1, 2, 3, 5, 7, int(G.p), int(G.p) ** 2, int(G.p) ** 3, 10, 49])
            q = B([QQ(r.randint(-50, 50)) / den for _ in range(4)])
            if q == 0:
                q = B.one()
        out.append(q)
    return out
