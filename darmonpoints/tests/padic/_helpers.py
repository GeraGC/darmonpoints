"""Shared helpers of the padic equivalence tests: fields, seeded random elements, fingerprints, counters.

Counts: every test calls ``count(name, n)``; at the end of a module the counts are printed as lines
``PADIC-COUNT <module> <name> <n>`` (stderr) and, if ``PADIC_COUNTS_DIR`` is set, written to
``<dir>/<module>.json`` (the report collects them).
"""
import json
import os
import random
import sys

import sage.all  # noqa: F401
from sage.all import GF, QQ, ZZ, PolynomialRing, Qp, Qq, Zp, set_random_seed

PRIMES = (3, 5, 7, 11, 13)
_Qx = PolynomialRing(QQ, "x")
X = _Qx.gen()

COUNTS = {}


def count(name, n=1):
    COUNTS[name] = COUNTS.get(name, 0) + n


def dump_counts(module):
    for k in sorted(COUNTS):
        print("PADIC-COUNT %s %s %s" % (module, k, COUNTS[k]), file=sys.stderr)
    d = os.environ.get("PADIC_COUNTS_DIR")
    if d:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, module + ".json"), "w") as f:
            json.dump(COUNTS, f, indent=1, sort_keys=True)
    COUNTS.clear()  # (the modules run one after the other in one process)


def least_nonresidue(p):
    return next(a for a in range(2, p) if not GF(p)(a).is_square())


def inert_legacy_poly(p):
    """A monic x^2 - x - c irreducible modulo p (a 'legacy'-type model of Q_{p^2})."""
    for c in range(1, 200):
        if (1 + 4 * c) % p and GF(p)(1 + 4 * c).is_square() is False:
            return X ** 2 - X - c
    raise ValueError(p)


def field(kind, p, prec):
    """The test fields: Qp, Zp, Qq (Conway), B1 (x^2 - delta), leg (x^2 - x - c), eis (x^2 - p), eis2 (x^2 - p*delta)."""
    Q = Qp(p, prec)
    if kind == "Qp":
        return Q
    if kind == "Zp":
        return Zp(p, prec)
    if kind == "Qq":
        return Qq(ZZ(p) ** 2, prec, names="a")
    if kind == "B1":
        return Q.extension((X ** 2 - least_nonresidue(p)).change_ring(Q), names="g")
    if kind == "leg":
        return Q.extension(inert_legacy_poly(p).change_ring(Q), names="g")
    if kind == "eis":
        return Q.extension((X ** 2 - p).change_ring(Q), names="pi")
    if kind == "eis2":
        return Q.extension((X ** 2 - p * least_nonresidue(p)).change_ring(Q), names="pi")
    raise ValueError(kind)


UNRAMIFIED_KINDS = ("Qq", "B1", "leg")
E1_KINDS = ("Qp",) + UNRAMIFIED_KINDS
RAMIFIED_KINDS = ("eis", "eis2")


def seeded(seed):
    """A python Random and Sage's global seed, both set from ``seed``."""
    set_random_seed(seed)
    return random.Random(seed)


def random_integral(K, rng, unit=False):
    """A random element of the ring of integers of K, known to the precision cap (a unit if ``unit``)."""
    p = ZZ(K.prime())
    cap = K.precision_cap()
    e = ZZ(K.absolute_e())
    N = -((-cap) // e)  # digits of p needed for pi^cap
    while True:
        if K.absolute_degree() == 1:
            y = K(ZZ(rng.randrange(p ** N)))
        else:
            g = K.gen()
            y = sum((K(ZZ(rng.randrange(p ** N))) * g ** i for i in range(K.absolute_degree())), K(0))
        if not unit or y.valuation() == 0:
            return y


def fingerprint(x):
    """A string that determines a p-adic element (digits and precision) and its parent."""
    if isinstance(x, list):
        return [fingerprint(o) for o in x]
    try:
        prec = x.precision_absolute()
    except AttributeError:
        prec = None
    return "%s | prec %s | %s" % (x, prec, id(x.parent()) if hasattr(x, "parent") else type(x))


def run(f, *args, **kwds):
    """(result, None) or (None, exception type)."""
    try:
        return f(*args, **kwds), None
    except Exception as e:  # noqa: BLE001  (the tests compare exception types)
        return None, type(e)
