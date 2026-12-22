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
from sage.all import GF, QQ, ZZ, Infinity, PolynomialRing, Qp, Qq, Zp, set_random_seed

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


# Random lift tests (verify fix round): an inexact input is lifted to exact completions in the same field with a
# larger precision cap, whose roots are computed independently; a root returned must be congruent to a root of every
# lift to its own precision. p = 2 and p = 3 are explicit in these tests (PRIMES has no 2).


def to_larger_cap(z, Kb):
    """``z`` (an element of a p-adic field) as an element of ``Kb``, the same field with a larger precision cap, with
    the same absolute precision. Eisenstein extensions go through the pi-adic digits: Sage's conversion between two caps
    of an Eisenstein extension garbles the last digits of elements known to the smaller cap."""
    N = z.precision_absolute()
    if z == 0:
        return Kb(0) if N == Infinity else Kb(0).add_bigoh(N)
    if z.parent().absolute_e() == 1:
        w = Kb(z)
    else:
        pi = Kb.uniformizer()
        v = z.valuation()
        w = sum((Kb(ZZ(d)) * pi ** (v + i) for i, d in enumerate(z.expansion()) if d != 0), Kb(0)).add_bigoh(N)
    if w.precision_absolute() != N:
        raise AssertionError((z, w))
    return w


def random_completion(z, Kb, rng):
    """A random exact completion of ``z`` in ``Kb`` (larger cap): ``z + pi^N t``, N the absolute precision of ``z`` and
    t a random integer of ``Kb`` (``z`` padded with zeros one time in five)."""
    w = to_larger_cap(z, Kb)
    N = z.precision_absolute()
    if N == Infinity:
        return w
    w = w.lift_to_precision()
    if rng.random() < 0.2:
        return w
    return w + Kb.uniformizer() ** N * random_integral(Kb, rng)


def congruent(r, s):
    """Whether ``r`` is congruent to ``s`` to the precision of ``r`` (``s`` known at least that far; for an exact zero
    ``r``: ``s`` is zero to its precision)."""
    N = r.precision_absolute()
    if r == 0 and N == Infinity:
        return s == 0
    return s.precision_absolute() >= N and (r - s).valuation() >= N


_UNITY = {}


def _verified_roots(x, n, cands):
    need = x.valuation() + x.parent().precision_cap() // 2
    out = []
    for y in cands:
        if (y ** n - x).valuation() < need:
            continue
        if not any((y - z).valuation() >= need - x.valuation() // n - 6 for z in out):
            out.append(y)
    return out


def _root_candidates(x, n):
    """Candidate n-th roots of x from Sage's nth_root, Sage's polynomial roots and darmonpoints.padic.roots.our_nroot
    (each may raise: Sage's nth_root raises TypeError for p | n in Eisenstein extensions)."""
    from darmonpoints.padic.roots import our_nroot

    out = []
    for f in (
        lambda: x.nth_root(n, all=True),
        lambda: [r for r, _ in PolynomialRing(x.parent(), "t")([-x] + [0] * (n - 1) + [1]).roots()],
        lambda: our_nroot(x, n, return_all=True),
    ):
        try:
            out += list(f())
        except Exception:  # noqa: BLE001  (a method that fails is skipped; the others decide)
            pass
    return out


def nth_roots_oracle(x, n):
    """All ``n``-th roots of ``x`` (an element known to a large precision): one root checked to high precision
    (``v(y^n - x) >= v(x) + cap/2``) from any of three methods, times the ``n``-th roots of unity of the field (found
    and checked the same way); ``[]`` if none of the methods finds a checked root."""
    if x == 0:
        return [x]
    if n < 0:
        x, n = ~x, -n
    V = _verified_roots(x, n, _root_candidates(x, n))
    if not V:
        return []
    K = x.parent()
    if (K, n) not in _UNITY:
        _UNITY[(K, n)] = _verified_roots(K(1), n, _root_candidates(K(1), n))
    return [V[0] * z for z in _UNITY[(K, n)]]
