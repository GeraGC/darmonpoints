"""Helpers of the WP 2a2 tests: the NEW stored groups next to the OLD ones (helpers of 2a1 are re-used, not edited)."""
import copy
import random

import sage.all  # noqa: F401
from sage.all import ComplexField, QQ, RealField, ZZ

from ._helpers import count, dump_counts, outcome, rng, same_outcome, seed_of, stored_fuchsian, timed  # noqa: F401

_CACHE = {}


def new_fuchsian():
    """[(label, data, old group, new FuchsianGroup)], the new ones from ``FuchsianGroup.from_data`` (validated)."""
    from darmonpoints.groups.fuchsian import FuchsianGroup

    if "new" not in _CACHE:
        out = []
        for label, data, old in stored_fuchsian():
            out.append((label, data, old, FuchsianGroup.from_data(data)))
        _CACHE["new"] = out
    return _CACHE["new"]


def old_view(new, old):
    """A shallow copy of the group ``new`` whose ``element_class`` builds OLD elements on the group ``old``: the element
    tests of 2a1, which take ``G.element_class(G, ...)`` as the old side and ``GroupElement(G, ...)`` as the new one,
    then compare old elements on the old parent with new elements on the new parent. (Old elements cannot have the new
    group as parent: it is not a Sage ``Parent``. Element hashes include ``hash(parent)``, so the copy also takes the
    hash of ``old``.)"""
    V = copy.copy(new)
    V.__class__ = type("OldView", (type(new),), {"__hash__": lambda self: hash(old)})
    V.element_class = lambda _parent, *args, **kwargs: old.element_class(old, *args, **kwargs)
    return V


def random_group_quaternion(G, r, maxlen=40):
    """A product of 1..maxlen random generators and inverses (a quaternion of norm 1 of the order)."""
    U = G.Ugens
    q = G.B.one()
    for _ in range(r.randint(1, maxlen)):
        i = r.randrange(len(U))
        q = q * (U[i] if r.random() < 0.5 else U[i] ** -1)
    return q


def norm_one_elements(G, radius, cap):
    """Norm-1 elements of the order found by the box search of ``qalg.search`` (not products of generators), completed
    with products of several of them and their inverses (still not products of the generators) up to ``cap`` elements."""
    from darmonpoints.qalg.search import enumerate_elements_of_norm

    found = enumerate_elements_of_norm(G._order, 1, radius=max(radius, 6), max_elements=-1, return_all=True)
    out, seen = [], set()
    for x in found:
        if x not in seen:
            seen.add(x)
            out.append(x)
    r = random.Random(len(out) + 17)
    base = list(out)
    tries = 0
    while len(out) < cap and base and tries < 20 * cap:
        tries += 1
        x = G.B.one()
        for _ in range(r.randint(2, 7)):
            y = r.choice(base)
            x = x * (y if r.random() < 0.5 else y**-1)
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out[:cap]


def az0_pair(G, delta, realprec=800):
    """(az0 in double, az0 as the old C float32 code computes it) for the first step of the angular word problem of
    the stored group ``G`` on ``delta``: independent of ``groups.fuchsian._worda`` (numpy float32 emulation)."""
    import numpy as np

    CC = ComplexField(realprec)
    P = CC(0, 0.9)
    Pconj = P.conjugate()
    mats = G._splitting_at_infinity(realprec)
    phi = G.F_into_RR
    embgg = phi(delta[0]) + phi(delta[1]) * mats[1] + phi(delta[2]) * mats[2] + phi(delta[3]) * mats[3]
    x, y = P, CC(1)
    x, y = embgg[0, 0] * x + embgg[0, 1] * y, embgg[1, 0] * x + embgg[1, 1] * y
    d = float((x - P * y).argument()) - float((x - Pconj * y).argument())
    twopi = float(np.float32(2 * float(G.pi)))
    # double version of the wrapping
    a = d
    while a < 0:
        a += 2 * float(G.pi)
    while a > 2 * float(G.pi):
        a -= 2 * float(G.pi)
    # float32 version: every assignment rounds to single precision
    f = np.float32(d)
    tp = np.float32(twopi)
    while f < 0:
        f = np.float32(f + tp)
    while f > tp:
        f = np.float32(f - tp)
    return a, float(f)


def ref_word_rep(G, delta, f32=True, recompute_z0=False, fdargs=None, findex=None, max_steps=500, trace=None):
    """A pure-Python port of the angular word problem (the reference of the tests, written from the old
    ``get_word_rep_fast`` and independent of ``_worda.pyx``): ``f32`` rounds ``az0`` and ``twopi`` to single precision
    after every assignment (numpy.float32), as the C ``float`` of the old code; ``recompute_z0`` is the WRONG variant
    that recomputes ``z0`` from ``x / y`` in the VERY RARE branch (the old code uses the stale value)."""
    import numpy as np
    from bisect import bisect_left

    fdargs = G.fdargs if fdargs is None else fdargs
    findex = G.findex if findex is None else findex
    CC = ComplexField(800)
    RR = RealField(800)
    P = CC(0, 0.9)
    Pconj = P.conjugate()
    mats = G._splitting_at_infinity(800)
    phi = G.F_into_RR
    tw = G.get_embgquats_twisted(P)
    gammas_inv = [None] + [o.conjugate() for o in G.gquats[1:]]
    B = delta.parent()
    ngq = int(G.ngquats)
    cast = (lambda v: np.float32(v)) if f32 else (lambda v: float(v))
    twopi = cast(2 * float(G.pi))
    emb = lambda q: phi(q[0]) + phi(q[1]) * mats[1] + phi(q[2]) * mats[2] + phi(q[3]) * mats[3]
    embgg = emb(delta)
    x, y = P, CC(1)
    z0 = CC(0)
    oldji = 0
    ans = []
    steps = 0
    while not delta.is_one():
        if (-delta).is_one():
            delta = B.one()
            if trace is not None:
                trace["minus_exit"] = trace.get("minus_exit", 0) + 1
            break
        steps += 1
        if steps > max_steps:
            raise RuntimeError("ref: too many steps")
        x, y = embgg[0, 0] * x + embgg[0, 1] * y, embgg[1, 0] * x + embgg[1, 1] * y
        az0 = cast(float((x - P * y).argument()) - float((x - Pconj * y).argument()))
        while az0 < 0:
            az0 = cast(az0 + twopi)
        while az0 > twopi:
            az0 = cast(az0 - twopi)
        az = float(az0)
        if az > fdargs[-1]:
            z1 = x / y
            z0 = (z1 - P) / (z1 - Pconj)
            ji = findex[0]
            a, b, c, d = tw[ji]
            if ((a * z0 + b) / (c * z0 + d)).abs() > z0.abs():
                ji = findex[1]
            if trace is not None:
                trace["less_common"] = trace.get("less_common", 0) + 1
        else:
            ji = findex[bisect_left(fdargs, az) + 1]
            if trace is not None:
                trace["common"] = trace.get("common", 0) + 1
        if ji == -oldji:
            if trace is not None:
                trace["very_rare"] = trace.get("very_rare", 0) + 1
            if recompute_z0:
                z1 = x / y
                z0 = (z1 - P) / (z1 - Pconj)
            a, b, c, d = tw[ji]
            z0 = (a * z0 + b) / (c * z0 + d)
            ii = -ngq
            while ii <= ngq:
                if ii == 0:
                    ii += 1
                    continue
                if ii + ji != 0:
                    a, b, c, d = tw[ii]
                    if ((a * z0 + b) / (c * z0 + d)).abs() < z0.abs():
                        ji = ii
                        break
                    ii += 1
                else:
                    ii += 1
                    if trace is not None:
                        trace["rare_skip"] = trace.get("rare_skip", 0) + 1
        if ji > 0:
            gg, embgg, newcs = G.gquats[ji], G.embgquats[ji], G.translate[ji]
        else:
            gg, embgg, newcs = gammas_inv[-ji], G.embgquats[-ji].adjugate(), G.translate_inv[-ji]
        delta = gg * delta
        oldji = ji
        ans.extend(newcs)
    return ans


class AlarmTimeout(Exception):
    pass


def with_timeout(seconds, f, *args, **kwargs):
    """('ok', value) / ('err', class) / ('timeout', None): the call is interrupted by SIGALRM after ``seconds``
    (the loops under test are Python loops, so the handler runs)."""
    import signal

    def handler(signum, frame):
        raise AlarmTimeout()

    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(seconds)
    try:
        return ("ok", f(*args, **kwargs))
    except AlarmTimeout:
        return ("timeout", None)
    except Exception as e:  # noqa: BLE001
        return ("err", type(e))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
