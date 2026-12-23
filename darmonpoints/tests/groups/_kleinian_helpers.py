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
TIMEOUT = 90  # seconds: finite, an order of magnitude above every case (each builds in about a second), small enough to stop a non-terminating mutant


def count(name, k=1):
    COUNTS[name] = COUNTS.get(name, 0) + k


def release_caches():
    """Drop the per-process caches of old/new groups and recorded calls (memory: the old code and the port leak C-level
    memory per ``normalized_basis`` call, see the report)."""
    import gc

    _OLD.clear()
    try:
        from . import test_kleinian_group as g

        g._NEW.clear()
    except Exception:  # noqa: BLE001
        pass
    try:
        from . import test_kleinian_geometry as t

        t.RECORDED.clear()
    except Exception:  # noqa: BLE001
        pass
    gc.collect()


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
    "cubic": dict(poly=[-2, 0, 0, 1], ab=([-1], [1, -2]), level=None, gt="PSL2", tier="fast"),
    "qi_sl2": dict(poly=[1, 0, 1], ab=None, level=None, gt="SL2", tier="fast"),
    "qi_gl2": dict(poly=[1, 0, 1], ab=None, level=None, gt="GL2", tier="fast"),
    "q2_gl2": dict(poly=[2, 0, 1], ab=None, level=None, gt="GL2", tier="fast"),  # units +-1: GL2 works
    "q2_sl2": dict(poly=[2, 0, 1], ab=None, level=None, gt="SL2", tier="fast"),
    # slow tier (DARMON_SLOW_TESTS=1): larger levels
    "qi_l7": dict(poly=[1, 0, 1], ab=None, level=[7], gt="PSL2", tier="slow"),  # inert prime, norm 49
    "qi_l13": dict(poly=[1, 0, 1], ab=None, level=[3, 2], gt="PSL2", tier="slow"),  # (3+2i), norm 13
    "q3_l7": dict(poly=[1, -1, 1], ab=None, level=[2, 1], gt="PSL2", tier="slow"),  # (2+w), norm 7
    "q2_l11": dict(poly=[2, 0, 1], ab=None, level=[3, 1], gt="PSL2", tier="slow"),  # (3+w), norm 11
    "d7_eich11": dict(poly=[2, -1, 1], ab=([-1, -4], [-33, 12]), level=[1, 2], gt="PSL2", tier="slow"),  # norm 11
    "cubic_eich29": dict(poly=[-2, 0, 0, 1], ab=([-1], [1, -2]), level=[3, 1], gt="PSL2", tier="slow"),  # (c+3), norm 29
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
    """The old ``ArithGroup_nf_kleinian`` of a case (no Magma). Old defect: ``ArithGroup_nf_generic.__init__`` takes
    ``timeout`` as a named argument and does not pass it on, so ``ArithGroup_nf_kleinian(..., timeout=T)`` never times
    out. The group is therefore built with ``compute_presentation=False`` and ``_init_geometric_data(timeout=...)`` is
    called by hand, which is the call the constructor would make with the timeout it dropped."""
    from darmonpoints.arithgroup import ArithGroup_nf_kleinian

    F, a, b, lev = case_data(case)
    import gmpy2

    saved = gmpy2.get_context().precision  # the old code leaves the global gmpy2 precision changed
    try:
        with fixed_seed(seed):
            G = ArithGroup_nf_kleinian(
                F, a, b, lev, grouptype=CASES[case]["gt"], magma=None, compute_presentation=False
            )
            G._init_geometric_data(timeout=timeout, **kw)
            return G
    finally:
        gmpy2.get_context().precision = saved


def build_old_default(case, seed=SEED, timeout=TIMEOUT):
    """The constructor path as it is (``timeout`` swallowed: pinned old defect)."""
    from darmonpoints.arithgroup import ArithGroup_nf_kleinian
    import gmpy2

    F, a, b, lev = case_data(case)
    saved = gmpy2.get_context().precision
    try:
        with fixed_seed(seed):
            return ArithGroup_nf_kleinian(F, a, b, lev, grouptype=CASES[case]["gt"], magma=None, timeout=timeout)
    finally:
        gmpy2.get_context().precision = saved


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


# ---------------------------------------------------------------------------------------------------------------
# comparison tools
# ---------------------------------------------------------------------------------------------------------------
import contextlib as _cl
import random as _random

import gmpy2
from gmpy2 import mpc, mpfr

PRS = (20, 60)  # the two working precisions (digits) of the function-level tests


def old_module():
    from darmonpoints import kleinian

    return kleinian


@_cl.contextmanager
def ambient(bits):
    """Set the ambient gmpy2 precision for the duration (restored after)."""
    c = gmpy2.get_context()
    old = c.precision
    c.precision = bits
    try:
        yield
    finally:
        gmpy2.get_context().precision = old


def new_ctx(pr):
    from darmonpoints.groups.kleinian.geometry import Context

    return Context(pr)


def old_ctx(pr):
    """The old ``_Ctx`` (it sets the global precision: restored here)."""
    K = old_module()
    with ambient(gmpy2.get_context().precision):
        return K._Ctx(pr)


def canon(x):
    """A comparable structure with exact ``repr`` of every mpfr/mpc (precision included), Sage objects by repr and
    type, spheres/circles by their fields; sets sorted. Classes of old and new spheres are told apart by name only."""
    if isinstance(x, (mpfr, mpc)):
        return ("mp", type(x).__name__, repr(x))
    if isinstance(x, bool) or x is None:
        return x
    if isinstance(x, (int, str)):
        return x
    if isinstance(x, (list, tuple)):
        return (type(x).__name__, tuple(canon(y) for y in x))
    if isinstance(x, (set, frozenset)):
        return ("set", tuple(sorted(canon(y) for y in x)))
    if isinstance(x, dict):
        return ("dict", tuple((str(k), canon(v)) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))))
    n = type(x).__name__
    if n == "Sphere":
        return ("Sphere", canon(x.center), canon(x.radius), canon(x.g), canon(x.matrix), canon(x.edges))
    if n == "Circle":
        return ("Circle", canon(x.center), canon(x.radius)) + tuple(
            canon(getattr(x, a)) for a in ("e1", "e2", "e3") if hasattr(x, a)
        )
    return (n, repr(x))


def outcome(fn, *args, **kw):
    """('ok', canon(value)) or ('err', class name, message)."""
    try:
        return ("ok", canon(fn(*args, **kw)))
    except BaseException as e:  # noqa: BLE001
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        return ("err", type(e).__name__, str(e))


def rng_of(label, seed=SEED):
    import zlib

    return _random.Random(zlib.crc32(label.encode()) ^ seed)


SPECIALS = (0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 1e-30, 1e-12, 3.0)


def rnum(rng, scale=2.0):
    r = rng.random()
    if r < 0.12:
        return mpfr(rng.choice(SPECIALS))
    return mpfr(rng.uniform(-scale, scale))


def rquat(rng, kind="any"):
    """A quaternion (4-tuple of mpfr at the ambient precision)."""
    if kind == "zero":
        return tuple(mpfr(0) for _ in range(4))
    if kind == "ball":  # a point of the open ball
        while True:
            v = [rng.uniform(-1, 1) for _ in range(3)]
            n = sum(c * c for c in v)
            if n < 0.97:
                return (mpfr(v[0]), mpfr(v[1]), mpfr(v[2]), mpfr(0))
    if kind == "sphere":  # (nearly) on the unit sphere
        v = [rng.gauss(0, 1) for _ in range(3)]
        n = sum(c * c for c in v) ** 0.5
        return (mpfr(v[0] / n), mpfr(v[1] / n), mpfr(v[2] / n), mpfr(0))
    if kind == "point":
        return (rnum(rng), rnum(rng), rnum(rng), mpfr(0))
    return (rnum(rng), rnum(rng), rnum(rng), rnum(rng))


def rpair(rng):
    """Two quaternions, sometimes parallel / equal / opposite / zero."""
    x = rquat(rng, rng.choice(["any", "point", "ball"]))
    r = rng.random()
    if r < 0.1:
        return x, x
    if r < 0.2:
        c = mpfr(rng.choice([2.0, -3.0, 0.5, -1.0]))
        return x, tuple(c * a for a in x)
    if r < 0.25:
        return x, rquat(rng, "zero")
    return x, rquat(rng, rng.choice(["any", "point", "ball"]))


def snap_domain(F, FE, IE):
    """A plain-data snapshot of an exterior domain (to replay on old and new classes)."""

    def sph(S):
        return (S.center, S.radius, S.g, S.matrix, set(S.edges))

    def edge(e):
        C = e[0]
        return ((C.center, C.radius, getattr(C, "e3", None)), list(e[1]), set(e[2]))

    return [sph(S) for S in F], [edge(e) for e in FE], [edge(e) for e in IE]


def build_domain(snap, SphereCls, CircleCls):
    Fs, FEs, IEs = snap

    def mk(s):
        S = SphereCls(s[0], s[1], s[2], s[3])
        S.edges = set(s[4])
        return S

    def edge(e):
        c = e[0]
        C = CircleCls(c[0], c[1], c[2]) if c[2] is not None else CircleCls(c[0], c[1])
        return [C, list(e[1]), set(e[2])]

    return [mk(s) for s in Fs], [edge(e) for e in FEs], [edge(e) for e in IEs]


def working_cases():
    """The cases whose old group builds (qi_gl2 raises in the old unit-relation code; it is pinned in
    test_kleinian_group) and that are in the active tier."""
    return [c for c, d in CASES.items() if c != "qi_gl2" and (d["tier"] == "fast" or SLOW)]


def case_elements(G, rng, n):
    """Elements of the group of an old group ``G`` (quaternions of ``G.B``): generators, inverses, the identity,
    scalars (units), random products of generators (length <= 6), basis elements of the order (not of norm one), and
    for M_2 a few parabolic elements."""
    B = G.B
    out = [B.one()] + [g for g in G.Ugens] + [g ** -1 for g in G.Ugens]
    F = G.F
    out += [B(F(u)) for u in F.unit_group().gens_values()]
    out += [B(-1)]
    out += list(G._get_O_basis())[:8]
    if G.B.invariants() == (1, 1):
        i, j, k = B.gens()
        for x in [1, F.gen(), 2, 1 + F.gen()]:
            out.append(1 + x * (j + k) / 2)
            out.append(1 + x * (j - k) / 2)
    while len(out) < n:
        w = [rng.choice(range(1, len(G.Ugens) + 1)) * rng.choice([1, -1]) for _ in range(rng.randrange(1, 7))]
        q = B.one()
        for i in w:
            q = q * (G.Ugens[i - 1] if i > 0 else G.Ugens[-i - 1] ** -1)
        out.append(q)
    return out[:n] if len(out) > n else out


class KTest(unittest.TestCase):
    """Base class: every test starts and ends at the ambient gmpy2 precision 53 (the old code leaves the global
    precision changed; no test may depend on it)."""

    def setUp(self):
        gmpy2.get_context().precision = 53

    def tearDown(self):
        gmpy2.get_context().precision = 53


def prime_caches(new_groups=False):
    """Build (in the parent process) the old groups of the active cases, and with ``new_groups`` the new ones, so that the
    forked test processes inherit them."""
    for c in working_cases():
        old_group(c)
    if new_groups:
        from .test_kleinian_group import new_group

        for c in working_cases():
            new_group(c)
    gmpy2.get_context().precision = 53


def isolated(cls):
    """Class decorator: run every ``test_*`` method of the class in a forked child process.

    Why: the old ``kleinian`` code and the port both lose a few tens of MB of C-level memory per ``normalized_basis``
    call (found while writing these tests: about 30 MB per call, 12 GB for the whole suite in one process), and
    ``unittest discover`` runs all tests of the directory in one process. The child dies after the test, the parent
    stays small; the caches built in the parent (``prime_caches``) are inherited. Failures, errors and skips are
    reported by the parent exactly as the child raised them (traceback text); the child's ``count`` totals are merged.
    """
    import functools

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
        if name.startswith("test") and callable(getattr(cls, name)):
            setattr(cls, name, wrap(getattr(cls, name)))
    return cls
