r"""
The normalized basis (a Dirichlet-type fundamental domain) and the presentation of an arithmetic Kleinian group
(WP 2b): port of ``kleinian.py`` lines 1045-1642 (``_definite_gram`` ... ``presentation``), bit for bit: the order of
every floating-point operation, the iteration orders, the epsilons, the random generator (``random.Random(seed)``, or
Sage's ``getrandbits`` when ``seed is None``) and the PARI calls (``qfminim`` on the Gram matrix built here).

A time limit raises :class:`darmonpoints.core.errors.Timeout` (the old ``KleinianTimeout``). ``log`` (an optional
:class:`darmonpoints.core.logging.Log`) replaces Sage's global ``verbose``; ``None`` is silent.

EXAMPLES: see :func:`normalized_basis` and :func:`presentation`.
"""

import random as _pyrandom
from itertools import product

import gmpy2
from gmpy2 import mpfr
from sage.rings.integer_ring import ZZ
from sage.rings.rational_field import QQ

from ...core.errors import Timeout
from .geometry.context import Context
from .geometry.exterior import (
    exterior_domain,
    is_in_exterior_domain,
    update_exterior_domain,
)
from .geometry.intervals import point_in_interval
from .geometry.quat import action, mmul, qadd, qscal, qsub, qzero, scalar, sqrnorm, zero_to_p
from .geometry.spheres import _isscalar, _key, end_points, point_in_circle
from .geometry.volumes import compute_zetas, polyhedron_volume, radius_ball, volume_ball
from .order import Embedding, isometric_sphere, reduce_element

__all__ = [
    "definite_gram",
    "short_vectors",
    "EnumState",
    "process_vector",
    "enumerate_ball",
    "covolume",
    "unit_index",
    "random_hyperbolic_ball",
    "my_index",
    "normalized_basis",
    "presentation",
]


# ---------------------------------------------------------------------------
# Enumeration
# ---------------------------------------------------------------------------


def definite_gram(ctx, emb, data, basis, center1, facteur, balance):
    r"""
    Gram matrix (twice the quadratic form, as in Magma) of
    ``facteur * (|m_11|^2 + |m_12|^2 + balance * sum_{v real} v(nrd x))``
    where ``m`` is the matrix of ``x`` conjugated so that it measures the
    displacement of ``center1``.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.basis import definite_gram
        sage: from darmonpoints.groups.kleinian.order import OrderData, Embedding
        sage: from darmonpoints.groups.kleinian.geometry import Context, qzero
        sage: F.<w> = NumberField(x^2 + 1)
        sage: B = QuaternionAlgebra(F, 1, 1)
        sage: i, j, k = B.gens()
        sage: basis = [w^e * o for o in [(1 + i)/2, (j + k)/2, (j - k)/2, (1 - i)/2] for e in range(2)]
        sage: ctx = Context(20)
        sage: data = OrderData(B, basis, lambda x: True)
        sage: emb = Embedding(ctx, data)
        sage: G = definite_gram(ctx, emb, data, basis, qzero(), ctx.R(4), ctx.zero)
        sage: len(G), G[0][1] == G[1][0], G[0][0] > 0
        (8, True, True)
    """
    with ctx.local():
        return _definite_gram(ctx, emb, data, basis, center1, facteur, balance)


def _definite_gram(ctx, emb, data, basis, center1, facteur, balance):
    n = len(basis)
    h1 = zero_to_p(ctx, center1)[0]
    h2i = zero_to_p(ctx, qzero())[1]
    mats = [mmul(mmul(h2i, emb.matrix(x, normalize=False)), h1) for x in basis]
    rows = [qadd(qscal(0, m[0]), m[0]) + m[1] for m in mats]  # 8 real coordinates
    G = [[mpfr(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            s = sum(rows[i][k] * rows[j][k] for k in range(8))
            G[i][j] = G[j][i] = 2 * facteur * s
    if balance != 0:
        a, b = data.B.invariants()
        for v in emb.real_places:
            av, bv = mpfr(v(a)), mpfr(v(b))
            D = [mpfr(1), -av, -bv, av * bv]
            coeffs = [[mpfr(v(c)) for c in x.coefficient_tuple()] for x in basis]
            for i in range(n):
                for j in range(i, n):
                    s = sum(D[k] * coeffs[i][k] * coeffs[j][k] for k in range(4))
                    G[i][j] += 2 * facteur * balance * s
                    if j != i:
                        G[j][i] = G[i][j]
    return G


def _positive_definite_exact(strings):
    r"""
    Whether the symmetric matrix whose entries are the decimal strings ``strings`` (rows of rows) is positive definite,
    decided exactly: the pivots of its `LDL^T` decomposition over `\QQ` are all positive. A string that is not a finite
    decimal number makes the answer ``False``.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.basis import _positive_definite_exact as pd
        sage: pd([["2", "1"], ["1", "2"]]), pd([["1", "2"], ["2", "1"]]), pd([["0"]]), pd([["1", "1"], ["1", "1"]])
        (True, False, False, False)
        sage: pd([["1", "1"], ["1", "1.0000000000000000000000000001"]]), pd([["nan"]])
        (True, False)
    """
    n = len(strings)
    try:
        A = [[gmpy2.mpq(x) for x in row] for row in strings]
    except ValueError:
        return False
    for i in range(n):
        if A[i][i] <= 0:
            return False
        for j in range(i + 1, n):
            f = A[j][i] / A[i][i]
            for k in range(i + 1, n):
                A[j][k] -= f * A[i][k]
    return True


def _qfminim_isolated(Gp, bound_string, maxcount):
    r"""
    ``qfminim`` in a forked child: its result as a list of integer vectors, or ``[]`` if the child raises or is killed by
    a signal (the segfault of PARI on a degenerate form).
    """
    import json
    import os

    rfd, wfd = os.pipe()
    pid = os.fork()
    if pid == 0:  # child: never returns into the caller's code
        status = 1
        try:
            os.close(rfd)
            from sage.libs.pari import pari

            res = pari.qfminim(Gp, pari(bound_string), maxcount, 2)
            data = json.dumps([[int(c) for c in v] for v in res[2]]).encode()
            with os.fdopen(wfd, "wb") as out:
                out.write(data)
            status = 0
        except BaseException:  # noqa: BLE001
            pass
        finally:
            os._exit(status)
    os.close(wfd)
    chunks = []
    with os.fdopen(rfd, "rb") as inp:
        while True:
            chunk = inp.read(65536)
            if not chunk:
                break
            chunks.append(chunk)
    _, wait_status = os.waitpid(pid, 0)
    if not (os.WIFEXITED(wait_status) and os.WEXITSTATUS(wait_status) == 0):
        return []
    return [[ZZ(c) for c in v] for v in json.loads(b"".join(chunks).decode())]


def short_vectors(G, bound, maxcount):
    r"""
    The vectors `v` (up to sign) with `v^T G v \le` ``bound``, at most ``maxcount`` of them, by PARI's ``qfminim``
    on the Gram matrix ``G`` of ``mpfr`` (entries written as decimal strings). Any PARI exception gives ``[]``
    (as in the old code: a defect, see the report).

    A segmentation fault of ``qfminim`` was seen in long test runs; it was traced to PARI's state after an interrupted
    computation in the same process (a cysignals alarm), not to the form: no form is known to crash a fresh process.
    As a precaution the form (exactly the decimal strings PARI receives) is first tested for positive definiteness by
    exact `LDL^T` pivots over `\QQ`: if all pivots are positive
    ``qfminim`` runs in this process, as before; otherwise it runs in a forked child, whose result is returned, with
    ``[]`` if the child raises or is killed. No result changes with respect to the old function.

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.basis import short_vectors
        sage: G = [[mpfr(2), mpfr(0)], [mpfr(0), mpfr(2)]]
        sage: sorted(map(tuple, short_vectors(G, mpfr(2), 10)))
        [(0, 1), (1, 0)]
        sage: short_vectors([[mpfr(0)]], mpfr(1), 10)    # PARI refuses a degenerate form
        []
    """
    from sage.libs.pari import pari

    n = len(G)
    strings = [[str(G[i][j]) for j in range(n)] for i in range(n)]
    if not _positive_definite_exact(strings):
        Gp = pari.matrix(n, n, [pari(strings[i][j]) for i in range(n) for j in range(n)])
        return _qfminim_isolated(Gp, str(bound), maxcount)
    Gp = pari.matrix(n, n, [pari(strings[i][j]) for i in range(n) for j in range(n)])
    try:
        res = pari.qfminim(Gp, pari(str(bound)), maxcount, 2)
    except Exception:
        return []
    return [[ZZ(c) for c in v] for v in res[2]]


class EnumState:
    r"""
    The mutable state of the enumeration: ``data``, ``grouptype`` (1 norm one, 2 units), ``stepu``, ``divadapt``,
    ``totalvect``, ``totalgpelt``, ``enum`` (list of the elements found), ``enum_keys``, ``partialgpelt``.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.basis import EnumState
        sage: EnumState().__dict__
        {}
    """


def process_vector(st, x, allowsq):
    r"""
    Record the element ``x`` of the order found by the enumeration: skipped if scalar or of norm 0; kept (and counted
    in ``st.partialgpelt``) if its reduced norm is 1 (or, with ``allowsq``, a square unit, then divided by its square
    root) and ``st.data.contains(x)``; with ``allowsq`` and ``st.grouptype >= 2`` a unit of non-square norm is kept
    without being counted or tested.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.basis import EnumState, process_vector
        sage: F.<w> = NumberField(x^2 + 1)
        sage: B = QuaternionAlgebra(F, 1, 1)
        sage: class D: F = F; B = B; contains = staticmethod(lambda x: True)
        sage: st = EnumState(); st.data = D; st.enum = []; st.enum_keys = set(); st.partialgpelt = 0; st.grouptype = 1
        sage: process_vector(st, B(1), True); st.partialgpelt     # scalar: skipped
        0
        sage: process_vector(st, B([5/3, 4/3, 0, 0]), False); st.partialgpelt, len(st.enum)   # norm one
        (1, 1)
        sage: process_vector(st, B([5/3, 4/3, 0, 0]), False); st.partialgpelt     # a repetition is not counted again
        1
    """
    B = st.data.B
    if _isscalar(x):
        return
    nx = x.reduced_norm()
    if nx == 0:
        return
    F = st.data.F
    if abs(F(nx).norm()) == 1:
        if nx == 1 or (allowsq and F(nx).is_square()):
            if nx != 1:
                x = x / F(nx).sqrt()
            key = _key(x)
            if key not in st.enum_keys and st.data.contains(x):
                st.enum_keys.add(key)
                st.enum.append(x)
                st.partialgpelt += 1
        elif allowsq and st.grouptype >= 2:
            key = _key(x)
            if key not in st.enum_keys:
                st.enum_keys.add(key)
                st.enum.append(x)


def enumerate_ball(st, basis, G, allowsq):
    r"""
    Enumerate the short vectors of the Gram matrix ``G`` (at most 1000, bound ``st.stepu``), process each with
    :func:`process_vector`, and adapt ``st.stepu`` and ``st.divadapt`` by Page's heuristic (the step grows when few
    vectors were found and shrinks when many were). Runs in the caller's precision (``stepu`` is an ``mpfr``).

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.basis import EnumState, enumerate_ball
        sage: F.<w> = NumberField(x^2 + 1)
        sage: B = QuaternionAlgebra(F, 1, 1)
        sage: class D: F = F; B = B; contains = staticmethod(lambda x: True)
        sage: st = EnumState(); st.data = D; st.enum = []; st.enum_keys = set(); st.partialgpelt = 0
        sage: st.grouptype = 1; st.stepu = mpfr(4); st.divadapt = mpfr(9)/10; st.totalvect = 0
        sage: enumerate_ball(st, [B(1), B.gen(0), B.gen(1), B.gen(2)], [[mpfr(2 * (a == b)) for a in range(4)] for b in range(4)], True)
        sage: st.totalvect > 0, st.stepu > 4      # few vectors: the step grows
        (True, True)
    """
    maxvenum = 1000
    vecs = short_vectors(G, st.stepu, maxvenum + 2)
    partialvect = 0
    for v in vecs:
        x = sum((c * o for c, o in zip(v, basis)), st.data.B(0))
        partialvect += 1
        process_vector(st, x, allowsq)
        if partialvect >= maxvenum:
            break
    # adapt the step (Page's heuristic)
    da = st.divadapt
    if partialvect >= 900:
        st.stepu /= (100 + 5 / da) / 100
    if partialvect >= 200:
        st.stepu /= (100 + 2 / da) / 100
    if partialvect >= 60:
        st.stepu /= (100 + 1 / da) / 100
    if partialvect <= 1:
        st.stepu *= (100 + 7 / da) / 100
    if partialvect <= 10:
        st.stepu *= (100 + 4 / da) / 100
    if partialvect <= 20:
        st.stepu *= (100 + 1 / da) / 100
    st.divadapt += mpfr(1) / 9
    st.totalvect += partialvect


# ---------------------------------------------------------------------------
# Covolume
# ---------------------------------------------------------------------------


def covolume(data, prec_bits=200):
    r"""
    Covolume of the norm one group (modulo `\pm 1`) of a maximal order: a private port of ``kleinian.covolume``
    (it uses PARI's ``lfun`` for `\zeta_F(2)`; ``qalg.invariants.covolume`` uses Sage's ``zeta_function`` and so
    differs in the last bits). The PARI ``realprecision`` is restored, also after an exception.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.basis import covolume
        sage: from darmonpoints.groups.kleinian.order import OrderData
        sage: F.<w> = NumberField(x^2 + 1)
        sage: B = QuaternionAlgebra(F, 1, 1)
        sage: C = covolume(OrderData(B, [], None), 100)      # PSL2(Z[i]): |d|^(3/2) zeta_F(2) / (4 pi^2) (Humbert)
        sage: abs(C - 0.3053218647) < 1e-9
        True
    """
    from sage.libs.pari import pari
    from sage.rings.real_mpfr import RealField

    F = data.F
    RRf = RealField(prec_bits)
    pol = F.defining_polynomial().change_ring(QQ)
    old = pari.default("realprecision")
    try:
        pari.set_real_precision(int(prec_bits * 0.302) + 5)
        L = pari.lfuncreate(pari(pol).subst(pol.variable_name(), "y"))
        zK2 = RRf(pari.lfun(L, 2).real())
    finally:
        pari.set_real_precision(old)
    DK = RRf(ZZ(F.discriminant()).abs())
    phi = 1
    for nP in data.ramified_primes_norms():
        phi *= nP - 1
    n = F.degree()
    pi = RRf.pi()
    return DK ** (RRf(3) / 2) * zK2 * phi / (4 * pi**2) ** (n - 1)


def unit_index(F):
    r"""
    `[U^+ : U^2]` where `U^+` are the units positive at all real places.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.basis import unit_index
        sage: unit_index(NumberField(x^2 + 1, 'w')), unit_index(NumberField(x^3 - 2, 'c'))
        (2, 2)
    """
    U = F.unit_group()
    gens = U.gens_values()
    real = F.real_embeddings()
    # units mod squares form an F_2 vector space; count those totally positive
    count = 0
    for exps in product(range(2), repeat=len(gens)):
        u = F(1)
        for e, g in zip(exps, gens):
            if e:
                u *= g
        if all(v(u) > 0 for v in real):
            count += 1
    return count


# ---------------------------------------------------------------------------
# Main algorithm
# ---------------------------------------------------------------------------


def _add_nb(ctx, emb, g, F, FE, IE, G):
    G[_key(g)] = g
    update_exterior_domain(ctx, F, FE, IE, isometric_sphere(emb, g))
    gi = g**-1
    G[_key(gi)] = gi
    update_exterior_domain(ctx, F, FE, IE, isometric_sphere(emb, gi))


def _keep_same_group(ctx, emb, G, F, FE, IE, check_time):
    S = list(G.values())
    while True:
        add = 0
        for gamma in S:
            check_time()
            _, delta, _, _ = reduce_element(ctx, emb, gamma, F, word=False)
            gb = delta * gamma
            if not _isscalar(gb):
                add += 1
                update_exterior_domain(ctx, F, FE, IE, isometric_sphere(emb, gb))
                update_exterior_domain(ctx, F, FE, IE, isometric_sphere(emb, gb**-1))
        S = [f.g for f in F]
        if add == 0:
            break
    G.clear()
    for g in S:
        G[_key(g)] = g


def _check_pairing(ctx, emb, G, F, FE, IE, check_time):
    allpaired = True
    ie = 0
    while ie < len(FE):
        check_time()
        e = FE[ie]
        Sz = [z for z in end_points(e) if sqrnorm(z) < 1 - ctx.eps110]
        if len(Sz) < 2:
            theta = point_in_interval(ctx, e[1])
            Sz.append(point_in_circle(e[0], theta))
        if Sz and not is_in_exterior_domain(Sz[0], F, ctx.eps110):
            raise RuntimeError("Invalid edge in the exterior domain")
        for z1 in Sz:
            for f in sorted(e[2]):
                if f < len(F):
                    gamma = F[f].g
                    if not is_in_exterior_domain(
                        action(ctx, F[f].matrix, z1), F, ctx.eps110
                    ):
                        allpaired = False
                        _, delta, _, _ = reduce_element(
                            ctx, emb, gamma, F, z=z1, word=False
                        )
                        gamma = delta * gamma
                        if not _isscalar(gamma):
                            _add_nb(ctx, emb, gamma, F, FE, IE, G)
        ie += 1
    return allpaired


def _random_in_sphere(rng):
    while True:
        x, y, z = (2 * rng.random() - 1 for _ in range(3))
        w = x * x + y * y + z * z
        if 0 < w <= 1:
            w = w**0.5
            return mpfr(x / w), mpfr(y / w), mpfr(z / w)


def random_hyperbolic_ball(ctx, rng, r):
    r"""
    A random point of the hyperbolic ball of radius ``r`` around 0 (uniform for the hyperbolic volume: the volume
    is drawn with ``rng.random()``, the direction with :func:`_random_in_sphere`), as a point of the unit ball.

    EXAMPLES::

        sage: import random
        sage: from darmonpoints.groups.kleinian.basis import random_hyperbolic_ball
        sage: from darmonpoints.groups.kleinian.geometry import Context, sqrnorm
        sage: ctx = Context(20)
        sage: p = random_hyperbolic_ball(ctx, random.Random(int(1)), ctx.R(3))
        sage: sqrnorm(p) < 1, p[3] == 0
        (True, True)
    """
    with ctx.local():
        v = mpfr(rng.random()) * volume_ball(r)
        w = _random_in_sphere(rng)
        rh = radius_ball(v, ctx.eps110)
        ch = gmpy2.cosh(rh)
        re = gmpy2.sqrt((ch - 1) / (ch + 1))
        return (re * w[2], re * w[0], re * w[1], mpfr(0))


def my_index(LG, contains, B):
    r"""
    Index, coset representatives and generators of the subgroup of the
    group generated by ``LG`` cut out by ``contains`` (Page's ``myIndex``).

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.basis import my_index
        sage: F.<w> = NumberField(x^2 + 1)
        sage: B = QuaternionAlgebra(F, 1, 1)
        sage: g = B([5/3, 4/3, 0, 0])
        sage: n, reps, gens = my_index([g], lambda x: True, B)
        sage: n, len(reps), len(gens)
        (1, 1, 1)
    """
    S1 = [B.one()]
    S1new = [B.one()]
    S2 = {}
    while S1new:
        S1next = []
        for s in S1new:
            for g in LG:
                x = s * g
                xinv = x**-1
                insg = False
                for t in S1 + S1next:
                    txinv = t * xinv
                    if contains(txinv):
                        insg = True
                        y = txinv**-1
                        S2[_key(y)] = y
                if not insg:
                    S1next.append(x)
        S1 += S1next
        S1new = S1next
    return len(S1), S1, list(S2.values())


def normalized_basis(
    data,
    grouptype="NormOne",
    pr=60,
    pr_zetas=None,
    period_enum=100,
    initial_gens=None,
    nb_enum=0,
    max_time=0,
    seed=None,
    _index=1,
    log=None,
):
    r"""
    Compute a fundamental domain (Dirichlet domain centred at the image of
    ``data.center``) of the norm one group (``grouptype='NormOne'``) or the
    unit group (``grouptype='Units'``) of the order, modulo the centre.

    Returns a dictionary with the faces (spheres with attributes ``g`` and
    ``matrix``), the finite and infinite edges, the volume and covolume.

    The whole computation runs in a local gmpy2 context of ``ctx.bits`` bits (the result mpfr numbers have that
    precision); the ambient precision is unchanged. ``seed`` seeds ``random.Random``; ``None`` takes 64 bits from
    Sage's ``getrandbits`` (so ``set_random_seed`` makes it reproducible). ``max_time`` (seconds, 0 for no limit):
    :class:`~darmonpoints.core.errors.Timeout`. ``NotImplementedError`` for another ``grouptype``.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.basis import normalized_basis
        sage: from darmonpoints.groups.kleinian.order import order_data
        sage: F.<w> = NumberField(x^2 + 1)
        sage: B = QuaternionAlgebra(F, 1, 1)
        sage: i, j, k = B.gens()
        sage: basis = [w^e * o for o in [(1 + i)/2, (j + k)/2, (j - k)/2, (1 - i)/2] for e in range(2)]
        sage: data = order_data(B, basis, lambda x: True, F.ideal(1))
        sage: res = normalized_basis(data, pr=20, seed=1)
        sage: abs(res['volume'] / res['covolume'] - 1) < 10^-10
        True
        sage: res['index'], len(res['faces'])
        (1, 6)
        sage: normalized_basis(data, grouptype="Other")
        Traceback (most recent call last):
        ...
        NotImplementedError: Only the NormOne and Units group types are implemented
    """
    from sage.misc.prandom import getrandbits
    from sage.misc.timing import walltime

    if grouptype not in ("NormOne", "Units"):
        raise NotImplementedError(
            "Only the NormOne and Units group types are implemented"
        )
    gtype = 1 if grouptype == "NormOne" else 2
    if pr_zetas is None:
        pr_zetas = pr
    ctx = Context(pr)
    rng = _pyrandom.Random(int(seed) if seed is not None else int(getrandbits(64)))
    t0 = walltime()

    def check_time():
        if max_time and walltime(t0) > max_time:
            raise Timeout("Timed out (%s sec) in normalized_basis" % max_time)

    with ctx.local():
        return _normalized_basis(
            ctx, rng, check_time, data, grouptype, gtype, pr, pr_zetas, period_enum,
            initial_gens, nb_enum, max_time, _index, log,
        )


def _normalized_basis(
    ctx, rng, check_time, data, grouptype, gtype, pr, pr_zetas, period_enum,
    initial_gens, nb_enum, max_time, _index, log,
):
    verbose = log.verbose if log is not None else (lambda *a, **k: None)
    B = data.B
    K = data.F
    degK = K.degree()
    omega = K.maximal_order().basis()[1]
    initial_gens = list(initial_gens or [])
    index = _index
    if not data.is_maximal():
        verbose("Computing for a maximal order first", level=1)
        resmax = normalized_basis(
            data.maximal,
            grouptype=grouptype,
            pr=pr,
            pr_zetas=pr_zetas,
            period_enum=period_enum,
            max_time=max_time,
            seed=int(rng.getrandbits(64)),
            log=log,
        )
        LG = [f.g for f in resmax["faces"]]
        index, _, genes = my_index(LG, data.contains, B)
        verbose(
            "Subgroup has index %s, %s generators found" % (index, len(genes)), level=1
        )
        initial_gens += genes
        nb_enum = 1
    emb = Embedding(ctx, data)

    indexunits = unit_index(K) if gtype == 2 else 1
    Covol = mpfr(covolume(data, ctx.bits)) * index / indexunits
    verbose("covolume %s" % Covol, level=2)

    db = 1
    for nP in data.ramified_primes_norms():
        db *= nP
    disc = abs(mpfr(int(ZZ(K.discriminant()) ** 4 * db**2)))

    NbEnum = nb_enum
    if NbEnum == 0:
        NbEnum = int(gmpy2.floor(mpfr("0.3") * Covol * gmpy2.log(2 + Covol))) + 1
    if degK == 2 and db == 1:
        NbEnum *= 2

    zetas = compute_zetas(pr_zetas)

    F, FE, IE = [], [], []
    G = {}
    factor = max(gmpy2.floor(disc * index / 5000), mpfr(1) / 2)
    propi = 6
    magicmul = mpfr(18) / 10
    stepu = 4 * factor * (magicmul * gmpy2.sqrt(disc) ** (mpfr(1) / (2 * degK)) + degK)
    balance = stepu / (4 * factor * degK)
    radenum = radius_ball(10 * max(Covol ** (2 + mpfr(1) / 10), mpfr(2)), ctx.eps110)

    st = EnumState()
    st.data = data
    st.grouptype = gtype
    st.stepu = stepu
    st.divadapt = mpfr(9) / 10
    st.totalvect = 0
    st.totalgpelt = 0

    basis = data.basis
    allpaired = False
    Vol = mpfr(0)
    nochange = 0
    period = 1
    nbit = 0
    while True:
        nbit += 1
        check_time()
        period -= 1
        if period <= 0:
            st.enum = []
            st.enum_keys = set()
            ball = 1
            newelts = 0
            while True:
                check_time()
                allowsq = True
                if ball % 10 < propi and len(IE) != 0:
                    allowsq = False
                    enumcenter = random_hyperbolic_ball(ctx, rng, radenum / 4)
                    ed = rng.randrange(len(IE))
                    theta = point_in_interval(ctx, IE[ed][1])
                    x = point_in_circle(IE[ed][0], theta)
                    x = qscal(1 - gmpy2.exp(-radenum), x)
                    hx = zero_to_p(ctx, x)[0]
                    enumcenter = action(ctx, hx, enumcenter)
                else:
                    enumcenter = random_hyperbolic_ball(ctx, rng, radenum)
                Gram = _definite_gram(
                    ctx, emb, data, basis, enumcenter, 4 * factor, balance
                )
                st.partialgpelt = 0
                enumerate_ball(st, basis, Gram, allowsq)
                newelts += st.partialgpelt
                st.totalgpelt += st.partialgpelt
                ball += 1
                if newelts >= NbEnum:
                    break
            enum = list(st.enum)
            for g in initial_gens:
                if not _isscalar(g):
                    enum.append(g)
            # "Bianchi helper": parabolic side pairings at the cusps
            for ied in list(IE):
                ieg = F[min(ied[2])].g
                if ieg.reduced_trace() ** 2 == 4 * ieg.reduced_norm():
                    c = ieg.coefficient_tuple()
                    x, y = c[0], c[2] - c[3]
                    for om in [K.one(), omega]:
                        gamma = B(
                            [
                                1,
                                x * y * om,
                                (y**2 - x**2) * om / 2,
                                (x**2 + y**2) * om / 2,
                            ]
                        )
                        enum.append(gamma)
                        _add_nb(ctx, emb, gamma, F, FE, IE, G)
            for gamma in enum:
                check_time()
                if F:
                    _, delta, _, _ = reduce_element(ctx, emb, gamma, F, word=False)
                    gb = delta * gamma
                else:
                    gb = gamma
                if not _isscalar(gb) and _key(gb) not in G:
                    _add_nb(ctx, emb, gb, F, FE, IE, G)
            period = period_enum
            _keep_same_group(ctx, emb, G, F, FE, IE, check_time)

        anf, anfe, anie = len(F), len(FE), len(IE)
        allpaired = _check_pairing(ctx, emb, G, F, FE, IE, check_time)
        if not allpaired and len(IE) == 0 and nochange <= 1:
            period += 1
        if len(F) == anf and len(FE) == anfe and len(IE) == anie:
            period = 1
            nochange += 1
            propi = min(propi + 1, 7)
        else:
            nochange = 0
            propi = max(propi - 1, 3)
        radenum += mpfr(1) / 6
        if FE:
            radenum += mpfr(1) / 5
        if nochange % 10 == 9:
            NbEnum *= 2
        if nochange % 5 == 4:
            NbEnum *= 2
        Vol = mpfr(0)
        if F and len(IE) <= 1 and allpaired:
            v = polyhedron_volume(ctx, F, FE, zetas)
            Vol = v if v is not None else mpfr(0)
        if log is not None:
            verbose(
                "iteration %s: #F = %s, #FE = %s, #IE = %s, paired = %s, Vol/Covol = %s"
                % (nbit, len(F), len(FE), len(IE), allpaired, float(Vol / Covol)),
                level=1,
            )
        if 0 < Vol < Covol * mpfr(9999) / 10000:
            verbose(
                "Error in the computation, rebuilding the exterior domain.", level=1
            )
            F2, FE2, IE2 = exterior_domain(ctx, list(F))
            F[:], FE[:], IE[:] = F2, FE2, IE2
            allpaired = False
        if (allpaired and abs(Vol / Covol - 1) < mpfr(1) / 1000) or abs(
            Vol / Covol - 1
        ) < mpfr(10) ** -10:
            break
    return {
        "faces": F,
        "finite_edges": FE,
        "infinite_edges": IE,
        "volume": Vol,
        "covolume": Covol,
        "index": index,
        "ctx": ctx,
        "embedding": emb,
        "iterations": nbit,
    }


# ---------------------------------------------------------------------------
# Presentation
# ---------------------------------------------------------------------------


def _order(g):
    if _isscalar(g):
        return 1
    if g.reduced_trace() ** 2 - 4 * g.reduced_norm() == 0:
        return 0
    o = 1
    gg = g
    while not _isscalar(gg):
        gg *= g
        o += 1
        if o > 1000:
            raise RuntimeError("Element of infinite order in an edge cycle")
    return o


def _compute_cycles(ctx, emb, F, FE, pairing):
    eps = ctx.eps13
    visited = [0] * len(FE)
    cycles = []
    words = []
    one = F[0].g.parent().one()
    reste = set(range(len(FE)))
    while reste:
        e = min(reste)
        if visited[e] != 0:
            reste.discard(e)
            continue
        cycle = []
        word = []
        e1 = e
        f = min(FE[e][2])
        transfo = one
        while True:
            cycle.append(e1)
            fs = sorted(FE[e1][2])
            f1 = fs[0]
            f2 = fs[1] if len(fs) > 1 else fs[0]
            if _isscalar(F[f].g * F[f1].g):
                f1 = f2
            f = f1
            transfo = F[f].g * transfo
            word.append(f)
            theta = point_in_interval(ctx, FE[e1][1])
            z = point_in_circle(FE[e1][0], theta)
            z1 = action(ctx, F[f].matrix, z)
            cands = sorted(reste & F[pairing[f]].edges)
            found = None
            for c in cands:
                cir = FE[c][0]
                if (
                    abs(sqrnorm(qsub(z1, cir.center)) - cir.radius**2) <= eps
                    and abs(scalar(qsub(z1, cir.center), cir.e3)) <= eps
                ):
                    found = c
                    break
            if found is None:
                raise RuntimeError("Did not find an adequate edge in the cycle")
            visited[e1] = f + 1
            e1 = found
            if e1 == e:
                break
        for c in cycle:
            reste.discard(c)
        cycles.append((cycle, transfo))
        words.append(word)
    return cycles, words


def presentation(faces, finite_edges, data=None, ctx=None, emb=None):
    r"""
    A presentation of the group with fundamental domain given by ``faces``
    and ``finite_edges`` (modulo the centre). Returns ``(gens, relations)``:
    ``gens[i]`` is the side pairing element of face ``i`` and each relation
    is a list of signed 1-based indices. ``ctx`` defaults to ``Context(60)``; the computation runs in its precision.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.basis import normalized_basis, presentation
        sage: from darmonpoints.groups.kleinian.order import order_data
        sage: F.<w> = NumberField(x^2 + 1)
        sage: B = QuaternionAlgebra(F, 1, 1)
        sage: i, j, k = B.gens()
        sage: basis = [w^e * o for o in [(1 + i)/2, (j + k)/2, (j - k)/2, (1 - i)/2] for e in range(2)]
        sage: data = order_data(B, basis, lambda x: True, F.ideal(1))
        sage: res = normalized_basis(data, pr=20, seed=1)
        sage: gens, rels = presentation(res['faces'], res['finite_edges'], data, res['ctx'], res['embedding'])
        sage: len(gens), len(rels)
        (6, 10)
    """
    if ctx is None:
        ctx = Context(60)
    with ctx.local():
        return _presentation(faces, finite_edges, data, ctx, emb)


def _presentation(faces, finite_edges, data, ctx, emb):
    F = faces
    FE = finite_edges
    nf = len(F)
    eps = ctx.eps12
    rels = []
    pairing = list(range(nf))
    order_ = sorted(range(nf), key=lambda i: sqrnorm(F[i].center))
    groups = []
    i = 0
    while i < nf:
        grp = [order_[i]]
        while (
            i + 1 < nf
            and abs(sqrnorm(F[order_[i]].center) - sqrnorm(F[order_[i + 1]].center))
            <= eps
        ):
            i += 1
            grp.append(order_[i])
        groups.append(grp)
        i += 1
    for grp in groups:
        for a in range(len(grp)):
            for b in range(a, len(grp)):
                i1, i2 = grp[a], grp[b]
                if _isscalar(F[i1].g * F[i2].g):
                    rels.append([i1 + 1, i2 + 1])
                    pairing[i1] = i2
                    pairing[i2] = i1
    cycles, words = _compute_cycles(ctx, emb, F, FE, pairing)
    for (cycle, transfo), w in zip(cycles, words):
        rel = [f + 1 for f in reversed(w)]
        o = _order(transfo)
        if o != 0:
            rels.append(rel * o)
    return [f.g for f in F], rels
