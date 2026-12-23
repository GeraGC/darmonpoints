r"""
Thin cypari2 helpers for PARI quaternion algebras (``alginit``).

Successor of the algebra helpers of Rickards' ``fdom.c`` exported by :mod:`darmonpoints.afuch` (``algab`` ...
``algorderlevel``, MAP row 41) and of Aurel Page's GP code for Eichler orders (``fdom/eichler.gp``, also embedded
as ``quatorder._GP_EICHLER``, MAP row 42). Everything here calls PARI library functions through cypari2: no GP
function is defined in the PARI session (the old code defined ``dp_*`` functions globally on first use). The only GP
source text is the anonymous closure of :func:`nrd_filter_closure`, which defines no name; its caller keeps it.

Elements of the algebra are PARI column vectors in the basis of the maximal order stored by ``alginit`` ("basis
form") or pairs over the splitting field ``L = F(i)`` ("algebra form"); ``[e, f, g, h]`` means `e + fi + gj + hk`.

EXAMPLES::

    sage: from darmonpoints.qalg import _pari_alg as pa
    sage: A = pari.alginit(pari.nfinit("y"), [6, 5])
    sage: pa.algab(A), pa.algsplitoo(A), pa.algreduceddisc(A)
    ([6, 5], 1, Mat(6))
    sage: x = pa.alg1ijktobasis(A, [1, 2, 3, 4]); pa.algbasisto1ijk(A, x)
    [1, 2, 3, 4]
    sage: M = pa.eichler_prime_power(A, pari.idealprimedec(A.algcenter(), 5)[0], 1, seed=1)
    sage: M.matdet(), pa.algisorder(A, M)
    (5, True)
"""

from contextlib import contextmanager
from itertools import combinations

from sage.libs.pari import pari

__all__ = [
    "algab",
    "algalgto1ijk",
    "algbasisto1ijk",
    "alg1ijktoalg",
    "alg1ijktobasis",
    "algramifiedplacesf",
    "algreduceddisc",
    "algsplitoo",
    "algisorder",
    "algorderlevel",
    "alg_from_center",
    "alg_mod_pr",
    "eichler_idempotent",
    "eichler_prime_power",
    "has_algeichlerbasis",
    "pari_seed",
    "nrd_filter_closure",
]


def _splitting_pol(A):
    # rnf of L = F(sqrt(a)); component 1 (GP's rnf.pol) is x^2 - a
    return pari.algsplittingfield(A)[0]


def algab(A):
    r"""
    ``[a, b]`` with `A = (a, b)_F` (port of ``fdom.c`` ``algab``).
    """
    pol = _splitting_pol(A)
    a = -pari.subst(pol, pari.variable(pol), 0)
    b = pari.lift(pari.algb(A))
    return pari([a, b])


def algalgto1ijk(A, x):
    r"""
    ``[e, f, g, h]`` with `x = e + fi + gj + hk`, for ``x`` in algebra form.
    """
    x = pari.liftall(x)
    v = pari.variable(_splitting_pol(A))
    e = pari.polcoef(x[0], 0, v)
    f = pari.polcoef(x[0], 1, v)
    g = pari.polcoef(x[1], 0, v)
    mh = pari.polcoef(x[1], 1, v)
    return pari([e, f, g, -mh])


def algbasisto1ijk(A, x):
    r"""
    ``[e, f, g, h]`` for ``x`` in basis form.
    """
    return algalgto1ijk(A, pari.algbasistoalg(A, x))


def alg1ijktoalg(A, x):
    r"""
    The algebra form of `x = e + fi + gj + hk` given as ``[e, f, g, h]``.
    """
    X = pari.variable(_splitting_pol(A))
    x = pari(x)
    return pari([x[0] + x[1] * X, x[2] - x[3] * X]).Col()


def alg1ijktobasis(A, x):
    r"""
    The basis form of `x = e + fi + gj + hk` given as ``[e, f, g, h]``.
    """
    return pari.algalgtobasis(A, alg1ijktoalg(A, x))


def algramifiedplacesf(A):
    r"""
    The finite ramified places of ``A`` (PARI prime ideals).
    """
    hass = pari.alghassef(A)
    return pari([hass[0][i] for i in range(len(hass[0])) if hass[1][i] != 0])


def algreduceddisc(A):
    r"""
    The reduced discriminant of ``A`` as an ideal of the centre (HNF matrix).
    """
    F = pari.algcenter(A)
    rp = algramifiedplacesf(A)
    if len(rp) == 0:
        return pari.idealhnf(F, 1)
    return pari.idealfactorback(F, rp, pari([1] * len(rp)), 0)


def algsplitoo(A):
    r"""
    The (1-based) index of the unique split infinite place of ``A``, or 0 if there is none or more than one.
    """
    split = 0
    infram = pari.alghassei(A)
    for i in range(len(infram)):
        if infram[i] == 0:
            if split > 0:
                return 0
            split = i + 1
    return split


def algisorder(A, O):
    r"""
    Whether the columns of ``O`` (basis form) span a ring: products of basis elements stay in the lattice.
    """
    Oinv = pari.matsolve(O, pari.matid(len(O)))
    n = len(O)
    for i in range(n):
        for j in range(n):
            if any(c.type() != "t_INT" for c in Oinv * pari.algmul(A, O[i], O[j])):
                return False
    return True


def _trace_det(A, a):
    # det(trd(a_i a_j)) for four elements a_i (basis form), as an element of the centre
    M = pari.matrix(4, 4)
    for i in range(4):
        M[i, i] = pari.algtrace(A, pari.algsqr(A, a[i]), 0)
        for j in range(i + 1, 4):
            M[i, j] = M[j, i] = pari.algtrace(A, pari.algmul(A, a[i], a[j]), 0)
    d = pari.matdet(pari.liftall(M))
    pol = pari.algcenter(A)[0]
    return d if pari.poldegree(pol) <= 1 else pari.Mod(d, pol)


def algorderlevel(A, O, factored=0):
    r"""
    The level of the order with basis ``O`` (columns, basis form): the ideal `\mathfrak{N}` with
    `\mathrm{disc}(O) = \mathrm{disc}(A)^2 \mathfrak{N}^2` (port of ``fdom.c`` ``algorderlevel``).
    """
    F = pari.algcenter(A)
    if O == pari.matid(len(O)):
        return pari.idealfactor(F, 1) if factored else pari(1)
    dnorm = pari(1)
    for P in algramifiedplacesf(A):
        dnorm *= pari.idealnorm(F, P)
    zdisc = (pari.matdet(O) * dnorm) ** 2
    I = pari(0)
    for a in combinations([O[i] for i in range(len(O))], 4):
        I = pari.idealadd(F, I, _trace_det(A, list(a)))
        if pari.idealnorm(F, I) == zdisc:
            break
    else:
        raise ArithmeticError("the discriminant of the order was not found")
    lsqr = pari.idealdiv(F, I, pari.idealpow(F, algreduceddisc(A), 2), 1)
    fact = pari.idealfactor(F, lsqr)
    for i in range(len(fact[0])):
        fact[i, 1] = fact[i, 1] // 2
    if factored:
        return fact
    return pari.idealfactorback(F, fact, None, 0)


# ----------------------------------------------------------------------------------------------------------------
# Eichler orders (port of fdom/eichler.gp by Aurel Page, through cypari2; see the module docstring)


def alg_from_center(A, x):
    r"""
    The element ``x`` of the centre (basis form of the centre) as an element of ``A`` (basis form).
    """
    y = pari.algbasistoalg(A, pari.vector(pari.algdim(A, 1)).Col())
    y[0] = pari.nfbasistoalg(pari.algcenter(A), x)
    return pari.algalgtobasis(A, y)


def alg_mod_pr(A, pr):
    r"""
    ``[map, mapi]``: an isomorphism of `O / \mathfrak{p} O` (``O`` the stored maximal order) with a matrix algebra
    over the residue field, and an inverse (``dp_algmodpr``). Uses PARI's random generator (``algsplit``).
    """
    p = pr[0]
    Ap = pari.algtableinit(pari.algmultable(A), p)
    g = alg_from_center(A, pr[1])
    g = pari.algtomatrix(Ap, g)
    g = pari.matimagemod(g, p)
    Q, pro, lif = pari.algquotient(Ap, g, 1)
    mp, mpi = pari.algsplit(Q)
    return mp * pro, lif * mpi


def eichler_idempotent(A, pr):
    r"""
    An idempotent of `O / \mathfrak{p} O` mapping to ``diag(1, 0)``-like matrix units (``dp_eichleridempotent``).
    """
    mp, mpi = alg_mod_pr(A, pr)
    d = int(pari.algdegree(A))
    n = int(pr[3])
    e = pari.vector(n * d * d).Col()
    for i in range(1, d):
        e[n * (d + 1) * i] = 1
    return mpi * e


@contextmanager
def pari_seed(seed):
    r"""
    Run a block with PARI's random generator seeded by ``seed`` (``setrand``), restoring the previous state after.
    ``seed=None`` leaves the generator alone.

    EXAMPLES::

        sage: from darmonpoints.qalg._pari_alg import pari_seed
        sage: with pari_seed(5): a = pari.random(10**10)
        sage: with pari_seed(5): b = pari.random(10**10)
        sage: a == b
        True
    """
    if seed is None:
        yield
        return
    old = pari.getrand()
    pari.setrand(int(seed))
    try:
        yield
    finally:
        pari.setrand(old)


def eichler_prime_power(A, pr, k, seed=None):
    r"""
    The HNF matrix (basis form columns) of an Eichler order of level `\mathfrak{p}^k` inside the stored maximal
    order of ``A`` (``dp_eichlerprimepower``). The choice depends on PARI's random generator: with ``seed`` it is
    seeded (and restored afterwards), so the result is reproducible.
    """
    with pari_seed(seed):
        p = pr[0]
        e = eichler_idempotent(A, pr)
        polidem = pari("3*x^2 - 2*x^3")
        i = 1
        ram = int(pr[2])
        while i < k:
            e = pari.algpoleval(A, polidem, e)
            i *= 2
            e = e % (p ** (-((-i) // ram)))  # p^ceil(i / e(pr))
        N = int(pari.algdim(A, 1))
        Id = pari.matid(N)
        Me = pari([pari.algmul(A, Id[j], e) for j in range(N)]).Mat()
        nf = pari.algcenter(A)
        zk = nf[6]
        Mzk = pari([alg_from_center(A, z) for z in zk]).Mat()
        prk = pari.idealtwoelt(nf, pari.idealpow(nf, pr, k))
        Mprk = pari.algtomatrix(A, alg_from_center(A, prk[1]), 1)
        return pari.mathnfmodid(pari.matconcat(pari([Me, Mzk, Mprk])), prk[0])


def has_algeichlerbasis():
    r"""
    Whether PARI has the native ``algeichlerbasis`` (PARI >= 2.19; Sage's PARI is 2.17.2 at the time of writing).
    """
    return tuple(pari.version()) >= (2, 19, 0) and hasattr(pari, "algeichlerbasis")


_NRD_FILTER_SRC = (
    "(Qs, V, aff, pol, mode, tgt) -> my(res = List(), d = #Qs, cs, z = vector(#Qs), W, V1); "
    "if(#V == 0, return([])); V1 = if(aff, matconcat([V; vector(#V, j, 1)]), V); "
    "W = vector(d, c, Qs[c] * V1); for(j = 1, #V1, cs = vector(d, c, W[c][,j]~ * V1[,j]); "
    "if(cs == z, next); if(mode == 0, if(cs == tgt, listput(res, j)), "
    "if(abs(norm(Mod(Polrev(cs, 'y), pol))) == tgt, listput(res, j)))); Vec(res)"
)


def nrd_filter_closure():
    r"""
    A new anonymous GP closure ``(Qs, V, aff, pol, mode, tgt) -> indices`` (1-based) of the columns ``v`` of ``V``
    with ``sum_c (v~ Qs[c] v) y^c`` equal to ``tgt`` (``mode = 0``) or of absolute norm ``tgt`` modulo ``pol``
    (``mode = 1``); with ``aff`` a coordinate 1 is appended to each ``v``. Same code as ``quatorder``'s
    ``dp_nrdfilter``, but no GP name is defined: keep the returned object.

    EXAMPLES::

        sage: from darmonpoints.qalg._pari_alg import nrd_filter_closure
        sage: f = nrd_filter_closure()
        sage: f([pari.matid(2)], pari("[1, 2; 0, 1]"), 0, pari("y"), 1, 5)  # columns (1,0), (2,1): norms 1 and 5
        [2]
    """
    return pari(_NRD_FILTER_SRC)
