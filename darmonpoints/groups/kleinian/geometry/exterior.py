r"""
Exterior domains: the part of the ball outside a family of spheres, as a polyhedron (WP 2b): port of
``kleinian.py`` lines 438-646, bit for bit.

A domain is a triple ``(F, FE, IE)``: ``F`` the list of faces (:class:`~.spheres.Sphere` with their ``edges``
sets), ``FE`` the finite edges and ``IE`` the infinite edges (edges on the unit sphere), each edge a list
``[circle, interval, set of face indices]`` (the index ``len(F)`` is the face being added while updating).
:func:`update_exterior_domain` modifies the lists in place. The public functions take a
:class:`~.context.Context` and run in its precision; the internal helpers use the caller's.

EXAMPLES::

    sage: from darmonpoints.groups.kleinian.geometry import Context, Sphere, exterior_domain, qzero, qreal
    sage: ctx = Context(20)
    sage: L = [Sphere(qreal(ctx.R(x)), ctx.R(1)/2) for x in (1, -1)]   # two balls of radius 1/2 centred on the unit sphere
    sage: F, FE, IE = exterior_domain(ctx, L)
    sage: len(F), len(FE), len(IE)
    (2, 0, 2)
"""

from gmpy2 import mpfr
import gmpy2

from .context import with_ctx
from .intervals import intersection_compacts, length_interval, point_in_interval
from .quat import colinear, qadd, qscal, qsub, qzero, scalar, sqrnorm, triple, vecprod
from .spheres import (
    Sphere,
    angle_in_plane,
    is_exterior,
    is_interior,
    point_in_circle,
    same_circle,
    same_sphere,
    spheres_intersection,
)

__all__ = [
    "is_in_exterior_domain",
    "cut_interval",
    "interval_of_circle",
    "update_exterior_domain",
    "exterior_domain",
]


def is_in_exterior_domain(w, L, eps):
    r"""
    Whether ``w`` is outside (up to the relative tolerance ``eps``) every sphere of ``L``.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import Sphere, is_in_exterior_domain, qzero, qreal
        sage: from gmpy2 import mpfr
        sage: L = [Sphere(qzero(), mpfr(1))]
        sage: is_in_exterior_domain(qreal(2), L, mpfr(1e-10)), is_in_exterior_domain(qreal(mpfr(1)/2), L, mpfr(1e-10))
        (True, False)
    """
    for s in L:
        if sqrnorm(qsub(w, s.center)) < s.radius**2 * (1 - eps):
            return False
    return True


@with_ctx
def cut_interval(ctx, C, S, interior):
    r"""
    The union of intervals of angles of the points of the circle ``C`` that
    are in the interior (or exterior) of the sphere ``S``.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import Context, Circle, Sphere, cut_interval, qzero, qreal
        sage: ctx = Context(20)
        sage: C = Circle(qzero(), ctx.one, (ctx.zero, ctx.zero, ctx.one, ctx.zero))
        sage: len(cut_interval(ctx, C, Sphere(qreal(ctx.R(1)), ctx.one), True))   # the arc around angle 0 wraps: 0, a1, a2, 2 pi
        4
        sage: cut_interval(ctx, C, Sphere(qreal(10), ctx.one), True), len(cut_interval(ctx, C, Sphere(qreal(10), ctx.one), False))
        ([], 2)
    """
    eps12 = ctx.eps12
    CCenter, Ce1, Ce2, Ce3 = C.center, C.e1, C.e2, C.e3
    SCenter = S.center
    R1 = S.radius
    R2 = C.radius
    pi2 = ctx.pi2
    if R2 >= eps12:
        N = qsub(CCenter, SCenter)
        D = sqrnorm(N)
        if D >= (R1 + R2) ** 2:
            return [] if interior else [mpfr(0), pi2]
        if R2 == 0:
            Inter = [CCenter] if D == R1**2 else []
        elif D <= eps12:
            if abs(R1 - R2) <= eps12:
                p0 = point_in_circle(C, mpfr(0))
                Inter = [p0, p0, p0]
            else:
                Inter = []
        else:
            M = qscal(mpfr(1) / 2, qadd(CCenter, SCenter))
            Cent = qadd(M, qscal((R1**2 - R2**2) / (2 * D), N))
            if not colinear(N, Ce3, eps12):
                Y = vecprod(Ce3, N)
                a = triple(Y, N, Ce3)
                Z = vecprod(Y, N)
                b = scalar(Ce3, qsub(CCenter, Cent))
                Pt = qadd(Cent, qscal(b / a, Z))
                A = sqrnorm(Y)
                Bc = scalar(Y, qsub(Pt, SCenter))
                CC = sqrnorm(qsub(Pt, SCenter)) - R1**2
                Delta = Bc**2 - 4 * A * CC
                if Delta < 0:
                    Inter = []
                elif Delta / A > eps12 * R2:
                    SD = gmpy2.sqrt(Delta)
                    Inter = [
                        qadd(Pt, qscal((-Bc + SD) / (2 * A), Y)),
                        qsub(Pt, qscal((Bc + SD) / (2 * A), Y)),
                    ]
                else:
                    Inter = [qsub(Pt, qscal(Bc / (2 * A), Y))]
            else:
                if abs(R1**2 - R2**2 - D) <= eps12:
                    p0 = point_in_circle(C, mpfr(0))
                    Inter = [p0, p0, p0]
                else:
                    Inter = []
        angles = [angle_in_plane(ctx, qsub(x, CCenter), Ce1, Ce2) for x in Inter]
    else:
        angles = []
    n = len(angles)
    if n > 2:
        return [mpfr(0), pi2]
    if n <= 1:
        ptci = qadd(
            CCenter, qscal(R2, qadd(qscal(mpfr(3) / 5, Ce1), qscal(mpfr(4) / 5, Ce2)))
        )
        ok = is_interior(ptci, S, eps12) if interior else is_exterior(ptci, S, eps12)
        return [mpfr(0), pi2] if ok else []
    a1, a2 = angles
    if a1 >= a2:
        a1, a2 = a2, a1
    theta = point_in_interval(ctx, [a1, a2])
    p = point_in_circle(C, theta)
    ok = is_interior(p, S, eps12) if interior else is_exterior(p, S, eps12)
    if ok:
        return [a1, a2]
    return [mpfr(0), a1, a2, pi2]


@with_ctx
def interval_of_circle(ctx, C, L, usphere, skip):
    r"""
    Angles of the points of ``C`` exterior to the spheres of ``L`` (except
    the indices in ``skip``) and, if ``usphere``, interior to the unit sphere.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import Context, Circle, Sphere, interval_of_circle, qzero, qreal
        sage: ctx = Context(20)
        sage: C = Circle(qzero(), ctx.R(1)/2, (ctx.zero, ctx.zero, ctx.one, ctx.zero))
        sage: interval_of_circle(ctx, C, [], True, set())
        [mpfr('0.0',76), mpfr('6.28318530717958647692524',76)]
        sage: interval_of_circle(ctx, C, [Sphere(qzero(), ctx.one)], True, {0}) == interval_of_circle(ctx, C, [], True, set())
        True
    """
    pi2 = ctx.pi2
    Linterv = []
    if usphere:
        Linterv.append(cut_interval(ctx, C, Sphere(qzero(), mpfr(1)), True))
    for s, S in enumerate(L):
        if s in skip:
            continue
        Linterv.append(cut_interval(ctx, C, S, False))
        if s % 20 == 19:
            if intersection_compacts(Linterv, pi2) == []:
                return []
    return intersection_compacts(Linterv, pi2)


def _eat_edges(ctx, E, S, FP):
    pi2 = ctx.pi2
    keep = []
    for e in E:
        interv = cut_interval(ctx, e[0], S, False)
        lg = length_interval(e[1])
        e[1] = intersection_compacts([e[1], interv], pi2)
        newlg = length_interval(e[1])
        if newlg < lg:
            FP |= e[2]
        if newlg > ctx.eps13:
            keep.append(e)
    E[:] = keep


def _new_edges(ctx, F, S, FP):
    unit = Sphere(qzero(), mpfr(1))
    NFE = []
    n = len(F)
    for f in sorted(FP):
        C = spheres_intersection(ctx, F[f], S)
        if C.radius >= ctx.eps13:
            interv = interval_of_circle(ctx, C, F, True, {f})
            if length_interval(interv) >= ctx.eps13:
                NFE.append([C, interv, {f, n}])
    C = spheres_intersection(ctx, unit, S)
    NIE = []
    if C.radius >= ctx.eps13:
        interv = interval_of_circle(ctx, C, F, False, set())
        if length_interval(interv) >= ctx.eps13:
            NIE = [[C, interv, {n}]]
    return NFE, NIE


def _eliminate_multiple_edges(ctx, F, E, NE, nbF):
    n = len(E)
    for ne in NE:
        old = False
        for edge in range(n):
            if same_circle(ne[0], E[edge][0], ctx.eps12):
                E[edge][2] = E[edge][2] | ne[2]
                old = True
                break
        if not old:
            E.append(ne)
    for e in E:
        if len(e[2]) > nbF:
            theta = point_in_interval(ctx, e[1])
            x = point_in_circle(e[0], theta)
            STest = Sphere(x, ctx.eps110)
            cands = []
            for f in sorted(e[2]):
                CTest = spheres_intersection(ctx, F[f], STest)
                lt = length_interval(interval_of_circle(ctx, CTest, F, True, {f}))
                cands.append((lt, f))
            cands.sort(key=lambda t: -t[0])
            e[2] = set(f for _, f in cands[:nbF])


def _eliminate_faces(F, FE, IE):
    setF = set()
    for e in FE:
        setF |= e[2]
    for e in IE:
        setF |= e[2]
    newF = sorted(setF)
    index = {f: i for i, f in enumerate(newF)}
    F[:] = [F[f] for f in newF]
    for f in F:
        f.edges = set()
    for ie, e in enumerate(FE):
        e[2] = set(index[f] for f in e[2])
        for f in e[2]:
            F[f].edges.add(ie)
    for e in IE:
        e[2] = set(index[f] for f in e[2])


@with_ctx
def update_exterior_domain(ctx, F, FE, IE, S):
    r"""
    Intersect the polyhedron (faces ``F``, finite edges ``FE``, infinite
    edges ``IE``) with the exterior of the sphere ``S``. Modifies the lists.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import Context, Sphere, update_exterior_domain, qreal
        sage: ctx = Context(20)
        sage: F, FE, IE = [], [], []
        sage: S = Sphere(qreal(1), ctx.R(1)/2)
        sage: update_exterior_domain(ctx, F, FE, IE, S)
        sage: update_exterior_domain(ctx, F, FE, IE, Sphere(qreal(1), ctx.R(1)/2))   # the same sphere again: no change
        sage: len(F), len(IE)
        (1, 1)
    """
    for f in F:
        if same_sphere(f, S, ctx.eps12):
            return
    FP = set()
    _eat_edges(ctx, IE, S, FP)
    _eat_edges(ctx, FE, S, FP)
    NFE, NIE = _new_edges(ctx, F, S, FP)
    F.append(S)
    _eliminate_multiple_edges(ctx, F, FE, NFE, 2)
    _eliminate_multiple_edges(ctx, F, IE, NIE, 1)
    _eliminate_faces(F, FE, IE)


@with_ctx
def exterior_domain(ctx, L):
    r"""
    The exterior domain of the list of spheres ``L``: ``(F, FE, IE)``.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import Context, Sphere, exterior_domain, qreal
        sage: ctx = Context(20)
        sage: F, FE, IE = exterior_domain(ctx, [Sphere(qreal(1), ctx.R(1)/2)])
        sage: len(F), len(FE), len(IE)
        (1, 0, 1)
    """
    F, FE, IE = [], [], []
    for S in L:
        update_exterior_domain(ctx, F, FE, IE, S)
    return F, FE, IE
