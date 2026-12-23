r"""
Hyperbolic volumes in the ball model (WP 2b): port of ``kleinian.py`` lines 648-815, bit for bit.

The Lobachevsky function and the volume of a polyhedron given as ``(F, E)`` (faces and finite edges of an
:mod:`.exterior` domain), decomposed into tetrahedra. ``compute_zetas``, ``volume_ball``, ``d_volume_ball`` and
``radius_ball`` take no context and compute in the caller's precision; the others take a
:class:`~.context.Context`.

EXAMPLES::

    sage: from darmonpoints.groups.kleinian.geometry import Context, lobachevsky, compute_zetas
    sage: ctx = Context(20)
    sage: zetas = compute_zetas(20)
    sage: abs(float(lobachevsky(ctx, ctx.pi / 3, zetas)) - 0.33831379) < 1e-6   # Lambda(pi/3) = 0.3383138...
    True
"""

from math import floor
from math import log as _flog

import gmpy2
from gmpy2 import mpc, mpfr

from .context import with_ctx
from .quat import qadd, qinv, qscal, qsub, scalar, sqrnorm
from .spheres import end_points, perturbated_btoh, points_to_sphere

__all__ = [
    "compute_zetas",
    "lobachevsky",
    "polyhedron_volume",
    "volume_ball",
    "d_volume_ball",
    "radius_ball",
]


def compute_zetas(pr):
    r"""
    The coefficients `\zeta(2n) / (n (2n + 1))` for the series of :func:`lobachevsky` at ``pr`` digits (ambient
    precision).

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import compute_zetas
        sage: len(compute_zetas(20)), float(compute_zetas(20)[0])
        (34, 0.5483113556160755)
    """
    N = floor(pr / _flog(4, 10)) + 1
    return [gmpy2.zeta(mpfr(2 * n)) / (n * (2 * n + 1)) for n in range(1, N + 1)]


@with_ctx
def lobachevsky(ctx, x, zetas):
    r"""
    The Lobachevsky function `\Lambda(x) = -\int_0^x \log|2\sin t|\,dt` (series in `x/\pi`, with the usual
    reductions modulo `\pi`).

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import Context, lobachevsky, compute_zetas
        sage: ctx = Context(20)
        sage: zetas = compute_zetas(20)
        sage: lobachevsky(ctx, ctx.zero, zetas)
        mpfr('0.0',76)
        sage: abs(lobachevsky(ctx, -ctx.pi / 5, zetas) + lobachevsky(ctx, ctx.pi / 5, zetas)) < 1e-15
        True
    """
    pi = ctx.pi
    if x < 0:
        return -lobachevsky(ctx, -x, zetas)
    if x >= pi:
        return lobachevsky(ctx, x - gmpy2.floor(x / pi) * pi, zetas)
    if x > pi / 2:
        return -lobachevsky(ctx, pi - x, zetas)
    if x == 0:
        return mpfr(0)
    quo = x / pi
    quo2 = quo * quo
    logquo = gmpy2.log10(1 / quo2)
    N = int(
        gmpy2.floor(
            (ctx.pr + gmpy2.log10(mpfr(2) / 3) - gmpy2.log10(1 - quo2)) / logquo
        )
    )
    N = min(max(N, 0), len(zetas))
    value = mpfr(0)
    for n in range(N, 0, -1):
        value += zetas[n - 1]
        value *= quo2
    value *= x
    value += x - x * gmpy2.log(2 * x)
    return value


def _sign(x):
    return (x > 0) - (x < 0)


def _std_tetra(ctx, y, z, zetas):
    dist = abs(y - z)
    eps12 = ctx.eps12
    if abs(z) <= eps12 or dist <= eps12:
        return mpfr(0)
    cosalpha = abs(y) / abs(z)
    cosgamma = abs(y)
    alpha = mpfr(0) if cosalpha >= 1 else gmpy2.acos(cosalpha)
    gamma = gmpy2.acos(cosgamma)
    hpi = ctx.pi / 2
    return (
        lobachevsky(ctx, alpha + gamma, zetas)
        + lobachevsky(ctx, alpha - gamma, zetas)
        + 2 * lobachevsky(ctx, hpi - alpha, zetas)
    ) / 4


def _norm_c(z):
    return z.real**2 + z.imag**2


def _centered_tetra(ctx, y, z, zetas):
    N = _norm_c(z - y)
    if N < ctx.eps12:
        return mpfr(0)
    t = -(y * (z - y).conjugate()).real / N
    D = y + t * (z - y)
    return abs(
        _sign((D * z.conjugate()).imag) * _std_tetra(ctx, D, z, zetas)
        + _sign((y * D.conjugate()).imag) * _std_tetra(ctx, D, y, zetas)
    )


def _normalized_tetra(ctx, x, y, z, zetas):
    return abs(
        _sign((y * z.conjugate()).imag) * _centered_tetra(ctx, y, z, zetas)
        + _sign((x * y.conjugate()).imag) * _centered_tetra(ctx, x, y, zetas)
        + _sign((z * x.conjugate()).imag) * _centered_tetra(ctx, x, z, zetas)
    )


def _infinity_vertex_tetra(ctx, x, y, z, zetas):
    s = points_to_sphere(x, y, z)
    if s.radius == 0:
        return mpfr(0)
    X = qscal(1 / s.radius, qsub(x, s.center))
    Y = qscal(1 / s.radius, qsub(y, s.center))
    Z = qscal(1 / s.radius, qsub(z, s.center))
    return _normalized_tetra(
        ctx, mpc(X[0], X[1]), mpc(Y[0], Y[1]), mpc(Z[0], Z[1]), zetas
    )


def _semi_ideal_tetra(ctx, X, Y, Z, v, zetas):
    e = ctx.eps12
    if sqrnorm(qsub(X, v)) <= e or sqrnorm(qsub(Y, v)) <= e or sqrnorm(qsub(Z, v)) <= e:
        return mpfr(0)
    return _infinity_vertex_tetra(
        ctx, qinv(qsub(v, X)), qinv(qsub(v, Y)), qinv(qsub(v, Z)), zetas
    )


def _infinity_end(X, Y):
    x = (X[0], X[1], mpfr(0), mpfr(0))
    y = (Y[0], Y[1], mpfr(0), mpfr(0))
    d = sqrnorm(qsub(x, y))
    alpha = (sqrnorm(X) - sqrnorm(Y) + 2 * (sqrnorm(y) - scalar(x, y))) / d
    beta = (sqrnorm(Y) - sqrnorm(X) + 2 * (sqrnorm(x) - scalar(x, y))) / d
    S = qadd(qscal(alpha, x), qscal(beta, y))
    P = scalar(S, qscal(mpfr(1) / 2, qadd(x, y))) - (sqrnorm(X) + sqrnorm(Y)) / 2
    delta = sqrnorm(S) / 4 - P
    r = gmpy2.sqrt(delta)
    u = qscal(1 / gmpy2.sqrt(sqrnorm(qsub(y, x))), qsub(y, x))
    return qadd(qscal(mpfr(1) / 2, S), qscal(r, u))


def _tetrahedron_volume(ctx, X, Y, Z, V, zetas):
    e = ctx.eps12
    pts = [X, Y, Z, V]
    for i in range(4):
        for j in range(i + 1, 4):
            if sqrnorm(qsub(pts[i], pts[j])) <= e:
                return mpfr(0)
    v = _infinity_end(X, V)
    return _semi_ideal_tetra(ctx, X, Y, Z, v, zetas) - _semi_ideal_tetra(
        ctx, V, Y, Z, v, zetas
    )


@with_ctx
def polyhedron_volume(ctx, F, E, zetas):
    r"""
    The hyperbolic volume of the polyhedron with faces ``F`` and finite edges ``E`` (the end points of the edges are
    moved by :func:`~.spheres.perturbated_btoh`, and the polyhedron is cut into tetrahedra with the first vertex of
    the first face as apex). ``None`` if some face has no edge (infinite volume).

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import Context, polyhedron_volume, compute_zetas
        sage: ctx = Context(20)
        sage: polyhedron_volume(ctx, [object()], [], compute_zetas(20)) is None   # a face without edges
        True
    """
    edges_of_face = [[] for _ in F]
    for e in E:
        for f in e[2]:
            edges_of_face[f].append(end_points(e))
    tetras = []
    for f in range(len(F)):
        if not edges_of_face[f]:
            return None  # infinite volume
        x0 = edges_of_face[f][0][0]
        for ep in edges_of_face[f]:
            if len(ep) < 2:
                continue
            tetras.append([perturbated_btoh(x0)] + [perturbated_btoh(w) for w in ep])
    x00 = perturbated_btoh(edges_of_face[0][0][0])
    vol = mpfr(0)
    for t in tetras:
        vol += _tetrahedron_volume(ctx, t[0], t[1], t[2], x00, zetas)
    return vol


def volume_ball(r):
    r"""
    The volume `\pi(\sinh 2r - 2r)` of the hyperbolic ball of radius ``r`` (ambient precision).

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import volume_ball
        sage: volume_ball(mpfr(1))
        mpfr('5.1109327057082883')
    """
    return gmpy2.const_pi() * (gmpy2.sinh(2 * r) - 2 * r)


def d_volume_ball(r):
    r"""
    The derivative `2\pi(\cosh 2r - 1)` of :func:`volume_ball`.

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import d_volume_ball
        sage: d_volume_ball(mpfr(0))
        mpfr('0.0')
    """
    return 2 * gmpy2.const_pi() * (gmpy2.cosh(2 * r) - 1)


def radius_ball(v, eps):
    r"""
    The radius of the hyperbolic ball of volume ``v`` (Newton's method until the relative volume error is below
    ``eps``; the Euclidean formula when ``v <= eps``). Ambient precision.

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import radius_ball, volume_ball
        sage: abs(volume_ball(radius_ball(mpfr(7), mpfr(1e-12))) / 7 - 1) < 1e-12
        True
    """
    if v <= eps:
        return (3 * v / (4 * gmpy2.const_pi())) ** (mpfr(1) / 3)
    r = max(gmpy2.log(2 * v / gmpy2.const_pi()) / 2, mpfr(1) / 10)
    while True:
        diffe = volume_ball(r) - v
        r = r - diffe / d_volume_ball(r)
        if abs(diffe) < v * eps:
            return r
