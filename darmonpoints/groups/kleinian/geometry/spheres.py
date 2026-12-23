r"""
Spheres, circles and the geometry of the ball model (WP 2b): port of ``kleinian.py`` lines 230-392, bit for bit.

``Sphere.g`` is an element of the quaternion algebra (a Sage quaternion) and ``Sphere.matrix`` its matrix on the
ball; ``spheres_intersection`` reads ``g.reduced_trace()`` of both spheres to detect parabolic pairs. Functions
without a ``ctx`` argument compute in the caller's precision context.

EXAMPLES::

    sage: from gmpy2 import mpfr
    sage: from darmonpoints.groups.kleinian.geometry import Context, Sphere, qzero, spheres_intersection, qreal
    sage: ctx = Context(20)
    sage: S1 = Sphere(qzero(), ctx.R(1)); S2 = Sphere(qreal(1), ctx.R(1))
    sage: C = spheres_intersection(ctx, S1, S2)
    sage: abs(float(C.radius)**2 - 0.75) < 1e-12   # the circle of intersection has radius sqrt(3)/2
    True
"""

import gmpy2
from gmpy2 import mpc, mpfr

from .context import with_ctx
from .quat import point, qadd, qinv, qmul, qreal, qscal, qsub, scalar, sqrnorm, vecprod

__all__ = [
    "Sphere",
    "Circle",
    "plane_basis",
    "angle_in_plane",
    "point_in_circle",
    "delta_dist",
    "is_interior",
    "is_exterior",
    "intersection_angle",
    "spheres_intersection",
    "points_to_sphere",
    "end_points",
    "btoh",
    "perturbated_btoh",
    "same_sphere",
    "same_circle",
]


class Sphere:
    r"""
    A sphere of the ball model: ``center`` (a point), ``radius``, and optionally the algebra element ``g`` and its
    ball matrix ``matrix`` (the sphere is the isometric sphere of ``g``); ``edges`` is the set of indices of the
    edges on it (filled by :mod:`.exterior`).

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import Sphere, qzero
        sage: from gmpy2 import mpfr
        sage: S = Sphere(qzero(), mpfr(1))
        sage: S.g is None, S.edges
        (True, set())
    """

    __slots__ = ("center", "radius", "g", "matrix", "edges")

    def __init__(self, center, radius, g=None, matrix=None):
        self.center = center
        self.radius = radius
        self.g = g
        self.matrix = matrix
        self.edges = set()


class Circle:
    r"""
    A circle in 3-space: ``center``, ``radius``, and, if ``orthogonal`` (a normal vector) is given, the normal ``e3``
    and an orthonormal basis ``e1, e2`` of its plane (:func:`plane_basis`). A circle of negative radius is the
    "empty" answer of :func:`spheres_intersection`.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import Circle, qzero
        sage: from gmpy2 import mpfr
        sage: C = Circle(qzero(), mpfr(2), (mpfr(0), mpfr(0), mpfr(1), mpfr(0)))
        sage: [float(c) for c in C.e1], [float(c) for c in C.e2]
        ([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
    """

    __slots__ = ("center", "radius", "e1", "e2", "e3")

    def __init__(self, center, radius, orthogonal=None):
        self.center = center
        self.radius = radius
        if orthogonal is not None:
            self.e3 = orthogonal
            self.e1, self.e2 = plane_basis(orthogonal)


def plane_basis(N):
    r"""
    An orthonormal basis ``(e1, e2)`` of the plane orthogonal to ``N`` (``e1`` is the normalised `iN`, or `1` when
    that vanishes, ``e2`` the normalised vector product of ``N`` and ``e1``).

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import plane_basis
        sage: e1, e2 = plane_basis((mpfr(0), mpfr(0), mpfr(1), mpfr(0)))
        sage: [float(c) for c in e1], [float(c) for c in e2]
        ([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
    """
    i = (mpfr(0), mpfr(1), mpfr(0), mpfr(0))
    e1 = point(qmul(i, N))
    if sqrnorm(e1) == 0:
        e1 = qadd(e1, qreal(1))
    else:
        e1 = qscal(1 / gmpy2.sqrt(sqrnorm(e1)), e1)
    e2 = vecprod(N, e1)
    e2 = qscal(1 / gmpy2.sqrt(sqrnorm(e2)), e2)
    return e1, e2


@with_ctx
def angle_in_plane(ctx, x, e1, e2):
    r"""
    The angle in `[0, 2\pi)` of ``x`` in the plane with orthonormal basis ``e1, e2`` (0 for the zero vector).

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import Context, angle_in_plane
        sage: ctx = Context(20)
        sage: e1 = (ctx.one, ctx.zero, ctx.zero, ctx.zero); e2 = (ctx.zero, ctx.one, ctx.zero, ctx.zero)
        sage: float(angle_in_plane(ctx, (-ctx.one, ctx.zero, ctx.zero, ctx.zero), e1, e2)) - 3.14159265358979 < 1e-12
        True
        sage: angle_in_plane(ctx, (ctx.zero,) * 4, e1, e2)
        mpfr('0.0',76)
    """
    z = mpc(scalar(x, e1), scalar(x, e2))
    if z == 0:
        return mpfr(0)
    theta = gmpy2.phase(z)
    if theta < 0:
        theta += ctx.pi2
    return theta


def point_in_circle(C, theta):
    r"""
    The point of the circle ``C`` at angle ``theta``.

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import Circle, qzero, point_in_circle
        sage: C = Circle(qzero(), mpfr(2), (mpfr(0), mpfr(0), mpfr(1), mpfr(0)))
        sage: [float(c) for c in point_in_circle(C, mpfr(0))]
        [2.0, 0.0, 0.0, 0.0]
    """
    return qadd(
        C.center,
        qscal(
            C.radius, qadd(qscal(gmpy2.cos(theta), C.e1), qscal(gmpy2.sin(theta), C.e2))
        ),
    )


def delta_dist(u, v):
    r"""
    `|u - v|^2 / ((1 - |u|^2)(1 - |v|^2))`, a function of the hyperbolic distance of two points of the ball.

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import delta_dist, qzero
        sage: delta_dist(qzero(), qzero())
        mpfr('0.0')
    """
    return sqrnorm(qsub(u, v)) / ((1 - sqrnorm(u)) * (1 - sqrnorm(v)))


def is_interior(w, S, eps):
    r"""
    Whether ``w`` is in the closed ball of ``S``, with relative tolerance ``eps`` on the squared radius.

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import Sphere, is_interior, qzero, qreal
        sage: S = Sphere(qzero(), mpfr(1))
        sage: is_interior(qreal(mpfr(1)/2), S, mpfr(1e-10)), is_interior(qreal(2), S, mpfr(1e-10))
        (True, False)
    """
    return sqrnorm(qsub(w, S.center)) <= S.radius**2 * (1 + eps)


def is_exterior(w, S, eps):
    r"""
    Whether ``w`` is outside the open ball of ``S``, with relative tolerance ``eps`` on the squared radius.

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import Sphere, is_exterior, qzero, qreal
        sage: S = Sphere(qzero(), mpfr(1))
        sage: is_exterior(qreal(mpfr(1)/2), S, mpfr(1e-10)), is_exterior(qreal(2), S, mpfr(1e-10))
        (False, True)
    """
    return sqrnorm(qsub(w, S.center)) >= S.radius**2 * (1 - eps)


def intersection_angle(S1, S2):
    r"""
    The angle of intersection of two spheres (``ValueError`` if they do not intersect).

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import Sphere, intersection_angle, qzero, qreal
        sage: abs(float(intersection_angle(Sphere(qzero(), mpfr(1)), Sphere(qreal(1), mpfr(1)))) - 2.0943951023931957) < 1e-12
        True
        sage: intersection_angle(Sphere(qzero(), mpfr(1)), Sphere(qreal(5), mpfr(1)))
        Traceback (most recent call last):
        ...
        ValueError: The spheres do not intersect.
    """
    cosa = (sqrnorm(qsub(S1.center, S2.center)) - (S1.radius**2 + S2.radius**2)) / (
        2 * S1.radius * S2.radius
    )
    if abs(cosa) > 1:
        raise ValueError("The spheres do not intersect.")
    return gmpy2.acos(cosa)


def _isscalar(x):
    return x == x.conjugate()


def _key(x):
    r"""
    A hashable key for a quaternion. We use the rational coordinates since
    ``coefficient_tuple()`` over number fields may contain non-normalized
    zeros (a Sage bug) that hash and compare inconsistently.
    """
    return tuple(tuple(c.list()) for c in x.coefficient_tuple())


@with_ctx
def spheres_intersection(ctx, S1, S2):
    r"""
    The circle of intersection of two spheres; a circle of radius ``-1`` (and no center) when they do not meet
    (concentric, disjoint, nested, or tangent isometric spheres of two parabolic elements with a common fixed point).

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import Context, Sphere, spheres_intersection, qzero, qreal
        sage: ctx = Context(20)
        sage: spheres_intersection(ctx, Sphere(qzero(), ctx.one), Sphere(qreal(5), ctx.one)).radius
        mpfr('-1.0',76)
    """
    N = qsub(S2.center, S1.center)
    D = sqrnorm(N)
    if D <= ctx.eps12:
        return Circle(None, mpfr(-1))
    M = qscal(mpfr(1) / 2, qadd(S2.center, S1.center))
    R1 = S1.radius
    R2 = S2.radius
    Rsqr = ((R1 + R2) ** 2 - D) * (D - (R1 - R2) ** 2) / (4 * D)
    if Rsqr < 0:
        return Circle(None, mpfr(-1))
    if Rsqr < ctx.eps12 and S1.g is not None and S2.g is not None:
        g1, g2 = S1.g, S2.g
        if (
            g1.reduced_trace() ** 2 == 4
            and g2.reduced_trace() ** 2 == 4
            and _isscalar(g1 * g2 * (g2 * g1) ** -1)
        ):
            return Circle(None, mpfr(-1))
    return Circle(qadd(M, qscal((R1**2 - R2**2) / (2 * D), N)), gmpy2.sqrt(Rsqr), N)


def points_to_sphere(x, y, z):
    r"""
    The sphere through the three points ``x, y, z`` whose centre has third coordinate 0 (computed from the first two
    coordinates of the points, as in Page's code; radius 0 and centre ``x`` when the projections are aligned).

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import points_to_sphere, qreal, qzero
        sage: S = points_to_sphere(qreal(1), qreal(-1), (mpfr(0), mpfr(1), mpfr(0), mpfr(0)))
        sage: float(S.radius)
        1.0
        sage: float(points_to_sphere(qzero(), qreal(1), qreal(2)).radius)
        0.0
    """
    a = y[0] - x[0]
    b = y[1] - x[1]
    c = z[0] - x[0]
    d = z[1] - x[1]
    alpha = (sqrnorm(y) - sqrnorm(x)) / 2
    beta = (sqrnorm(z) - sqrnorm(x)) / 2
    D = a * d - b * c
    if D == 0:
        return Sphere(x, mpfr(0))
    t1 = (d * alpha - b * beta) / D
    t2 = (a * beta - c * alpha) / D
    Y = (t1, t2, mpfr(0), mpfr(0))
    return Sphere(Y, gmpy2.sqrt(sqrnorm(qsub(Y, x))))


def end_points(e):
    r"""
    The end points (one or two points) of an edge ``e = [circle, interval, faces]``: the points of its circle at
    the first two angles of the interval (the interval is a sorted list of angles).

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import Circle, qzero, end_points
        sage: C = Circle(qzero(), mpfr(1), (mpfr(0), mpfr(0), mpfr(1), mpfr(0)))
        sage: len(end_points([C, [mpfr(0), mpfr(1)], set()])), len(end_points([C, [mpfr(0), mpfr(0)], set()]))
        (2, 1)
    """
    C, I = e[0], e[1]
    p1 = point_in_circle(C, I[1])
    p2 = point_in_circle(C, I[2 % len(I)])
    if p1 == p2:
        return [p1]
    return [p1, p2]


def btoh(w):
    r"""
    Cayley map from the ball to the upper half space, `(1 + wj)^{-1}(w + j)`.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import btoh, qzero
        sage: [float(c) for c in btoh(qzero())]
        [0.0, 0.0, 1.0, 0.0]
    """
    j = (mpfr(0), mpfr(0), mpfr(1), mpfr(0))
    return qmul(qinv(qadd(qreal(1), qmul(w, j))), qadd(w, j))


def perturbated_btoh(w):
    r"""
    :func:`btoh` followed by a fixed Moebius perturbation (the point `j` goes to `1000000000/1174263548`) that sends
    the cusp at infinity to a finite point.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import perturbated_btoh, qzero
        sage: [round(float(c), 6) for c in perturbated_btoh(qzero())]
        [0.493617, 0.0, 0.420363, 0.0]
    """
    j = (mpfr(0), mpfr(0), mpfr(1), mpfr(0))
    if w == j:
        return qreal(mpfr(1000000000) / 1174263548)
    z = btoh(w)
    den = qadd(qscal(mpfr(1174263548) / 1000000000, z), qreal(1))
    return qmul(z, qinv(den))


def same_sphere(S1, S2, eps):
    r"""
    Whether two spheres agree up to ``eps`` in centre and radius.

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import Sphere, same_sphere, qzero
        sage: same_sphere(Sphere(qzero(), mpfr(1)), Sphere(qzero(), mpfr(1) + mpfr(1e-20)), mpfr(1e-10))
        True
    """
    return (
        sqrnorm(qsub(S1.center, S2.center)) < eps**2
        and abs(S1.radius - S2.radius) < eps
    )


def same_circle(C1, C2, eps):
    r"""
    Whether two circles agree up to ``eps`` in centre, radius and plane.

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import Circle, same_circle, qzero
        sage: n = (mpfr(0), mpfr(0), mpfr(1), mpfr(0))
        sage: same_circle(Circle(qzero(), mpfr(1), n), Circle(qzero(), mpfr(1), n), mpfr(1e-10))
        True
    """
    return (
        sqrnorm(qsub(C1.center, C2.center)) < eps**2
        and abs(C1.radius - C2.radius) < eps
        and sqrnorm(vecprod(C1.e3, C2.e3)) * C1.radius * C2.radius
        < sqrnorm(C1.e3) * sqrnorm(C2.e3) * eps**2
    )
