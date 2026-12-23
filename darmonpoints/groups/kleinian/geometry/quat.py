r"""
Quaternions and 2x2 quaternion matrices on ``mpfr`` coordinates (WP 2b): port of the arithmetic block of
``kleinian.py`` (lines 104-224), bit for bit.

A quaternion is a 4-tuple ``(a, b, c, d)`` of ``gmpy2.mpfr`` (`a + bi + cj + dk`; points of the unit ball have
``d = 0``); a matrix is a 4-tuple ``(A, B, C, D)`` of quaternions. None of the functions without a ``ctx`` argument
enters a precision context: they compute in the caller's context. ``action`` and ``zero_to_p`` take a
:class:`~.context.Context` and run in a local context of its precision.

**Left actions only**: ``action(ctx, mmul(m, n), w) = action(ctx, m, action(ctx, n, w))`` up to rounding and the
clamping of points that leave the unit ball.

EXAMPLES::

    sage: from gmpy2 import mpfr
    sage: from darmonpoints.groups.kleinian.geometry import qmul, qinv, qconj, sqrnorm
    sage: i = (mpfr(0), mpfr(1), mpfr(0), mpfr(0)); j = (mpfr(0), mpfr(0), mpfr(1), mpfr(0))
    sage: [int(c) for c in qmul(i, j)]   # ij = k
    [0, 0, 0, 1]
    sage: qmul(i, qinv(i))[0] == 1
    True
"""

import gmpy2
from gmpy2 import mpfr

from .context import with_ctx

__all__ = [
    "qadd",
    "qsub",
    "qscal",
    "qmul",
    "qconj",
    "sqrnorm",
    "qinv",
    "qzero",
    "qreal",
    "point",
    "vecprod",
    "colinear",
    "triple",
    "scalar",
    "mmul",
    "action",
    "zero_to_p",
]


def qadd(x, y):
    r"""
    Sum of two quaternions.

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import qadd
        sage: [int(c) for c in qadd(tuple(map(mpfr, [1, 2, 3, 4])), tuple(map(mpfr, [4, 3, 2, 1])))]
        [5, 5, 5, 5]
    """
    return (x[0] + y[0], x[1] + y[1], x[2] + y[2], x[3] + y[3])


def qsub(x, y):
    r"""
    Difference of two quaternions.

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import qsub
        sage: [int(c) for c in qsub(tuple(map(mpfr, [1, 2, 3, 4])), tuple(map(mpfr, [4, 3, 2, 1])))]
        [-3, -1, 1, 3]
    """
    return (x[0] - y[0], x[1] - y[1], x[2] - y[2], x[3] - y[3])


def qscal(c, x):
    r"""
    The scalar ``c`` times the quaternion ``x``.

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import qscal
        sage: [int(c) for c in qscal(mpfr(3), tuple(map(mpfr, [1, 2, 3, 4])))]
        [3, 6, 9, 12]
    """
    return (c * x[0], c * x[1], c * x[2], c * x[3])


def qmul(x, y):
    r"""
    Product of two quaternions (`i^2 = j^2 = k^2 = -1`, `ij = k`).

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import qmul
        sage: j = (mpfr(0), mpfr(0), mpfr(1), mpfr(0)); k = (mpfr(0), mpfr(0), mpfr(0), mpfr(1))
        sage: [int(c) for c in qmul(j, k)]   # jk = i
        [0, 1, 0, 0]
        sage: [int(c) for c in qmul(k, j)]   # kj = -i
        [0, -1, 0, 0]
    """
    a1, b1, c1, d1 = x
    a2, b2, c2, d2 = y
    return (
        a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2,
        a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
        a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2,
        a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2,
    )


def qconj(x):
    r"""
    The conjugate `a - bi - cj - dk`.

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import qconj
        sage: [int(c) for c in qconj(tuple(map(mpfr, [1, 2, 3, 4])))]
        [1, -2, -3, -4]
    """
    return (x[0], -x[1], -x[2], -x[3])


def sqrnorm(x):
    r"""
    The squared norm `a^2 + b^2 + c^2 + d^2`.

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import sqrnorm
        sage: sqrnorm(tuple(map(mpfr, [1, 2, 3, 4])))
        mpfr('30.0')
    """
    return x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]


def qinv(x):
    r"""
    The inverse ``conj(x) / sqrnorm(x)`` (for ``x = 0`` the entries are ``nan``, as in the old code: the gmpy2
    context does not trap).

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import qinv
        sage: [float(c) for c in qinv(tuple(map(mpfr, [0, 2, 0, 0])))]
        [0.0, -0.5, -0.0, -0.0]
    """
    n = sqrnorm(x)
    return (x[0] / n, -x[1] / n, -x[2] / n, -x[3] / n)


def qzero():
    r"""
    The zero quaternion.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import qzero
        sage: [int(c) for c in qzero()]
        [0, 0, 0, 0]
    """
    z = mpfr(0)
    return (z, z, z, z)


def qreal(r):
    r"""
    The quaternion ``(r, 0, 0, 0)``.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import qreal
        sage: [int(c) for c in qreal(5)]
        [5, 0, 0, 0]
    """
    z = mpfr(0)
    return (mpfr(r), z, z, z)


def point(x):
    r"""
    The point ``(x0, x1, x2, 0)`` of the ball (forgets the ``k`` coordinate).

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import point
        sage: [int(c) for c in point(tuple(map(mpfr, [1, 2, 3, 4])))]
        [1, 2, 3, 0]
    """
    return (x[0], x[1], x[2], mpfr(0))


def vecprod(x, y):
    r"""
    The vector product of the first three coordinates (the fourth coordinate of the result is 0).

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import vecprod
        sage: [int(c) for c in vecprod(tuple(map(mpfr, [1, 0, 0, 0])), tuple(map(mpfr, [0, 1, 0, 0])))]
        [0, 0, 1, 0]
    """
    return (
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
        mpfr(0),
    )


def colinear(x, y, eps):
    r"""
    Whether the first three coordinates of ``x`` and ``y`` are colinear up to ``eps`` (each component of the vector
    product has absolute value at most ``eps``).

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import colinear
        sage: v = tuple(map(mpfr, [1, 2, 3, 0])); w = tuple(map(mpfr, [2, 4, 6, 0]))
        sage: colinear(v, w, mpfr(1e-10)), colinear(v, tuple(map(mpfr, [1, 0, 0, 0])), mpfr(1e-10))
        (True, False)
    """
    return (
        abs(x[1] * y[2] - x[2] * y[1]) <= eps
        and abs(x[2] * y[0] - x[0] * y[2]) <= eps
        and abs(x[0] * y[1] - x[1] * y[0]) <= eps
    )


def triple(x, y, z):
    r"""
    The triple product `(x \times y) \cdot z` (first three coordinates).

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import triple
        sage: e = [tuple(mpfr(int(i == j)) for j in range(4)) for i in range(4)]
        sage: triple(e[0], e[1], e[2])
        mpfr('1.0')
    """
    return (
        (x[1] * y[2] - x[2] * y[1]) * z[0]
        + (x[2] * y[0] - x[0] * y[2]) * z[1]
        + (x[0] * y[1] - x[1] * y[0]) * z[2]
    )


def scalar(x, y):
    r"""
    The scalar product of the first three coordinates.

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import scalar
        sage: scalar(tuple(map(mpfr, [1, 2, 3, 4])), tuple(map(mpfr, [4, 3, 2, 1])))
        mpfr('16.0')
    """
    return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]


# 2x2 matrices over the quaternions: tuples (A, B, C, D)


def mmul(m, n):
    r"""
    Product of two 2x2 quaternion matrices ``(A, B, C, D)`` (row-major).

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import mmul, qreal, qzero
        sage: one = (qreal(1), qzero(), qzero(), qreal(1))
        sage: m = (qreal(2), qreal(3), qreal(5), qreal(7))
        sage: mmul(one, m) == m
        True
    """
    A, B, C, D = m
    E, F, G, H = n
    return (
        qadd(qmul(A, E), qmul(B, G)),
        qadd(qmul(A, F), qmul(B, H)),
        qadd(qmul(C, E), qmul(D, G)),
        qadd(qmul(C, F), qmul(D, H)),
    )


@with_ctx
def action(ctx, g, w):
    r"""
    Action of ``g`` on the point ``w`` of the unit ball (a left action; a result outside the closed ball is moved
    to the sphere of radius `1 - \varepsilon_{9/10}`).

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import Context, action, qreal, qzero
        sage: ctx = Context(20)
        sage: one = (qreal(1), qzero(), qzero(), qreal(1))
        sage: w = (ctx.R(1)/3, ctx.R(1)/5, ctx.zero, ctx.zero)
        sage: action(ctx, one, w) == w
        True
    """
    A, B, C, D = g
    gw = qmul(qadd(qmul(A, w), B), qinv(qadd(qmul(C, w), D)))
    gw = point(gw)
    n = sqrnorm(gw)
    if n >= 1:
        gw = qscal((1 - ctx.eps910) / gmpy2.sqrt(n), gw)
    return gw


@with_ctx
def zero_to_p(ctx, p):
    r"""
    Matrices sending 0 to ``p`` and back (Page's ``ZerotoP``); a ``p`` on or outside the unit sphere is first
    moved inside by the factor `1 - \varepsilon_{9/10}`.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import Context, action, zero_to_p, qzero, sqrnorm
        sage: ctx = Context(20)
        sage: p = (ctx.R(1)/3, ctx.R(1)/5, ctx.zero, ctx.zero)
        sage: h, hinv = zero_to_p(ctx, p)
        sage: sqrnorm(tuple(a - b for a, b in zip(action(ctx, h, qzero()), p))) < ctx.eps12
        True
    """
    r2 = 1 - sqrnorm(p)
    if r2 <= 0:
        return zero_to_p(ctx, qscal(1 - ctx.eps910, p))
    ri = 1 / gmpy2.sqrt(r2)
    one = qreal(ri)
    mone = qreal(-ri)
    pp = qscal(ri, p)
    pc = qscal(ri, qconj(p))
    return (one, qscal(-1, pp), pc, mone), (mone, pp, qscal(-1, pc), one)
