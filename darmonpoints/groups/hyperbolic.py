r"""
Planar hyperbolic geometry on the upper half plane (WP 2a1): a **port** of ``hyperbolic_distance``,
``geodesic_circle``, ``is_in_open_interval``, ``perturb_point_on_arc``, ``intersect_geodesic_arcs``,
``sorted_ideal_endpoints``, ``moebius_transform`` and ``angle_sign`` of ``arithgroup.py``: same signatures, same
numerics, same ``eps`` defaults (``10**-10``), same return types (including ``None`` and ``Infinity``), and Sage
geodesic objects as inputs where the old functions take them.

Points are complex numbers (or elements of ``AA``/number fields with a real/imaginary part) or the point at infinity;
:func:`intersect_geodesic_arcs` returns ``None`` when the open arcs do not meet. Nothing here is certified: the
comparisons use ``eps`` or exact arithmetic on the inputs as given. Exact or certified intersection belongs to
``seeds.dv_divisor`` (Stage 3).

Old behaviours kept (see the tests): ``geodesic_circle`` treats real parts closer than ``10**-10`` as equal
(a vertical line); ``intersect_geodesic_arcs`` tests *open* arcs; ``angle_sign`` asserts that the geodesics
intersect (``AssertionError`` otherwise).
"""

from sage.functions.hyperbolic import acosh
from sage.geometry.hyperbolic_space.hyperbolic_geodesic import HyperbolicGeodesicUHP
from sage.rings.infinity import Infinity
from sage.rings.integer_ring import Z as ZZ
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.qqbar import AA

from ..fields.numfield import imag_part, real_part
from ..padic.points import is_infinity

__all__ = [
    "hyperbolic_distance",
    "geodesic_circle",
    "is_in_open_interval",
    "perturb_point_on_arc",
    "intersect_geodesic_arcs",
    "sorted_ideal_endpoints",
    "moebius_transform",
    "angle_sign",
]


def hyperbolic_distance(alpha, beta):
    r"""
    The hyperbolic distance between two points of the upper half plane.

    EXAMPLES::

        sage: from darmonpoints.groups.hyperbolic import hyperbolic_distance
        sage: CC = ComplexField(100)
        sage: abs(hyperbolic_distance(CC(0, 1), CC(0, 2)) - log(RealField(100)(2))) < 1e-25
        True
    """
    x1, y1 = alpha.real(), alpha.imag()
    x2, y2 = beta.real(), beta.imag()
    return acosh(1 + ((x2 - x1) ** 2 + (y2 - y1) ** 2) / (2 * y1 * y2))


def geodesic_circle(alpha, beta, return_equation=True):
    r"""
    The geodesic through ``alpha`` and ``beta``: with ``return_equation`` the equation (a polynomial in ``x, y``,
    of degree 1 for a vertical line), otherwise the pair ``(center, radius^2)`` of its circle (``(real part,
    Infinity)`` for a vertical line). Real parts closer than ``10**-10`` count as equal.

    From a picture (pg 79) in "Hyperbolic Geometry", in an article Cannon, Floyd, Kenyon, Parry.

    EXAMPLES::

        sage: from darmonpoints.groups.hyperbolic import geodesic_circle
        sage: CC = ComplexField(100)
        sage: c, r2 = geodesic_circle(CC(-1), CC(1), False)
        sage: (c, r2) == (0, 1)
        True
        sage: geodesic_circle(CC(0, 1), CC(0, 3), False)
        (0.00000000000000000000000000000, +Infinity)
    """
    K = alpha.parent() if not is_infinity(alpha) else beta.parent()

    if is_infinity(alpha):
        alpha, beta = beta, alpha
    if is_infinity(beta) or (alpha.real() - beta.real()).abs() < 10**-10:
        x, y = PolynomialRing(K, 2, names="x,y").gens()
        return x - alpha.real() if return_equation is True else (alpha.real(), Infinity)

    z0 = (alpha + beta) / 2
    z1 = (beta - alpha) * K(-1).sqrt()
    t = -z0.imag() / z1.imag()
    C = z0 + z1 * t
    # verbose('z0 = %s, z1 = %s, t = %s, C = %s'%(z0, z1, t, C))
    assert C.imag().abs() < 10**-10, C
    try:
        r2 = (alpha - C).norm()
    except AttributeError:
        r2 = (alpha - C) ** 2
    x, y = PolynomialRing(C.parent(), 2, names="x,y").gens()
    return (
        (x - C.real()) ** 2 + y**2 - r2 if return_equation is True else (C.real(), r2)
    )


def is_in_open_interval(x, a, b, eps=10**-10):
    r"""
    Whether ``x`` lies in the open interval between ``a`` and ``b`` (``b`` may be ``Infinity``), at distance more
    than ``eps`` of the ends.

    EXAMPLES::

        sage: from darmonpoints.groups.hyperbolic import is_in_open_interval
        sage: is_in_open_interval(2, 1, 3), is_in_open_interval(1, 3, 1), is_in_open_interval(1 + 10^-12, 1, 3)
        (True, False, False)
        sage: is_in_open_interval(5, 1, Infinity), is_in_open_interval(0, 1, Infinity)
        (True, False)
    """
    a, b = sorted([a, b])
    if b is Infinity:
        return x - a > eps
    else:
        return x > a + eps and x < b - eps


def perturb_point_on_arc(x1, x2, z, r):
    r"""
    Two points of the geodesic through ``x1`` and ``x2``, on either side of
    its point ``z``, at a distance of about ``r * imag(z)^2`` from ``z``; the
    one with the larger real part first.

    The points are found by moving the real part of ``z``. On a nearly vertical
    geodesic (a circle of huge radius) that move may leave the circle; then
    they are found by moving along the circle instead (same Euclidean step).

    TESTS::

        sage: from darmonpoints.groups.hyperbolic import perturb_point_on_arc, geodesic_circle
        sage: CC = ComplexField(100)
        sage: x1, x2 = CC(0.3995910306, 2.1742750611), CC(0.3998280809, 0.0189087006)
        sage: c, r2 = geodesic_circle(x1, x2, False)
        sage: z = CC(0.39978596686898815, (r2 - (0.39978596686898815 - c)^2).sqrt())
        sage: z1, z2 = perturb_point_on_arc(x1, x2, z, 10^-3)
        sage: [((w.real() - c)^2 + w.imag()^2 - r2).abs() < 10^-8 for w in (z1, z2)]
        [True, True]
        sage: z1.real() > z2.real(), (z1 - z).abs() < 10^-3, (z2 - z).abs() < 10^-3
        (True, True, True)
    """
    RR = z.real().parent()
    r = RR(r)
    center, r2 = geodesic_circle(x1, x2, False)
    ans = []
    CC = z.parent()
    rnorm = r * (z.imag() ** 2)
    if r2 is Infinity:
        ans.append(CC(RR(z.real()), RR(z.imag() + rnorm)))
        ans.append(CC(RR(z.real()), RR(z.imag() - rnorm)))
        return ans
    y2s = [
        r2 - (z.real() + rnorm - center) ** 2,
        r2 - (z.real() - rnorm - center) ** 2,
    ]
    if all(y2 >= 0 for y2 in y2s):
        ans.append(CC(RR(z.real() + rnorm), RR(y2s[0].sqrt())))
        ans.append(CC(RR(z.real() - rnorm), RR(y2s[1].sqrt())))
        return ans
    # Nearly vertical geodesic: move along the circle, by the angle rnorm / radius
    center, radius = RR(center), RR(r2).sqrt()
    theta = (CC(z) - center).arg()
    delta = RR(rnorm) / radius
    for t in (theta - delta, theta + delta):
        ans.append(CC(center + radius * t.cos(), radius * t.sin()))
    return ans


def intersect_geodesic_arcs(x1, x2, y1, y2):
    r"""
    TESTS::

        sage: from darmonpoints.groups.hyperbolic import intersect_geodesic_arcs
        sage: intersect_geodesic_arcs(1,3,2,4)
        1/2*I*sqrt(3) + 5/2
        sage: print(intersect_geodesic_arcs(-1, 1, 0, AA(-1).sqrt()))
        None
        sage: intersect_geodesic_arcs(-1, 1, 0, 2*AA(-1).sqrt())
        I
        sage: intersect_geodesic_arcs(-3, 3, 2*AA(-1).sqrt(), Infinity)
        3*I
    """
    # verbose('Entering intersect_geodesic_arcs')
    e1 = geodesic_circle(x1, x2)
    e2 = geodesic_circle(y1, y2)
    if e2.degree() == 1:  # e2 is a line
        e1, e2 = e2, e1
        x1, x2, y1, y2 = y1, y2, x1, x2
    if e1.degree() == 1:  # e1 is a line
        if e2.degree() == 1:  # Both are lines!
            # verbose('Done intersect_geodesic_arcs')
            return None
        alpha = -e1.constant_coefficient()  # x-coordinate of intersection
        x, y = e2.parent().gens()
        y_squared = -e2.subs(
            {x: alpha}
        ).constant_coefficient()  # y-coordinate of intersection, squared
        if y_squared < 0:
            # verbose('Done intersect_geodesic_arcs')
            return None
        else:
            yy = y_squared.sqrt()
            if is_in_open_interval(
                yy, imag_part(x1), imag_part(x2), 0
            ) and is_in_open_interval(alpha, real_part(y1), real_part(y2), 0):
                # verbose('Done intersect_geodesic_arcs')
                return alpha + yy * AA(-1).sqrt()
            else:
                # verbose('Done intersect_geodesic_arcs')
                return None
    e = e1 - e2
    x, y = e.parent().gens()
    xx = -e.constant_coefficient() / e.monomial_coefficient(x)
    x, y = e1.parent().gens()
    y_squared = -e1.subs({x: xx}).constant_coefficient()
    if y_squared < 0:
        # verbose('Done intersect_geodesic_arcs')
        return None
    if is_in_open_interval(xx, real_part(x1), real_part(x2), 0) and is_in_open_interval(
        xx, real_part(y1), real_part(y2), 0
    ):
        yy = y_squared.sqrt()
        # verbose('Done intersect_geodesic_arcs')
        return xx + yy * AA(-1).sqrt()
    else:
        # verbose('Done intersect_geodesic_arcs')
        return None


def sorted_ideal_endpoints(geodesic):
    r"""
    Determine the ideal (boundary) endpoints of the complete
    hyperbolic geodesic corresponding to ``geodesic``.

    OUTPUT:

    - a list of 2 boundary points

    EXAMPLES::

        sage: from darmonpoints.groups.hyperbolic import sorted_ideal_endpoints
        sage: CC = ComplexField(100)
        sage: UHP = HyperbolicPlane().UHP()
        sage: [p.coordinates() for p in sorted_ideal_endpoints(UHP.get_geodesic(CC(0, 1), CC(0, 2)))]
        [0.00000000000000000000000000000, +Infinity]
        sage: [p.coordinates() for p in sorted_ideal_endpoints(UHP.get_geodesic(CC(0, 2), CC(0, 1)))]
        [+Infinity, 0.00000000000000000000000000000]
    """

    start = geodesic._start.coordinates()
    end = geodesic._end.coordinates()
    [x1, x2] = [real_part(k) for k in [start, end]]
    [y1, y2] = [imag_part(k) for k in [start, end]]
    M = geodesic._model
    # infinity is the first endpoint, so the other ideal endpoint
    # is just the real part of the second coordinate
    if is_infinity(start):
        return [M.get_point(start), M.get_point(x2)]
    # Same idea as above
    if is_infinity(end):
        return [M.get_point(x1), M.get_point(end)]
    # We could also have a vertical line with two interior points
    if x1 == x2:
        if y1 < y2:
            return [M.get_point(x1), M.get_point(Infinity)]
        else:
            return [M.get_point(Infinity), M.get_point(x1)]
    # Otherwise, we have a semicircular arc in the UHP
    c = ((x1 + x2) * (x2 - x1) + (y1 + y2) * (y2 - y1)) / (2 * (x2 - x1))
    r = ((c - x1) ** 2 + y1**2).sqrt()
    if x1 < x2:
        return [M.get_point(c - r), M.get_point(c + r)]
    else:
        return [M.get_point(c + r), M.get_point(c - r)]


def moebius_transform(A, z):
    r"""
    Given a matrix ``A`` in `GL(2, \CC)` and a point ``z`` in the complex
    plane return the Moebius transformation action of ``A`` on ``z``.

    INPUT:

    - ``A`` -- a `2 \times 2` invertible matrix over the complex numbers
    - ``z`` -- a complex number or infinity

    OUTPUT:

    - a complex number or infinity

    EXAMPLES::

        sage: from darmonpoints.groups.hyperbolic import moebius_transform
        sage: CC = ComplexField(100)
        sage: moebius_transform(matrix(CC, 2, [0, -1, 1, 0]), CC(0, 1)) == CC(0, 1)
        True
        sage: moebius_transform(matrix(CC, 2, [1, 2, 0, 1]), Infinity)
        +Infinity
        sage: moebius_transform(matrix(CC, 2, [1, 0, 0, -1]), CC(1, 1)) == CC(1, 1) / CC(-1)  # orientation reversing
        False
    """
    if A.ncols() == 2 and A.nrows() == 2 and A.det() != 0:
        (a, b, c, d) = A.list()
        if is_infinity(z):
            if c == 0:
                return Infinity
            return a / c
        if a * d - b * c < 0:
            w = z.conjugate()  # Reverses orientation
        else:
            w = z
        if c * z + d == 0:
            return Infinity
        return (a * w + b) / (c * w + d)
    raise TypeError(
        "A must be an invertible 2x2 matrix over the"
        " complex numbers or a symbolic ring"
    )


def angle_sign(left, right):  # UHP
    r"""
    Return the sign (``-1``, ``0`` or ``1``, an integer) of the angle between the two completed geodesics
    ``left`` and ``right`` (Sage geodesics of the upper half plane) if they intersect: ``0`` if they are equal.
    ``AssertionError`` if they do not intersect.

    EXAMPLES::

        sage: from darmonpoints.groups.hyperbolic import angle_sign
        sage: CC = ComplexField(100)
        sage: UHP = HyperbolicPlane().UHP()
        sage: axis = UHP.get_geodesic(CC(0, 1), CC(0, 2))
        sage: circle = UHP.get_geodesic(CC(-1), CC(1))
        sage: angle_sign(axis, circle), angle_sign(circle, axis), angle_sign(axis, axis)
        (-1, 1, 0)
    """
    (p1, p2) = (k.coordinates() for k in sorted_ideal_endpoints(left))
    (q1, q2) = (k.coordinates() for k in sorted_ideal_endpoints(right))
    if not is_infinity(p1) and not is_infinity(p2):  # geodesic not a straight line
        # So we send it to the geodesic with endpoints [0, oo]
        T = HyperbolicGeodesicUHP._crossratio_matrix(p1, (p1 + p2) / 2, p2)
    else:
        # geodesic is a straight line, so we send it to the geodesic
        # with endpoints [0,oo]
        if is_infinity(p1):
            T = HyperbolicGeodesicUHP._crossratio_matrix(p1, p2 + 1, p2)
        else:
            T = HyperbolicGeodesicUHP._crossratio_matrix(p1, p1 + 1, p2)
    # b1 and b2 are the endpoints of the image of right
    if T.determinant().sign() < 0:
        q1, q2 = q2, q1
    b1, b2 = (moebius_transform(T, k) for k in [q1, q2])
    # If right is now a straight line...
    if is_infinity(b1) or is_infinity(b2):
        # then since they intersect, they are equal
        return ZZ(0)
    assert b1 * b2 < 0
    return ZZ(b1.sign())
