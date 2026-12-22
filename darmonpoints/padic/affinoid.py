r"""
The p-adic upper half plane: the standard affinoid and its translates, and Moebius transformations (successors of
``util.is_in_principal_affinoid``, ``find_containing_affinoid``, ``point_radius``, ``find_center``, ``act_flt``,
``affine_transformation`` and ``act_flt_in_disc``).

The vertices of the Bruhat-Tits tree are written as integer matrices `\begin{pmatrix} p^n & a \\ 0 & 1
\end{pmatrix}` (times `\begin{pmatrix} 0 & 1 \\ p N & 0 \end{pmatrix}` for points of negative valuation), as in
the old functions.

**Precision.** The answers are the old ones whenever the digits of the inputs determine them. When they do not, the
new functions raise :class:`~darmonpoints.core.errors.PrecisionError` where the old ones returned an artefact of the
precision:

- ``find_containing_affinoid`` / ``point_radius`` of a point all of whose known digits lie in `\QQ_p` (the old
  functions returned the vertex at the depth of the precision);
- ``is_in_principal_affinoid`` of a zero known to `O(1)` or less (the old function answered ``True``);
- ``find_center`` when a comparison of valuations involves a value indistinguishable from zero (the old function
  compared the precision as if it were the valuation);
- ``find_center`` of two equal exact points (exact zeros) raises ``ValueError`` (the old function looped for
  ever); ``find_containing_affinoid`` / ``point_radius`` of the exact zero raise ``ValueError``;
- ``act_flt`` when the denominator is indistinguishable from zero without being exactly zero (the old function
  returned infinity). ``act_flt(g, Infinity)`` is `a/c` (infinity if `c = 0`); the old function raised
  ``NotImplementedError`` for every ``g`` (it asked whether the parent of infinity is a field).

EXAMPLES::

    sage: from darmonpoints.padic.affinoid import find_containing_affinoid, point_radius
    sage: K.<a> = Qq(5^2, 20)
    sage: find_containing_affinoid(5, 5*a + 3)
    [5 3]
    [0 1]
    sage: point_radius(5*a + 3)
    1
    sage: find_containing_affinoid(5, K(3) + O(5^10))
    Traceback (most recent call last):
    ...
    PrecisionError: all the known digits of 3 + O(5^10) are in Q_p: the vertex is not determined
"""

from sage.matrix.constructor import Matrix
from sage.rings.infinity import Infinity
from sage.rings.integer_ring import Z as ZZ

from ..core.errors import PrecisionError
from .points import is_infinity

__all__ = [
    "is_in_principal_affinoid",
    "find_containing_affinoid",
    "point_radius",
    "find_center",
    "act_flt",
    "affine_transformation",
    "act_flt_in_disc",
]


def _M2Z(v):
    return Matrix(ZZ, 2, 2, v)


def _is_exact(x):
    prec = getattr(x, "precision_absolute", None)
    return prec is None or prec() == Infinity


def _is_inexact_zero(x):
    return x.is_zero() and x.precision_absolute() != Infinity


def is_in_principal_affinoid(p, z):
    r"""
    Whether ``z`` lies in the standard affinoid: `v(z) = 0` and the residue of ``z`` is not in `\mathbb{F}_p`.

    EXAMPLES::

        sage: from darmonpoints.padic.affinoid import is_in_principal_affinoid
        sage: K.<a> = Qq(7^2, 10)
        sage: is_in_principal_affinoid(7, a + 7), is_in_principal_affinoid(7, K(3) + 7*a), is_in_principal_affinoid(7, a/7)
        (True, False, False)
        sage: is_in_principal_affinoid(7, K(0).add_bigoh(0))
        Traceback (most recent call last):
        ...
        PrecisionError: the residue of O(7^0) is not known
    """
    if _is_inexact_zero(z) and z.precision_absolute() < 1:
        raise PrecisionError("the residue of %s is not known" % (z,))
    if z.valuation() != 0:
        return False
    for i in range(p):
        if (z - z.parent()(i)).valuation() > 0:
            return False
    return True


def _unramified_digits(z):
    r"""
    The p-adic digits of ``z`` (an element of valuation `\ge 0` of an unramified extension of `\QQ_p`), each as
    the tuple of coordinates of a residue, starting at `p^0`.
    """
    K = z.parent()
    if K.absolute_e() != 1 or K.absolute_f() == 1:
        raise TypeError("the point must lie in an unramified extension of Q_p, not in %s" % (K,))
    if z.is_zero():
        if z.precision_absolute() == Infinity:
            raise ValueError("the point 0 is in P^1(Q_p), not in the p-adic upper half plane")
        raise PrecisionError("the point %s is zero to its precision" % (z,))
    val = z.valuation()
    return [()] * val + [tuple(d) for d in z.unit_part().expansion()]


def find_containing_affinoid(p, z, level=1):
    r"""
    The vertex (an integer matrix) of the affinoid of the p-adic upper half plane that the point ``z`` of an
    unramified extension of `\QQ_p` (not in `\QQ_p`) reduces to: ``v.inverse()`` sends ``z`` into the standard
    affinoid.

    EXAMPLES::

        sage: from darmonpoints.padic.affinoid import find_containing_affinoid
        sage: K.<a> = Qq(5^2, 20)
        sage: find_containing_affinoid(5, a)
        [1 0]
        [0 1]
        sage: v = find_containing_affinoid(5, 5*a + 3).inverse(); v
        [ 1/5 -3/5]
        [   0    1]
        sage: A, B, C, D = v.list(); (A*(5*a + 3) + B) / (C*(5*a + 3) + D)
        a + O(5^19)
        sage: find_containing_affinoid(5, 1/(5*a), level=3)
        [ 0  1]
        [15  0]
    """
    if z.valuation(p) < 0:
        return _M2Z([0, 1, p * level, 0]) * find_containing_affinoid(p, 1 / (p * z))
    a = 0
    for n, d in enumerate(_unramified_digits(z)):
        if len(d) > 1:
            return _M2Z([p**n, a, 0, 1])
        if d:
            a += p**n * d[0]
    raise PrecisionError("all the known digits of %s are in Q_p: the vertex is not determined" % (z,))


def point_radius(z, level=1):
    r"""
    The distance in the Bruhat-Tits tree from the standard vertex to the vertex of :func:`find_containing_affinoid`
    (``level`` is not used, as in the old function).

    EXAMPLES::

        sage: from darmonpoints.padic.affinoid import point_radius
        sage: K.<a> = Qq(5^2, 20)
        sage: point_radius(a), point_radius(3 + 25*a), point_radius(1/(5*a))
        (0, 2, 1)
    """
    p = z.parent().prime()
    if z.valuation(p) < 0:
        return 1 + point_radius(1 / (p * z))
    for n, d in enumerate(_unramified_digits(z)):
        if len(d) > 1:
            return n
    raise PrecisionError("all the known digits of %s are in Q_p: the vertex is not determined" % (z,))


def _valuation_ge(A, C):
    r"""
    Whether `v(A) \ge v(C)`: ``True``, ``False``, or ``None`` when the precisions of ``A`` and ``C`` do not decide
    it.
    """
    A0, C0 = A.is_zero(), C.is_zero()
    if not A0 and not C0:
        return A.valuation() >= C.valuation()
    if A0 and A.precision_absolute() == Infinity:  # A is exactly zero
        return True
    if A0:  # v(A) >= its precision PA
        if not C0 and A.precision_absolute() >= C.valuation():
            return True
    elif C.precision_absolute() != Infinity:  # C inexact zero, v(C) >= its precision PC
        if A.valuation() < C.precision_absolute():
            return False
    else:  # C exactly zero, A not zero
        return False
    return None


def find_center(p, level, t1, t2):
    r"""
    The vertex where the geodesics from the standard vertex towards ``t1`` and ``t2`` separate (the vertex
    closest to both ends among the descendants `\begin{pmatrix} p & a \\ 0 & 1 \end{pmatrix}`, `0 \le a < p`, of
    the standard vertex). ``level`` is not used (as in the old function).

    EXAMPLES::

        sage: from darmonpoints.padic.affinoid import find_center
        sage: K.<a> = Qq(5^2, 20)
        sage: find_center(5, 1, 3 + 25*a, 3 + 25*a + 125)
        [25  3]
        [ 0  1]
        sage: find_center(5, 1, a, 2*a)
        [1 0]
        [0 1]
        sage: find_center(5, 1, K(3) + O(5^4), K(3) + O(5^4))
        Traceback (most recent call last):
        ...
        PrecisionError: whether 3 + O(5^4) lies below the vertex [3125, 3, 0, 1] is not determined at its precision
    """
    if _is_exact(t1) and _is_exact(t2) and t1 == t2:
        raise ValueError("the two points are the same point of P^1(Q_p): no centre")
    old_dir = _M2Z([1, 0, 0, 1])
    E0Zp = [_M2Z([p, a, 0, 1]) for a in range(p)]
    while True:
        new_dir = None
        for e0 in E0Zp:
            g = old_dir * e0
            a, b, c, d = g.adjugate().list()
            # Check whether t1 and t2 are in the open given by g (both: a point that is surely outside decides)
            inside = [_valuation_ge(a * t + b, c * t + d) for t in [t1, t2]]
            if False in inside:
                continue
            if None in inside:
                t = (t1, t2)[inside.index(None)]
                raise PrecisionError(
                    "whether %s lies below the vertex %s is not determined at its precision" % (t, g.list())
                )
            new_dir = g
            break
        if new_dir is None:
            return old_dir
        old_dir = new_dir


def act_flt(g, x):
    r"""
    The image of ``x`` (an element of a p-adic field, of `\CC`, of a number field, or infinity) under the
    Moebius transformation of the matrix ``g``.

    EXAMPLES::

        sage: from darmonpoints.padic.affinoid import act_flt
        sage: K = Qp(5, 10)
        sage: g = matrix(ZZ, 2, 2, [1, 2, 3, 4])
        sage: act_flt(g, K(1))
        4 + 2*5^2 + 5^3 + 4*5^4 + 2*5^5 + 3*5^6 + 2*5^8 + 5^9 + O(5^10)
        sage: act_flt(g, Infinity), act_flt(matrix(ZZ, 2, 2, [1, 2, 0, 1]), Infinity)
        (1/3, +Infinity)
        sage: act_flt(matrix(ZZ, 2, 2, [1, 0, 1, 1]), CC(-1))
        +Infinity
        sage: act_flt(matrix(ZZ, 2, 2, [1, 0, 1, 1]), K(-1).add_bigoh(4))
        Traceback (most recent call last):
        ...
        PrecisionError: the image of 4 + 4*5 + 4*5^2 + 4*5^3 + O(5^4) is not determined: the denominator O(5^4) is zero to its precision
    """
    a, b, c, d = g.list()
    if is_infinity(x):
        return Infinity if c == 0 else a / c
    K = x.parent()
    if not K.is_field():
        K = K.base_ring()
    den = K(c) * x + K(d)
    if den == 0:
        # exact rings (complex numbers of the archimedean upper half plane, number fields) have no precision
        prec = getattr(den, "precision_absolute", None)
        if prec is None or prec() == Infinity:
            return Infinity
        raise PrecisionError(
            "the image of %s is not determined: the denominator %s is zero to its precision" % (x, den)
        )
    return (K(a) * x + K(b)) / den


def affine_transformation(x1p, x2p, x3p):
    r"""
    The Moebius transformation sending ``x1p``, ``x2p``, ``x3p`` to `\infty, 0, 1`, as a function.

    EXAMPLES::

        sage: from darmonpoints.padic.affinoid import affine_transformation
        sage: K = Qp(7, 8)
        sage: f = affine_transformation(K(1), K(2), K(5))
        sage: f(K(2)), f(K(5)), f(K(3))
        (O(7^8),
         1 + O(7^8),
         3 + 2*7 + 2*7^2 + 2*7^3 + 2*7^4 + 2*7^5 + 2*7^6 + 2*7^7 + O(7^8))
    """
    return lambda x: (x - x2p) * (x3p - x1p) / ((x - x1p) * (x3p - x2p))


def act_flt_in_disc(g, x, P):
    r"""
    The action of the matrix ``g`` on the unit disc model of the upper half plane, in which the point ``P`` of the
    upper half plane is the centre: `x \mapsto z = (\bar P x - P)/(x - 1)`, `z \mapsto g z`, then back by
    `z \mapsto (z - P)/(z - \bar P)`.

    EXAMPLES::

        sage: from darmonpoints.padic.affinoid import act_flt_in_disc
        sage: P = CC(0, 1)
        sage: act_flt_in_disc(matrix(2, 2, [1, 0, 0, 1]), CC(0.5), P)
        0.500000000000000
    """
    Pconj = P.conjugate()
    z = (Pconj * x - P) / (x - 1)
    z1 = (g[0, 0] * z + g[0, 1]) / (g[1, 0] * z + g[1, 1])
    return (z1 - P) / (z1 - Pconj)
