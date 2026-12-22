r"""
Points of `\mathbb{P}^1` over p-adic fields: precision-aware keys (successor of ``divisors._hash``) and
``is_infinity`` (successor of ``util.is_infinity``).

**Keys of approximate points.** A divisor is a finite formal sum of points, stored in a dictionary indexed by a key
of the point. A p-adic point is only known modulo `\pi^A` (`A` its absolute precision), and Sage's ``==`` on
p-adic elements compares them modulo the smaller of the two precisions: it is not transitive (`a = O(p)` equals
`1` and `2`, which differ), so it cannot be the equality of a dictionary. Python's ``hash`` is not defined for
elements of extensions of `\QQ_p` (``TypeError``), and for elements of `\QQ_p` it ignores the precision.
The old ``divisors._hash`` therefore mixed four ad hoc keys (``hash(x)``, the FLINT representation *with* the
precision, ``hash(str(x))``, digits); two approximations of one point to different precisions got different keys
(the point was counted twice), and the integer hashes could collide (two points merged).

:func:`point_key` ``(x, N)`` is the class of `x` modulo `\pi^N O_K`, for an absolute precision `N` that the caller
chooses (typically the working precision of the divisor) and that ``x`` must be known to
(:class:`~darmonpoints.core.errors.PrecisionError` otherwise). Contract:

- if `x \equiv y \pmod{\pi^N}` (in particular two approximations of the same point, to precisions `\ge N`, from
  parents of different precision caps), then ``point_key(x, N) == point_key(y, N)``;
- if `v(x - y) < N`, the keys differ; keys at different `N` are never equal;
- the key is a tuple of exact Sage integers and rationals: its ``==`` is exact and transitive, and a dictionary
  compares the keys themselves after their hashes, so distinct classes are never merged;
- the key records the field (prime and exact defining polynomials of the tower, not the precision cap), so points
  of different fields get different keys: coerce the points of a divisor into one field first;
- the point at infinity has the key ``INFINITY_KEY``. The congruence is the one of the affine coordinate (as for
  the old keys), not the chordal distance of `\mathbb{P}^1`.

Relation with ``==``: if both ``x`` and ``y`` are known to exactly `N` digits, ``x == y`` iff their keys at `N`
agree; if one is known to fewer digits, ``==`` may hold while ``point_key`` raises for that one.

EXAMPLES::

    sage: from darmonpoints.padic.points import point_key
    sage: K.<a> = Qq(5^2, 20)
    sage: x = 3 + a + 5^7 * a
    sage: point_key(x, 6) == point_key(x.add_bigoh(6), 6) == point_key(Qq(5^2, 40, names='a')(3 + a), 6)
    True
    sage: point_key(x, 8) == point_key(3 + a, 8)
    False
    sage: point_key(x.add_bigoh(6), 8)
    Traceback (most recent call last):
    ...
    PrecisionError: the point is known to precision 6 < 8
    sage: point_key(K(0).add_bigoh(3), 3) == point_key(5^4 * a, 3)
    True
"""

from sage.rings.infinity import Infinity
from sage.rings.integer_ring import Z as ZZ
from sage.rings.padics.padic_generic import pAdicGeneric
from sage.rings.rational_field import Q as QQ

from ..core.errors import PrecisionError
from .integers import OKCoordinates

__all__ = ["INFINITY_KEY", "is_infinity", "field_id", "PointKeys", "point_key"]

INFINITY_KEY = ("infinity",)


def is_infinity(x):
    r"""
    Whether ``x`` is the point at infinity: ``x.is_infinity()`` if ``x`` has that method, else ``x is Infinity``.

    EXAMPLES::

        sage: from darmonpoints.padic.points import is_infinity
        sage: is_infinity(Infinity), is_infinity(-Infinity), is_infinity(Qp(5)(0)), is_infinity(1/2)
        (True, False, False, False)
    """
    f = getattr(x, "is_infinity", None)
    if f is not None:
        return f()
    return x is Infinity


def field_id(K):
    r"""
    The p-adic field ``K`` as data: ``(p,)`` for `\QQ_p` (or `\ZZ_p`), followed by the exact defining polynomial
    (coefficients, constant term first) of each step of the tower. The precision cap and the names are not part of
    it.

    EXAMPLES::

        sage: from darmonpoints.padic.points import field_id
        sage: field_id(Zp(5, 10)) == field_id(Qp(5, 30))
        True
        sage: field_id(Qp(5, 30).extension(x^2 - 2, names='g'))
        (5, (-2, 0, 1))
    """
    if K.absolute_degree() == 1:
        return (ZZ(K.prime()),)
    return field_id(K.base_ring()) + (tuple(QQ(c) for c in K.defining_polynomial(exact=True).list()),)


class PointKeys:
    r"""
    The keys of the points of one p-adic field ``K`` (see the module documentation). The object holds the
    coordinates of ``K`` in a `\ZZ_p`-basis of its ring of integers, so keep it when computing many keys.

    It accepts elements of every parent with the same :func:`field_id` (e.g. another precision cap).

    EXAMPLES::

        sage: from darmonpoints.padic.points import PointKeys
        sage: F.<pi> = Qp(3, 10).extension(x^2 - 3)
        sage: keys = PointKeys(F)
        sage: keys(1 + pi + pi^5, 5) == keys(1 + pi + O(pi^5), 5), keys(1 + pi + pi^5, 6) == keys(1 + pi, 6)
        (True, False)
        sage: keys(1/pi, 0) == keys(1/pi + 2, 0), keys(1/pi, 0) == keys(2/pi, 0)
        (True, False)
    """

    def __init__(self, K):
        if not isinstance(K, pAdicGeneric):
            raise TypeError("not a p-adic field or ring: %s" % (K,))
        self.K = K
        self.field = field_id(K)
        self.p = ZZ(K.prime())
        self.e = ZZ(K.absolute_e())
        self._coordinates = OKCoordinates(K)

    def __repr__(self):
        return "Keys of the points of %s" % (self.K,)

    def __call__(self, x, prec):
        r"""
        The key of ``x`` modulo `\pi^{prec}`.
        """
        if is_infinity(x):
            return INFINITY_KEY
        K = x.parent()
        if K is not self.K and field_id(K) != self.field:
            raise ValueError("the point %s is not in the field %s" % (x, self.K))
        N = ZZ(prec)
        A = x.precision_absolute()
        if A < N:
            raise PrecisionError("the point is known to precision %s < %s" % (A, N))
        v = x.valuation()
        if v >= N:  # (also an inexact zero: its valuation is its precision)
            return (self.field, N, "0")
        # make it integral: y = p^k x, known modulo pi^(N + k e)
        e = self.e
        k = max(ZZ(0), (-v + e - 1) // e)
        y = x * self.p**k if k else x
        O = self._coordinates
        c = O.coords(y)
        mods = O.moduli(N + k * e)
        return (self.field, N, k, tuple(ZZ(ci) % mi for ci, mi in zip(c, mods)))


def point_key(x, prec):
    r"""
    The key of the point ``x`` (an element of a p-adic field, or infinity) modulo `\pi^{prec}`; see the module
    documentation for the contract. For many points of one field use :class:`PointKeys`.

    EXAMPLES::

        sage: from darmonpoints.padic.points import point_key, INFINITY_KEY
        sage: K = Qp(7, 10)
        sage: point_key(K(1/7 + 3), 2) == point_key(K(1/7 + 3 + 7^2), 2)
        True
        sage: point_key(Infinity, 5) == INFINITY_KEY
        True
    """
    if is_infinity(x):
        return INFINITY_KEY
    return PointKeys(x.parent())(x, prec)
