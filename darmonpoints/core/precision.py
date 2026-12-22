r"""
Precision: guard digits and a value with a certified absolute precision.

**Contract of** :class:`Certified`. It is a pair ``(x, N)`` of an element ``x`` of a p-adic field and an integer
``N``, and it states that the exact value ``X`` it stands for satisfies `v(X - x) \geq N`. Valuations and
precisions are those of the parent, i.e. in units of its uniformizer (so `v(p) = e`, the ramification index).
The statement is certified if the statements about the inputs are: nothing is assumed about the digits of ``x``
beyond ``N``. Every operation returns the smaller of two numbers: the bound obtained from the errors of the
operands (below, `a, b` representatives with precisions `A, B`), and the precision that Sage tracks for the
computed representative.

- `\pm`: `\min(A, B)`;
- `a b`: `\min(v(a) + B, v(b) + A, A + B)`, where a representative that vanishes modulo its precision counts with
  `v = A` (resp. `B`);
- `1/a`: needs `v(a) < A` (otherwise :class:`~darmonpoints.core.errors.PrecisionError`); precision `A - 2v(a)`;
- `\log a` (Iwasawa branch, `\log p = 0`): needs `v(a) < A`; with `r = A - v(a)`, precision
  `\min_{k \geq 0} (p^k r - e k)`, the smallest valuation of the terms of `\log(1 + O(\pi^r))`;
- `\exp a`: needs `v(a) > e/(p-1)` and `A > e/(p-1)`; precision `A`.

Exact operands (integers, rationals, the exact zero) have no error. Any other operand which is not a
:class:`Certified` is converted to the parent and trusted only to its ``precision_absolute()``, so that for
instance `O(p^3)` is not taken to be zero. An exact zero is certified only to the
precision cap of the parent; in a capped-relative field a product of elements of positive valuation may correctly
be certified beyond the cap.

EXAMPLES::

    sage: from darmonpoints.core.precision import Certified
    sage: K = Qp(5, 20)
    sage: x = Certified(K(5), 10); y = Certified(K(3), 8)
    sage: (x + y).prec, (x * y).prec, x.inverse().prec
    (8, 9, 8)
    sage: Certified(K(5)**10, 10).inverse()
    Traceback (most recent call last):
    ...
    PrecisionError: cannot invert a value that vanishes modulo its precision

An inexact operand which vanishes modulo its precision still has an error::

    sage: x = Certified(K(1), 20); z = K(0).add_bigoh(3)
    sage: (x + z).prec, (x - z).prec, (x * z).prec
    (3, 3, 3)
    sage: (x + 0).prec, (x * 0).prec
    (20, 20)
"""

from sage.rings.infinity import Infinity
from sage.rings.integer_ring import Z as ZZ

from .errors import PrecisionError

__all__ = ["Certified", "guard_digits", "cocycle_loss", "integration_loss"]


def guard_digits(p, prec):
    r"""
    The number `g` of extra moments with which to lift so that integrals against the lift are right to
    ``prec + 1`` digits: the smallest `g \geq 1` with `g > \lfloor \log_p(\mathrm{prec} + g) \rfloor`
    (successor of ``cohomology_arithmetic.lift_guard_digits``).

    EXAMPLES::

        sage: from darmonpoints.core.precision import guard_digits
        sage: [guard_digits(3, 60), guard_digits(5, 60), guard_digits(5, 230), guard_digits(7, 20)]
        [4, 3, 4, 2]
    """
    p = ZZ(p)
    g = 1
    while g <= ZZ(prec + g).exact_log(p):
        g += 1
    return g


def cocycle_loss(p, n):
    r"""
    `\lceil \log_p n \rceil`, the digits lost by the Darmon-Vonk rule with ``n`` terms.

    EXAMPLES::

        sage: from darmonpoints.core.precision import cocycle_loss, integration_loss
        sage: [cocycle_loss(5, n) for n in (1, 5, 6, 25)], [integration_loss(5, n) for n in (1, 5, 6, 25)]
        ([0, 1, 2, 2], [0, 1, 1, 2])
    """
    n = ZZ(n)
    if n < 1:
        raise ValueError("n should be positive")
    k = n.exact_log(ZZ(p))
    return int(k if ZZ(p) ** k == n else k + 1)


def integration_loss(p, n):
    r"""
    `\lfloor \log_p n \rfloor`, the digits lost by integrating against ``n`` moments.

    EXAMPLES::

        sage: from darmonpoints.core.precision import integration_loss
        sage: integration_loss(3, 8), integration_loss(3, 9)
        (1, 2)
    """
    n = ZZ(n)
    if n < 1:
        raise ValueError("n should be positive")
    return int(n.exact_log(ZZ(p)))


class Certified:
    r"""
    A p-adic value with certified absolute precision (see the module documentation).

    ``prec`` defaults to the absolute precision of ``x`` and cannot exceed it.
    """

    __slots__ = ("_x", "_prec")

    def __init__(self, x, prec=None):
        known = x.precision_absolute()
        if prec is None:
            # an exact zero is only known to the precision cap of the field
            prec = x.parent().precision_cap() if known == Infinity else known
        elif known == Infinity:
            prec = min(prec, x.parent().precision_cap())
        elif prec > known:
            raise PrecisionError("the element is only known to precision %s" % known)
        self._prec = int(prec)
        # the representative: the digits below ``prec``, padded so that Sage's own tracking does not interfere
        self._x = x.add_bigoh(self._prec).lift_to_precision()

    @property
    def prec(self):
        return self._prec

    def parent(self):
        return self._x.parent()

    def element(self):
        r"""
        The value as an element of the parent, with its error term.

        EXAMPLES::

            sage: from darmonpoints.core.precision import Certified
            sage: Certified(Qp(5, 20)(7), 2).element()
            2 + 5 + O(5^2)
        """
        return self._x.add_bigoh(self._prec)

    def valuation(self):
        r"""
        The valuation of the representative, or ``prec`` if it vanishes modulo `\pi^{prec}`.

        EXAMPLES::

            sage: from darmonpoints.core.precision import Certified
            sage: K = Qp(5, 20)
            sage: Certified(K(50), 9).valuation(), Certified(K(50), 1).valuation()
            (2, 1)
        """
        x = self.element()
        return self._prec if x.is_zero() else int(x.valuation())

    def __repr__(self):
        return "%s (certified modulo pi^%s)" % (self.element(), self._prec)

    def _result(self, y, bound):
        return Certified(y, min(bound, y.precision_absolute()))

    def _coerce(self, other):
        if isinstance(other, Certified):
            if other.parent() is not self.parent():
                raise TypeError("values of different p-adic fields")
            return other
        x = self.parent()(other)
        # only the exact zero has infinite precision (None); anything else is wrapped with the precision it has
        return None if x.precision_absolute() == Infinity else Certified(x)

    def __neg__(self):
        return self._result(-self._x, self._prec)

    def __add__(self, other):
        o = self._coerce(other)
        if o is None:
            return self
        return self._result(self._x + o._x, min(self._prec, o._prec))

    __radd__ = __add__

    def __sub__(self, other):
        o = self._coerce(other)
        if o is None:
            return self
        return self._result(self._x - o._x, min(self._prec, o._prec))

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        o = self._coerce(other)
        if o is None:  # multiplication by an exact zero
            zero = self.parent()(0)
            return Certified(zero.add_bigoh(self.parent().precision_cap()))
        va, vb = self.valuation(), o.valuation()
        bound = min(va + o._prec, vb + self._prec, self._prec + o._prec)
        return self._result(self._x * o._x, bound)

    __rmul__ = __mul__

    def inverse(self):
        r"""
        The inverse.

        EXAMPLES::

            sage: from darmonpoints.core.precision import Certified
            sage: Certified(Qp(5, 20)(5), 10).inverse().prec
            8
        """
        v = self.valuation()
        if v >= self._prec:
            raise PrecisionError("cannot invert a value that vanishes modulo its precision")
        return self._result(~self._x, self._prec - 2 * v)

    def __truediv__(self, other):
        o = self._coerce(other)
        if o is None:
            raise ZeroDivisionError("division by zero")
        return self * o.inverse()

    def __rtruediv__(self, other):
        return self.inverse() * other

    def log(self):
        r"""
        The Iwasawa logarithm (`\log p = 0`).

        EXAMPLES::

            sage: from darmonpoints.core.precision import Certified
            sage: K = Qp(5, 30)
            sage: Certified(K(6), 10).log().prec
            10
        """
        v = self.valuation()
        if v >= self._prec:
            raise PrecisionError("cannot take the logarithm of a value that vanishes modulo its precision")
        r = self._prec - v
        p, e = int(self.parent().prime()), int(self.parent().absolute_e())
        bound, pk, k = r, 1, 0
        # p^k r - e k increases once p^k r (p - 1) > e
        while pk * r * (p - 1) <= e:
            pk, k = pk * p, k + 1
            bound = min(bound, pk * r - e * k)
        return self._result(self._x.log(p_branch=0), bound)

    def exp(self):
        r"""
        The exponential.

        EXAMPLES::

            sage: from darmonpoints.core.precision import Certified
            sage: K = Qp(5, 30)
            sage: Certified(K(5), 10).exp().prec
            10
        """
        p, e = int(self.parent().prime()), int(self.parent().absolute_e())
        if self._prec * (p - 1) <= e or self.valuation() * (p - 1) <= e:
            raise PrecisionError("outside the domain of convergence of the exponential")
        return self._result(self._x.exp(), self._prec)
