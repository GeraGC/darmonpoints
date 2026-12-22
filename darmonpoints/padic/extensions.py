r"""
Extensions of p-adic fields: the ramified quadratic extension ``QuadExt`` of an unramified field (successor of
``mixed_extension.QuadExtElement`` and ``QuadExt``, mixed_extension.pyx:120/253) and the Frobenius of unramified
fields (successor of ``util._frobenius``).

``QuadExt(K0, P)`` is `K_0[\pi]/(\pi^2 - P)` for `K_0` an unramified extension of `\QQ_p` (or `\QQ_p`) and `P`
an integer of valuation 1, or `K_0[\pi]/(f)` for a monic Eisenstein polynomial `f = x^2 - r x + s`. Elements are
pairs `a + b\pi` of elements of `K_0`; arithmetic is done on the pairs (each with its own Sage precision); the
valuation is `\min(2 v(a), 2 v(b) + 1)` in units of `\pi`. It is a Python class: the old one is a Python class
compiled by Cython without C types (every operation goes through Sage elements), so compiling it gains nothing
measurable (``darmonpoints/tests/padic/test_extensions.py`` times both), and the Python class is easier to test.
The old Cython module stays (it also holds ``get_word_rep_fast``) and is the oracle.

Differences with the old class: the polynomial must be Eisenstein over an unramified base (the old class accepted
any monic polynomial or any multiple of `p`, but its valuation is only right in that case); ``sqrt`` works for
`b \ne 0` (the old one called ``our_sqrt`` on the element itself, which raises ``AttributeError``), and when `b`
is an inexact zero `O(p^N)` (as after most arithmetic: products turn an exact zero coordinate into one) it returns
the root with its honest precision, a `\pi`-coordinate `O(p^{N - v_p(2) - v(x)})` (the old one treated `b` as an
exact zero and returned an exact zero coordinate), or raises :class:`~darmonpoints.core.errors.PrecisionError`
when the digits of `a + b\pi` do not determine the root; the root of an element whose two coordinates are zero to
their precisions is a zero with both coordinates inexact (the old one returned an exact zero `\pi`-coordinate,
wrong when the lifts of `a` have odd valuation); ``__bool__`` replaces the Python 2 ``__nonzero__``.

EXAMPLES::

    sage: from darmonpoints.padic.extensions import QuadExt
    sage: K0.<z> = Qq(7^2, 20)
    sage: K = QuadExt(K0, 7)
    sage: print(K.gen()**2)
    7 + O(7^21) + ( O(7^20) )*pi
    sage: u = K(3, 2) / K(5, 6)
    sage: u * K(5, 6) == K(3, 2)
    True
    sage: (K(1) + K.gen()).sqrt()**2 == K(1) + K.gen()
    True
"""

from sage.categories.fields import Fields
from sage.rings.infinity import Infinity
from sage.rings.integer_ring import Z as ZZ
from sage.rings.rational_field import Q as QQ
from sage.rings.ring import Field
from sage.structure.element import FieldElement
from sage.structure.richcmp import richcmp
from sage.structure.unique_representation import UniqueRepresentation

from ..core.errors import PrecisionError
from .roots import our_sqrt

__all__ = ["QuadExt", "QuadExtElement", "Frobenius", "frobenius"]


class QuadExtElement(FieldElement):
    r"""
    An element `a + b\pi` of a :class:`QuadExt`.

    EXAMPLES::

        sage: from darmonpoints.padic.extensions import QuadExt
        sage: K = QuadExt(Qp(5, 10), 5)
        sage: u = K(1, 2); u.list(), u.valuation(), (5 * u).valuation(), K.gen().valuation()
        ([1 + O(5^10), 2 + O(5^10)], 0, 2, 1)
        sage: u.norm_relative(), u.trace_relative()
        (1 + 5 + 4*5^2 + 4*5^3 + 4*5^4 + 4*5^5 + 4*5^6 + 4*5^7 + 4*5^8 + 4*5^9 + O(5^10),
         2 + O(5^10))
        sage: bool(K(0)), bool(K(0, 1))
        (False, True)
    """

    def __init__(self, parent, x, y=None, check=True):
        if parent is None:
            raise ValueError("The parent must be provided")
        self._p = parent._p
        if not check:
            self._a, self._b = x
        else:
            B = parent.base()
            if y is None:
                self._a, self._b = B(x), B.zero()
            else:
                self._a, self._b = B(x), B(y)
        FieldElement.__init__(self, parent)

    def _repr_(self):
        return "%s + ( %s )*pi" % (self._a, self._b)

    def __bool__(self):
        return bool(self._a) or bool(self._b)

    def list(self):
        return [self._a, self._b]

    def _add_(self, right):
        return self.__class__(self.parent(), (self._a + right._a, self._b + right._b), check=False)

    def _sub_(self, right):
        return self.__class__(self.parent(), (self._a - right._a, self._b - right._b), check=False)

    def _neg_(self):
        return self.__class__(self.parent(), (-self._a, -self._b), check=False)

    def _rmul_(self, right):
        # right is in the base of the parent
        return self.__class__(self.parent(), (right * self._a, right * self._b), check=False)

    def _lmul_(self, right):
        # right is in the base of the parent
        return self.__class__(self.parent(), (right * self._a, right * self._b), check=False)

    def _mul_(self, right):
        r, s = self.parent()._rs
        ac = self._a * right._a
        bd = self._b * right._b
        ab_times_cd = (self._a + self._b) * (right._a + right._b)
        if r is None:
            return self.__class__(self.parent(), (ac - bd * s, ab_times_cd - (ac + bd)), check=False)
        return self.__class__(self.parent(), (ac - bd * s, ab_times_cd - ac - bd + bd * r), check=False)

    def sqrt(self, return_all=False):
        r"""
        A square root (``ValueError`` if there is none). Only for `\pi^2 = P` (no linear term).

        Write the root as `x + y\pi`: `x^2 + P y^2 = a` and `2xy = b`, so `x^2` and `P y^2` are
        `(a \pm \sqrt{N})/2`, `N = a^2 - P b^2` the norm; `x^2` is the one of even valuation (`P y^2` has odd
        valuation), and `x` is ``our_sqrt`` of it, `y = b/(2x)`. When `x^2` is zero to its precision (`x` is small),
        or for `p = 2` known to too few digits for ``our_sqrt``, `y` is found from `P y^2` and `x = b/(2y)`. When
        `b = 0` exactly the root is ``our_sqrt(a)`` or a multiple of `\pi` (as in the old function). When `b = O(p^N)`
        is an inexact zero, `a` is only known modulo `p^{2N - v(a) + 1 - 2 v_p(2)}` (`P y^2` or `x^2`, whichever is
        not `a`, is that small), and the root is found from that; ``PrecisionError`` if this leaves `a`
        undetermined. When `a` and `b` are both zero to their precisions, `u = O(\pi^M)` with
        `M = \min(2 N_a, 2 N_b + 1)`, and the root is the zero `O(\pi^{\lceil M/2 \rceil})` (both coordinates
        inexact; as ``our_sqrt`` of an inexact zero).

        EXAMPLES::

            sage: from darmonpoints.padic.extensions import QuadExt
            sage: K = QuadExt(Qq(7^2, 10, names='z'), 7)
            sage: u = K(2, 3); r = u.sqrt(); r**2 == u
            True
            sage: K(3).sqrt()**2 == K(3), K(7).sqrt() == K.gen() or K(7).sqrt() == -K.gen()
            (True, True)
            sage: r = (K(3)**2).sqrt(); print(r)
            3 + O(7^10) + ( O(7^10) )*pi
            sage: (K.gen()**2).sqrt() in (K.gen(), -K.gen())
            True
            sage: v = K(4, K.base()(7)**8); v.sqrt()**2 == v
            True
            sage: K(7^6, K.base()(0).add_bigoh(2)).sqrt()
            Traceback (most recent call last):
            ...
            PrecisionError: the square root of a + O(p^2)*pi is not determined: a is only known modulo p^-1
            sage: print(K(K.base()(0).add_bigoh(5)).sqrt())  # u = O(pi^10): the root is O(pi^5)
            O(7^3) + ( O(7^2) )*pi
            sage: L = QuadExt(Qp(2, 20), 2)
            sage: print(L(1, L.base()(0).add_bigoh(6)).sqrt())  # a is known modulo 2^11, not 2^13
            1 + 2 + 2^2 + 2^3 + 2^4 + 2^5 + 2^6 + 2^7 + 2^8 + 2^9 + O(2^10) + ( O(2^5) )*pi
        """
        if return_all:
            raise NotImplementedError("return_all")
        r, s = self.parent()._rs
        if r is not None:
            raise NotImplementedError("square roots in extensions with a linear term")
        a, b = self._a, self._b
        base = self.parent().base()
        if a == 0 and b == 0:
            # a zero: u = O(pi^Mu), Mu = min(2 N_a, 2 N_b + 1), so every root of every lift lies in the ball
            # O(pi^k), k = ceil(Mu / 2), i.e. x = O(p^ceil(k/2)) and y = O(p^ceil((k-1)/2)); neither coordinate
            # is claimed exact unless u is the exact zero (the old function returned (O(p^ceil(N_a/2)), 0))
            Mu = min(2 * a.precision_absolute(), 2 * b.precision_absolute() + 1)
            if Mu == Infinity:
                return self.__class__(self.parent(), (base.zero(), base.zero()), check=False)
            k = -((-ZZ(Mu)) // 2)
            x, y = base.zero().add_bigoh(-((-k) // 2)), base.zero().add_bigoh(-((1 - k) // 2))
            return self.__class__(self.parent(), (x, y), check=False)
        if b == 0:
            N = b.precision_absolute()
            if N == Infinity:  # b exactly zero (the old function)
                try:
                    return self.__class__(self.parent(), (our_sqrt(a), base.zero()), check=False)
                except ValueError:
                    return self.__class__(self.parent(), (base.zero(), our_sqrt(base(-a * s)) / s), check=False)
            # b = 2xy = O(p^N): the smaller of x^2, P y^2 (the one that is not a to its valuation) has valuation
            # >= 2N - 2 v_p(2) - v(a) + 1 (v(y) >= N - v_p(2) - v(x) with v(x^2) = v(a), or the same with x and y
            # exchanged), so a is the larger one only modulo p^M, M = 2N - v(a) + 1 - 2 v_p(2)
            M = 2 * ZZ(N) - a.valuation() + 1 - 2 * ZZ(2).valuation(self._p)
            a_known = a.add_bigoh(M)
            if a_known == 0:
                raise PrecisionError(
                    "the square root of a + O(p^%s)*pi is not determined: a is only known modulo p^%s" % (N, M)
                )
            if a_known.valuation() % 2 == 0:
                x = our_sqrt(a_known)
                return self.__class__(self.parent(), (x, base(b / (2 * x))), check=False)
            y = our_sqrt(base(-a_known * s)) / s
            return self.__class__(self.parent(), (base(b / (2 * y)), y), check=False)
        sqrtnrm = our_sqrt(base(self.norm_relative()))
        halves = [base((a + sqrtnrm) / 2), base((a - sqrtnrm) / 2)]
        # x^2 is the half of even valuation, P y^2 the one of odd valuation; either may be zero to its precision, or
        # (p = 2) known to too few digits for our_sqrt: then the other one is used
        even = [t for t in halves if t != 0 and t.valuation() % 2 == 0]
        odd = [t for t in halves if t != 0 and t.valuation() % 2 == 1]
        if even:
            try:
                x = our_sqrt(even[0])
            except PrecisionError:
                if not odd:
                    raise
            else:
                y = base(b / (2 * x))
                return self.__class__(self.parent(), (x, y), check=False)
        if not odd:
            raise PrecisionError("the square root of %s is not determined at this precision" % (self,))
        y = our_sqrt(base(-odd[0] * s)) / s
        x = base(b / (2 * y))
        return self.__class__(self.parent(), (x, y), check=False)

    def norm_relative(self):
        r, s = self.parent()._rs
        c, d = self._a, self._b
        if r is None:
            return self.parent().base()(c * c + d * d * s)
        return self.parent().base()(c * c + c * d * r + d * d * s)

    def _div_(self, right):
        a, b = self._a, self._b
        c, d = right._a, right._b
        r, s = self.parent()._rs
        if r is None:
            den = c * c + d * d * s
            return self.__class__(self.parent(), ((a * c + b * d * s) / den, (b * c - a * d) / den), check=False)
        den = c * c + c * d * r + d * d * s
        return self.__class__(
            self.parent(), ((a * c + a * d * r + b * d * s) / den, (b * c - a * d) / den), check=False
        )

    def _richcmp_(self, right, op):
        return richcmp((self._a, self._b), (right._a, right._b), op)

    def valuation(self, p=None):
        return min([2 * self._a.valuation(p), 2 * self._b.valuation(p) + 1])

    def ordp(self, p=None):
        return self.valuation(p) / 2

    def trace_relative(self):
        parent = self.parent()
        base = parent.base()
        r = parent._rs[0]
        if r is None:
            return parent.relative_degree() * base(self._a)
        return parent.relative_degree() * base(self._a) + base(self._b) * base(r)

    def trace_absolute(self):
        y = self.trace_relative()
        if hasattr(y, "trace"):
            return y.trace()
        return y.trace_absolute()


class QuadExt(UniqueRepresentation, Field):
    r"""
    The ramified quadratic extension `K_0[\pi]/(f)` of an unramified p-adic field `K_0`, `f = x^2 - P` (``polynomial``
    an integer of valuation 1) or `f` a monic Eisenstein polynomial `x^2 - r x + s`.

    EXAMPLES::

        sage: from darmonpoints.padic.extensions import QuadExt
        sage: K0.<z> = Qq(7^2, 20)
        sage: K = QuadExt(K0, 7); K
        Quadratic extension defined by x^2 - 7 over its base.
        sage: print(K(3) * K(5))
        1 + 2*7 + O(7^20) + ( O(7^20) )*pi
        sage: print(K0(2) * K.gen())
        0 + ( 2 + O(7^20) )*pi
        sage: L = QuadExt(K0, QQ['x']([7, 7, 1])); f = L.polynomial(); f
        x^2 + 7*x + 7
        sage: (L.gen()**2 + 7 * L.gen() + 7) == 0
        True
        sage: QuadExt(K0, 49)
        Traceback (most recent call last):
        ...
        ValueError: x^2 - 49 is not an Eisenstein polynomial at 7
    """

    Element = QuadExtElement

    def __init__(self, base, polynomial, category=None):
        Field.__init__(self, base, category=category or Fields())
        self._p = base.prime()
        try:
            P = ZZ(polynomial)
        except TypeError:
            self._polynomial = polynomial
        else:
            self._polynomial = QQ["x"]([-P, 0, 1])
        f = self._polynomial
        if not f.is_monic():
            raise ValueError("Polynomial must be monic")
        p = ZZ(self._p)
        if (
            f.degree() != 2
            or QQ(f[0]).valuation(p) != 1
            or (f[1] != 0 and QQ(f[1]).valuation(p) < 1)
        ):
            raise ValueError("%s is not an Eisenstein polynomial at %s" % (f, p))
        if base.absolute_e() != 1:
            raise ValueError("the base must be unramified over Q_p")
        self._prec = base.precision_cap()
        if f[1] == 0:
            self._rs = None, f[0]
        else:
            self._rs = -f[1], f[0]

    def precision_cap(self):
        return self._prec

    def characteristic(self):
        return self.base().characteristic()

    def base_ring(self):
        return self.base().base_ring()

    def gen(self):
        return self.element_class(self, 0, 1)

    def unramified_generator(self):
        return self.element_class(self, self.base().gen())

    def prime(self):
        return self._p

    def polynomial(self):
        return self._polynomial

    def _element_constructor_(self, *args, **kwds):
        if len(args) != 1:
            return self.element_class(self, *args, **kwds)
        x = args[0]
        if isinstance(x, list):
            return self.element_class(self, x[0], x[1], **kwds)
        return self.element_class(self, x, **kwds)

    def _coerce_map_from_(self, S):
        if self.base().has_coerce_map_from(S):
            return True

    def _an_element_(self):
        a = self.base().an_element()
        b = self.base_ring().an_element()
        return self.element_class(self, a, b)

    def some_elements(self):
        return [
            self.an_element(),
            self.element_class(self, self.base().an_element()),
            self.element_class(self, self.base_ring().an_element()),
        ]

    def random_element(self):
        base = self.base()
        return self.element_class(self, (base.random_element(), base.random_element()), check=False)

    def _repr_(self):
        return "Quadratic extension defined by %s over its base." % self._polynomial

    def uniformizer(self):
        return self.gen()

    def residue_class_degree(self):
        return self.base().residue_class_degree()

    def ramification_index(self):
        return self.polynomial().degree()

    def relative_degree(self):
        return self.polynomial().degree()

    def absolute_degree(self):
        return self.relative_degree() * self.base().degree()

    def is_finite(self):
        return self.base().is_finite()


class Frobenius:
    r"""
    The Frobenius automorphism of an unramified p-adic field ``K``, keeping the powers of the Frobenius of the
    generator that it has needed (the old ``util._frobenius`` kept them in a module-level dictionary).

    For FLINT `q`-adic fields `u = p^v \sum c_i g^i` is mapped to `p^v \sum c_i \mathrm{Frob}(g)^i`, much faster
    than ``u.frobenius()``; the result has the absolute precision of ``u``. Other fields use ``u.frobenius()``.

    EXAMPLES::

        sage: from darmonpoints.padic.extensions import Frobenius
        sage: K.<a> = Qq(7^2, 20)
        sage: F = Frobenius(K)
        sage: u = (3 + 5*a) / (1 + 7*a)
        sage: F(u) == u.frobenius(), F(F(u)) == u
        (True, True)
    """

    def __init__(self, K):
        self.K = K
        self._flint = hasattr(K.one(), "_flint_rep_abs")
        self._powers = [K.one(), K.gen().frobenius()] if self._flint else None

    def __repr__(self):
        return "Frobenius of %s" % (self.K,)

    def __call__(self, u):
        if u.parent() is not self.K:
            raise ValueError("%s is not an element of %s" % (u, self.K))
        if not self._flint:
            return u.frobenius()
        K = self.K
        poly, v = u._flint_rep_abs()
        Fpows = self._powers
        c = poly.list()
        while len(Fpows) < len(c):
            Fpows.append(Fpows[-1] * Fpows[1])
        ans = sum((ZZ(ci) * Fpows[i] for i, ci in enumerate(c) if ci != 0), K.zero())
        if v != 0:
            ans *= K(K.prime()) ** v
        return ans.add_bigoh(u.precision_absolute())


def frobenius(u):
    r"""
    The Frobenius of ``u``, an element of an unramified extension of `\QQ_p`, with the precision of ``u`` (see
    :class:`Frobenius`; for many elements of one field keep a :class:`Frobenius` object).

    EXAMPLES::

        sage: from darmonpoints.padic.extensions import frobenius
        sage: K.<a> = Qq(5^2, 10)
        sage: frobenius(a) == a.frobenius(), frobenius(K(0).add_bigoh(3))
        (True, O(5^3))
    """
    return Frobenius(u.parent())(u)
