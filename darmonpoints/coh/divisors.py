r"""
Divisors of points of `\mathbb{P}^1` (WP 3a part ii; successor of ``divisors.DivisorsElement`` / ``Divisors``).

**One working precision per divisor** (director note 2026-12-29). A p-adic point is (residue, absolute precision).
A :class:`Divisor` has ONE working precision, the minimum absolute precision of its inexact points: on construction
every inexact point is capped to it (``add_bigoh``) and points with equal residue are merged (multiplicities added).
Exact points (the exact zero of the field, rationals, infinity) stay exact and have their own keys. When two divisors
are combined or compared (``+``, ``-``, ``==``, :meth:`Divisor.intersects`), the more precise one is first capped to the
smaller precision; raw points of different precisions are never compared. In an evaluation
(:meth:`Divisor.pair_with`) every difference has the smaller precision by p-adic arithmetic, without merging first. Consequences:

- ``3+O(5^5)`` and ``3+O(5^20)`` (in one divisor, or in two compared divisors) are one point ``3+O(5^5)``;
- ``==`` compares at the smaller precision, so it is NOT transitive across precisions. The hash therefore uses only
  what capping cannot change: the degree and the exact points with their multiplicities;
- the precision is remembered when points cancel: ``D - D`` of inexact points is zero only modulo ``p^N`` and keeps
  its working precision ``N`` (an inexact zero is not the exact zero; forgetting ``N`` would let a later sum claim
  more digits than it has, because points that were merged or cancelled at precision ``N`` may differ beyond it).
  Only a divisor built without inexact points (``Div(0)``, ``0 * D``) has working precision ``Infinity``;
- a map changes precisions (``z -> z/p`` loses a digit), so the discs of the cancelled points are kept (not part of the
  divisor: invisible to ``==``, iteration, the degree) and :meth:`Divisor.act` and :meth:`Divisor.apply_map` map them
  too: their images bound the working precision of the result. :meth:`Divisor.restrict` never raises the working
  precision;
- :meth:`Divisor.act` raises :class:`~darmonpoints.core.errors.PrecisionError` when the data do not decide whether a
  point is sent to infinity (the denominator is an inexact zero; the old class chose infinity).

Point keys are compared as keys, never as hashes: :func:`darmonpoints.padic.points.point_key` at the working
precision, a separate key for the exact zero, ``INFINITY_KEY`` for infinity, ``("exact", P)`` for exact points.

EXAMPLES::

    sage: from darmonpoints.coh.divisors import Divisors
    sage: K = Qp(5, 20); Div = Divisors(K)
    sage: D = Div([(1, K(3, 5)), (1, K(3 + 5^7)), (-1, K(1))])
    sage: D.working_precision(), D.degree(), len(D.support())
    (5, 1, 2)
    sage: Div(0).is_zero(), Div(K(0)).degree(), Div(K(0)) == Div(O(K(5)^8))
    (True, 1, False)
"""
from sage.arith.misc import GCD
from sage.misc.misc_c import prod
from sage.rings.infinity import Infinity
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.padics.padic_generic import pAdicGeneric
from sage.rings.padics.precision_error import PrecisionError

from ..core.errors import PrecisionError as UndecidedError
from ..padic.points import INFINITY_KEY, PointKeys, field_id, is_infinity


def _is_inexact(P):
    r"""
    Whether ``P`` is an inexact p-adic point (infinity and the exact zero are exact).
    """
    if is_infinity(P):
        return False
    parent = getattr(P, "parent", None)
    if parent is None or not isinstance(parent(), pAdicGeneric):
        return False
    return P.precision_absolute() != Infinity


def _cap(P, N):
    r"""
    The inexact point ``P`` at absolute precision ``N``. A point indistinguishable from zero at ``N`` is built from the
    exact zero (Sage's ``add_bigoh`` of an inexact zero to a negative precision crashes on ramified extensions).
    """
    if P.valuation() >= N:
        return P.parent()(0).add_bigoh(N)
    return P.add_bigoh(N)


class Divisors:
    r"""
    The group of divisors over the field ``base``. ``Div(data)`` with ``data``: 0 (the empty divisor, unless it is an
    element of ``base``), a point, a list of pairs ``(n, P)`` or a :class:`Divisor`. It also has the methods of a
    coefficient module that ``coh.chains`` uses (``zero``, ``coerce``, ``copy``, ``is_zero``, ``an_element``).
    """

    def __init__(self, base):
        self._base = base
        self._keys = {}

    def base(self):
        return self._base

    def base_ring(self):
        return self._base

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_keys"] = {}
        return d

    def __repr__(self):
        return "Group of divisors over " + repr(self._base)

    def _key(self, P):
        if is_infinity(P):
            return INFINITY_KEY
        parent = getattr(P, "parent", None)
        R = None if parent is None else parent()
        if R is None or not isinstance(R, pAdicGeneric):
            return ("exact", P)
        keys = self._keys.get(R)
        if keys is None:
            keys = self._keys[R] = PointKeys(R)
        A = P.precision_absolute()
        if A == Infinity:  # the exact zero: point_key cannot take it
            return (field_id(R), "exact-zero")
        return keys(P, A)

    def _normalize(self, pairs, target=Infinity, ghosts=()):
        r"""
        ``(data, points, precision, ghosts)`` of the formal sum of the pairs ``(n, P)``: the inexact points are capped to
        the minimum of their absolute precisions (those of the points ``ghosts``, which cancelled earlier, included, and
        ``target``) and merged by key. The returned ghosts are the inexact points that are not in the sum (any more).
        """
        pairs = [(n, P) for n, P in pairs if n != 0]
        ghosts = [P for P in ghosts if _is_inexact(P)]
        N = target
        for P in [P for _, P in pairs] + ghosts:
            if _is_inexact(P):
                N = min(N, P.precision_absolute())
        data, points, gone = {}, {}, {}
        for P in ghosts:
            if P.precision_absolute() > N:
                P = _cap(P, N)
            gone[self._key(P)] = P
        for n, P in pairs:
            if _is_inexact(P) and P.precision_absolute() > N:
                P = _cap(P, N)
            k = self._key(P)
            m = data.get(k, ZZ(0)) + n
            if m == 0:
                data.pop(k, None)
                points.pop(k, None)
                if _is_inexact(P):
                    gone[k] = P
            else:
                data[k] = m
                points[k] = P
        return data, points, N, {k: P for k, P in gone.items() if k not in data}

    def _make(self, data, points, prec, ghosts):
        D = Divisor.__new__(Divisor)
        D._parent = self
        D._data = data
        D._points = points
        D._prec = prec
        D._ghosts = ghosts
        return D

    def __call__(self, data):
        base = self._base
        if isinstance(data, Divisor):  # before the test ``== 0``, which an emptied divisor passes
            return self._make(dict(data._data), dict(data._points), data._prec, dict(data._ghosts))
        if data == 0 and (not hasattr(data, "parent") or data.parent() != base):
            return self.zero()
        if isinstance(data, list):
            return self._make(*self._normalize(data))
        P = base(data) if data != Infinity else data
        return self._make(*self._normalize([(ZZ(1), P)]))

    def zero(self):
        return self._make({}, {}, Infinity, {})

    def coerce(self, x):
        return x if isinstance(x, Divisor) else self(x)

    def copy(self, v):
        return v._copy()

    def is_zero(self, v):
        return v.is_zero()

    def an_element(self, degree=3):
        return self([(degree, self._base._an_element_())])


class Divisor:
    r"""
    A divisor (see the module documentation for the precision rule). Iteration gives ``(P, n)`` in the order in which
    the points appeared. Operations return new divisors; ``D[key] = P`` is the only mutation.
    """

    __slots__ = ("_parent", "_data", "_points", "_prec", "_ghosts")

    def __init__(self, parent, data):
        D = parent(data)
        self._parent, self._data, self._points, self._prec, self._ghosts = parent, D._data, D._points, D._prec, D._ghosts

    def parent(self):
        return self._parent

    def working_precision(self):
        r"""
        The common absolute precision of the inexact points, also of those that cancelled (``Infinity`` if there never
        was one).
        """
        return self._prec

    def _copy(self):
        return self._parent._make(dict(self._data), dict(self._points), self._prec, dict(self._ghosts))

    __copy__ = _copy

    def __deepcopy__(self, memo):
        return self._copy()

    def __getstate__(self):
        return (self._parent, self._data, self._points, self._prec, self._ghosts)

    def __setstate__(self, state):
        self._parent, self._data, self._points, self._prec, self._ghosts = state

    def capped(self, N):
        r"""
        This divisor at working precision ``min(N, working_precision())``.
        """
        if N >= self._prec:
            return self
        pairs = [(n, P) for P, n in self]
        return self._parent._make(*self._parent._normalize(pairs, N, self._ghosts.values()))

    def __iter__(self):
        return iter([(self._points[k], n) for k, n in self._data.items()])

    def __repr__(self):
        return "Divisor of degree %s" % self.degree()

    def value(self):
        if not self._data:
            return "0"
        return " + ".join("%s*(%s)" % (n, self._points[k]) for k, n in self._data.items())

    def degree(self):
        return sum(self._data.values(), ZZ(0))

    def size(self):
        r"""
        The sum of the absolute values of the multiplicities.
        """
        return sum((ZZ(n).abs() for n in self._data.values()), ZZ(0))

    def support(self):
        return [self._points[k] for k in self._data]

    def is_zero(self):
        return all(n == 0 for n in self._data.values())

    def gcd(self):
        return GCD([n for n in self._data.values()])

    def __getitem__(self, key):
        return self._points[key]

    def __setitem__(self, key, P):
        r"""
        Replace the representative of the point with key ``key`` by ``P`` (the same point at the working precision).
        """
        if key not in self._data:
            raise KeyError(key)
        if _is_inexact(P) and P.precision_absolute() > self._prec:
            P = _cap(P, self._prec)
        if self._parent._key(P) != key:
            raise ValueError("not the same point: %s" % (P,))
        self._points[key] = P

    # ---- comparison ----

    def _common(self, other):
        N = min(self._prec, other._prec)
        return self.capped(N), other.capped(N)

    def __eq__(self, other):
        if not isinstance(other, Divisor):
            base = self._parent.base()
            if isinstance(other, (int, Integer)) and other == 0:
                return self.is_zero()
            if not (other is Infinity or (hasattr(other, "parent") and other.parent() == base)):
                return NotImplemented
            other = self._parent(other)
        a, b = self._common(other)
        return a._data == b._data

    def __hash__(self):
        exact = frozenset((k, n) for k, n in self._data.items() if not _is_inexact(self._points[k]))
        return hash((self.degree(), exact))

    def intersects(self, right):
        a, b = self._common(right)
        return any(k in b._data for k in a._data)

    # ---- arithmetic ----

    def _combine(self, other, sign):
        acc = _Accumulator(self)
        acc.add(sign, other)
        return acc.divisor()

    def __add__(self, other):
        if isinstance(other, (int, Integer)) and other == 0:
            return self._copy()
        if not isinstance(other, Divisor):
            return NotImplemented
        return self._combine(other, 1)

    __radd__ = __add__

    def __sub__(self, other):
        if isinstance(other, (int, Integer)) and other == 0:
            return self._copy()
        if not isinstance(other, Divisor):
            return NotImplemented
        return self._combine(other, -1)

    def __neg__(self):
        return self.scale_by(-1)

    def scale_by(self, a):
        if a == 0:
            return self._parent.zero()
        data = {k: ZZ(a * n) for k, n in self._data.items()}
        return self._parent._make(data, dict(self._points), self._prec, dict(self._ghosts))

    def __mul__(self, a):
        if not isinstance(a, (int, Integer)):
            return NotImplemented
        return self.scale_by(a)

    __rmul__ = __mul__

    # ---- maps ----

    def apply_map(self, f):
        new_data = [(n, f(P)) for P, n in self]
        parent = Divisors(new_data[0][1].parent())
        return parent._make(*parent._normalize(new_data, ghosts=[f(P) for P in self._ghosts.values()]))

    def restrict(self, condition):
        pairs = [(n, P) for P, n in self if condition(P)]
        ghosts = [P for P in self._ghosts.values() if condition(P)]
        return self._parent._make(*self._parent._normalize(pairs, self._prec, ghosts))

    def act(self, g):
        r"""
        The image under the Moebius transformation of the 2x2 matrix ``g``. A point sent to an exact zero denominator
        goes to infinity; if the denominator is an inexact zero the image is not known (it may be any point of large
        absolute value) and :class:`~darmonpoints.core.errors.PrecisionError` is raised (old ``left_act_by_matrix``:
        infinity). The same holds for the discs of the cancelled points.

        EXAMPLES::

            sage: from darmonpoints.coh.divisors import Divisors
            sage: K = Qp(5, 20); Div = Divisors(K)
            sage: Div(7 + O(K(5)^3)).act(matrix(ZZ, [[1, 0], [1, -7]]))
            Traceback (most recent call last):
            ...
            PrecisionError: the point ... is not known to be or not to be sent to infinity
        """
        K = self._parent.base()
        a, b, c, d = g.list()

        def check(den, P):
            if _is_inexact(den) and den.is_zero():
                raise UndecidedError("the point %s is not known to be or not to be sent to infinity" % (P,))

        def image(P):
            nonlocal a, b, c, d
            if is_infinity(P):
                check(c, P)
                try:
                    return a / c
                except (PrecisionError, ZeroDivisionError):
                    return Infinity
            try:
                num = a * P + b
            except TypeError:
                a, b, c, d = K(a), K(b), K(c), K(d)
                num = a * P + b
            den = c * P + d
            check(den, P)
            try:
                return num / den
            except (PrecisionError, ZeroDivisionError):
                return Infinity

        images = [(n, image(P)) for P, n in self]
        ghosts = [image(P) for P in self._ghosts.values()]
        target = Infinity if images or ghosts else self._prec
        return self._parent._make(*self._parent._normalize(images, target, ghosts))

    # ---- pairing ----

    def _rational_function(self):
        return lambda z: prod(((z - P) ** n for P, n in self), z.parent()(1))

    def pair_with(self, D, multiplicative=False):
        r"""
        ``prod_{Q in D} f(Q)^{n_Q}`` with ``f = prod (z - P)^{n_P}`` of this divisor; ``D`` must have degree zero.
        Returns its logarithm unless ``multiplicative``.

        Each difference ``Q - P`` has the smaller of the two precisions, so the evaluation is at the common precision.
        The points of the two divisors are NOT capped and merged first: points of ``D`` that agree to the precision of
        this divisor would cancel and the product would claim more digits than it has.
        """
        if D.degree() != 0:
            raise AssertionError("the divisor paired with must have degree zero")
        rat = self._rational_function()
        ans = prod((rat(P) ** n for P, n in D), self._parent.base()(1))
        if multiplicative:
            return ans
        return ans.log(0)

    def as_list_of_differences(self):
        if self.degree() != 0:
            raise ValueError("The degree of the divisor should be zero")
        ans = []
        newdata = dict(self._data)
        while len(newdata) > 0:
            P = next(P for P, n in newdata.items() if n > 0)
            Q = next(Q for Q, n in newdata.items() if n < 0)
            newdata[P] -= 1
            if newdata[P] == 0:
                del newdata[P]
            newdata[Q] += 1
            if newdata[Q] == 0:
                del newdata[Q]
            ans.append((self._points[P], self._points[Q]))
        return ans


class _Accumulator:
    r"""
    A private mutable sum of divisors: ``add(sign, D)`` has the effect of ``acc = acc + sign * D`` without copying
    ``acc`` when ``D`` is not less precise than it.
    """

    def __init__(self, D):
        self._parent = D._parent
        self._set(D)

    def _set(self, D):
        self.data = dict(D._data)
        self.points = dict(D._points)
        self.prec = D._prec
        self.ghosts = dict(D._ghosts)

    def divisor(self):
        return self._parent._make(self.data, self.points, self.prec, self.ghosts)

    def add(self, sign, D):
        N = min(self.prec, D._prec)
        if N < self.prec:
            self._set(self.divisor().capped(N))
        D = D.capped(N)
        data, points, ghosts = self.data, self.points, self.ghosts
        for k, P in D._ghosts.items():
            if k not in data:
                ghosts[k] = P
        for k, n in D._data.items():
            m = data.get(k, ZZ(0)) + sign * n
            if m == 0:
                data.pop(k, None)
                points.pop(k, None)
                if _is_inexact(D._points[k]):
                    ghosts[k] = D._points[k]
            else:
                data[k] = m
                points[k] = D._points[k]
                ghosts.pop(k, None)
