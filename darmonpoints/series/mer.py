r"""
The Mittag-Leffler kinds of the series layer: ``"mer"`` (principal units `F`), ``"log"`` (`\log F`) and ``"dlog"``
(`(\log F)'`, weight 2); the old ``meromorphic.MeromorphicFunctions(Element)`` and ``theta_additive.LogSeries``
(MAP I.18; WP 3b part ii).

**Element semantics** (WP prompt B2). An element of one of these kinds is a
:class:`~darmonpoints.padic.truncated.TruncatedSeries` of `t`-adic length ``prec`` (one certified absolute precision
per coefficient) **plus a tail bound** for the coefficients of index `\ge` ``prec`` of the true series:

- a :class:`TailBound` `(c, s, L)`: `v(f_m) \ge c + s m - L \lfloor \log_p m \rfloor` for every `m \ge` ``prec``
  (valuations in units of the uniformizer of `K`; `c = +\infty` means that the tail is zero);
- ``None``: unknown (anything that needs the tail raises :class:`~darmonpoints.core.errors.PrecisionError`);
- the element is an **exact polynomial** (``exact_poly=True``; its tail is reported as ``+Infinity``): the old
  semantics, in which the truncated polynomial is the object; the action composes the polynomial and truncates the
  result at ``prec`` again, as the old ``left_act_by_matrix`` does. :class:`IntegerBackend` and bit-for-bit
  comparisons with the old code use it.

Defaults (when no tail is given): ``"mer"`` `v(F_m) \ge m` (``TailBound(0, 1)``, principal units of Mittag-Leffler
type: ``ml_integrality_check``), ``"log"`` `v(\ell_m) \ge m - e \lfloor \log_p m \rfloor` (``TailBound(0, 1, e)``;
proof: `F(t) = H(\pi t)` with `H \in 1 + u O_K[[u]]`, and the coefficient of `u^m` in
`\log H = \sum_k (-1)^{k+1} (H - 1)^k / k` has valuation `\ge -e \max_{k \le m} v_p(k)`), ``"dlog"``
`v(D_m) = v((m + 1)\ell_{m+1}) \ge (m + 1) - e\lfloor\log_p(m+1)\rfloor \ge (1 - e) + m - e\lfloor\log_p m\rfloor`
(``TailBound(1 - e, 1, e)``). The series of a divisor (:func:`from_divisor`, :func:`log_series_of_divisor`) gets
the bound proved from its points: `v(F_m) \ge r m`, `v(\ell_m) \ge r m - e v_p(m)`, `r` the smallest valuation of
the `x_Q`.

**Representation.** ``"mer"``: the series `H = F - 1` (constant term a structural zero), so that the constant term
`1` of `F` is exact; ``"log"``: `L` (constant term a structural zero); ``"dlog"``: `D`.

**Action** (:func:`act_series`). A 2x2 matrix acts on the left, `(gF)(x) = F(g^{-1} x)`: in charts `P_0 \to P_1`
the series is composed with `z = (at + b)/(ct + d)`, `(a, b, c, d) = P_0 \operatorname{adj}(P_1 g)` (the old
``get_action_data``), through the matrix `A` of :func:`action_data` (row `i` = the coefficients of `z^i`; weight 2:
of `z^i z'`): coefficient `j` of the result is `\sum_i f_i A_{ij}`, `i` over the known coefficients AND the tail;
``"mer"`` then divides by the constant term, ``"log"`` sets it to 0.

*Row bound* (used for the tail). Write `z = \beta + \delta t / (1 + \gamma t)` with `\beta = b/d`, `\gamma = c/d`,
`\delta = (ad - bc)/d^2`. Then `z^i = \sum_k \binom{i}{k} \beta^{i-k} \delta^k t^k (1 + \gamma t)^{-k}` and
`[t^m](1 + \gamma t)^{-k} = (-\gamma)^m \binom{k + m - 1}{m}`, so

.. MATH::

    v(A_{ij}) \ge \min_{0 \le k \le \min(i, j)} \big( (i - k) v(\beta) + k v(\delta) + (j - k) v(\gamma) \big)

(weight 2: plus `v(\delta)`, since `z' = \delta (1 + \gamma t)^{-2}`). For `j <` ``prec`` the tail contributes
`\ge \min_k (k v(\delta) + (j - k) v(\gamma) - k v(\beta)) + \min_{i \ge prec}(\mathrm{tail}(i) + i v(\beta))`
(nothing if `\beta = 0` exactly); if this minimum does not exist (the series does not converge: slope of the tail
plus `v(\beta)` not positive) the action raises ``PrecisionError``: there is no certified answer, never a guess.
The valuations are lower bounds valid for every lift of the entries.

*Tail of the result.* If `v(\beta), v(\delta), v(\gamma) \ge 0` and the input tail has `s \ge \max(L, 0)`, the
result has the tail `(c', \min(s, v(\gamma)), L)` with `c' = \min(c, T - s' \cdot prec + L\lfloor\log_p prec\rfloor)`,
`T = \min_{i < prec, k \le i} (v(f_i) + (i - k) v(\beta) + k v(\delta) + (prec - k) v(\gamma))` (proof in the
docstring of :func:`act_series`); otherwise the result tail is unknown (``None``). ``"mer"``: minus `v` of the
constant term.

**Precision guarantee.** Every coefficient, matrix entry and value returned is congruent, modulo the uniformizer to
its stated absolute precision, to the exact result for every lift of the inputs (coefficients, matrix entries,
points) and every true series compatible with the tail bound (the bookkeeping of
:mod:`~darmonpoints.padic.truncated`). An inexact zero is never an exact zero.

No module-level mutable state; no function takes a timeout; inputs are never modified.

EXAMPLES::

    sage: from darmonpoints.series.module import SeriesModule
    sage: K = Qp(5, 12); M = SeriesModule(K, 5, 6, "mer")
    sage: F = M.from_divisor([(K(1)/5, 1), (K(2)/25, -1)]); F.tail
    TailBound(0, 1, 0)
    sage: G = F.act(matrix(ZZ, 2, 2, [1, 2, 5, 3])); G.precisions()
    [+Infinity, 6, 6, 6, 6, 6]
    sage: (F + F).equal_to_precision(F.power(2)) is not None     # the module law of "mer" is the product
    True
"""
from sage.matrix.constructor import Matrix
from sage.rings.infinity import Infinity
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.rational_field import QQ
from sage.structure.element import Matrix as _SageMatrix

from darmonpoints.core.errors import PrecisionError
from darmonpoints.padic.truncated import TruncatedSeries, _dot, _fix, _scale, _val

__all__ = [
    "TailBound",
    "ActionData",
    "action_data",
    "act_series",
    "from_divisor",
    "log_series_of_divisor",
    "ml_integrality_check",
    "is_ml_integral",
    "dlog_coefficients",
    "derivative_coefficients",
    "IntegerBackend",
    "IntegerBackendPrecisionError",
]


# -- valuations with infinity ----------------------------------------------------------------------------------------


def _lin(n, v):
    # n * v with 0 * Infinity = 0 (n a non-negative integer, v an integer or +Infinity)
    return 0 if n == 0 else n * v


def _floor_log(m, p):
    # the largest k with p^k <= m (m >= 1)
    k, q = 0, p
    while q <= m:
        k += 1
        q *= p
    return k


def _e(K):
    try:
        return int(K.absolute_e())
    except AttributeError:
        return 1


class TailBound:
    r"""
    A lower bound `v(f_m) \ge c + s m - L \lambda(m)` for the valuations (units of the uniformizer) of the
    coefficients `f_m`, `m \ge` ``prec``, of the true series behind a truncated one (WP prompt B2), with
    `\lambda(m) = \lfloor \log_p m \rfloor` (default) or `\lambda(m) = v_p(m)` (``vp=True``, sharper: the
    logarithm of the series of a divisor). ``c`` may be ``+Infinity`` (the tail is zero); ``s`` and ``L \ge 0`` are
    integers. Immutable, compared and hashed by value, picklable.

    EXAMPLES::

        sage: from darmonpoints.series.mer import TailBound
        sage: T = TailBound(0, 1, 1); [T.at(m, 3) for m in (1, 3, 9, 10)]
        [1, 2, 7, 8]
        sage: T.min_from(4, 0, 3), TailBound(0, 1).min_from(4, -1, 3)
        Traceback (most recent call last):
        ...
        PrecisionError: the tail bound TailBound(0, 1, 0) with weight -1 does not give a convergent series
        sage: TailBound(5, 2) == loads(dumps(TailBound(5, 2))), TailBound(Infinity, 3)
        (True, TailBound(+Infinity, 0, 0))
    """

    __slots__ = ("_c", "_s", "_L", "_vp")

    def __init__(self, c, s=0, L=0, vp=False):
        if c == Infinity:
            c, s, L, vp = Infinity, ZZ(0), ZZ(0), False
        else:
            c = ZZ(c)
        s, L = ZZ(s), ZZ(L)
        if L < 0:
            raise ValueError("L must be non-negative")
        if L == 0:
            vp = False
        object.__setattr__(self, "_c", c)
        object.__setattr__(self, "_s", s)
        object.__setattr__(self, "_L", L)
        object.__setattr__(self, "_vp", bool(vp))

    def __setattr__(self, name, value):
        raise AttributeError("TailBound is immutable")

    @property
    def c(self):
        r"""
        The constant `c`.

        EXAMPLES::

            sage: from darmonpoints.series.mer import TailBound
            sage: TailBound(-2, 1).c
            -2
        """
        return self._c

    @property
    def s(self):
        r"""
        The slope `s`.

        EXAMPLES::

            sage: from darmonpoints.series.mer import TailBound
            sage: TailBound(-2, 3).s
            3
        """
        return self._s

    @property
    def vp(self):
        r"""
        Whether the logarithmic loss is `L v_p(m)` (else `L \lfloor\log_p m\rfloor`).

        EXAMPLES::

            sage: from darmonpoints.series.mer import TailBound
            sage: TailBound(0, 1, 1, vp=True).vp, TailBound(0, 1, 0, vp=True).vp
            (True, False)
        """
        return self._vp

    def floor_mode(self):
        r"""
        The same bound with `\lambda = \lfloor\log_p\rfloor` (weaker, since `v_p(m) \le \lfloor\log_p m\rfloor`).

        EXAMPLES::

            sage: from darmonpoints.series.mer import TailBound
            sage: TailBound(0, 1, 1, vp=True).floor_mode()
            TailBound(0, 1, 1)
        """
        if not self._vp:
            return self
        return TailBound(self._c, self._s, self._L)

    def _lam(self, m, p):
        if m < 1:
            return 0
        return ZZ(m).valuation(p) if self._vp else _floor_log(m, p)

    @property
    def L(self):
        r"""
        The logarithmic loss `L`.

        EXAMPLES::

            sage: from darmonpoints.series.mer import TailBound
            sage: TailBound(0, 1, 2).L
            2
        """
        return self._L

    def is_zero_tail(self):
        r"""
        Whether the bound says that the tail is zero (`c = +\infty`).

        EXAMPLES::

            sage: from darmonpoints.series.mer import TailBound
            sage: TailBound(Infinity).is_zero_tail(), TailBound(0, 1).is_zero_tail()
            (True, False)
        """
        return self._c == Infinity

    def at(self, m, p):
        r"""
        The bound for the coefficient of index ``m \ge 1``.

        EXAMPLES::

            sage: from darmonpoints.series.mer import TailBound
            sage: TailBound(1, 2, 1).at(5, 5)
            10
        """
        if self._c == Infinity:
            return Infinity
        return self._c + self._s * m - self._L * self._lam(m, p)

    def min_from(self, n, w, p):
        r"""
        `\min_{i \ge n} (\mathrm{bound}(i) + w i)` (``n \ge 0``, `\lfloor\log_p 0\rfloor` read as 0;
        ``+Infinity`` for a zero tail). ``PrecisionError``
        if `s + w \le 0` (the terms do not tend to infinity: no convergent series, nothing certified). The minimum
        is attained at `i = n` or at a power of `p` above `n` (between powers the function increases).

        EXAMPLES::

            sage: from darmonpoints.series.mer import TailBound
            sage: TailBound(0, 1, 1).min_from(2, 0, 2), TailBound(0, 1, 3).min_from(2, 0, 2)
            (1, -2)
        """
        if self._c == Infinity:
            return Infinity
        n = max(ZZ(n), 0)
        sw = self._s + w
        if sw <= 0:
            raise PrecisionError("the tail bound %r with weight %s does not give a convergent series" % (self, w))
        f = lambda i: self._c + sw * i - self._L * self._lam(i, p)  # noqa: E731
        best = f(n)
        if self._L > 0:
            # floor mode: the minimum is at n or at a power of p above n; vp mode: at n or at the smallest multiple
            # of p^k that is >= n, for some k (between these points the function increases)
            k = 1 if self._vp else _floor_log(n, p) + 1
            prev = None
            for _ in range(200):
                q = ZZ(p) ** k
                i = ((n + q - 1) // q) * q if self._vp else q
                val = f(max(i, q))
                if val < best:
                    best = val
                if q > n and prev is not None and val > prev:
                    break
                prev = val
                k += 1
        return best

    def shift(self, k):
        r"""
        The bound plus ``k`` (for a series multiplied by a scalar of valuation ``k``).

        EXAMPLES::

            sage: from darmonpoints.series.mer import TailBound
            sage: TailBound(1, 2).shift(-3)
            TailBound(-2, 2, 0)
        """
        if self._c == Infinity:
            return self
        return TailBound(self._c + k, self._s, self._L, self._vp)

    def meet(self, other):
        r"""
        A bound valid for both (the tail of a sum): `(\min c, \min s, \max L)`, a zero tail being neutral.

        EXAMPLES::

            sage: from darmonpoints.series.mer import TailBound
            sage: TailBound(0, 2).meet(TailBound(1, 1, 1)), TailBound(Infinity).meet(TailBound(3, 1))
            (TailBound(0, 1, 1), TailBound(3, 1, 0))
        """
        if self._c == Infinity:
            return other
        if other._c == Infinity:
            return self
        vp = self._vp and other._vp
        return TailBound(min(self._c, other._c), min(self._s, other._s), max(self._L, other._L), vp)

    def __eq__(self, other):
        return isinstance(other, TailBound) and (self._c, self._s, self._L, self._vp) == (other._c, other._s,
                                                                                            other._L, other._vp)

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(("TailBound", self._c, self._s, self._L, self._vp))

    def __reduce__(self):
        return (TailBound, (self._c, self._s, self._L, self._vp))

    def __repr__(self):
        if self._vp:
            return "TailBound(%s, %s, %s, vp=True)" % (self._c, self._s, self._L)
        return "TailBound(%s, %s, %s)" % (self._c, self._s, self._L)


def _meet_tails(t1, t2):
    # None (unknown) absorbs
    if t1 is None or t2 is None:
        return None
    return t1.meet(t2)


def default_tail(kind, K):
    r"""
    The default tail bound of an element of ``kind`` over ``K`` (module documentation): ``"mer"`` `(0, 1, 0)`,
    ``"log"`` `(0, 1, e)`, ``"dlog"`` `(1 - e, 1, e)`.

    EXAMPLES::

        sage: from darmonpoints.series.mer import default_tail
        sage: default_tail("mer", Qp(3, 5)), default_tail("dlog", Qp(3, 5))
        (TailBound(0, 1, 0), TailBound(0, 1, 1))
    """
    e = _e(K)
    if kind == "mer":
        return TailBound(0, 1, 0)
    if kind == "log":
        return TailBound(0, 1, e)
    if kind == "dlog":
        return TailBound(1 - e, 1, e)
    raise ValueError("no tail for the kind %r" % (kind,))


# -- certified scalars -----------------------------------------------------------------------------------------------


def _to_field(x, K):
    r"""
    ``x`` as an element of ``K`` with its precision (integers and rationals exact; lattice-precision rings refused;
    fixed-modulus and floating-point `\QQ_p` elements made precision tracking first).
    """
    try:
        P = x.parent()
    except AttributeError:
        return K(x)
    _reject_lattice(P)
    if P is ZZ or P is QQ:
        return K(x)
    try:
        fm, fp = P.is_fixed_mod(), P.is_floating_point()
    except AttributeError:
        return K(x)
    if fm:
        cap = ZZ(P.precision_cap())
        return K(x.lift()).add_bigoh(cap)
    if fp and not x.is_zero():
        return K(x).add_bigoh(x.precision_absolute())
    return K(x)


def _reject_lattice(P):
    try:
        t = P._prec_type()
    except AttributeError:
        return
    if t in ("lattice-cap", "lattice-float"):
        raise TypeError("lattice-precision rings (ZpLC, ZpLF) are not supported: convert to a capped-relative ring")


def _pair(x):
    # (representative, precision) of an element of K; (0, Infinity) for an exact zero
    A = x.precision_absolute()
    if A == Infinity:
        return x, Infinity
    return _fix(x, A)


def _vlow(rep, A):
    # a lower bound for the valuation of every lift of (rep, A): Infinity for an exact zero
    if A == Infinity:
        return Infinity if rep.is_zero() else int(rep.valuation())
    return _val(rep, A)


def _sum_products(K, const, terms):
    r"""
    ``const + sum x y`` for ``const`` a pair (rep, A) or ``None`` and ``terms`` a list of ``(x, X, vx, y, Y, vy)``
    (structural zeros skipped); returns ``(rep, A)`` certified.
    """
    s, bound = _dot(K, terms)
    if const is None:
        return s, bound
    c, C = const
    if C == Infinity and c.is_zero():
        return s, bound
    if bound == Infinity:
        return _fix(c, C) if C != Infinity else (c, Infinity)
    return _fix(c + s, min(C, bound))


def _triple(pair):
    rep, A = pair
    return (rep, A, _vlow(rep, A) if A != Infinity else Infinity)


# -- the action matrix -----------------------------------------------------------------------------------------------


class ActionData:
    r"""
    The certified matrix of the action on series of ``prec`` coefficients of the Moebius map
    `z = (at + b)/(ct + d)` (:func:`action_data`): row `i` holds the coefficients of `z^i` (weight 0; row 0 is the
    exact `1`) or of `z^i z'` (weight 2), each with a certified absolute precision, together with lower bounds for
    `v(\beta), v(\delta), v(\gamma)` (module documentation) that bound the rows beyond ``prec``. Immutable,
    compared by value (entries and precisions), picklable.

    EXAMPLES::

        sage: from darmonpoints.series.mer import action_data
        sage: from darmonpoints.series.module import SeriesModule
        sage: M = SeriesModule(Qp(5, 10), 5, 3, "mer"); A = action_data(M, matrix(ZZ, 2, 2, [1, 0, 5, 1]))
        sage: A.matrix()
        [1 + O(5^10)           0           0]
        [          0 1 + O(5^10) 5 + O(5^11)]
        [          0           0 1 + O(5^10)]
        sage: A.abcd, A.branch, A.valuation_bounds()
        ((1 + O(5^10),
          0,
          4*5 + 4*5^2 + 4*5^3 + 4*5^4 + 4*5^5 + 4*5^6 + 4*5^7 + 4*5^8 + 4*5^9 + 4*5^10 + O(5^11),
          1 + O(5^10)),
         'moebius',
         (+Infinity, 0, 1))
        sage: A == loads(dumps(A))
        True
    """

    __slots__ = ("_K", "_p", "_prec", "_weight", "_abcd", "_rows", "_vb", "_vd", "_vg", "_branch")

    @classmethod
    def _make(cls, K, prec, weight, abcd, rows, vb, vd, vg, branch):
        x = cls.__new__(cls)
        for name, val in (("_K", K), ("_p", ZZ(K.prime())), ("_prec", prec), ("_weight", weight), ("_abcd", abcd),
                          ("_rows", rows), ("_vb", vb), ("_vd", vd), ("_vg", vg), ("_branch", branch)):
            object.__setattr__(x, name, val)
        return x

    def __setattr__(self, name, value):
        raise AttributeError("ActionData is immutable")

    @property
    def abcd(self):
        r"""
        The entries `(a, b, c, d)` of the Moebius map `z = (at + b)/(ct + d)`.

        EXAMPLES::

            sage: from darmonpoints.series.mer import action_data
            sage: from darmonpoints.series.module import SeriesModule
            sage: action_data(SeriesModule(Qp(3, 5), 3, 2, "log"), matrix(ZZ, 2, 2, [2, 1, 3, 1])).abcd
            (1 + O(3^5),
             2 + 2*3 + 2*3^2 + 2*3^3 + 2*3^4 + O(3^5),
             2*3 + 2*3^2 + 2*3^3 + 2*3^4 + 2*3^5 + O(3^6),
             2 + O(3^5))
        """
        return self._abcd

    @property
    def branch(self):
        r"""
        ``"moebius"`` (the recurrence of the old ``_action_matrix_moebius``, used when `c/d` is integral) or
        ``"series"`` (power series products).

        EXAMPLES::

            sage: from darmonpoints.series.mer import action_data
            sage: from darmonpoints.series.module import SeriesModule
            sage: M = SeriesModule(Qp(3, 5), 3, 2, "log")
            sage: action_data(M, matrix(ZZ, 2, 2, [3, 0, 1, 1])).branch
            'series'
        """
        return self._branch

    @property
    def weight(self):
        r"""
        0 (rows `z^i`) or 2 (rows `z^i z'`).

        EXAMPLES::

            sage: from darmonpoints.series.mer import action_data
            sage: from darmonpoints.series.module import SeriesModule
            sage: action_data(SeriesModule(Qp(3, 5), 3, 2, "dlog"), matrix(ZZ, 2, 2, [1, 0, 3, 1])).weight
            2
        """
        return self._weight

    @property
    def prec(self):
        r"""
        The number of rows and columns.

        EXAMPLES::

            sage: from darmonpoints.series.mer import action_data
            sage: from darmonpoints.series.module import SeriesModule
            sage: action_data(SeriesModule(Qp(3, 5), 3, 4, "mer"), identity_matrix(ZZ, 2)).prec
            4
        """
        return self._prec

    def valuation_bounds(self):
        r"""
        Lower bounds ``(v(beta), v(delta), v(gamma))`` valid for every lift (``+Infinity`` for an exact zero).

        EXAMPLES::

            sage: from darmonpoints.series.mer import action_data
            sage: from darmonpoints.series.module import SeriesModule
            sage: action_data(SeriesModule(Qp(3, 5), 3, 2, "mer"), matrix(ZZ, 2, 2, [1, 3, 9, 1])).valuation_bounds()
            (1, 0, 2)
        """
        return (self._vb, self._vd, self._vg)

    def _row(self, i):
        # list of (rep, A) of row i; row 0 of weight 0 is the exact 1 (returned as None)
        return self._rows[i]

    def entry(self, i, j):
        r"""
        The entry `(i, j)` as an element of `K` with its certified precision (row 0 of weight 0: ``K(1)`` and 0).

        EXAMPLES::

            sage: from darmonpoints.series.mer import action_data
            sage: from darmonpoints.series.module import SeriesModule
            sage: action_data(SeriesModule(Qp(3, 5), 3, 2, "mer"), matrix(ZZ, 2, 2, [1, 3, 0, 1])).entry(1, 0)
            2*3 + 2*3^2 + 2*3^3 + 2*3^4 + 2*3^5 + O(3^6)
        """
        K = self._K
        row = self._rows[i]
        if row is None:
            return K(1) if j == 0 else K(0)
        rep, A = row[j]
        return rep if A == Infinity else rep.add_bigoh(A)

    def precisions(self):
        r"""
        The matrix of certified precisions (``+Infinity`` for structural zeros and the exact entries of row 0).

        EXAMPLES::

            sage: from darmonpoints.series.mer import action_data
            sage: from darmonpoints.series.module import SeriesModule
            sage: action_data(SeriesModule(Qp(3, 5), 3, 2, "mer"), identity_matrix(ZZ, 2)).precisions()
            [[+Infinity, +Infinity], [+Infinity, 5]]
        """
        out = []
        for row in self._rows:
            if row is None:
                out.append([Infinity] * self._prec)
            else:
                out.append([A for _, A in row])
        return out

    def matrix(self):
        r"""
        The matrix over `K` (rows = coefficients of `z^i`, the layout of the old ``compute_action_data``), each entry
        with its certified precision; immutable.

        EXAMPLES::

            sage: from darmonpoints.series.mer import action_data
            sage: from darmonpoints.series.module import SeriesModule
            sage: action_data(SeriesModule(Qp(3, 5), 3, 2, "mer"), identity_matrix(ZZ, 2)).matrix().is_immutable()
            True
        """
        n = self._prec
        m = Matrix(self._K, n, n, [self.entry(i, j) for i in range(n) for j in range(n)])
        m.set_immutable()
        return m

    def row_bound(self, i, j):
        r"""
        A lower bound for `v(A_{ij})` of the true (infinite) matrix, any `i, j \ge 0` (module documentation).

        EXAMPLES::

            sage: from darmonpoints.series.mer import action_data
            sage: from darmonpoints.series.module import SeriesModule
            sage: A = action_data(SeriesModule(Qp(3, 5), 3, 2, "mer"), matrix(ZZ, 2, 2, [1, 3, 9, 1]))
            sage: A.row_bound(10, 0), A.row_bound(10, 1)
            (10, 9)
        """
        vb, vd, vg = self._vb, self._vd, self._vg
        best = Infinity
        for k in range(min(i, j) + 1):
            val = _lin(i - k, vb) + _lin(k, vd) + _lin(j - k, vg)
            if val < best:
                best = val
        if self._weight == 2:
            best = best + vd if best != Infinity else best
        return best

    def tail_contribution(self, tail, j):
        r"""
        A lower bound for the valuation of `\sum_{i \ge prec} f_i A_{ij}` when the coefficients `f_i`,
        `i \ge prec`, satisfy ``tail`` (a :class:`TailBound`, or ``None`` = unknown). ``+Infinity`` if `\beta = 0`
        exactly (the rows beyond ``prec`` vanish in the columns `j < prec`); ``PrecisionError`` if the sum is not
        certified (unknown tail, or a divergent bound).

        EXAMPLES::

            sage: from darmonpoints.series.mer import action_data, TailBound
            sage: from darmonpoints.series.module import SeriesModule
            sage: A = action_data(SeriesModule(Qp(3, 5), 3, 2, "mer"), matrix(ZZ, 2, 2, [1, 3, 9, 1]))
            sage: A.tail_contribution(TailBound(0, 1), 0), A.tail_contribution(TailBound(0, 1), 1)
            (4, 3)
        """
        vb, vd, vg = self._vb, self._vd, self._vg
        if vb == Infinity:
            return Infinity
        if tail is None:
            raise PrecisionError("the tail of the series is unknown: the action is not determined")
        if tail.is_zero_tail():
            return Infinity
        M = tail.min_from(self._prec, vb, self._p)
        best = Infinity
        for k in range(j + 1):
            val = _lin(k, vd) + _lin(j - k, vg)
            if val == Infinity:
                continue
            val = val - k * vb
            if val < best:
                best = val
        if best == Infinity:
            return Infinity
        best = best + M
        if self._weight == 2:
            best = best + vd if vd != Infinity else Infinity
        return best

    def __eq__(self, other):
        if not isinstance(other, ActionData):
            return False
        if not (self._K is other._K or self._K == other._K):
            return False
        if (self._prec, self._weight, self._abcd) != (other._prec, other._weight, other._abcd):
            return False
        if self.precisions() != other.precisions():
            return False
        return all(self.entry(i, j) == other.entry(i, j) for i in range(self._prec) for j in range(self._prec))

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(("ActionData", self._prec, self._weight))

    def __reduce__(self):
        return (ActionData._make, (self._K, self._prec, self._weight, self._abcd, self._rows, self._vb, self._vd,
                                   self._vg, self._branch))

    def __repr__(self):
        return "ActionData(%s x %s, weight %s, abcd %s, %s)" % (self._prec, self._prec, self._weight, self._abcd,
                                                              self._branch)


def moebius_entries(M, c0, c1, K):
    r"""
    ``(a, b, c, d) = P_0 \operatorname{adj}(P_1 M)`` over ``K`` (the old ``get_action_data(M, P_0, P_1)``): the
    Moebius map by which a series of the chart ``c0`` acted on by ``M`` is composed, expressed in the chart ``c1``.
    ``M`` is not modified.

    EXAMPLES::

        sage: from darmonpoints.series.mer import moebius_entries
        sage: from darmonpoints.series.charts import standard_charts
        sage: ch = standard_charts(None, 5); K = Qp(5, 6)
        sage: moebius_entries(matrix(ZZ, 2, 2, [1, 2, 5, 3]), ch["e0"], ch["ebar"], K)
        (2*5 + O(5^7),
         2 + 4*5 + 4*5^2 + 4*5^3 + 4*5^4 + 4*5^5 + O(5^6),
         4*5 + 4*5^2 + 4*5^3 + 4*5^4 + 4*5^5 + 4*5^6 + O(5^7),
         5 + O(5^7))
    """
    if not isinstance(M, _SageMatrix) or M.nrows() != 2 or M.ncols() != 2:
        raise TypeError("a 2x2 matrix is needed, not %r" % (M,))
    g = Matrix(K, 2, 2, [_to_field(x, K) for x in M.list()])
    P0 = Matrix(K, 2, 2, [_to_field(x, K) for x in c0.matrix.list()])
    P1 = Matrix(K, 2, 2, [_to_field(x, K) for x in c1.matrix.list()])
    h = P1 * g
    a, b, c, d = h.list()
    adj = Matrix(K, 2, 2, [d, -b, -c, a])
    return tuple((P0 * adj).list())


def action_data(module, g, from_chart=None, to_chart=None, prec=None, cache=True, weight=None, branch=None):
    r"""
    The :class:`ActionData` of the matrix ``g`` (2x2 over `K`, `\ZZ` or `\QQ`, or a group element mapped by the
    module's ``embed``) acting from the chart ``from_chart`` to the chart ``to_chart`` (default: the module's chart)
    on series of ``prec`` (default: the module's) coefficients of the module's field (the old
    ``compute_action_data``/``get_action_data``, with certified precision instead of ``add_bigoh(prec + 1)``).
    ``weight`` defaults to the module's (2 for ``"dlog"``). ``branch``: ``None`` = the recurrence of the old
    ``_action_matrix_moebius`` when `c/d` is integral, power series products otherwise; ``"moebius"`` or
    ``"series"`` force one (both are certified; tests compare them). Cached in ``module.cache`` (key: kind, field,
    `p`, ``prec``, charts, the entries of ``g`` with their precisions, weight, branch) unless ``cache`` is false.

    Raises ``ValueError`` if `d` is an exact zero (`z` has a pole at `t = 0`; the old code raised
    ``AttributeError`` there), ``PrecisionError`` if `d` is zero to its precision.

    EXAMPLES::

        sage: from darmonpoints.series.mer import action_data
        sage: from darmonpoints.series.module import SeriesModule
        sage: M = SeriesModule(Qp(5, 8), 5, 3, "mer"); g = matrix(ZZ, 2, 2, [2, 3, 5, 7])
        sage: A = action_data(M, g); A is action_data(M, g), A == action_data(M, g, cache=False)
        (True, True)
        sage: A == action_data(M, g, branch="series")
        True
        sage: action_data(M, matrix(ZZ, 2, 2, [0, 1, 5, 3]))
        Traceback (most recent call last):
        ...
        ValueError: the lower right entry of the Moebius map is zero: the composed series has a pole at t = 0
    """
    from darmonpoints.series.module import CacheKeys

    if module.kind == "moments":
        raise NotImplementedError("action_data is for the kinds mer, log, dlog (moments: action_matrix)")
    K = module.K
    prec = module.prec if prec is None else ZZ(prec)
    c0 = module.chart if from_chart is None else from_chart
    c1 = c0 if to_chart is None else to_chart
    weight = (2 if module.kind == "dlog" else 0) if weight is None else ZZ(weight)
    if weight not in (0, 2):
        raise ValueError("weight must be 0 or 2")
    M = module._as_matrix(g)

    def compute():
        abcd = moebius_entries(M, c0, c1, K)
        return _compute_action_data(K, abcd, prec, weight, branch)

    if not cache:
        return compute()
    key = CacheKeys.action(module, "series_action", M, c0, c1, extra=(prec, weight, branch))
    return module.cache.lookup(key, compute)


def _square(S, n):
    r"""
    The first ``n`` coefficients of `S^2` (``S`` a :class:`~darmonpoints.padic.truncated.TruncatedSeries` with at
    least ``n`` coefficients), certified with the symmetry of the square: coefficient `k` is
    `\sum_{i < j,\ i + j = k} 2 s_i s_j + s_{k/2}^2`. With errors `e_i` (`v(e_i) \ge A_i`), the error of
    `2 s_i s_j` is `2 (s_i e_j + s_j e_i + e_i e_j)` and that of `s_h^2` is `2 s_h e_h + e_h^2`, so the doubled terms
    gain `v(2)` over the generic product (which treats `s_i s_j` and `s_j s_i` as independent): one digit at `p = 2`,
    none at odd `p` (also for the diagonal terms). The same computed sums as ``(S * S).truncate(n)``, reduced modulo
    the certified precision.

    EXAMPLES::

        sage: from darmonpoints.series.mer import _square
        sage: from darmonpoints.padic.truncated import TruncatedSeries
        sage: K = Qp(2, 10); S = TruncatedSeries(K, [K(1).add_bigoh(3), K(1).add_bigoh(3)], 2)
        sage: _square(S, 2).precisions(), (S * S).truncate(2).precisions()
        ([4, 4], [3, 3])
    """
    K = S._K
    two = _e(K) if ZZ(K.prime()) == 2 else 0
    c, A = S._c, S._A
    vals = [Infinity if a == Infinity else _val(r, a) for r, a in zip(c, A)]
    reps, precs = [], []
    for k in range(n):
        s, bound = None, Infinity
        for i in range(k // 2 + 1):
            j = k - i
            if A[i] == Infinity or A[j] == Infinity:  # structural zeros
                continue
            if i < j:
                term = 2 * c[i] * c[j]
                b = min(vals[i] + A[j], vals[j] + A[i], A[i] + A[j]) + two
            else:
                term = c[i] * c[i]
                b = min(vals[i] + A[i] + two, 2 * A[i])
            s = term if s is None else s + term
            bound = min(bound, b)
        if s is None:
            reps.append(K.zero())
            precs.append(Infinity)
        else:
            r_, B = _fix(s, bound)
            reps.append(r_)
            precs.append(B)
    return TruncatedSeries._make(K, reps, precs, n)


def _compute_action_data(K, abcd, prec, weight, branch):
    a, b, c, d = abcd
    if d.is_zero():
        if d.precision_absolute() == Infinity:
            raise ValueError("the lower right entry of the Moebius map is zero: the composed series has a pole at t = 0")
        raise PrecisionError("the lower right entry %s of the Moebius map is zero to its precision" % (d,))
    al, be, ga = a / d, b / d, c / d
    de = (a * d - b * c) / (d * d)
    pa, pb, pg, pd = _pair(al), _pair(be), _pair(ga), _pair(de)
    vb, vd, vg = _vlow(*pb), _vlow(*pd), _vlow(*pg)
    if branch is None:
        branch = "moebius" if vg >= 0 else "series"
    if branch not in ("moebius", "series"):
        raise ValueError("unknown branch %r" % (branch,))
    n = prec + 1 if weight == 2 else prec
    zero = (K.zero(), Infinity)
    # row 1: the coefficients of z = beta + (alpha - gamma beta) t - gamma (...) t^2 ... (recurrence u_k = beta w_k +
    # alpha w_{k-1} - gamma u_{k-1} with w = the exact 1)
    mg = _triple((-pg[0], pg[1]))
    rows_full = [None]
    if n >= 1:
        if branch == "moebius":
            u = [pb]
            for k in range(1, n):
                const = pa if k == 1 else None
                u.append(_sum_products(K, const, [mg + _triple(u[k - 1])]))
            rows_full.append(u)
            tb, ta = _triple(pb), _triple(pa)
            for i in range(2, prec):
                w = rows_full[-1]
                u = []
                for k in range(n):
                    terms = [tb + _triple(w[k])]
                    if k >= 1:
                        terms.append(ta + _triple(w[k - 1]))
                        terms.append(mg + _triple(u[k - 1]))
                    u.append(_sum_products(K, None, terms))
                rows_full.append(u)
        else:
            # z = (b + a t)/(d + c t), as power series (certified products and inverse)
            num = TruncatedSeries(K, [b, a], n)
            den = TruncatedSeries(K, [d, c], n)
            z = (num * den.inverse()).truncate(n)
            rows_full.append(list(zip(z._c, z._A)))
            row = z
            for i in range(2, prec):
                # z^2 by the certified square (the doubled cross terms gain v(2): one digit at p = 2, as the old Sage
                # squaring; review 3bii verify, N1), the higher powers by certified products
                row = _square(z, n) if i == 2 else (row * z).truncate(n)
                rows_full.append(list(zip(row._c, row._A)))
    if weight == 0:
        rows = tuple(None if r is None else tuple(r[:prec]) for r in rows_full[:prec])
        return ActionData._make(K, prec, 0, (a, b, c, d), rows, vb, vd, vg, branch)
    # weight 2: z' from z known to prec + 1 terms, rows z^i z'
    z1 = rows_full[1] if prec >= 1 and len(rows_full) > 1 else [pb] + [zero] * (n - 1)
    zt = TruncatedSeries._make(K, [r for r, _ in z1], [A for _, A in z1], n)
    zp = zt.derivative()  # prec terms
    rows = [tuple(zip(zp._c, zp._A))]
    for i in range(1, prec):
        r = rows_full[i]
        ri = TruncatedSeries._make(K, [x for x, _ in r[:prec]], [A for _, A in r[:prec]], prec)
        prodi = (ri * zp).truncate(prec)
        rows.append(tuple(zip(prodi._c, prodi._A)))
    return ActionData._make(K, prec, 2, (a, b, c, d), tuple(rows), vb, vd, vg, branch)


def act_series(kind, K, S, tail, exact, A):
    r"""
    The series of kind ``kind`` with internal series ``S`` (``"mer"``: `H = F - 1`; ``"log"``: `L`; ``"dlog"``:
    `D`), tail ``tail`` (a :class:`TailBound` or ``None``; ignored when ``exact``) acted on through the
    :class:`ActionData` ``A``: returns ``(S', tail')`` (module documentation).

    Coefficient `j` of the result is `\sum_{i < prec} f_i A_{ij}` (certified products and sums) with precision
    lowered to :meth:`ActionData.tail_contribution` (not for exact polynomials, which are composed and truncated as in
    the old code). ``"mer"``: the result is divided by its constant term `1 + \varepsilon` (``PrecisionError`` if
    that is zero to its precision), so that the constant term is again the exact 1; ``"log"``: the constant term is
    set to an exact 0 (the old ``LogSeries.act``).

    Tail of the result (proof). Let `m \ge prec`. A term with `i < prec` is bounded by
    `v(f_i) + (i - k) v\beta + k v\delta + (m - k) v\gamma \ge T + (m - prec) v\gamma` (`k \le i`). A term with
    `i \ge prec` and `v\beta, v\delta \ge 0` is `\ge c + s i - L\lfloor\log_p i\rfloor + (m - k) v\gamma` with
    `k \le \min(i, m)`: if `i \ge m` this is `\ge c + s m - L\lfloor\log_p m\rfloor` (the function
    `s i - L\lfloor\log_p i\rfloor` increases when `s \ge L`); if `i < m` it is
    `\ge c + s' i + s'(m - i) - L\lfloor\log_p m\rfloor`. Both are `\ge c' + s' m - L\lfloor\log_p m\rfloor`.

    EXAMPLES::

        sage: from darmonpoints.series.mer import act_series, action_data, TailBound
        sage: from darmonpoints.series.module import SeriesModule
        sage: from darmonpoints.padic.truncated import TruncatedSeries
        sage: K = Qp(3, 8); M = SeriesModule(K, 3, 3, "log"); A = action_data(M, matrix(ZZ, 2, 2, [1, 0, 3, 1]))
        sage: S, T = act_series("log", K, TruncatedSeries(K, [0, 3, 9], 3), TailBound(0, 1, 1), False, A); S
        0 + (3 + O(3^9))*t + (2*3^2 + O(3^10))*t^2 + O(t^3)
        sage: T
        TailBound(0, 1, 1)
    """
    n = A.prec
    terms = S._terms()
    start = 1 if kind in ("mer", "log") else 0
    out = []
    for j in range(n):
        tj = []
        for i in range(start, n):
            ci = terms[i]
            if ci[1] == Infinity:
                continue
            r = A._row(i)
            if r is None:
                continue
            tj.append(ci + _triple(r[j]))
        const = None
        rep, P = _sum_products(K, const, tj)
        if not exact:
            tc = A.tail_contribution(tail, j)
            if tc != Infinity:
                if P == Infinity:
                    rep, P = K.zero(), int(tc)
                else:
                    rep, P = _fix(rep, min(P, tc))
        out.append((rep, P))
    # result tail
    new_tail = None
    if not exact and tail is not None:
        new_tail = _act_tail(A, terms, tail, start)
    if kind == "log":
        out[0] = (K.zero(), Infinity)
        return TruncatedSeries._make(K, [r for r, _ in out], [P for _, P in out], n), new_tail
    if kind == "dlog":
        return TruncatedSeries._make(K, [r for r, _ in out], [P for _, P in out], n), new_tail
    # mer: G = 1 + sum_{i >= 1} h_i A_i; constant term 1 + eps
    eps, E = out[0]
    hs = out[1:]
    if E == Infinity and eps.is_zero():
        return TruncatedSeries._make(K, [K.zero()] + [r for r, _ in hs], [Infinity] + [P for _, P in hs], n), new_tail
    one = _fix(K(1) + eps, E)
    v0 = _vlow(*one)
    if v0 >= one[1]:
        raise PrecisionError("the constant term of the acted series is zero to its precision: cannot normalise")
    inv = _fix(~one[0], one[1] - 2 * v0)
    ti = _triple(inv)
    res = [(K.zero(), Infinity)]
    for rep, P in hs:
        if P == Infinity and rep.is_zero():
            res.append((K.zero(), Infinity))
        else:
            res.append(_dot(K, [_triple((rep, P)) + ti]))
    if new_tail is not None:
        new_tail = new_tail.shift(-v0)
    return TruncatedSeries._make(K, [r for r, _ in res], [P for _, P in res], n), new_tail


def eval_series(S, tail, exact, t):
    r"""
    The value at ``t`` (`v(t) \ge 0`, else ``ValueError``) of the true series behind the truncated series ``S``:
    the polynomial value if ``exact``; otherwise certified with the tail (``PrecisionError`` if it is unknown or
    does not make the series converge at `t`): the terms of index `\ge n` are bounded by
    `\min_{i \ge n}(\mathrm{tail}(i) + i\, v(t))`.

    EXAMPLES::

        sage: from darmonpoints.series.mer import eval_series, TailBound
        sage: from darmonpoints.padic.truncated import TruncatedSeries
        sage: K = Qp(5, 10); S = TruncatedSeries(K, [0, 5, 25], 3)
        sage: eval_series(S, TailBound(0, 1), False, K(1)), eval_series(S, None, True, K(1))
        (5 + 5^2 + O(5^3), 5 + 5^2 + O(5^11))
        sage: eval_series(S, TailBound(0, 1), False, K(5))
        5^2 + 5^4 + O(5^6)
    """
    K = S.base_ring()
    t = _to_field(t, K)
    if exact:
        return S(t)
    tr, X = _pair(t)
    if X == Infinity and tr.is_zero():
        return S(t)
    vx = _vlow(tr, X)
    if vx < 0:
        raise ValueError("the chart coordinate %s is not integral" % (t,))
    if tail is None:
        raise PrecisionError("the tail of the series is unknown: its value is not determined")
    if tail.is_zero_tail():
        return S(t)
    n = len(S)
    M = tail.min_from(n, vx, ZZ(K.prime()))
    return S(t, tail=M - n * vx)


def _act_tail(A, terms, tail, start):
    vb, vd, vg = A.valuation_bounds()
    if not (vb >= 0 and vd >= 0 and vg >= 0):
        return None
    if tail.is_zero_tail():
        s, L, c = vg, ZZ(0), Infinity
    else:
        tail = tail.floor_mode()
        if tail.s < 0 or tail.s < tail.L:
            return None
        s, L, c = min(tail.s, vg), tail.L, tail.c
    n = A.prec
    extra = vd if A.weight == 2 else 0
    T = Infinity
    for i in range(start, n):
        ci = terms[i]
        if ci[1] == Infinity:
            continue
        for k in range(i + 1):
            val = ci[2] + _lin(i - k, vb) + _lin(k, vd) + _lin(n - k, vg) + extra
            if val < T:
                T = val
    if s == Infinity:
        # gamma = 0 exactly and the tail is zero: z is linear, the rows i < prec vanish beyond prec
        if c == Infinity:
            return TailBound(Infinity)
        s = tail.s
    cands = [] if c == Infinity else [c]
    if T != Infinity:
        cands.append(T - s * n + L * _floor_log(n, A._p))
    if not cands:
        return TailBound(Infinity)
    return TailBound(min(cands), s, L)


# -- series of divisors ----------------------------------------------------------------------------------------------


def _divisor_pairs(D):
    r"""
    The list of ``(P, n)`` of a divisor given as an iterable of pairs (the order of the old ``DivisorsElement``
    iteration and of 3a's divisors); ``n`` a nonzero integer (zero multiplicities are dropped).
    """
    out = []
    for item in D:
        try:
            P, n = item
        except (TypeError, ValueError):
            raise TypeError("a divisor is an iterable of (point, multiplicity) pairs, not %r" % (item,))
        if not isinstance(n, (int, Integer)) and not (hasattr(n, "parent") and n.parent() is ZZ):
            try:
                n = ZZ(n)
            except (TypeError, ValueError):
                raise TypeError("the multiplicity %r is not an integer" % (n,))
        n = ZZ(n)
        if n != 0:
            out.append((P, n))
    return out


def _point_param(Q, P, K):
    # x_Q = (c Q + d)/(a Q + b) = 1 / (P . Q) for the chart matrix P = (a b; c d); Q = oo: c/a
    from darmonpoints.padic.points import is_infinity

    a, b, c, d = [_to_field(x, K) for x in P.list()]
    if is_infinity(Q):
        if a.is_zero():
            if a.precision_absolute() == Infinity:
                raise ZeroDivisionError("the point maps to infinity in the chart")
            raise PrecisionError("the point at infinity: its chart coordinate is not determined")
        return c / a
    Q = _to_field(Q, K)
    den = a * Q + b
    if den.is_zero():
        if den.precision_absolute() == Infinity:
            raise ZeroDivisionError("the point %s maps to infinity in the chart" % (Q,))
        raise PrecisionError("the chart coordinate of %s is not determined (denominator zero to its precision)" % (Q,))
    return (c * Q + d) / den


def _merge_points(pairs, K):
    # the SAME point given twice (the same object, or equal exact points, or infinity) is merged, the multiplicities
    # added (as the old Divisors does): (Q, 2) + (Q, -1) is (Q, 1), not two factors whose correlated errors the
    # certified arithmetic could not see. Two distinct inexact points that agree to their precision are NOT merged:
    # they may be different points (their completions are independent)
    from darmonpoints.padic.points import is_infinity

    order, mult = [], {}
    for Q, n in pairs:
        if is_infinity(Q):
            key = ("oo",)
        else:
            q = _to_field(Q, K)
            r, A = _pair(q)
            key = (repr(r), A) if A == Infinity else ("id", id(Q))
        if key not in mult:
            order.append((key, Q))
            mult[key] = ZZ(0)
        mult[key] += n
    return [(Q, mult[key]) for key, Q in order if mult[key] != 0]


def _divisor_xs(D, chart, K):
    return [(_pair(_point_param(Q, chart.matrix, K)), n) for Q, n in _merge_points(_divisor_pairs(D), K)]


def _binomial_factor(K, x, n, prec, p, e):
    r"""
    The coefficients 1..prec-1 of `(1 - x t)^n` (``x`` a pair (rep, A)), certified: `\binom{n}{k} (-x)^k`.
    """
    tx = _triple(x)
    out = [(K.zero(), Infinity)]
    pw = None
    for k in range(1, prec):
        pw = (tx[0], tx[1]) if pw is None else _dot(K, [_triple(pw) + tx])
        coef = ZZ(n).binomial(k) * (-1) ** k
        out.append(_scale(pw[0], pw[1], QQ(coef), p, e))
    return TruncatedSeries._make(K, [r for r, _ in out], [A for _, A in out], prec)


def _mer_mul(H1, H2):
    # (1 + H1)(1 + H2) - 1, all series of the same length with structural zero constant terms
    n = len(H1)
    return (H1 + H2 + (H1 * H2).truncate(n)).truncate(n)


def from_divisor(D, chart, prec, K, module=None, exact_poly=False):
    r"""
    The ``"mer"`` element `\prod_Q (1 - x_Q t)^{n_Q}`, `x_Q = (cQ + d)/(aQ + b)` for the chart matrix
    `(a\ b;\ c\ d)` (`Q = \infty`: `c/a`), truncated at ``prec`` (the old ``divisor_to_pseries``). ``D`` is an
    iterable of ``(Q, n_Q)`` pairs (points of `K` or infinity, integer multiplicities; the same point given twice, i.e.
    the same object or equal exact points, is merged as in the old ``Divisors``; distinct inexact points that agree to
    their precision are not, their completions being independent; the empty divisor gives the exact 1). ``module``: the ``"mer"`` module of the result (default: a new ``SeriesModule(K, p, prec, "mer",
    chart=chart)``).

    Precision: coefficient `k` of a factor is `\binom{n}{k}(-x)^k`, certified from the precision of `x_Q`, and the
    factors are multiplied with certified products (the old function claimed ``O(p^prec)`` for every coefficient,
    which over-claims for points known to fewer digits: README). Tail: `v(F_m) \ge r m`, `r` the smallest valuation
    of the `x_Q` (a lower bound for every lift); ``exact_poly=True`` gives the old semantics instead.
    ``ZeroDivisionError`` for a point mapped to infinity by the chart (as the old code), ``PrecisionError`` if that
    is not decided by the digits.

    EXAMPLES::

        sage: from darmonpoints.series.mer import from_divisor
        sage: from darmonpoints.series.charts import standard_chart
        sage: K = Qp(5, 10); e0 = standard_chart("e0", K, 5)
        sage: F = from_divisor([(K(1)/5, 1), (K(1)/25, -1)], e0, 4, K); F.coefficients()
        [1 + O(5^10), 4*5 + O(5^11), 4*5^3 + O(5^13), 4*5^5 + O(5^15)]
        sage: F.tail, from_divisor([], e0, 4, K).tail
        (TailBound(0, 1, 0), TailBound(+Infinity, 0, 0))
    """
    from darmonpoints.series.module import SeriesModule, SeriesElement

    if module is None:
        module = SeriesModule(K, K.prime(), prec, "mer", chart=chart)
    if module.kind != "mer":
        raise ValueError("from_divisor builds an element of kind mer")
    K, prec = module.K, module.prec
    p, e = ZZ(K.prime()), _e(K)
    H = TruncatedSeries._make(K, [K.zero()] * prec, [Infinity] * prec, prec)
    r = Infinity
    for x, n in _divisor_xs(D, chart, K):
        r = min(r, _vlow(*x))
        H = _mer_mul(H, _binomial_factor(K, x, n, prec, p, e))
    tail = TailBound(Infinity) if r == Infinity else TailBound(0, r, 0)
    return SeriesElement._make_series(module, chart, H, None if exact_poly else tail, exact_poly)


def log_series_of_divisor(D, chart, prec, K, module=None, exact_poly=False):
    r"""
    The ``"log"`` element `\log \prod_Q (1 - x_Q t)^{n_Q} = -\sum_Q n_Q \sum_{k \ge 1} x_Q^k t^k / k` (the old
    ``theta_additive.log_series_of_divisor``; ``x_Q`` as in :func:`from_divisor`). As the old function it raises
    ``NotImplementedError`` if some `x_Q` has valuation `\le 0` (not a principal unit; for an `x_Q` zero to its
    precision `A \ge 1` the bound `A` is used). The constant term is an exact 0 (the old one was ``O(p^prec)``).
    Precision certified: `x^k / k` loses `e v_p(k)`. Tail: `v(\ell_m) \ge r m - e v_p(m)`
    (``TailBound(0, r, e, vp=True)``), or ``exact_poly``.

    EXAMPLES::

        sage: from darmonpoints.series.mer import log_series_of_divisor
        sage: from darmonpoints.series.charts import standard_chart
        sage: K = Qp(3, 6); L = log_series_of_divisor([(K(1)/3, 1)], standard_chart("e0", K, 3), 4, K)
        sage: L.coefficients(), L.tail
        ([0,
          2*3 + 2*3^2 + 2*3^3 + 2*3^4 + 2*3^5 + 2*3^6 + O(3^7),
          3^2 + 3^3 + 3^4 + 3^5 + 3^6 + 3^7 + O(3^8),
          2*3^2 + 2*3^3 + 2*3^4 + 2*3^5 + 2*3^6 + 2*3^7 + O(3^8)],
         TailBound(0, 1, 1, vp=True))
    """
    from darmonpoints.series.module import SeriesModule, SeriesElement

    if module is None:
        module = SeriesModule(K, K.prime(), prec, "log", chart=chart)
    if module.kind != "log":
        raise ValueError("log_series_of_divisor builds an element of kind log")
    K, prec = module.K, module.prec
    p, e = ZZ(K.prime()), _e(K)
    acc = [[] for _ in range(prec)]
    r = Infinity
    for x, n in _divisor_xs(D, chart, K):
        vx = _vlow(*x)
        if vx <= 0:
            raise NotImplementedError("The series is not a principal unit")
        r = min(r, vx)
        tx = _triple(x)
        pw = None
        for k in range(1, prec):
            pw = (tx[0], tx[1]) if pw is None else _dot(K, [_triple(pw) + tx])
            acc[k].append(_scale(pw[0], pw[1], QQ(-n) / k, p, e))
    reps, precs = [K.zero()], [Infinity]
    for k in range(1, prec):
        s, bound = None, Infinity
        for rep, A in acc[k]:
            s = rep if s is None else s + rep
            bound = min(bound, A)
        if s is None:
            reps.append(K.zero())
            precs.append(Infinity)
        else:
            rep, A = _fix(s, bound)
            reps.append(rep)
            precs.append(A)
    L = TruncatedSeries._make(K, reps, precs, prec)
    tail = TailBound(Infinity) if r == Infinity else TailBound(0, r, e, vp=True)
    return SeriesElement._make_series(module, chart, L, None if exact_poly else tail, exact_poly)


# -- operations of the mer kind (on H = F - 1) and tails ----------------------------------------------------------------


def _global_affine(S, tail, s, include_zero, start=1):
    r"""
    `\tilde c` with `v(f_i) \ge \tilde c + s i` for every index `i \ge` ``start`` of the true series (and for
    `i = 0` with `f_0 = 1`, valuation 0, if ``include_zero``), from the known coefficients of ``S`` and the affine
    ``tail`` (`L = 0`, slope `\ge s`); ``None`` if the tail is unknown, has `L > 0` or a smaller slope.
    """
    if tail is None or (not tail.is_zero_tail() and (tail.L != 0 or tail.s < s)):
        return None
    c = Infinity if tail.is_zero_tail() else tail.c
    if include_zero:
        c = min(c, 0)
    for i, (rep, A, v) in enumerate(S._terms()):
        if i < start or A == Infinity:
            continue
        c = min(c, v - s * i)
    return c


def mer_product(S1, t1, S2, t2):
    r"""
    The product of two principal units given by `H_1 = F_1 - 1`, `H_2 = F_2 - 1` (same field and length) with tails
    ``t1``, ``t2``: returns ``(H, tail)``. Tail: with `s = \min(s_1, s_2)` and `\tilde c_k` such that
    `v(f_{k,i}) \ge \tilde c_k + s i` for all `i \ge 0` (`f_{k,0} = 1`), every coefficient of the product satisfies
    `v \ge \tilde c_1 + \tilde c_2 + s m`; ``None`` when a tail is unknown or not affine (`L > 0`).

    EXAMPLES::

        sage: from darmonpoints.series.mer import mer_product, TailBound
        sage: from darmonpoints.padic.truncated import TruncatedSeries
        sage: K = Qp(5, 6); H = TruncatedSeries(K, [0, 5, 25], 3)
        sage: S, T = mer_product(H, TailBound(0, 1), H, TailBound(0, 1)); S.coefficients(), T
        ([0, 2*5 + O(5^7), 3*5^2 + O(5^8)], TailBound(0, 1, 0))
    """
    H = _mer_mul(S1, S2)
    if t1 is None or t2 is None:
        return H, None
    slopes = [t.s for t in (t1, t2) if not t.is_zero_tail()]
    s = min(slopes) if slopes else ZZ(0)
    c1 = _global_affine(S1, t1, s, True)
    c2 = _global_affine(S2, t2, s, True)
    if c1 is None or c2 is None:
        return H, None
    return H, TailBound(c1 + c2, s, 0)


def mer_inverse(S, tail):
    r"""
    `1/(1 + H) - 1` and its tail: with `\hat c` such that `v(h_i) \ge \hat c + s i` (`i \ge 1`), the inverse
    `\sum_k (-H)^k` has `v \ge s m` if `\hat c \ge 0`, else `v \ge (s + \hat c) m`.

    EXAMPLES::

        sage: from darmonpoints.series.mer import mer_inverse, TailBound
        sage: from darmonpoints.padic.truncated import TruncatedSeries
        sage: K = Qp(5, 6); S, T = mer_inverse(TruncatedSeries(K, [0, 5], 3), TailBound(Infinity)); S.coefficients(), T
        ([0, 4*5 + 4*5^2 + 4*5^3 + 4*5^4 + 4*5^5 + 4*5^6 + O(5^7), 5^2 + O(5^8)],
         TailBound(0, 1, 0))
    """
    K, n = S.base_ring(), len(S)
    terms = S._terms()
    zero = (K.zero(), Infinity, Infinity)
    G = [zero] * n
    # G = -H - H G
    for k in range(1, n):
        tk = [terms[i] + G[k - i] for i in range(1, k)]
        s_, bound = _dot(K, tk)
        hk = terms[k]
        if hk[1] == Infinity and bound == Infinity:
            continue
        if bound == Infinity:
            rep, A = _fix(-hk[0], hk[1])
        elif hk[1] == Infinity:
            rep, A = _fix(-s_, bound)
        else:
            rep, A = _fix(-hk[0] - s_, min(hk[1], bound))
        G[k] = (rep, A, _vlow(rep, A))
    R = TruncatedSeries._make(K, [r for r, _, _ in G], [A for _, A, _ in G], n)
    if tail is None:
        return R, None
    if tail.is_zero_tail():
        # a polynomial 1 + H: the best slope s with v(h_i) >= s i on the known coefficients (then c_hat >= 0)
        vals = [QQ(v) / i for i, (rep, A, v) in enumerate(terms) if i >= 1 and A != Infinity]
        if not vals:
            return R, TailBound(Infinity)
        s = ZZ(min(vals).floor())
    else:
        if tail.L != 0:
            return R, None
        s = tail.s
    ch = _global_affine(S, tail, s, False)
    if ch is None:
        return R, None
    if ch >= 0:
        return R, TailBound(0, s, 0)
    return R, TailBound(0, s + ch, 0)


def mer_power(S, tail, k):
    r"""
    `(1 + H)^k - 1` and its tail (binary powering with :func:`mer_product`; `k < 0` through :func:`mer_inverse`).

    EXAMPLES::

        sage: from darmonpoints.series.mer import mer_power, mer_product, TailBound
        sage: from darmonpoints.padic.truncated import TruncatedSeries
        sage: K = Qp(5, 6); H = TruncatedSeries(K, [0, 5, 25], 3)
        sage: mer_power(H, TailBound(0, 1), 2)[0].coefficients() == mer_product(H, None, H, None)[0].coefficients()
        True
    """
    K, n = S.base_ring(), len(S)
    k = ZZ(k)
    if k < 0:
        S, tail = mer_inverse(S, tail)
        k = -k
    res = TruncatedSeries._make(K, [K.zero()] * n, [Infinity] * n, n)
    rt = TailBound(Infinity)
    base, bt = S, tail
    while k:
        if k & 1:
            res, rt = mer_product(res, rt, base, bt)
        k >>= 1
        if k:
            base, bt = mer_product(base, bt, base, bt)
    return res, rt


def derivative_tail(tail, p, e):
    r"""
    The tail of the derivative: `v((m + 1) f_{m+1}) \ge c + s(m + 1) - L\lfloor\log_p(m+1)\rfloor \ge
    (c + s - L) + s m - L\lfloor\log_p m\rfloor`; in the `v_p` mode
    `v((m + 1) f_{m+1}) \ge (c + s) + s m - (L - e) v_p(m + 1)`, affine if `L \le e`.

    EXAMPLES::

        sage: from darmonpoints.series.mer import derivative_tail, TailBound
        sage: derivative_tail(TailBound(0, 1, 1), 3, 1), derivative_tail(None, 3, 1)
        (TailBound(0, 1, 1), None)
        sage: derivative_tail(TailBound(0, 2, 1, vp=True), 3, 1)
        TailBound(2, 2, 0)
    """
    if tail is None or tail.is_zero_tail():
        return tail
    if tail.vp:
        # (m + 1) f_{m+1}: c + s(m + 1) - L v_p(m + 1) + e v_p(m + 1)
        if tail.L <= e:
            return TailBound(tail.c + tail.s, tail.s, 0)
        L = tail.L - e
        return TailBound(tail.c + tail.s - L, tail.s, L)
    return TailBound(tail.c + tail.s - tail.L, tail.s, tail.L)


def derivative_coefficients(S, tail=None):
    r"""
    The derivative of the internal series ``S`` (for ``"mer"`` this is `F' = H'`; the old ``_derivative_coeffs``)
    as a :class:`~darmonpoints.padic.truncated.TruncatedSeries` of length ``len(S) - 1``, and its tail.

    EXAMPLES::

        sage: from darmonpoints.series.mer import derivative_coefficients
        sage: from darmonpoints.padic.truncated import TruncatedSeries
        sage: derivative_coefficients(TruncatedSeries(Qp(5, 6), [0, 5, 25], 3))[0].coefficients()
        [5 + O(5^7), 2*5^2 + O(5^8)]
    """
    K = S.base_ring()
    return S.derivative(), derivative_tail(tail, ZZ(K.prime()), _e(K))


def dlog_coefficients(S, tail=None):
    r"""
    `F'/F` for `F = 1 + H` (``S`` = `H`; the old ``_dlog_coeffs``), length ``len(S) - 1``, and its tail (product of
    the derivative tail and the inverse tail, affine tails only).

    EXAMPLES::

        sage: from darmonpoints.series.mer import dlog_coefficients, TailBound
        sage: from darmonpoints.padic.truncated import TruncatedSeries
        sage: D, T = dlog_coefficients(TruncatedSeries(Qp(5, 6), [0, 5, 0], 3), TailBound(0, 1)); D.coefficients(), T
        ([5 + O(5^7), 4*5^2 + 4*5^3 + 4*5^4 + 4*5^5 + 4*5^6 + 4*5^7 + O(5^8)],
         TailBound(1, 1, 0))
    """
    K, n = S.base_ring(), len(S)
    Hp = S.derivative()
    G, gt = mer_inverse(S, tail)
    # F'/F = H' (1 + G) = H' + H' G
    D = (Hp + (Hp * G.truncate(n - 1)).truncate(n - 1)).truncate(n - 1)
    if tail is None or gt is None:
        return D, None
    dt = derivative_tail(tail, ZZ(K.prime()), _e(K))
    if any(not t.is_zero_tail() and t.L != 0 for t in (dt, gt)):
        return D, None
    slopes = [t.s for t in (dt, gt) if not t.is_zero_tail()]
    s = min(slopes) if slopes else ZZ(0)
    # D_m = sum_{i + j = m} H'_i (1 + G)_j, with global affine bounds of H' (all i >= 0) and of 1 + G (all j >= 0)
    c1 = _global_affine(Hp, dt, s, False, start=0)
    c2 = _global_affine(G, gt, s, True)
    if c1 is None or c2 is None:
        return D, None
    if c1 == Infinity:
        return D, TailBound(Infinity)
    return D, TailBound(c1 + c2, s, 0)


def ml_integrality_check(F, raise_error=True):
    r"""
    The invariant of the old ``darmonvonk._improve_log.scaled_log``: `F_0 = 1` and `v(F_m) \ge m` for
    `1 \le m <` ``prec`` (valuations in units of the uniformizer, as Sage's). ``F``: a ``"mer"`` element (its
    constant term is the exact 1), a :class:`~darmonpoints.padic.truncated.TruncatedSeries`, or a list of
    coefficients of `F` with at least one p-adic entry (to know the field). Returns ``True``; if the invariant fails,
    raises ``ValueError("The values are not principal units of the right kind")`` (the old message), or returns
    ``False`` when ``raise_error`` is false. `F_0 = 1` is read to the precision of `F_0` (as the old check). A
    coefficient `F_m` that is zero to a precision `A < m` does not decide `v(F_m) \ge m`: ``PrecisionError`` (the old
    check accepted it: an inexact zero compared equal to 0), raised only if nothing else fails.

    EXAMPLES::

        sage: from darmonpoints.series.mer import ml_integrality_check
        sage: K = Qp(3, 8)
        sage: ml_integrality_check([K(1), K(3), 9]), ml_integrality_check([K(1), 3, 3], raise_error=False)
        (True, False)
        sage: ml_integrality_check([K(1), 3, K(0).add_bigoh(1)])
        Traceback (most recent call last):
        ...
        PrecisionError: the coefficient 2 is zero modulo pi^1 only: v >= 2 is not decided
    """
    from darmonpoints.series.module import SeriesElement

    def fail():
        if raise_error:
            raise ValueError("The values are not principal units of the right kind")
        return False

    if isinstance(F, SeriesElement):
        if F.kind != "mer":
            raise ValueError("ml_integrality_check needs a mer element")
        pairs = list(zip(F._data._c, F._data._A))
        first = True
    else:
        if isinstance(F, TruncatedSeries):
            pairs = list(zip(F._c, F._A))
        else:
            F = list(F)
            K = next((x.parent() for x in F if hasattr(x, "parent") and hasattr(x.parent(), "prime")), None)
            if K is None:
                raise TypeError("a list needs a p-adic coefficient to fix the field")
            if not K.is_field():
                K = K.fraction_field()
            pairs = [_pair(_to_field(x, K)) for x in F]
        if not pairs:
            return True
        c0, A0 = pairs[0]
        first = (c0 - 1).is_zero() if A0 != Infinity else (c0 == 1)
    if not first:
        return fail()
    undecided = None
    for m in range(1, len(pairs)):
        rep, A = pairs[m]
        if A == Infinity and rep.is_zero():
            continue
        if _val(rep, A) >= m:
            continue
        if rep.is_zero():
            if undecided is None:
                undecided = (m, A)
            continue
        return fail()
    if undecided is not None:
        raise PrecisionError("the coefficient %s is zero modulo pi^%s only: v >= %s is not decided"
                             % (undecided[0], undecided[1], undecided[0]))
    return True


def is_ml_integral(F):
    r"""
    The boolean variant of :func:`ml_integrality_check` (``PrecisionError`` when undecided).

    EXAMPLES::

        sage: from darmonpoints.series.mer import is_ml_integral
        sage: K = Qp(5, 6); is_ml_integral([K(1), 5, 25]), is_ml_integral([K(2), 5])
        (True, False)
    """
    return ml_integrality_check(F, raise_error=False)


# -- the integer backend -------------------------------------------------------------------------------------------


class IntegerBackendPrecisionError(PrecisionError, ValueError):
    r"""
    A coefficient is known to fewer than `n` digits (the old ``ValueError("Not enough precision")`` of
    ``MeromorphicIntegerArithmetic``): a :class:`~darmonpoints.core.errors.PrecisionError` that is also a
    ``ValueError``, so that the old callers' ``except ValueError`` fallbacks still catch it.

    EXAMPLES::

        sage: from darmonpoints.series.mer import IntegerBackendPrecisionError
        sage: issubclass(IntegerBackendPrecisionError, ValueError)
        True
    """


class IntegerBackend:
    r"""
    Integer arithmetic of series of ``n = module.prec`` coefficients modulo `p^n` (the old
    ``meromorphic.MeromorphicIntegerArithmetic``, MAP "merge"): an element of `O_K` is its coordinates in the
    `\ZZ_p`-basis of :func:`~darmonpoints.padic.integers.ok_coordinates` reduced modulo `p^n`, a series the list of
    the `d` FLINT integer polynomials of its coordinates. Only for `\QQ_p` and unramified `K`
    (``NotImplementedError`` otherwise, as the old class). The old mod-`p^n` semantics are kept unchanged (the
    results agree with the p-adic computation at absolute precision `n`; :meth:`to_series` returns exact-polynomial
    elements with every coefficient known to precision `n`).

    Raises as the old class: ``ValueError("Not integral")`` for a coefficient of negative valuation,
    :class:`IntegerBackendPrecisionError` (a ``ValueError``) for one known to fewer than `n` digits,
    ``ValueError("Not a unit")`` from :meth:`scalar_inverse`.

    EXAMPLES::

        sage: from darmonpoints.series.mer import IntegerBackend
        sage: from darmonpoints.series.module import SeriesModule
        sage: R.<x> = QQ[]; K.<g> = Qp(5, 10).extension(x^2 - 3); M = SeriesModule(K, 5, 5, "mer")
        sage: f = M([1, 5*g, 25, 0, 5^4*g + 5], exact_poly=True); I = IntegerBackend(M); F = I.from_series(f)
        sage: I.to_series(I.mul(F, F)) == f + f, I.to_series(I.inverse(F)) == -f
        (True, True)
    """

    def __init__(self, module):
        from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing

        from darmonpoints.padic.integers import ok_coordinates

        if module.kind == "moments":
            raise ValueError("IntegerBackend needs a module of kind mer, log or dlog")
        K = module.K
        O = ok_coordinates(K)
        if O.e != 1 or O._kind not in ("Qp", "unramified"):
            raise NotImplementedError("Only implemented for Qp and its unramified extensions")
        self._module = module
        self._O = O
        self.d = d = O.d
        self.n = n = ZZ(module.prec)
        self.p = p = ZZ(K.prime())
        self.N = p**n
        self._R = PolynomialRing(ZZ, names="t")
        self._structure = tuple((r, s, l, O.R[s][r, l]) for r in range(d) for s in range(d) for l in range(d)
                                if O.R[s][r, l] != 0)
        self.one = (self._R.one(),) + (self._R.zero(),) * (d - 1)

    @property
    def module(self):
        r"""
        The module of the series.

        EXAMPLES::

            sage: from darmonpoints.series.mer import IntegerBackend
            sage: from darmonpoints.series.module import SeriesModule
            sage: IntegerBackend(SeriesModule(Qp(3, 5), 3, 4, "mer")).module.prec
            4
        """
        return self._module

    def _red(self, F):
        N = self.N
        return [f % N for f in F]

    def coordinates(self, x):
        r"""
        The coordinates of the element ``x`` of `O_K` modulo `p^n` (old ``_coords``; raises as the class says).

        EXAMPLES::

            sage: from darmonpoints.series.mer import IntegerBackend
            sage: from darmonpoints.series.module import SeriesModule
            sage: I = IntegerBackend(SeriesModule(Qp(3, 5), 3, 2, "mer")); I.coordinates(Qp(3, 5)(-1))
            [8]
            sage: I.coordinates(Qp(3, 5)(1).add_bigoh(1))
            Traceback (most recent call last):
            ...
            IntegerBackendPrecisionError: Not enough precision
        """
        x = self._module.K(x) if not hasattr(x, "precision_absolute") else x
        if x.is_zero():
            if x.precision_absolute() < self.n:
                raise IntegerBackendPrecisionError("Not enough precision")
            return [ZZ(0)] * self.d
        if x.precision_absolute() < self.n:
            raise IntegerBackendPrecisionError("Not enough precision")
        try:
            c = self._O.coords(x)
        except (TypeError, ArithmeticError) as e:
            raise ValueError("Not integral") from e
        return [ZZ(o) % self.N for o in c]

    def from_series(self, f):
        r"""
        The integer representation of the first `n` coefficients of ``f`` (an element of the module's kind, a
        :class:`~darmonpoints.padic.truncated.TruncatedSeries`, or a list; the old ``from_element``).

        EXAMPLES::

            sage: from darmonpoints.series.mer import IntegerBackend
            sage: from darmonpoints.series.module import SeriesModule
            sage: M = SeriesModule(Qp(3, 5), 3, 3, "mer"); IntegerBackend(M).from_series(M([1, 3, 9]))
            [9*t^2 + 3*t + 1]
        """
        from darmonpoints.series.module import SeriesElement

        n, d = self.n, self.d
        K = self._module.K
        one_exact = isinstance(f, SeriesElement) and f.kind == "mer"
        if isinstance(f, (SeriesElement, TruncatedSeries)):
            vals = f.coefficients()
        else:
            vals = [K(x) for x in f]
        vals = list(vals[:n]) + [K(0)] * max(0, n - len(vals))
        coords = [([ZZ(1)] + [ZZ(0)] * (d - 1)) if (k == 0 and one_exact) else self.coordinates(o)
                  for k, o in enumerate(vals)]
        return [self._R([c[r] for c in coords]) for r in range(d)]

    def to_series(self, F, chart=None):
        r"""
        The exact-polynomial element (coefficients known to precision `n`) of the module's kind whose series is
        ``F`` (the old ``to_element``; a ``"mer"`` series is normalised by the old constructor rule: divided by its
        constant term if that is not 1).

        EXAMPLES::

            sage: from darmonpoints.series.mer import IntegerBackend
            sage: from darmonpoints.series.module import SeriesModule
            sage: M = SeriesModule(Qp(3, 5), 3, 3, "mer"); I = IntegerBackend(M)
            sage: I.to_series(I.from_series(M([1, 3, 9]))).coefficients()
            [1 + O(3^5), 3 + O(3^3), 3^2 + O(3^3)]
        """
        n, d, O = self.n, self.d, self._O
        lists = [f.padded_list(n) for f in F]
        vals = [O.element([lists[r][k] for r in range(d)], n) for k in range(n)]
        return self._module(vals, chart=chart, exact_poly=True)

    def mul(self, F, H):
        r"""
        The product of the series ``F`` and ``H`` modulo `t^n` and `p^n`.

        EXAMPLES::

            sage: from darmonpoints.series.mer import IntegerBackend
            sage: from darmonpoints.series.module import SeriesModule
            sage: I = IntegerBackend(SeriesModule(Qp(3, 5), 3, 3, "mer")); R = I.one[0].parent()
            sage: I.mul([R([1, 3])], [R([1, 3])])
            [9*t^2 + 6*t + 1]
        """
        n = self.n
        if self.d == 1:
            return [F[0]._mul_trunc_(H[0], n) % self.N]
        out = [self._R.zero()] * self.d
        for r, s, l, c in self._structure:
            out[l] += c * F[r]._mul_trunc_(H[s], n)
        return self._red(out)

    def constant_term(self, F):
        r"""
        The coordinates of the constant term.

        EXAMPLES::

            sage: from darmonpoints.series.mer import IntegerBackend
            sage: from darmonpoints.series.module import SeriesModule
            sage: I = IntegerBackend(SeriesModule(Qp(3, 5), 3, 3, "mer")); R = I.one[0].parent()
            sage: I.constant_term([R([4, 3])])
            [4]
        """
        return [f[0] for f in F]

    def _scalar(self, c):
        return [self._R(o) for o in c]

    def scalar_inverse(self, c):
        r"""
        The coordinates of the inverse of the unit of `O_K` with coordinates ``c`` (``ValueError("Not a unit")``).

        EXAMPLES::

            sage: from darmonpoints.series.mer import IntegerBackend
            sage: from darmonpoints.series.module import SeriesModule
            sage: I = IntegerBackend(SeriesModule(Qp(3, 5), 3, 3, "mer")); I.scalar_inverse([2])
            [14]
            sage: I.scalar_inverse([3])
            Traceback (most recent call last):
            ...
            ValueError: Not a unit
        """
        x = self._O.element(c, self.n)
        if x.valuation() != 0:
            raise ValueError("Not a unit")
        return self.coordinates(~x)

    def inverse(self, F):
        r"""
        The inverse of ``F`` (constant term a unit; Newton iteration `Y \mapsto Y(2 - FY)`, doubling the
        `t`-adic precision until it reaches `n`).

        EXAMPLES::

            sage: from darmonpoints.series.mer import IntegerBackend
            sage: from darmonpoints.series.module import SeriesModule
            sage: I = IntegerBackend(SeriesModule(Qp(3, 5), 3, 5, "mer")); R = I.one[0].parent()
            sage: F = [R([1, 3, 1])]; I.mul(F, I.inverse(F))
            [1]
        """
        Y = self._scalar(self.scalar_inverse(self.constant_term(F)))
        k = 1
        while k < self.n:
            E = self.mul(F, Y)
            E = [-e for e in E]
            E[0] += 2
            Y = self.mul(Y, E)
            k *= 2
        return Y

    def normalize(self, F):
        r"""
        The multiple of ``F`` with constant term 1 (it must be a unit).

        EXAMPLES::

            sage: from darmonpoints.series.mer import IntegerBackend
            sage: from darmonpoints.series.module import SeriesModule
            sage: I = IntegerBackend(SeriesModule(Qp(3, 5), 3, 2, "mer")); R = I.one[0].parent()
            sage: I.normalize([R([2, 2])])
            [t + 1]
        """
        c = self.constant_term(F)
        if c == [1] + [0] * (self.d - 1):
            return F
        return self.mul(F, self._scalar(self.scalar_inverse(c)))

    def valuation(self, F):
        r"""
        The valuation of ``F - 1`` (at most `n`; the old ``valuation``).

        EXAMPLES::

            sage: from darmonpoints.series.mer import IntegerBackend
            sage: from darmonpoints.series.module import SeriesModule
            sage: I = IntegerBackend(SeriesModule(Qp(3, 5), 3, 3, "mer")); R = I.one[0].parent()
            sage: I.valuation([R([1, 9, 3])]), I.valuation([R([1])])
            (1, 3)
        """
        n, p = self.n, self.p
        G = list(F)
        G[0] = G[0] - 1
        ans = n
        for f in G:
            for c in f.list():
                if c != 0:
                    ans = min(ans, c.valuation(p))
        return ans

    def action_matrix(self, A):
        r"""
        The integer matrix of the action on the flattened coordinates of a series of the matrix ``A`` (an
        :class:`ActionData` or the `n \times n` matrix over `K` of the old ``compute_action_data``).

        EXAMPLES::

            sage: from darmonpoints.series.mer import IntegerBackend, action_data
            sage: from darmonpoints.series.module import SeriesModule
            sage: M = SeriesModule(Qp(3, 5), 3, 2, "mer"); I = IntegerBackend(M)
            sage: I.action_matrix(action_data(M, matrix(ZZ, 2, 2, [1, 0, 3, 1])))
            [1 0]
            [0 1]
        """
        from sage.matrix.constructor import block_matrix, matrix

        if isinstance(A, ActionData):
            A = A.matrix()
        n, d, N = self.n, self.d, self.N
        if A.nrows() != n or A.ncols() != n:
            raise ValueError("Wrong size")
        coords = [[self.coordinates(a) for a in row] for row in A.rows()]
        As = [matrix(ZZ, n, n, [[c[s] for c in row] for row in coords]) for s in range(d)]
        if d == 1:
            return As[0]
        blocks = [[matrix(ZZ, n, n, 0) for l in range(d)] for r in range(d)]
        for r, s, l, c in self._structure:
            blocks[r][l] += c * As[s]
        return block_matrix(ZZ, blocks, subdivide=False) % N

    def act(self, F, B):
        r"""
        The action on ``F`` of the integer matrix ``B`` of :meth:`action_matrix` (not normalised).

        EXAMPLES::

            sage: from darmonpoints.series.mer import IntegerBackend, action_data
            sage: from darmonpoints.series.module import SeriesModule
            sage: M = SeriesModule(Qp(3, 5), 3, 2, "mer"); I = IntegerBackend(M); R = I.one[0].parent()
            sage: I.act([R([1, 3])], I.action_matrix(action_data(M, matrix(ZZ, 2, 2, [1, 1, 0, 1]))))
            [3*t + 7]
        """
        from sage.matrix.constructor import matrix

        n, d = self.n, self.d
        v = matrix(ZZ, 1, n * d, [c for f in F for c in f.padded_list(n)])
        w = ((v * B) % self.N).list()
        R = self._R
        return [R(w[r * n: (r + 1) * n]) for r in range(d)]
