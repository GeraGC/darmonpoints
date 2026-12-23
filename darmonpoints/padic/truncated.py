r"""
Truncated power series over p-adic fields with a certified precision per coefficient; logarithm and exponential
of principal units; polynomial evaluation, powers and reversion of power series (``padic.truncated``, L1, WP 1b3).

Successor of ``theta_additive.log_principal`` / ``exp_small`` / ``principal_part_log``, ``integrals.log_pseries``
(:func:`log_series`), ``meromorphic.evalpoly``, ``util.list_powers`` and ``util._series_revert``
(:func:`series_revert`); MAP rows 236, 283, 397 and 413.

**Precision contract.** Precisions and valuations are those of the parent, in units of its uniformizer
(`v(p) = e`). An element known to absolute precision `N` stands for each of its *lifts*, the exact values congruent
to it modulo `\pi^N`; an inexact zero `O(\pi^N)` is not zero. A value returned with absolute precision `M` is
congruent modulo `\pi^M` to the exact result for every lift of the inputs, and it never claims more digits than
Sage computes at the precision cap. The bounds are those of :class:`darmonpoints.core.precision.Certified`
(sums `\min(A, B)`; products `\min(v(a) + B, v(b) + A, A + B)` with `v = A` for a representative that vanishes
modulo `\pi^A`; inverse `A - 2v(a)`; exact rational factor `r`: `A + e\,v_p(r)`). The computations run on the
*representatives* (the digits below the precision, padded with zeros), so that Sage's own precision tracking
only records the losses due to the finite cap.

- :func:`log_principal`: `\log u` of a principal unit known to `A`: precision `\min_{j \ge 0}(p^j A - e j)`
  (the smallest valuation of a term of `\log(1 + O(\pi^A))`); `u = 1 + O(\pi^A)` needs `A \ge 1`.
- :func:`exp_small`: `\exp s` for `v(s) > e/(p-1)`, with `s` known to `N`: precision `N`; an inexact zero
  `O(\pi^N)` with `N \le e/(p-1)` raises :class:`~darmonpoints.core.errors.PrecisionError` (some lifts are outside
  the disc of convergence).
- :func:`principal_part_log`: `\log(w^{q-1})/(q-1)`; `w^{q-1}` is known to
  `\min_{0 \le j \le v_p(q-1)} (e(v_p(q-1) - j) + p^j A)` (`= A` when `p \nmid q - 1`).
- :class:`TruncatedSeries`: `\sum_{k<n} a_k t^k + O(t^n)` with one certified absolute precision per
  coefficient; exact zeros (precision ``+Infinity``) are *structural* (they make the `t`-adic bookkeeping exact,
  e.g. the constant term of a logarithm); every other coefficient is known to a finite precision. The arithmetic
  (sum, product, inverse, derivative, integral, `\log`, `\exp`, composition, reversion, evaluation) combines the
  bounds above coefficient by coefficient, so the result is certified whenever the inputs are.
- :func:`evalpoly`, :func:`list_powers`, :func:`series_revert` on Sage objects: the old functions, bit for bit
  (their precision is Sage's own tracking).

Bit for bit with the old functions: :func:`log_principal`, :func:`exp_small`, :func:`principal_part_log` and
:func:`log_series` for inputs known to the precision cap (same digits, same precision); for inputs known to fewer
digits the new value agrees with the old one to the smaller of the two precisions, and the new precision is the
certified one (the old functions over-claimed in the cases listed in ``README.md``).

The representation of :class:`TruncatedSeries` is convertible to the flat integer buffers of the kernels
(:meth:`TruncatedSeries.to_flat`, :meth:`TruncatedSeries.from_flat`): `n d` integers, the coordinates of
`\pi^{-s} a_k` in the `\ZZ_p`-basis of `O_K` of :class:`darmonpoints.padic.integers.OKCoordinates`, reduced
modulo the moduli of `\pi^N O_K`, with a common shift `s \le 0`.

No module-level mutable state: the tables of inverses `1/k` of the old ``theta_additive._inverse_integers``
(a per-field ``cached_function``) are rebuilt per call.

EXAMPLES::

    sage: from darmonpoints.padic.truncated import log_principal, exp_small, TruncatedSeries
    sage: K = Qq(5^2, 10, names='g')
    sage: u = K(1 + 5 * K.gen())
    sage: log_principal(u) == u.log()
    True
    sage: exp_small(log_principal(u)) == u
    True
    sage: f = TruncatedSeries(K, [1, 5, 3], 3)
    sage: (f.log().exp() - f).precisions()
    [10, 11, 10]
"""

from math import log as _ln

from sage.rings.infinity import Infinity
from sage.rings.integer import Integer
from sage.rings.integer_ring import Z as ZZ
from sage.rings.rational import Rational
from sage.rings.rational_field import Q as QQ

from ..core.errors import PrecisionError

__all__ = [
    "TruncatedSeries",
    "evalpoly",
    "exp_small",
    "list_powers",
    "log_bound",
    "log_principal",
    "log_series",
    "power_bound",
    "principal_part_log",
    "series_revert",
]


def _pe(K):
    r"""
    The prime `p` and the absolute ramification index `e` of the p-adic ring ``K``, as python integers.
    """
    try:
        e = K.absolute_e()
    except AttributeError:
        e = K.ramification_index()
    return int(K.prime()), int(e)


def _vp(n, p):
    r"""
    `v_p(n)` of a nonzero rational.
    """
    return int(QQ(n).valuation(p))


def log_bound(p, e, r):
    r"""
    The smallest valuation of a term of `\log(1 + z)` for `v(z) \geq r > 0`: `\min_{j \geq 0} (p^j r - e j)`
    (the term `z^k/k`, `k = m p^j`, has valuation at least `p^j r - e j`). It is the precision of `\log u` for a
    principal unit `u` known to absolute precision `r`.

    EXAMPLES::

        sage: from darmonpoints.padic.truncated import log_bound
        sage: log_bound(5, 1, 3), log_bound(2, 1, 1), log_bound(2, 2, 1), log_bound(2, 2, 2)
        (3, 1, 0, 2)

    Ramified, `e \geq 3`: over `\QQ_3(3^{1/3})`, `\log(1 + O(\pi))` is only `O(\pi^0)` (the term `z^3/3` has
    valuation `3 - 3 = 0`)::

        sage: log_bound(3, 3, 1), log_bound(3, 3, 2), log_bound(2, 4, 1), log_bound(5, 5, 1)
        (0, 2, -4, 0)
    """
    if r <= 0:
        raise ValueError("log_bound needs r > 0")
    bound, pj, j = r, 1, 0
    # p^j r - e j decreases as long as p^j r (p - 1) < e
    while pj * r * (p - 1) <= e:
        pj, j = pj * p, j + 1
        bound = min(bound, pj * r - e * j)
    return bound


def power_bound(p, e, m, A):
    r"""
    A lower bound for `v((w + \delta)^m - w^m)` when `w` is a unit and `v(\delta) \geq A > 0`, `m \geq 1`:
    `\min_{0 \leq j \leq v_p(m)} (e (v_p(m) - j) + p^j A)` (from `v_p\binom{m}{k} \geq v_p(m) - v_p(k)`).

    EXAMPLES::

        sage: from darmonpoints.padic.truncated import power_bound
        sage: power_bound(5, 1, 24, 3), power_bound(5, 1, 25, 1), power_bound(2, 2, 4, 1)
        (3, 3, 4)
    """
    if m < 1:
        raise ValueError("power_bound needs m >= 1")
    k = _vp(m, p)
    return min(e * (k - j) + p**j * A for j in range(k + 1))


def _work_field(K):
    r"""
    The field in which the logarithm and exponential are computed (the fraction field of a p-adic ring: the
    old functions raised ``ValueError`` there as soon as a term ``1/k`` had `p | k`).
    """
    return K if K.is_field() else K.fraction_field()


def _inverse_integers(K, n):
    r"""
    The list ``[None, 1/1, 1/2, ..., 1/n]`` of elements of ``K`` (as the old ``theta_additive._inverse_integers``,
    without its module-level cache).
    """
    return [None] + [K(QQ(1) / k) for k in range(1, n + 1)]


def log_principal(u, prec=None):
    r"""
    Logarithm of a principal unit ``u`` (`u \equiv 1` modulo the maximal ideal), with the power series of
    `\log(1 + y)`, to absolute precision ``prec`` (default: that of ``u``), never more than certified.

    The certified precision is ``log_bound(p, e, A)`` for ``u`` known to `A` (equal to `A` when `e = 1`). Bit for
    bit with ``theta_additive.log_principal`` for ``u`` known to the precision cap. ``ValueError`` if ``u`` is not a
    principal unit; :class:`~darmonpoints.core.errors.PrecisionError` for ``u = 1 + O(pi^A)`` with `A < 1`.

    EXAMPLES::

        sage: from darmonpoints.padic.truncated import log_principal
        sage: K = Qq(5^2, 10, names='g')
        sage: u = K(1 + 5 * K.gen())
        sage: log_principal(u) == u.log()
        True

    The bound is sound but not always tight: over `\QQ_2(\sqrt 2)`, `\log(1 + O(\pi))` is `O(\pi)` (the two
    terms of valuation 0 cancel modulo `\pi`, the residue field being `\GF{2}`), and the bound gives `O(\pi^0)` (the
    old function returned `O(\pi)`); it is the only case with `e \le 2` where the bound is below `A`::

        sage: L = Qp(2, 10).extension(QQ['x']([-2, 0, 1]), names='pi')
        sage: log_principal(L(1).add_bigoh(1))
        O(pi^0)
    """
    K0 = u.parent()
    p, e = _pe(K0)
    A = u.precision_absolute()
    if prec is None or prec == Infinity:
        prec = A
    y = u - 1
    if y.is_zero():
        # every lift is 1 + z with v(z) >= A
        if A < 1:
            raise PrecisionError("log_principal: %s is not known to be a principal unit" % u)
        return K0(0).add_bigoh(min(prec, log_bound(p, e, A)))
    vy = y.valuation()
    if vy <= 0:
        raise ValueError("Not a principal unit")
    K = _work_field(K0)
    y = K(u).lift_to_precision() - 1
    # The k-th term has valuation k * vy - e * v_p(k) >= f(k) = k * vy - e * log_p(k), and f is increasing for
    # k >= e / (vy * ln(p)). Stop when all the remaining terms are negligible (as the old function).
    lnp = float(_ln(p))
    kmax = 1
    while kmax * vy * lnp < e or (kmax + 1) * vy - e * float(_ln(kmax + 1)) / lnp < prec:
        kmax += 1
    inv = _inverse_integers(K, kmax)
    # Horner: log(1+y) = y (1 - y (1/2 - y (1/3 - ...)))
    ans = inv[kmax]
    for k in range(kmax - 1, 0, -1):
        ans = inv[k] - y * ans
    ans = (y * ans).add_bigoh(min(prec, log_bound(p, e, A)))
    return ans if K is K0 else K0(ans)


def exp_small(s, prec=None):
    r"""
    Exponential of ``s``, `v(s) > e/(p-1)`, to absolute precision ``prec`` (default: that of ``s``, at most the
    precision cap), never more than certified (the precision `N` of ``s``).

    Bit for bit with ``theta_additive.exp_small`` for ``s`` known to the precision cap. ``ValueError`` if
    `v(s) \leq e/(p-1)`; :class:`~darmonpoints.core.errors.PrecisionError` if ``s = O(pi^N)`` with
    `N \leq e/(p-1)` (the old function returned `1 + O(\pi^N)`, although `\exp` diverges at some lifts).

    EXAMPLES::

        sage: from darmonpoints.padic.truncated import exp_small, log_principal
        sage: K = Qq(5^2, 10, names='g')
        sage: u = K(1 + 5 * K.gen())
        sage: exp_small(log_principal(u)) == u
        True
        sage: exp_small(Qp(2, 10)(0).add_bigoh(1))
        Traceback (most recent call last):
        ...
        PrecisionError: exp_small: O(2) is not known to be in the disc of convergence
    """
    K0 = s.parent()
    p, e = _pe(K0)
    N = s.precision_absolute()
    if prec is None or prec == Infinity:
        prec = min(N, K0.precision_cap())
    if s.is_zero():
        if N != Infinity and N * (p - 1) <= e:
            raise PrecisionError("exp_small: %s is not known to be in the disc of convergence" % s)
        return K0(1).add_bigoh(min(prec, N))
    vs = s.valuation()
    if vs * (p - 1) <= e:
        raise ValueError("exp does not converge")
    K = _work_field(K0)
    s = K(s).lift_to_precision()
    # The k-th term has valuation k * vs - e * v_p(k!) >= k * vs - e * (k - 1) / (p - 1), which is increasing in k.
    kmax = 1
    while (kmax + 1) * vs - e * QQ(kmax) / (p - 1) < prec:
        kmax += 1
    inv = _inverse_integers(K, kmax)
    # Horner: exp(s) = 1 + s (1 + s/2 (1 + s/3 (...)))
    ans = K(1)
    for k in range(kmax, 0, -1):
        ans = 1 + s * inv[k] * ans
    ans = ans.add_bigoh(min(prec, N))
    return ans if K is K0 else K0(ans)


def principal_part_log(w, q):
    r"""
    For a unit ``w``, the logarithm of its principal part `w/\omega(w)` (`\omega` the Teichmueller lift), computed
    as `\log(w^{q-1})/(q-1)`; ``q`` is the cardinality of the residue field (any `q \ge 2` with `w^{q-1}` a
    principal unit). Certified precision: :func:`log_principal` of `w^{q-1}` known to :func:`power_bound`.

    EXAMPLES::

        sage: from darmonpoints.padic.truncated import principal_part_log, log_principal
        sage: K = Qq(5^2, 10, names='g')
        sage: w = K.gen() + 5
        sage: principal_part_log(w, 25) == log_principal(w / K.teichmuller(w))
        True
    """
    K = w.parent()
    p, e = _pe(K)
    m = ZZ(q) - 1
    if m < 1:
        raise ValueError("principal_part_log: q must be at least 2")
    if w.is_zero() or w.valuation() != 0:
        raise ValueError("Not a principal unit")
    A = w.precision_absolute()
    W = w.lift_to_precision() ** m
    W = W.add_bigoh(power_bound(p, e, m, A))
    return log_principal(W) / m


def evalpoly(poly, x, prec=None, check=True):
    r"""
    The value at ``x`` of the polynomial with coefficient list ``poly`` (low degree first), keeping the terms of
    degree ``< prec`` (default: all), by Horner's rule (successor of ``meromorphic.evalpoly``, bit for bit; the
    precision is Sage's own tracking). With ``check``, ``ValueError`` if `v(x) < 0` (the old function asserted it).

    EXAMPLES::

        sage: from darmonpoints.padic.truncated import evalpoly
        sage: K = Qp(5, 10)
        sage: evalpoly([K(1), K(2), K(3)], K(5))
        1 + 2*5 + 3*5^2 + O(5^10)
        sage: evalpoly([K(1), K(2), K(3)], K(5), prec=2)
        1 + 2*5 + O(5^10)
    """
    if prec is None:
        prec = len(poly)
    if len(poly) == 0:
        return 0
    poly = poly[:prec]
    K = x.parent()
    P0 = poly[0].parent()
    if P0 is not K:
        K = (P0(1) * K(1)).parent()
        x = K(x)
    if P0 is not K or any(a.parent() is not K for a in poly):
        poly = [K(a) for a in poly]
    if check and x.valuation() < 0:
        raise ValueError("evalpoly: x must be integral")
    result = K(0)
    for a in reversed(poly):
        result *= x
        result += a
    return result


def list_powers(x, M):
    r"""
    The list `[1, x, x^2, \ldots, x^M]` (successor of ``util.list_powers``, bit for bit; ``None`` for ``None``).

    EXAMPLES::

        sage: from darmonpoints.padic.truncated import list_powers
        sage: list_powers(Qp(3, 5)(3), 3)
        [1 + O(3^5), 3 + O(3^6), 3^2 + O(3^7), 3^3 + O(3^8)]
    """
    if x is None:
        return x
    plist = [x.parent()(1)]
    for i in range(M):
        plist.append(x * plist[-1])
    return plist


def series_revert(f):
    r"""
    The compositional inverse of the power series ``f``: :meth:`TruncatedSeries.revert` (certified) for a
    :class:`TruncatedSeries`; for a Sage power series, Sage's ``revert`` (``reverse`` in older versions), as the
    old ``util._series_revert`` (bit for bit).

    EXAMPLES::

        sage: from darmonpoints.padic.truncated import series_revert
        sage: R.<q> = PowerSeriesRing(QQ)
        sage: series_revert(q + q^2 + O(q^5))
        q - q^2 + 2*q^3 - 5*q^4 + O(q^5)
    """
    if isinstance(f, TruncatedSeries):
        return f.revert()
    try:
        revert = f.revert
    except AttributeError:
        revert = f.reverse
    return revert()


def log_series(x, prec):
    r"""
    The series `\log(1 - x t) = -\sum_{m \geq 1} x^m t^m / m` modulo `t^{prec + 1}`, as a :class:`TruncatedSeries`
    over the parent of ``x`` (successor of ``integrals.log_pseries(R, x, prec)``, which returns the same
    coefficients as an element of ``R``). ``ValueError`` if `v(x) \leq 0`. Coefficient `m` is certified to
    `(m-1) v(x) + N - e v_p(m)` for ``x`` known to `N`; the constant term is an exact zero.

    EXAMPLES::

        sage: from darmonpoints.padic.truncated import log_series
        sage: log_series(Qp(5, 6)(5), 2).coefficients()
        [0, 4*5 + 4*5^2 + 4*5^3 + 4*5^4 + 4*5^5 + 4*5^6 + O(5^7), 2*5^2 + 2*5^3 + 2*5^4 + 2*5^5 + 2*5^6 + 2*5^7 + O(5^8)]
    """
    if x.valuation() <= 0:
        raise ValueError("Valuation problem")
    K = _work_field(x.parent())
    x = K(x)
    p, e = _pe(K)
    N = x.precision_absolute()
    prec = int(prec)
    if x.is_zero() and N == Infinity:
        return TruncatedSeries(K, [], prec + 1)
    xr = x.lift_to_precision()
    vx = N if xr.is_zero() else int(xr.valuation())
    coeffs, precs = [K.zero()], [Infinity]
    xpow = None
    for m in range(1, prec + 1):
        xpow = xr if m == 1 else xpow * xr
        c = -(xpow / QQ(m))
        bound = (m - 1) * vx + N - e * _vp(m, p)
        c, A = _fix(c, bound)
        coeffs.append(c)
        precs.append(A)
    return TruncatedSeries._make(K, coeffs, precs, prec + 1)


# ---------------------------------------------------------------------------------------------------------------
# Scalar bookkeeping. A coefficient is a pair (rep, A): rep an element of K whose digits beyond A are zero, A an
# int, or +Infinity for a structural (exact) zero, whose rep is the exact zero.


def _fix(y, bound):
    r"""
    The pair (representative, precision) of a computed element ``y``: precision ``min(bound, Sage's precision of
    y)``, representative ``y`` modulo `\pi^{precision}` padded with zeros.
    """
    T = y.precision_absolute()
    A = bound if bound < T else T
    if A == Infinity:
        return y, Infinity
    A = int(A)
    return y.add_bigoh(A).lift_to_precision(), A


def _val(rep, A):
    r"""
    The valuation used in the product bound: that of ``rep``, or ``A`` if ``rep`` vanishes modulo `\pi^A`.
    """
    return A if rep.is_zero() else int(rep.valuation())


def _dot(K, terms):
    r"""
    `\sum x_i y_i` for ``terms`` a list of ``(x, X, vx, y, Y, vy)``, structural zeros skipped; returns ``(rep, A)``.
    """
    s, bound = None, Infinity
    for x, X, vx, y, Y, vy in terms:
        if X == Infinity or Y == Infinity:
            continue
        t = x * y
        s = t if s is None else s + t
        b = min(vx + Y, vy + X, X + Y)
        if b < bound:
            bound = b
    if s is None:
        return K.zero(), Infinity
    return _fix(s, bound)


def _scale(x, X, r, p, e):
    r"""
    ``x * r`` for an exact rational ``r``.
    """
    if X == Infinity or r == 0:
        return x.parent().zero(), Infinity
    return _fix(x * r, X + e * _vp(r, p))


class TruncatedSeries:
    r"""
    A truncated power series `\sum_{k < n} a_k t^k + O(t^n)` over a p-adic field `K`, each coefficient with a
    certified absolute precision (see the module documentation).

    INPUT:

    - ``K`` -- a p-adic field;
    - ``coefficients`` -- a list of elements of ``K`` (missing ones up to ``n`` are exact zeros);
    - ``n`` -- the `t`-adic precision (default: the length of ``coefficients``);
    - ``precisions`` -- optional list of absolute precisions (at most those of the coefficients; default: theirs).
      ``+Infinity`` is allowed only for exact zeros, which are structural.

    EXAMPLES::

        sage: from darmonpoints.padic.truncated import TruncatedSeries
        sage: K = Qp(5, 10)
        sage: f = TruncatedSeries(K, [1, 5, K(2).add_bigoh(3)], 4); f
        (1 + O(5^10)) + (5 + O(5^11))*t + (2 + O(5^3))*t^2 + 0*t^3 + O(t^4)
        sage: f.precisions()
        [10, 11, 3, +Infinity]
        sage: (f * f).precisions()
        [10, 11, 3, 4]
        sage: g = f.inverse(); (f * g).coefficients()
        [1 + O(5^10), O(5^11), O(5^3), O(5^4)]
    """

    __slots__ = ("_K", "_c", "_A", "_n", "_p", "_e")

    def __init__(self, K, coefficients, n=None, precisions=None):
        if not K.is_field():
            raise TypeError("TruncatedSeries needs a p-adic field (use its fraction field)")
        coefficients = list(coefficients)
        n = len(coefficients) if n is None else int(n)
        if n < 0:
            raise ValueError("negative t-adic precision")
        coefficients = coefficients[:n] + [K.zero()] * max(0, n - len(coefficients))
        if precisions is None:
            precisions = [None] * n
        else:
            precisions = list(precisions)[:n] + [None] * max(0, n - len(precisions))
        reps, precs = [], []
        for a, A in zip(coefficients, precisions):
            a = K(a)
            known = a.precision_absolute()
            if A is None:
                A = known
            elif A > known:
                raise PrecisionError("the coefficient %s is only known to precision %s" % (a, known))
            if A == Infinity:
                reps.append(a)
                precs.append(Infinity)
            else:
                A = int(A)
                reps.append(a.add_bigoh(A).lift_to_precision())
                precs.append(A)
        self._K, self._c, self._A, self._n = K, reps, precs, n
        self._p, self._e = _pe(K)

    @classmethod
    def _make(cls, K, reps, precs, n):
        ans = cls.__new__(cls)
        ans._K, ans._c, ans._A, ans._n = K, reps, precs, n
        ans._p, ans._e = _pe(K)
        return ans

    @classmethod
    def from_sage(cls, f, n=None):
        r"""
        The truncated series of a Sage power series or polynomial ``f`` over a p-adic field (``n`` defaults to
        ``f.prec()`` for a power series of finite precision, else to the number of coefficients).

        EXAMPLES::

            sage: from darmonpoints.padic.truncated import TruncatedSeries
            sage: R.<t> = PowerSeriesRing(Qp(5, 10))
            sage: TruncatedSeries.from_sage(1 + 5*t + O(t^3)).precisions()
            [10, 11, +Infinity]
        """
        if n is None:
            try:
                n = f.prec()
            except AttributeError:
                n = Infinity
            if n == Infinity:
                n = len(f.list())
        return cls(f.base_ring(), f.padded_list(n) if hasattr(f, "padded_list") else f.list()[:n], n)

    # -- accessors --------------------------------------------------------------------------------------------

    def base_ring(self):
        return self._K

    def prec(self):
        r"""
        The `t`-adic precision `n` (the series is known modulo `t^n`).
        """
        return self._n

    def __len__(self):
        return self._n

    def coefficients(self):
        r"""
        The coefficients `a_0, \ldots, a_{n-1}` as elements of `K` with their certified precision (structural
        zeros as exact zeros).
        """
        return [c if A == Infinity else c.add_bigoh(A) for c, A in zip(self._c, self._A)]

    def __getitem__(self, k):
        if not 0 <= k < self._n:
            raise IndexError("coefficient %s of a series known modulo t^%s" % (k, self._n))
        c, A = self._c[k], self._A[k]
        return c if A == Infinity else c.add_bigoh(A)

    def precisions(self):
        r"""
        The certified absolute precisions of the coefficients (``+Infinity`` for structural zeros).
        """
        return list(self._A)

    def valuations(self):
        r"""
        The valuations of the coefficients (the precision for a coefficient that vanishes modulo it).
        """
        return [_val(c, A) for c, A in zip(self._c, self._A)]

    def relative_precisions(self):
        r"""
        The relative precisions (absolute precision minus valuation; ``+Infinity`` for structural zeros).
        """
        return [A if A == Infinity else A - v for A, v in zip(self._A, self.valuations())]

    def order(self):
        r"""
        The index of the first coefficient that is not a structural zero (`n` if there is none).
        """
        return next((k for k, A in enumerate(self._A) if A != Infinity), self._n)

    def __repr__(self):
        terms = []
        for k, a in enumerate(self.coefficients()):
            s = "0" if (self._A[k] == Infinity) else "(%s)" % a
            terms.append(s if k == 0 else "%s*t" % s if k == 1 else "%s*t^%s" % (s, k))
        terms.append("O(t^%s)" % self._n)
        return " + ".join(terms)

    def power_series(self, R=None):
        r"""
        The Sage power series ``sum a_k t^k + O(t^n)`` (in ``R``, default ``PowerSeriesRing(K, 't')``).
        """
        if R is None:
            from sage.rings.power_series_ring import PowerSeriesRing

            R = PowerSeriesRing(self._K, "t")
        return R(self.coefficients()).add_bigoh(self._n)

    def truncate(self, m):
        r"""
        The series modulo `t^m` (`m \leq n`).
        """
        m = min(int(m), self._n)
        return TruncatedSeries._make(self._K, self._c[:m], self._A[:m], m)

    # -- ring operations --------------------------------------------------------------------------------------

    def _check(self, other):
        if not isinstance(other, TruncatedSeries) or other._K is not self._K:
            raise TypeError("series over different fields")

    def __neg__(self):
        return TruncatedSeries._make(self._K, [-c for c in self._c], list(self._A), self._n)

    def __add__(self, other):
        self._check(other)
        m = min(self._n, other._n)
        reps, precs = [], []
        for k in range(m):
            A, B = self._A[k], other._A[k]
            if A == Infinity and B == Infinity:
                reps.append(self._K.zero())
                precs.append(Infinity)
            else:
                c, P = _fix(self._c[k] + other._c[k], min(A, B))
                reps.append(c)
                precs.append(P)
        return TruncatedSeries._make(self._K, reps, precs, m)

    def __sub__(self, other):
        return self + (-other)

    def _terms(self):
        return [(c, A, _val(c, A)) for c, A in zip(self._c, self._A)]

    def __mul__(self, other):
        if isinstance(other, TruncatedSeries):
            self._check(other)
            m = min(self._n + other.order(), other._n + self.order())
            return self._convolve(self._terms(), other._terms(), m)
        if isinstance(other, (int, Integer, Rational)):
            r = QQ(other)
            out = [_scale(c, A, r, self._p, self._e) for c, A in zip(self._c, self._A)]
        else:
            y = self._K(other)
            Y = y.precision_absolute()
            if Y == Infinity:  # an exact zero
                out = [(self._K.zero(), Infinity)] * self._n
            else:
                y, Y = _fix(y, Y)
                vy = _val(y, Y)
                out = [_dot(self._K, [(c, A, _val(c, A), y, Y, vy)]) for c, A in zip(self._c, self._A)]
        return TruncatedSeries._make(self._K, [c for c, _ in out], [A for _, A in out], self._n)

    __rmul__ = __mul__

    def _convolve(self, a, b, m):
        r"""
        The first ``m`` coefficients of the product of the coefficient lists ``a``, ``b`` (triples (rep, A, v));
        the caller guarantees that they are determined.
        """
        K = self._K
        na, nb = len(a), len(b)
        reps, precs = [], []
        for k in range(m):
            lo, hi = max(0, k - nb + 1), min(k, na - 1)
            c, P = _dot(K, [a[i] + b[k - i] for i in range(lo, hi + 1)])
            reps.append(c)
            precs.append(P)
        return TruncatedSeries._make(K, reps, precs, m)

    def derivative(self):
        r"""
        `\sum k a_k t^{k-1} + O(t^{n-1})`.
        """
        out = [_scale(self._c[k], self._A[k], k, self._p, self._e) for k in range(1, self._n)]
        return TruncatedSeries._make(self._K, [c for c, _ in out], [A for _, A in out], max(0, self._n - 1))

    def integral(self):
        r"""
        `\sum a_k t^{k+1}/(k+1) + O(t^{n+1})`, with an exact zero constant term.
        """
        out = [(self._K.zero(), Infinity)]
        out += [_scale(self._c[k], self._A[k], QQ(1) / (k + 1), self._p, self._e) for k in range(self._n)]
        return TruncatedSeries._make(self._K, [c for c, _ in out], [A for _, A in out], self._n + 1)

    def inverse(self):
        r"""
        `1/f`; needs `a_0` nonzero modulo its precision (otherwise ``PrecisionError``; ``ZeroDivisionError`` for a
        structural zero).

        EXAMPLES::

            sage: from darmonpoints.padic.truncated import TruncatedSeries
            sage: K = Qp(3, 8)
            sage: TruncatedSeries(K, [3, 1], 3).inverse()
            (3^-1 + O(3^7)) + (2*3^-2 + 2*3^-1 + 2 + 2*3 + 2*3^2 + 2*3^3 + 2*3^4 + 2*3^5 + O(3^6))*t + (3^-3 + O(3^5))*t^2 + O(t^3)
        """
        K, n = self._K, self._n
        if n == 0:
            return self
        c0, A0 = self._c[0], self._A[0]
        if A0 == Infinity:
            raise ZeroDivisionError("the constant term is zero")
        v0 = _val(c0, A0)
        if v0 >= A0:
            raise PrecisionError("cannot invert a series whose constant term vanishes modulo its precision")
        g0, G0 = _fix(~c0, A0 - 2 * v0)
        f = self._terms()
        g = [(g0, G0, _val(g0, G0))]
        for k in range(1, n):
            s, S = _dot(K, [f[i] + g[k - i] for i in range(1, k + 1)])
            if S == Infinity:
                g.append((K.zero(), Infinity, Infinity))
                continue
            s, S = _dot(K, [(-s, S, _val(s, S)) + g[0]])
            g.append((s, S, _val(s, S)))
        return TruncatedSeries._make(K, [c for c, _, _ in g], [A for _, A, _ in g], n)

    def dlog(self):
        r"""
        The logarithmic derivative `f'/f + O(t^{n-1})`.
        """
        return (self.derivative() * self.inverse()).truncate(self._n - 1)

    def log(self):
        r"""
        `\log f = \log a_0 + \int f'/f`, for `a_0` a principal unit (:func:`log_principal`).

        EXAMPLES::

            sage: from darmonpoints.padic.truncated import TruncatedSeries
            sage: K = Qp(5, 10)
            sage: TruncatedSeries(K, [1, 5], 3).log()
            (O(5^10)) + (5 + O(5^11))*t + (2*5^2 + 2*5^3 + 2*5^4 + 2*5^5 + 2*5^6 + 2*5^7 + 2*5^8 + 2*5^9 + 2*5^10 + 2*5^11 + O(5^12))*t^2 + O(t^3)
        """
        if self._n == 0:
            return self
        L0, A0 = _fix(log_principal(self[0]), Infinity)
        h = self.dlog().integral()
        h._c[0], h._A[0] = L0, A0
        return h

    def exp(self):
        r"""
        `\exp f = \exp(a_0) \exp(f - a_0)`; `a_0` a structural zero or in the disc of convergence
        (:func:`exp_small`). The recursion `E_k = \frac1k \sum_{i=1}^k i a_i E_{k-i}`, `E_0 = 1`.

        EXAMPLES::

            sage: from darmonpoints.padic.truncated import TruncatedSeries
            sage: K = Qp(5, 10)
            sage: f = TruncatedSeries(K, [0, 5], 3).exp(); f
            (1 + O(5^10)) + (5 + O(5^11))*t + (3*5^2 + 2*5^3 + 2*5^4 + 2*5^5 + 2*5^6 + 2*5^7 + 2*5^8 + 2*5^9 + 2*5^10 + 2*5^11 + O(5^12))*t^2 + O(t^3)
        """
        K, n = self._K, self._n
        if n == 0:
            return self
        one, ONE = _fix(K(1), Infinity)
        E = [(one, ONE, 0)]
        a = self._terms()
        for k in range(1, n):
            terms = []
            for i in range(1, k + 1):
                c, A = _scale(a[i][0], a[i][1], i, self._p, self._e)
                terms.append((c, A, _val(c, A)) + E[k - i])
            s, S = _dot(K, terms)
            s, S = _scale(s, S, QQ(1) / k, self._p, self._e)
            E.append((s, S, _val(s, S)))
        ans = TruncatedSeries._make(K, [c for c, _, _ in E], [A for _, A, _ in E], n)
        if self._A[0] == Infinity:
            return ans
        return ans * exp_small(self[0])

    def compose(self, g):
        r"""
        `f(g(t))` for a series ``g`` whose constant term is a structural zero; known modulo
        `t^{\min(r n_f, n_g)}`, `r` the order of ``g``.

        EXAMPLES::

            sage: from darmonpoints.padic.truncated import TruncatedSeries
            sage: K = Qp(7, 6)
            sage: f = TruncatedSeries(K, [1, 1, 1], 3); g = TruncatedSeries(K, [0, 7, 1], 4)
            sage: f.compose(g)
            (1 + O(7^6)) + (7 + O(7^7))*t + (1 + 7^2 + O(7^6))*t^2 + O(t^3)
        """
        self._check(g)
        if g._A and g._A[0] != Infinity:
            raise ValueError("compose: the constant term of g must be an exact zero")
        K = self._K
        r = g.order()
        m = min(r * self._n, g._n)
        if m == 0 or self._n == 0:
            return TruncatedSeries._make(K, [], [], m)
        gl = g._terms()[:m]
        zero = (K.zero(), Infinity, Infinity)
        f = self._terms()
        res = [f[self._n - 1]] + [zero] * (m - 1)
        for k in range(self._n - 2, -1, -1):
            prod = self._convolve(res, gl, m)
            c, A = prod._c[0], prod._A[0]
            fk = f[k]
            if not (A == Infinity and fk[1] == Infinity):
                c, A = _fix(c + fk[0], min(A, fk[1]))
            prod._c[0], prod._A[0] = c, A
            res = prod._terms()
        return TruncatedSeries._make(K, [c for c, _, _ in res], [A for _, A, _ in res], m)

    def revert(self):
        r"""
        The compositional inverse `g` (`f(g(t)) = g(f(t)) = t`) modulo `t^n`. Needs `a_0` a structural zero
        (``PrecisionError`` for an inexact zero, ``ValueError`` otherwise) and `a_1` invertible.
        Coefficient by coefficient: `g_m = (\delta_{m1} - \sum_{j=2}^m a_j [t^m] g^j) / a_1`.

        EXAMPLES::

            sage: from darmonpoints.padic.truncated import TruncatedSeries
            sage: K = Qp(5, 10)
            sage: f = TruncatedSeries(K, [0, 1, 1], 4)
            sage: g = f.revert(); g
            0 + (1 + O(5^10))*t + (4 + 4*5 + 4*5^2 + 4*5^3 + 4*5^4 + 4*5^5 + 4*5^6 + 4*5^7 + 4*5^8 + 4*5^9 + O(5^10))*t^2 + (2 + O(5^10))*t^3 + O(t^4)
            sage: f.compose(g).coefficients()
            [0, 1 + O(5^10), O(5^10), O(5^10)]
        """
        K, n = self._K, self._n
        if n == 0:
            return self
        c0, A0 = self._c[0], self._A[0]
        if A0 != Infinity:
            if c0.is_zero():
                raise PrecisionError("revert: the constant term is only known to be O(pi^%s)" % A0)
            raise ValueError("revert: the constant term is not zero")
        zero = (K.zero(), Infinity, Infinity)
        if n == 1:
            return TruncatedSeries._make(K, [K.zero()], [Infinity], 1)
        c1, A1 = self._c[1], self._A[1]
        if A1 == Infinity:
            raise ValueError("revert: the linear coefficient is zero")
        v1 = _val(c1, A1)
        if v1 >= A1:
            raise PrecisionError("revert: the linear coefficient vanishes modulo its precision")
        i1, I1 = _fix(~c1, A1 - 2 * v1)
        inv1 = (i1, I1, _val(i1, I1))
        f = self._terms()
        g = [zero] * n
        g[1] = inv1
        # P[j][m] = [t^m] g^j for 2 <= j <= m < n (zero for m < j); P[1] = g
        P = [None, g] + [[zero] * n for _ in range(2, n)]
        for m in range(2, n):
            for j in range(2, m + 1):
                c, A = _dot(K, [g[i] + P[j - 1][m - i] for i in range(1, m - j + 2)])
                P[j][m] = (c, A, _val(c, A))
            s, S = _dot(K, [f[j] + P[j][m] for j in range(2, m + 1)])
            if S != Infinity:
                c, A = _dot(K, [(-s, S, _val(s, S)) + inv1])
                g[m] = (c, A, _val(c, A))
        return TruncatedSeries._make(K, [c for c, _, _ in g], [A for _, A, _ in g], n)

    def __call__(self, x, tail=None):
        r"""
        The value at ``x`` (`v(x) \geq 0`, else ``ValueError``) of `\sum_{k<n} a_k x^k`, certified for every lift of
        the coefficients and of ``x``. With ``tail`` a lower bound for the valuations of all the unknown
        coefficients `a_k`, `k \geq n` (and the series convergent at ``x``), the value of the whole series: the
        precision is also at most ``tail + n v(x)``.

        EXAMPLES::

            sage: from darmonpoints.padic.truncated import TruncatedSeries
            sage: K = Qp(5, 10)
            sage: f = TruncatedSeries(K, [1, 1, 1], 3)
            sage: f(K(5)), f(K(5), tail=0)
            (1 + 5 + 5^2 + O(5^10), 1 + 5 + 5^2 + O(5^3))
            sage: f(K(5).add_bigoh(4))
            1 + 5 + 5^2 + O(5^4)
        """
        K = self._K
        x = K(x)
        X = x.precision_absolute()
        if X == Infinity:  # the exact zero
            if self._n == 0:
                val, bound = K.zero(), Infinity
            else:
                val, bound = self._c[0], self._A[0]
            if tail is not None and self._n == 0:
                bound = min(bound, tail)
            return val if bound == Infinity else val.add_bigoh(bound)
        xr, X = _fix(x, X)
        vx = _val(xr, X)
        if vx < 0:
            raise ValueError("TruncatedSeries: x must be integral")
        bound = Infinity
        val = K.zero()
        for k in range(self._n - 1, -1, -1):
            val = val * xr + self._c[k]
        for k, (c, A) in enumerate(zip(self._c, self._A)):
            if A == Infinity:
                continue
            b = A + k * vx
            if k >= 1:
                b = min(b, _val(c, A) + (k - 1) * vx + X)
            bound = min(bound, b)
        if tail is not None:
            bound = min(bound, tail + self._n * vx)
        return val if bound == Infinity else val.add_bigoh(bound)

    # -- flat integer buffers ---------------------------------------------------------------------------------

    def to_flat(self, N, O=None):
        r"""
        ``(buf, shift)``: ``buf`` the flat list of the `n d` integer coordinates of `\pi^{-shift} a_k` in the
        `\ZZ_p`-basis of `O_K` of ``O`` (default ``ok_coordinates(K)``), each reduced modulo the corresponding
        modulus of `\pi^N O_K`; ``shift`` `= \min(0, \min_k v(a_k))`. The precisions are not part of the buffer
        (see :meth:`precisions`); the digits beyond each precision are zeros.

        EXAMPLES::

            sage: from darmonpoints.padic.truncated import TruncatedSeries
            sage: K = Qp(5, 10)
            sage: f = TruncatedSeries(K, [K(1)/5, 7], 2)
            sage: buf, shift = f.to_flat(3); buf, shift
            ([1, 35], -1)
            sage: TruncatedSeries.from_flat(K, buf, 3, shift).coefficients()
            [5^-1 + O(5^2), 2 + 5 + O(5^2)]
        """
        if O is None:
            from .integers import ok_coordinates

            O = ok_coordinates(self._K)
        vals = [v for v, A in zip(self.valuations(), self._A) if A != Infinity]
        shift = min([0] + vals)
        scale = self._K.uniformizer() ** (-shift) if shift else None
        mods = O.moduli(N)
        buf = []
        for c in self._c:
            y = c * scale if scale is not None else c
            buf += [ZZ(a) % m for a, m in zip(O.coords(y), mods)]
        return buf, shift

    @classmethod
    def from_flat(cls, K, buf, N, shift=0, precisions=None, n=None, O=None):
        r"""
        The inverse of :meth:`to_flat`: coefficient `k` is `\pi^{shift}` times the element of the coordinates
        ``buf[k d : (k+1) d]`` modulo `\pi^N`, with precision ``N + shift`` (or ``precisions[k]`` if smaller).
        """
        if O is None:
            from .integers import ok_coordinates

            O = ok_coordinates(K)
        d = O.d
        if n is None:
            n = len(buf) // d
        scale = K.uniformizer() ** shift if shift else None
        coeffs, precs = [], []
        for k in range(n):
            y = O.element(buf[k * d : (k + 1) * d], N)
            if scale is not None:
                y = y * scale
            A = N + shift
            if precisions is not None and precisions[k] is not None:
                A = min(A, precisions[k])
            coeffs.append(y.add_bigoh(A))
            precs.append(A)
        return cls(K, coeffs, n, precs)
