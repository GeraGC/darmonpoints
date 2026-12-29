r"""
The flat integer buffers of :mod:`darmonpoints.padic.kernels` seen from the series layer: the layout of a p-adic
field in the kernels, points, series coefficients and columns of moments (WP 3b part i).

The kernels (``padic/kernels/README.md``) work with points of `O = \ZZ[g]/(g^2 - t_1 g - t_0)` (``dK = 2``) or
`\ZZ` (``dK = 1``) as pairs ``(x0, x1)`` (coordinates in the basis `1, g`), stride 2 in every buffer, ``x1 = 0`` when
``dK = 1``, all entries modulo one modulus `p^n`. :class:`~darmonpoints.padic.truncated.TruncatedSeries`
(``to_flat`` / ``from_flat``) writes a coefficient as its ``d`` coordinates in the `\ZZ_p`-basis `\pi^i g^j` of
:func:`~darmonpoints.padic.integers.ok_coordinates`, one modulus per coordinate, with a common shift `s \le 0`. The
functions here are the explicit adapter between the two (the "stride / modulus adapter" deferred by WP 1b3) and the
kernel buffer contract of WP 1b2:

- :class:`KernelLayout`: ``dK``, ``t0``, ``t1`` of a field (`\QQ_p`, or an unramified quadratic extension in any
  model: `x^2 - \delta` (B1), `x^2 - x - c` (legacy), Conway ``Qq``); ramified fields and degree > 2 raise
  ``NotImplementedError`` (the kernels' valuation code assumes `e = 1`; ``padic/kernels/README.md``, "Deferred");
- :func:`to_point_buffer` / :func:`from_point_buffer`: points;
- :func:`series_to_coefficient_buffer` / :func:`coefficient_buffer_to_series`: series coefficients;
- :func:`moment_column` / :func:`from_moment_column`: the ``(n + 1) x 1`` integer column of moments used by
  :mod:`darmonpoints.padic.linalg` (row `m` reduced modulo the filtration `p^{n - m}`).

**Precision.** A buffer carries no precisions: every entry is a residue modulo its modulus. Writing an element into
a buffer modulo `p^n` loses nothing if the element is known to absolute precision at least `n` (in the units of the
uniformizer, which for these fields is `p`), and raises :class:`~darmonpoints.core.errors.PrecisionError` otherwise
(a buffer never pads unknown digits with zeros). Reading a buffer back returns elements with absolute precision `n`
(shifted by the common shift for series). No function here takes a timeout or keeps state between calls.

EXAMPLES::

    sage: from darmonpoints.series.buffers import KernelLayout, to_point_buffer, from_point_buffer
    sage: K = Qp(5, 10).extension(QQ['x']([-2, 0, 1]).change_ring(Qp(5, 10)), names='g'); g = K.gen()
    sage: L = KernelLayout(K); L.dK, L.t0, L.t1
    (2, 2, 0)
    sage: buf = to_point_buffer([1 + 5 * g, g], 3, L); buf.tolist()
    [1, 5, 0, 1]
    sage: from_point_buffer(buf, 3, L)
    [1 + g*5 + O(5^3), g + O(5^3)]
"""
from sage.matrix.constructor import Matrix
from sage.rings.infinity import Infinity
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.rational_field import QQ

from darmonpoints.core.errors import FieldMismatchError, PrecisionError
from darmonpoints.padic.kernels.buffers import FmpzVec

__all__ = [
    "KernelLayout",
    "points_precision",
    "to_point_buffer",
    "from_point_buffer",
    "series_to_coefficient_buffer",
    "coefficient_buffer_to_series",
    "moment_column",
    "from_moment_column",
]

_DEFERRED = "ramified / degree > 2: see padic/kernels/README Deferred"


def _field_of(K):
    if not hasattr(K, "prime") or not hasattr(K, "absolute_e"):
        raise TypeError("a p-adic field is needed, not %r" % (K,))
    return K if K.is_field() else K.fraction_field()


class KernelLayout:
    r"""
    How the elements of a p-adic field ``K`` are written in the kernel buffers: ``dK`` coordinates in the basis
    `1, g` of `O_K`, with `g^2 = t_1 g + t_0` (``g`` the generator of ``K`` over `\QQ_p`, ``t0``, ``t1`` from its
    monic integral minimal polynomial; ``dK = 1``, ``t0 = t1 = 0`` for `\QQ_p`).

    Immutable; equality and hash by value (``p``, ``dK``, ``t0``, ``t1``, ``kind``, and the defining polynomial and
    precision cap of ``K``); picklable. ``kind`` is ``"Qp"`` or ``"unramified"``. Ramified fields and fields of
    degree > 2 raise ``NotImplementedError`` (provisional, author open decision 2); a non-monic or non-integral
    defining polynomial raises ``ValueError``.

    EXAMPLES::

        sage: from darmonpoints.series.buffers import KernelLayout
        sage: KernelLayout(Qp(7, 20)).dK, KernelLayout(Qp(7, 20)).kind
        (1, 'Qp')
        sage: L = KernelLayout(Qq(49, 20, names='a')); L.dK, L.t0, L.t1, L.kind
        (2, -3, -6, 'unramified')
        sage: KernelLayout(Qq(49, 20, names='a')) == L, loads(dumps(L)) == L
        (True, True)
        sage: K = Qp(7, 20); KernelLayout(K.extension(QQ['x']([-7, 0, 1]).change_ring(K), names='pi'))
        Traceback (most recent call last):
        ...
        NotImplementedError: ramified / degree > 2: see padic/kernels/README Deferred
    """

    __slots__ = ("_K", "_p", "_dK", "_t0", "_t1", "_kind", "_key")

    def __init__(self, K):
        K = _field_of(K)
        p = ZZ(K.prime())
        deg = K.absolute_degree()
        if deg == 1:
            dK, t0, t1, kind, poly = 1, ZZ(0), ZZ(0), "Qp", None
        elif deg == 2 and K.absolute_e() == 1 and K.base_ring().absolute_degree() == 1:
            f = K.defining_polynomial(exact=True)
            c = [QQ(a) for a in f.list()]
            if len(c) != 3 or c[2] != 1 or any(a not in ZZ for a in c):
                raise ValueError("the defining polynomial %s of K is not monic integral" % (f,))
            dK, t0, t1, kind, poly = 2, ZZ(-c[0]), ZZ(-c[1]), "unramified", tuple(c)
        else:
            raise NotImplementedError(_DEFERRED)
        self._K, self._p, self._dK, self._t0, self._t1, self._kind = K, p, dK, t0, t1, kind
        self._key = (p, dK, t0, t1, kind, poly, ZZ(K.precision_cap()))

    @property
    def K(self):
        r"""
        The field (its fraction field if a ring was given).

        EXAMPLES::

            sage: from darmonpoints.series.buffers import KernelLayout
            sage: KernelLayout(Zp(5, 10)).K
            5-adic Field with capped relative precision 10
        """
        return self._K

    @property
    def p(self):
        r"""
        The prime.

        EXAMPLES::

            sage: from darmonpoints.series.buffers import KernelLayout
            sage: KernelLayout(Qq(49, 20, names='a')).p
            7
        """
        return self._p

    @property
    def dK(self):
        r"""
        The number of coordinates of a point: 1 for `\QQ_p`, 2 for an unramified quadratic field.

        EXAMPLES::

            sage: from darmonpoints.series.buffers import KernelLayout
            sage: KernelLayout(Qp(7, 20)).dK, KernelLayout(Qq(49, 20, names='a')).dK
            (1, 2)
        """
        return self._dK

    @property
    def t0(self):
        r"""
        The constant `t_0` of `g^2 = t_1 g + t_0` (0 for `\QQ_p`).

        EXAMPLES::

            sage: from darmonpoints.series.buffers import KernelLayout
            sage: K = Qp(7, 10); L = KernelLayout(K.extension(QQ['x']([-1, -1, 1]).change_ring(K), names='g'))
            sage: L.t0, KernelLayout(K).t0
            (1, 0)
        """
        return self._t0

    @property
    def t1(self):
        r"""
        The coefficient `t_1` of `g^2 = t_1 g + t_0` (0 for `\QQ_p`).

        EXAMPLES::

            sage: from darmonpoints.series.buffers import KernelLayout
            sage: K = Qp(7, 10); L = KernelLayout(K.extension(QQ['x']([-1, -1, 1]).change_ring(K), names='g'))
            sage: L.t1, KernelLayout(K.extension(QQ['x']([-3, 0, 1]).change_ring(K), names='g')).t1
            (1, 0)
        """
        return self._t1

    @property
    def kind(self):
        r"""
        ``"Qp"`` or ``"unramified"``.

        EXAMPLES::

            sage: from darmonpoints.series.buffers import KernelLayout
            sage: KernelLayout(Qp(7, 20)).kind, KernelLayout(Qq(49, 20, names='a')).kind
            ('Qp', 'unramified')
        """
        return self._kind

    def __eq__(self, other):
        return isinstance(other, KernelLayout) and self._key == other._key

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(("KernelLayout",) + self._key)

    def __reduce__(self):
        return (KernelLayout, (self._K,))

    def __setattr__(self, name, value):
        if hasattr(self, "_key"):
            raise AttributeError("KernelLayout is immutable")
        object.__setattr__(self, name, value)

    def __repr__(self):
        return "KernelLayout(p=%s, dK=%s, t0=%s, t1=%s, %s)" % (self._p, self._dK, self._t0, self._t1, self._kind)

    def coordinates(self, x, n):
        r"""
        The ``dK`` coordinates of ``x`` (an element of ``K``, of `\QQ_p`, or an exact rational) in the basis
        `1, g`, reduced to `[0, p^n)`. ``PrecisionError`` if ``x`` is known to absolute precision `< n` or is
        not integral; exact rationals must be `p`-integral (else ``PrecisionError``, as for any non-integral input).
        For ``dK = 2`` the point is first converted into ``K``, which keeps at most the precision cap of ``K``:
        ``PrecisionError`` also if fewer than `n` digits are left after the conversion.

        EXAMPLES::

            sage: from darmonpoints.series.buffers import KernelLayout
            sage: K = Qq(9, 10, names='a'); L = KernelLayout(K)
            sage: L.coordinates(K.gen() * 3 + 1, 2), L.coordinates(QQ(1)/2, 2)
            ([1, 3], [5, 0])
            sage: L.coordinates(K(1).add_bigoh(1), 2)
            Traceback (most recent call last):
            ...
            PrecisionError: the point 1 + O(3) is known to precision 1 < 2
            sage: KernelLayout(Qq(9, 3, names='a')).coordinates(K.gen(), 5)
            Traceback (most recent call last):
            ...
            PrecisionError: the point a + O(3^10) is known to precision 3 < 5 in 3-adic Unramified Extension Field in a defined by x^2 + 2*x + 2 (precision cap 3)
        """
        p, N = self._p, self._p ** n
        if isinstance(x, (int, Integer)) or (hasattr(x, "parent") and x.parent() is QQ):
            x = QQ(x)
            if x != 0 and x.valuation(p) < 0:
                raise PrecisionError("the point %s is not integral" % (x,))
            c0 = (x.numerator() * x.denominator().inverse_mod(N)) % N if N > 1 else ZZ(0)
            return [ZZ(c0)] + [ZZ(0)] * (self._dK - 1)
        try:
            P = x.parent()
            ok = ZZ(P.prime()) == p
        except (AttributeError, TypeError):
            ok = False
        if not ok:
            raise TypeError("the point %r is not an element of a %s-adic field" % (x, p))
        A = x.precision_absolute()
        if A < n:
            raise PrecisionError("the point %s is known to precision %s < %s" % (x, A, n))
        if x.valuation() < 0:
            raise PrecisionError("the point %s is not integral" % (x,))
        if self._dK == 1:
            if P.absolute_degree() != 1:
                raise FieldMismatchError("a point of %s does not fit the layout of Q_p" % (P,))
            return [ZZ(x.lift()) % N]
        try:
            y = self._K(x)
        except (TypeError, ValueError) as e:
            raise FieldMismatchError("the point %s is not in %s" % (x, self._K)) from e
        # the conversion truncates to the precision cap of the layout's field: check what is left, so that no digit
        # is padded with zeros (review 3bi finding 1)
        if y.precision_absolute() < n:
            raise PrecisionError("the point %s is known to precision %s < %s in %s (precision cap %s)"
                                 % (x, y.precision_absolute(), n, self._K, self._K.precision_cap()))
        if y.is_zero():
            return [ZZ(0), ZZ(0)]
        poly, v = y._flint_rep_abs()
        pv = p**v
        c = [ZZ(a) * pv % N for a in poly.list()]
        return (c + [ZZ(0)] * 2)[:2]


def points_precision(xs):
    r"""
    The smallest absolute precision of the p-adic elements of ``xs`` (exact rationals are ignored); ``ValueError``
    if there is none. This is the ``n`` that :func:`to_point_buffer` uses for ``n=None``.

    EXAMPLES::

        sage: from darmonpoints.series.buffers import points_precision
        sage: K = Qp(3, 10); points_precision([K(1), K(2).add_bigoh(4), 5])
        4
    """
    precs = [x.precision_absolute() for x in xs if not isinstance(x, (int, Integer)) and x.parent() is not QQ]
    if not precs:
        raise ValueError("no p-adic element: give n")
    return min(precs)


def to_point_buffer(xs, n, layout):
    r"""
    The points ``xs`` as an ``FmpzVec`` of stride 2: ``x0, x1`` (coordinates in `1, g`, ``x1 = 0`` when
    ``layout.dK == 1``) per point, reduced to `[0, p^n)`.

    ``n=None`` means :func:`points_precision` of ``xs``. Precision: the entries are the exact residues of the points
    modulo `p^n`; ``PrecisionError`` if a point is known to fewer than ``n`` digits or is not integral (nothing is
    padded with zeros). ``n`` must be positive.

    EXAMPLES::

        sage: from darmonpoints.series.buffers import KernelLayout, to_point_buffer
        sage: K = Qp(3, 10); L = KernelLayout(K)
        sage: to_point_buffer([K(5), K(-1), 2], 2, L).tolist()
        [5, 0, 8, 0, 2, 0]
        sage: to_point_buffer([K(5).add_bigoh(3), K(1)], None, L).tolist()
        [5, 0, 1, 0]
        sage: to_point_buffer([K(1)/3], 2, L)
        Traceback (most recent call last):
        ...
        PrecisionError: the point 3^-1 + O(3^9) is not integral
    """
    xs = list(xs)
    if n is None:
        n = points_precision(xs)
    n = ZZ(n)
    if n < 1:
        raise ValueError("n must be positive")
    out = []
    for x in xs:
        c = layout.coordinates(x, n)
        out.extend(c)
        if layout.dK == 1:
            out.append(ZZ(0))
    return FmpzVec.from_list(out)


def from_point_buffer(buf, n, layout, K=None):
    r"""
    The inverse of :func:`to_point_buffer`: the points of ``K`` (default ``layout.K``) with coordinates the pairs
    of ``buf`` (a list or ``FmpzVec`` of even length), each with absolute precision ``n``. For ``dK = 1`` the
    second coordinate of every pair must be 0 (``ValueError``). ``PrecisionError`` if ``K`` cannot hold a point to
    absolute precision ``n`` (its precision cap is too small): the result never claims fewer digits than ``n``
    silently.

    EXAMPLES::

        sage: from darmonpoints.series.buffers import KernelLayout, from_point_buffer
        sage: L = KernelLayout(Qp(3, 10)); from_point_buffer([5, 0, 8, 0], 2, L)
        [2 + 3 + O(3^2), 2 + 2*3 + O(3^2)]
        sage: from_point_buffer([5, 1], 2, L)
        Traceback (most recent call last):
        ...
        ValueError: second coordinate 1 != 0 in a buffer of Q_p points
        sage: from_point_buffer([5, 0], 12, L)
        Traceback (most recent call last):
        ...
        PrecisionError: the point 2 + 3 + O(3^10) has precision 10 < 12 in 3-adic Field with capped relative precision 10
    """
    vals = buf.tolist() if isinstance(buf, FmpzVec) else [ZZ(a) for a in buf]
    if len(vals) % 2:
        raise ValueError("a point buffer has even length")
    K = layout.K if K is None else K
    if layout.dK == 2:
        g = K.gen()
    out = []
    for k in range(0, len(vals), 2):
        x0, x1 = vals[k], vals[k + 1]
        if layout.dK == 1:
            if x1 != 0:
                raise ValueError("second coordinate %s != 0 in a buffer of Q_p points" % (x1,))
            y = K(x0).add_bigoh(n)
        else:
            y = (K(x0) + K(x1) * g).add_bigoh(n)
        if y.precision_absolute() < n:
            raise PrecisionError("the point %s has precision %s < %s in %s" % (y, y.precision_absolute(), n, K))
        out.append(y)
    return out


def _check_adapter(layout, O, n):
    # The two layouts must agree on the basis and on the moduli: this is checked, not assumed.
    p = layout.p
    if layout.dK == 1:
        if O.d != 1 or O.moduli(n) != [p**n]:
            raise ValueError("unexpected ok_coordinates layout for Q_p")
    else:
        K = layout.K
        if O.d != 2 or O.moduli(n) != [p**n, p**n] or O.basis[0] != 1 or O.basis[1] != K.gen():
            raise ValueError("ok_coordinates basis %s is not (1, g) of %s" % (O.basis, K))


def series_to_coefficient_buffer(F, n, layout):
    r"""
    ``(buf, shift)``: the coefficients of the :class:`~darmonpoints.padic.truncated.TruncatedSeries` ``F`` in the
    kernel layout, i.e. an ``FmpzVec`` of stride 2 with the coordinates (in `1, g`, padded with ``x1 = 0`` for
    `\QQ_p`) of `p^{-shift} a_k` modulo `p^n`, and the common shift `s = \min(0, \min_k v(a_k)) \le 0` of
    ``TruncatedSeries.to_flat`` (structural zeros are ignored).

    Precision: lossless if every non-structural coefficient is known to absolute precision `\ge n + s`; otherwise
    ``PrecisionError`` (the buffer would claim digits that are not known). The adapter between ``to_flat`` (one
    modulus per coordinate of the basis `\pi^i g^j`) and the kernel layout (basis `1, g`, one modulus) is checked on
    every call: for the fields of :class:`KernelLayout` the bases and moduli coincide (unramified) or differ by the
    padding (`\QQ_p`).

    EXAMPLES::

        sage: from darmonpoints.series.buffers import KernelLayout, series_to_coefficient_buffer, coefficient_buffer_to_series
        sage: from darmonpoints.padic.truncated import TruncatedSeries
        sage: K = Qp(5, 10); L = KernelLayout(K)
        sage: F = TruncatedSeries(K, [K(1)/5, 7, 0], 3)
        sage: buf, s = series_to_coefficient_buffer(F, 3, L); buf.tolist(), s
        ([1, 0, 35, 0, 0, 0], -1)
        sage: coefficient_buffer_to_series(buf, 3, L, s).coefficients()
        [5^-1 + O(5^2), 2 + 5 + O(5^2), O(5^2)]
        sage: series_to_coefficient_buffer(TruncatedSeries(K, [K(1).add_bigoh(2)], 1), 3, L)
        Traceback (most recent call last):
        ...
        PrecisionError: coefficient 0 is known to precision 2 < 3
    """
    from darmonpoints.padic.integers import ok_coordinates

    K = layout.K
    if F.base_ring() is not K and (F.base_ring().prime() != K.prime() or F.base_ring() != K):
        raise FieldMismatchError("the series is over %s, the layout over %s" % (F.base_ring(), K))
    n = ZZ(n)
    if n < 1:
        raise ValueError("n must be positive")
    O = ok_coordinates(K)
    _check_adapter(layout, O, n)
    precs, vals = F.precisions(), F.valuations()
    shift = min([0] + [v for v, A in zip(vals, precs) if A != Infinity])
    for k, A in enumerate(precs):
        if A != Infinity and A < n + shift:
            raise PrecisionError("coefficient %s is known to precision %s < %s" % (k, A, n + shift))
    flat, s = F.to_flat(n, O)
    if s != shift:
        raise RuntimeError("to_flat shift %s != %s" % (s, shift))
    if layout.dK == 1:
        out = []
        for a in flat:
            out.extend((a, 0))
        flat = out
    return FmpzVec.from_list(flat), shift


def coefficient_buffer_to_series(buf, n, layout, shift=0, precisions=None, length=None):
    r"""
    The inverse of :func:`series_to_coefficient_buffer`: the series over ``layout.K`` whose coefficient `k` is
    `p^{shift}` times the element of the `k`-th pair of ``buf``, with absolute precision ``n + shift`` (or
    ``precisions[k]`` if smaller). For `\QQ_p` the second coordinate of every pair must be 0 (``ValueError``).

    EXAMPLES::

        sage: from darmonpoints.series.buffers import KernelLayout, coefficient_buffer_to_series
        sage: K = Qq(9, 10, names='a'); L = KernelLayout(K)
        sage: coefficient_buffer_to_series([1, 2, 0, 3], 2, L).coefficients()
        [(2*a + 1) + O(3^2), a*3 + O(3^2)]
    """
    from darmonpoints.padic.integers import ok_coordinates
    from darmonpoints.padic.truncated import TruncatedSeries

    vals = buf.tolist() if isinstance(buf, FmpzVec) else [ZZ(a) for a in buf]
    if len(vals) % 2:
        raise ValueError("a coefficient buffer has even length")
    K = layout.K
    O = ok_coordinates(K)
    _check_adapter(layout, O, n)
    if layout.dK == 1:
        if any(vals[k + 1] != 0 for k in range(0, len(vals), 2)):
            raise ValueError("nonzero second coordinate in a buffer of Q_p coefficients")
        vals = vals[0::2]
    return TruncatedSeries.from_flat(K, vals, n, shift=shift, precisions=precisions, n=length, O=O)


def _moment_list(v, p, n):
    from darmonpoints.series.module import SeriesElement

    if isinstance(v, SeriesElement):
        if v.kind != "moments" or v.module().prime() != p or v.module().prec != n:
            raise ValueError("the element is not a vector of %s-adic moments of depth %s" % (p, n + 1))
        if v.precisions() != [n - m for m in range(n + 1)]:
            raise PrecisionError("the vector is known to less than the filtration precision")
        return list(v.list())
    v = [ZZ(a) for a in v]
    if len(v) != n + 1:
        raise ValueError("expected %s moments, got %s" % (n + 1, len(v)))
    return v


def moment_column(v, p, n):
    r"""
    The ``(n + 1) x 1`` integer column (``Matrix_integer_dense``) of the moments ``v`` (a list of integers or a
    moments :class:`~darmonpoints.series.module.SeriesElement` with prime ``p`` and ``n`` = its ``prec``), row `m`
    reduced to `[0, p^{n - m})` (the filtration; the last row is 0). The column used by
    :mod:`darmonpoints.padic.linalg` (``scaled_matvec``, ``filtration_valuation``).

    Precision: the column carries no precisions; an element known to less than the filtration precision raises
    ``PrecisionError``.

    EXAMPLES::

        sage: from darmonpoints.series.buffers import moment_column, from_moment_column
        sage: c = moment_column([30, 30, 30, 30], 3, 3); c.list()
        [3, 3, 0, 0]
        sage: from_moment_column(c, 3, 3)
        [3, 3, 0, 0]
    """
    p, n = ZZ(p), ZZ(n)
    v = _moment_list(v, p, n)
    return Matrix(ZZ, n + 1, 1, [v[m] % p ** (n - m) for m in range(n + 1)])


def from_moment_column(col, p, n):
    r"""
    The moments (list of integers, row `m` reduced to `[0, p^{n - m})`) of an ``(n + 1) x 1`` integer column; the
    inverse of :func:`moment_column` (``MomentModule.from_column`` makes the element).

    EXAMPLES::

        sage: from darmonpoints.series.buffers import from_moment_column
        sage: from_moment_column(matrix(ZZ, 3, 1, [10, 10, 10]), 3, 2)
        [1, 1, 0]
    """
    p, n = ZZ(p), ZZ(n)
    if col.nrows() != n + 1 or col.ncols() != 1:
        raise ValueError("expected a %s x 1 column" % (n + 1,))
    return [ZZ(col[m, 0]) % p ** (n - m) for m in range(n + 1)]
