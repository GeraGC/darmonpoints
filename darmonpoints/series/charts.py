r"""
Charts of the series layer: a parameter matrix, a convergence domain and an oriented-edge class (WP 3b part i).

A series of a chart `c` with parameter matrix `P = \begin{pmatrix} a & b \\ c & d \end{pmatrix}` is expanded in the
chart variable `t = P \cdot x = (a x + b)/(c x + d)` of a point `x \in \mathbb{P}^1(K)`: its value at `x` is
`F(P \cdot x)` (the convention of the old ``meromorphic.MeromorphicFunctionsElement``, parameter ``parameter``).
Hence the coordinate `t_0` of a point in a chart `c_0` is the Moebius image of its coordinate `t_1` in a chart `c_1`
under :func:`transition` `(c_0, c_1) = P_0 \operatorname{adj}(P_1)`, and a function of the chart `c_0` acted on by
`g` and expanded in the chart `c_1` is the composition with :func:`act_matrix` `(g, c_0, c_1) =
P_0 \operatorname{adj}(P_1 g)` (`= P_0 g^{-1} P_1^{-1}` as a Moebius map; the old ``get_action_data``).

**The two standard charts** (TH4 section 2.4, D11). Let `e_0 = (v_0, v_1)` be the standard edge of the Bruhat-Tits
tree, `v_0` the vertex of `\ZZ_p^2`, and `\Gamma_0(p)` (lower left entry divisible by `p`, `d` a unit) its
stabiliser. For `K` unramified over `\QQ_p` (valuations are integers), `e_0` cuts `\mathbb{P}^1(K)` into the closed
disc `D_0 = \{v(x) \ge 0\} = O_K` (the ends through `v_0`) and its complement `D_1 = \{v(x) \le -1\} \cup
\{\infty\}` (the ends through `v_1`); `\Gamma_0(p)` preserves both (if `p | c`, `d` a unit and `v(x) \ge 0`, then
`cx + d` is a unit and `ax + b` integral).

- ``"e0"``: `P = 1`, domain `D_0` (the old "Uinf" expansion: the series of a divisor supported in `D_1` converges on
  `D_0`), edge class `E_0` (the orbit of `e_0`).
- ``"ebar"``: `P = \begin{pmatrix} 0 & 1 \\ p & 0 \end{pmatrix}` (`t = 1/(p x)`), domain `D_1`, edge class `E_1`
  (the orbit of `e_1 = \bar e_0 = (v_1, v_0)`). Derivation: `P` swaps `D_0` and `D_1` (`v(1/(px)) = -1 - v(x)`),
  so `t` ranges over `O_K` exactly when `x \in D_1`: the ebar series is the series of the same edge seen from `v_1`,
  expanded in a variable that is integral on the `v_1` side, as the e0 series is integral on the `v_0` side. `P` is of
  `w_p` type (`\det P = -p`, it normalises `\Gamma_0(p)` and swaps `v_0`, `v_1`; every `w_p` of a stored level has
  embedded valuations `(1, 0, 1, 1)` and also swaps `D_0` and `D_1`). This agrees with the provisional matrix of the
  WP prompt (open decision 9); the test ``test_charts.StoredLevelCharts`` checks it on the stored levels.
- the vertex chart ``"v"`` (needed only for ramified points on annuli): :func:`vertex_chart` raises
  ``NotImplementedError``.

For ramified `K` the annulus `-e < v(x) < 0` lies on the edge and belongs to neither disc: :func:`standard_charts`
raises ``NotImplementedError`` there.

A :class:`ChartDomain` is a finite union of closed balls (or all of `K`) minus a finite union of closed balls, with a
flag for `\infty`; it describes complements of discs and affinoids (``ChartDomain.standard_affinoid(p)`` is `A_0`,
`\mathbb{P}^1` minus the `p + 1` residue discs). Membership is decided from the digits of the point
(``PrecisionError`` when they do not decide it).

No module-level mutable state; charts and domains are immutable, compared and hashed by value, and picklable.

EXAMPLES::

    sage: from darmonpoints.series.charts import standard_charts, transition
    sage: K = Qp(5, 10); ch = standard_charts(K, 5); e0, eb = ch["e0"], ch["ebar"]
    sage: e0.contains(K(3)), eb.contains(K(3)), eb.contains(K(1)/5), eb.contains(Infinity)
    (True, False, True, True)
    sage: transition(eb, e0)
    [0 1]
    [5 0]
    sage: eb.coordinate(K(1)/5)
    1 + O(5^10)
"""
from sage.matrix.constructor import Matrix
from sage.rings.infinity import Infinity
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.rational_field import QQ
from sage.structure.element import Matrix as _SageMatrix

from darmonpoints.core.errors import PrecisionError
from darmonpoints.padic.affinoid import act_flt
from darmonpoints.padic.points import is_infinity

__all__ = [
    "entry_key",
    "matrix_key",
    "ChartDomain",
    "Chart",
    "standard_charts",
    "standard_chart",
    "vertex_chart",
    "transition",
    "act_matrix",
    "EDGE_CLASSES",
]

EDGE_CLASSES = ("E0", "E1", None)


def _is_exact_rational(x):
    return isinstance(x, (int, Integer)) or (hasattr(x, "parent") and x.parent() is QQ)


def entry_key(x):
    r"""
    A hashable key of a matrix entry or point coordinate that includes its precision: exact rationals give
    ``("Q", x)``; p-adic elements their Sage cache key (parent, digits, valuation, relative precision). Two entries
    have the same key iff they are the same exact number, or the same p-adic element of the same parent known to the
    same precision.

    EXAMPLES::

        sage: from darmonpoints.series.charts import entry_key
        sage: K = Qp(5, 10)
        sage: entry_key(K(7)) == entry_key(K(7).add_bigoh(3)), entry_key(K(7)) == entry_key(K(7))
        (False, True)
        sage: entry_key(1) == entry_key(QQ(1)), entry_key(1) == entry_key(K(1))
        (True, False)
    """
    if _is_exact_rational(x):
        return ("Q", QQ(x))
    try:
        return ("padic", x._cache_key())
    except AttributeError:
        pass
    try:
        P = x.parent()
    except AttributeError:
        raise TypeError("cannot key %r" % (x,))
    if P.is_exact():
        return ("exact", P, x)
    raise TypeError("cannot key the inexact element %r of %s" % (x, P))


def matrix_key(g):
    r"""
    The tuple of :func:`entry_key` of the entries of the 2x2 matrix ``g`` (row by row).

    EXAMPLES::

        sage: from darmonpoints.series.charts import matrix_key
        sage: matrix_key(matrix(ZZ, 2, 2, [1, 2, 3, 4]))
        (('Q', 1), ('Q', 2), ('Q', 3), ('Q', 4))
    """
    return tuple(entry_key(a) for a in g.list())


def _immutable_copy(g):
    if not isinstance(g, _SageMatrix):
        raise TypeError("a 2x2 matrix is needed, not %r" % (g,))
    if g.nrows() != 2 or g.ncols() != 2:
        raise ValueError("a 2x2 matrix is needed")
    h = g.__copy__()
    h.set_immutable()
    return h


def _adj(g):
    a, b, c, d = g.list()
    return Matrix(g.base_ring(), 2, 2, [d, -b, -c, a])


def _in_ball(x, center, r, p):
    # three-valued: True, False, or None (the digits do not decide)
    if _is_exact_rational(x) and _is_exact_rational(center):
        diff = QQ(x) - QQ(center)
        return diff == 0 or diff.valuation(p) >= r
    if _is_exact_rational(x):
        P = center.parent()
        diff = P(x) - center
    else:
        P = x.parent()
        diff = x - P(center)
    A = diff.precision_absolute()
    v = diff.valuation()
    if v < A:
        return v >= r
    return True if A >= r else None


def _any3(values):
    values = list(values)
    if any(v is True for v in values):
        return True
    if all(v is False for v in values):
        return False
    return None


class ChartDomain:
    r"""
    A domain of `\mathbb{P}^1(K)`: (the union of the closed balls ``included``, or all of `K` if ``included`` is
    ``None``) minus the union of the closed balls ``removed``, together with `\infty` iff ``infinity``.

    A ball is a pair ``(center, radius_val)``: the set `\{x : v(x - \text{center}) \ge \text{radius\_val}\}`
    (valuation in the units of the uniformizer of the field of `x`; `v_p` for exact rationals); ``center`` is an exact
    rational or an element of a p-adic field. Immutable, equal and hashed by value (centers with their precision),
    picklable.

    EXAMPLES::

        sage: from darmonpoints.series.charts import ChartDomain
        sage: A0 = ChartDomain.standard_affinoid(3); K = Qq(9, 10, names='a'); a = K.gen()
        sage: A0.contains(a), A0.contains(a + 1), A0.contains(K(1)), A0.contains(K(1)/3), A0.contains(Infinity)
        (True, True, False, False, False)
        sage: A0.contains(a.add_bigoh(0))
        Traceback (most recent call last):
        ...
        PrecisionError: the digits of O(3^0) do not decide whether it lies in the domain
    """

    __slots__ = ("_p", "_inc", "_rem", "_inf", "_key")

    def __init__(self, p, included=None, removed=(), infinity=False):
        p = ZZ(p)
        if not p.is_prime():
            raise ValueError("p must be prime")

        def balls(lst):
            out = []
            for c, r in lst:
                if not _is_exact_rational(c) and not hasattr(c, "precision_absolute"):
                    raise TypeError("a ball center is an exact rational or a p-adic element, not %r" % (c,))
                out.append((QQ(c) if _is_exact_rational(c) else c, ZZ(r)))
            return tuple(out)

        object.__setattr__(self, "_p", p)
        object.__setattr__(self, "_inc", None if included is None else balls(included))
        object.__setattr__(self, "_rem", balls(removed))
        object.__setattr__(self, "_inf", bool(infinity))
        bkey = lambda bs: tuple((entry_key(c), r) for c, r in bs)  # noqa: E731
        key = (p, None if self._inc is None else bkey(self._inc), bkey(self._rem), self._inf)
        object.__setattr__(self, "_key", key)

    def __setattr__(self, name, value):
        raise AttributeError("ChartDomain is immutable")

    @classmethod
    def standard_affinoid(cls, p):
        r"""
        `A_0 = \mathbb{P}^1` minus the `p + 1` residue discs of `\mathbb{P}^1(\mathbb{F}_p)`: the points of
        `O_K` whose reduction is not in `\mathbb{F}_p` (for unramified `K`).

        EXAMPLES::

            sage: from darmonpoints.series.charts import ChartDomain
            sage: ChartDomain.standard_affinoid(5).contains(Qp(5)(7))
            False
        """
        return cls(p, included=((0, 0),), removed=tuple((a, 1) for a in range(ZZ(p))), infinity=False)

    @property
    def p(self):
        r"""
        The prime.

        EXAMPLES::

            sage: from darmonpoints.series.charts import ChartDomain
            sage: ChartDomain(7).p
            7
        """
        return self._p

    @property
    def included(self):
        r"""
        The tuple of the balls ``(center, radius_val)`` whose union is the domain before removals, or ``None``
        (all of `K`).

        EXAMPLES::

            sage: from darmonpoints.series.charts import ChartDomain
            sage: ChartDomain(5, included=((0, 1),)).included, ChartDomain(5).included is None
            (((0, 1),), True)
        """
        return self._inc

    @property
    def removed(self):
        r"""
        The tuple of the removed balls ``(center, radius_val)``.

        EXAMPLES::

            sage: from darmonpoints.series.charts import ChartDomain
            sage: ChartDomain.standard_affinoid(3).removed
            ((0, 1), (1, 1), (2, 1))
        """
        return self._rem

    @property
    def infinity(self):
        r"""
        Whether `\infty` belongs to the domain.

        EXAMPLES::

            sage: from darmonpoints.series.charts import ChartDomain
            sage: ChartDomain(5, removed=((0, 0),), infinity=True).infinity, ChartDomain(5).infinity
            (True, False)
        """
        return self._inf

    def contains(self, x):
        r"""
        Whether ``x`` (an element of a p-adic field, an exact rational, or ``Infinity``) lies in the domain, decided
        from its digits: ``PrecisionError`` if the digits of ``x`` do not decide it (exact rationals always decide).

        EXAMPLES::

            sage: from darmonpoints.series.charts import ChartDomain
            sage: D = ChartDomain(5, included=((0, 1),)); K = Qp(5, 10)
            sage: D.contains(K(5)), D.contains(K(1)), D.contains(K(0).add_bigoh(1)), D.contains(25)
            (True, False, True, True)
            sage: D.contains(K(0).add_bigoh(0))
            Traceback (most recent call last):
            ...
            PrecisionError: the digits of O(5^0) do not decide whether it lies in the domain
        """
        if is_infinity(x):
            return self._inf
        p = self._p
        inc = True if self._inc is None else _any3(_in_ball(x, c, r, p) for c, r in self._inc)
        if inc is False:
            return False
        rem = _any3(_in_ball(x, c, r, p) for c, r in self._rem) if self._rem else False
        if rem is True:
            return False
        if inc is True and rem is False:
            return True
        raise PrecisionError("the digits of %s do not decide whether it lies in the domain" % (x,))

    def __eq__(self, other):
        return isinstance(other, ChartDomain) and self._key == other._key

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(("ChartDomain",) + self._key)

    def __reduce__(self):
        return (ChartDomain, (self._p, self._inc, self._rem, self._inf))

    def __repr__(self):
        inc = "K" if self._inc is None else " u ".join("B(%s, %s)" % b for b in self._inc)
        rem = "".join(" - B(%s, %s)" % b for b in self._rem)
        return "ChartDomain(%s%s%s)" % (inc, rem, " + {oo}" if self._inf else "")


class Chart:
    r"""
    A chart: ``name``, the parameter matrix ``matrix`` `P` (2x2, invertible; an immutable copy is kept, the
    caller's matrix is never modified), the convergence domain ``domain`` (a :class:`ChartDomain`) and the
    oriented-edge class ``edge_class`` (``"E0"``, ``"E1"`` or ``None``). The chart variable of a point `x` is
    `P \cdot x`.

    Equality and hash by value: the name, the edge class, the domain and the matrix entries **with their
    precisions** (two parameter matrices are equal iff their entries are the same exact numbers, or the same p-adic
    elements known to the same precision: a matrix known to fewer digits is a different chart). Picklable.

    EXAMPLES::

        sage: from darmonpoints.series.charts import Chart, ChartDomain
        sage: K = Qp(5, 10); D = ChartDomain(5, included=((0, 0),))
        sage: c1 = Chart("c", matrix(K, 2, 2, [1, 0, 0, 1]), D); c2 = Chart("c", matrix(K, 2, 2, [1, 0, 0, K(1).add_bigoh(3)]), D)
        sage: c1 == c2, c1 == loads(dumps(c1)), hash(c1) == hash(loads(dumps(c1)))
        (False, True, True)
        sage: Chart("c", matrix(ZZ, 2, 2, [1, 1, 1, 1]), D)
        Traceback (most recent call last):
        ...
        ValueError: the parameter matrix is not invertible
    """

    __slots__ = ("_name", "_matrix", "_domain", "_edge", "_key")

    def __init__(self, name, matrix, domain, edge_class=None):
        if not isinstance(name, str):
            raise TypeError("the chart name is a string")
        if not isinstance(domain, ChartDomain):
            raise TypeError("the domain is a ChartDomain")
        if edge_class not in EDGE_CLASSES:
            raise ValueError("edge_class must be one of %s" % (EDGE_CLASSES,))
        P = _immutable_copy(matrix)
        if P.determinant() == 0:
            raise ValueError("the parameter matrix is not invertible")
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_matrix", P)
        object.__setattr__(self, "_domain", domain)
        object.__setattr__(self, "_edge", edge_class)
        object.__setattr__(self, "_key", (name, edge_class, domain, matrix_key(P)))

    def __setattr__(self, name, value):
        raise AttributeError("Chart is immutable")

    @property
    def name(self):
        r"""
        The name of the chart.

        EXAMPLES::

            sage: from darmonpoints.series.charts import standard_charts
            sage: standard_charts(None, 5)["ebar"].name
            'ebar'
        """
        return self._name

    @property
    def matrix(self):
        r"""
        The parameter matrix (immutable).

        EXAMPLES::

            sage: from darmonpoints.series.charts import standard_charts
            sage: P = standard_charts(None, 5)["ebar"].matrix; P, P.is_immutable()
            (
            [0 1]
            [5 0], True
            )
        """
        return self._matrix

    @property
    def domain(self):
        r"""
        The convergence domain (a :class:`ChartDomain`).

        EXAMPLES::

            sage: from darmonpoints.series.charts import standard_charts
            sage: standard_charts(None, 5)["ebar"].domain
            ChartDomain(K - B(0, 0) + {oo})
        """
        return self._domain

    @property
    def edge_class(self):
        r"""
        The oriented-edge class: ``"E0"``, ``"E1"`` or ``None``.

        EXAMPLES::

            sage: from darmonpoints.series.charts import standard_charts
            sage: ch = standard_charts(None, 5); ch["e0"].edge_class, ch["ebar"].edge_class
            ('E0', 'E1')
        """
        return self._edge

    def contains(self, x):
        r"""
        Whether the point ``x`` lies in the convergence domain (see :meth:`ChartDomain.contains`; ``PrecisionError``
        if its digits do not decide).

        EXAMPLES::

            sage: from darmonpoints.series.charts import standard_charts
            sage: K = Qp(5, 10); eb = standard_charts(K, 5)["ebar"]
            sage: eb.contains(K(1)/5), eb.contains(K(1)), eb.contains(Infinity)
            (True, False, True)
        """
        return self._domain.contains(x)

    def coordinate(self, x):
        r"""
        The chart variable `P \cdot x` of the point ``x`` (``padic.affinoid.act_flt``; ``PrecisionError`` if the
        denominator vanishes to its precision).

        EXAMPLES::

            sage: from darmonpoints.series.charts import standard_chart
            sage: standard_chart("ebar", Qp(3, 5), 3).coordinate(Qp(3, 5)(1)/9)
            3 + O(3^6)
        """
        return act_flt(self._matrix, x)

    def point(self, t):
        r"""
        The point whose chart variable is ``t`` (the inverse of :meth:`coordinate`).

        EXAMPLES::

            sage: from darmonpoints.series.charts import standard_chart
            sage: K = Qp(3, 5); c = standard_chart("ebar", K, 3); c.point(c.coordinate(K(1)/9))
            3^-2 + O(3^3)
        """
        return act_flt(_adj(self._matrix), t)

    def __eq__(self, other):
        return isinstance(other, Chart) and self._key == other._key

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(("Chart",) + self._key)

    def __reduce__(self):
        return (Chart, (self._name, self._matrix, self._domain, self._edge))

    def __repr__(self):
        return "Chart(%r, %s, %r, %s)" % (self._name, self._matrix.list(), self._domain, self._edge)


def _check_field(K, p):
    p = ZZ(p)
    if K is not None:
        if ZZ(K.prime()) != p:
            raise ValueError("the field is %s-adic, not %s-adic" % (K.prime(), p))
        if K.absolute_e() != 1:
            raise NotImplementedError("ramified field: points on annuli need the vertex chart (not implemented)")
    return p


def standard_charts(K, p):
    r"""
    The two standard charts ``{"e0": ..., "ebar": ...}`` (see the module documentation) for the prime ``p``; ``K``
    (a p-adic field, or ``None`` for `\QQ_p`) is only checked: unramified (``NotImplementedError`` otherwise) and of
    prime ``p``. The parameter matrices are exact integer matrices, so the charts do not depend on the field.

    EXAMPLES::

        sage: from darmonpoints.series.charts import standard_charts
        sage: ch = standard_charts(None, 7); sorted(ch), ch["ebar"].matrix.list(), ch["ebar"].edge_class
        (['e0', 'ebar'], [0, 1, 7, 0], 'E1')
        sage: K = Qp(7, 10); standard_charts(K.extension(QQ['x']([-7, 0, 1]).change_ring(K), names='pi'), 7)
        Traceback (most recent call last):
        ...
        NotImplementedError: ramified field: points on annuli need the vertex chart (not implemented)
    """
    p = _check_field(K, p)
    e0 = Chart("e0", Matrix(ZZ, 2, 2, [1, 0, 0, 1]), ChartDomain(p, included=((0, 0),)), "E0")
    eb = Chart("ebar", Matrix(ZZ, 2, 2, [0, 1, p, 0]), ChartDomain(p, removed=((0, 0),), infinity=True), "E1")
    return {"e0": e0, "ebar": eb}


def vertex_chart(K, p):
    r"""
    The vertex chart ``"v"`` of TH4 (expansions on annuli, for ramified points): not implemented (open decision 6).

    EXAMPLES::

        sage: from darmonpoints.series.charts import vertex_chart
        sage: vertex_chart(None, 5)
        Traceback (most recent call last):
        ...
        NotImplementedError: the vertex chart 'v' is not implemented (TH4: only needed for ramified points on annuli)
    """
    raise NotImplementedError("the vertex chart 'v' is not implemented (TH4: only needed for ramified points on annuli)")


def standard_chart(name, K, p):
    r"""
    The standard chart called ``name`` (``"e0"``, ``"ebar"``; ``"v"`` raises ``NotImplementedError``; any other
    name ``ValueError``).

    EXAMPLES::

        sage: from darmonpoints.series.charts import standard_chart
        sage: standard_chart("e0", None, 3).matrix.is_one()
        True
    """
    if name == "v":
        return vertex_chart(K, p)
    ch = standard_charts(K, p)
    if name not in ch:
        raise ValueError("unknown standard chart %r" % (name,))
    return ch[name]


def transition(c0, c1):
    r"""
    The matrix `P_0 \operatorname{adj}(P_1)` (immutable): the coordinate of a point in the chart ``c0`` is its image,
    under this Moebius map, of its coordinate in the chart ``c1`` (`t_0 = P_0 P_1^{-1} t_1`). It is the action matrix
    of the identity from ``c0`` to ``c1`` (the old ``get_action_data(1, P_0, P_1)``).

    EXAMPLES::

        sage: from darmonpoints.series.charts import standard_charts, transition
        sage: ch = standard_charts(None, 5); transition(ch["e0"], ch["ebar"])
        [ 0 -1]
        [-5  0]
        sage: transition(ch["e0"], ch["e0"]).is_one()
        True
    """
    M = c0.matrix * _adj(c1.matrix)
    M.set_immutable()
    return M


def act_matrix(g, c0, c1):
    r"""
    The matrix `P_0 \operatorname{adj}(P_1 g)` (immutable; ``g`` is not modified): a series `F` of the chart ``c0``
    acted on (on the left) by ``g`` is, in the chart ``c1``, the series `F(M \cdot t)` with ``M`` this matrix (the
    old ``get_action_data(g, P_0, P_1)``: `(g F)(x) = F(g^{-1} x)`).

    EXAMPLES::

        sage: from darmonpoints.series.charts import standard_charts, act_matrix
        sage: ch = standard_charts(None, 5); g = matrix(ZZ, 2, 2, [1, 2, 5, 11])
        sage: act_matrix(g, ch["e0"], ch["e0"]) == g.adjugate(), g.is_immutable()
        (True, False)
    """
    M = c0.matrix * _adj(c1.matrix * g)
    M.set_immutable()
    return M
