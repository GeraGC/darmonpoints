r"""
The single series type of the series layer: :class:`SeriesModule`, :class:`SeriesElement`, :class:`ActionCache`
(WP 3b part i: the moments kind; part ii: the kinds ``"log"``, ``"dlog"``, ``"mer"``, whose series arithmetic,
action data and tails are in :mod:`~darmonpoints.series.mer`).

**Kinds.** ``"moments"`` (the old ``OCVn``: moments `\mu_0, \dots, \mu_n` of a distribution, moment `m` known modulo
`p^{n - m}`; see :mod:`~darmonpoints.series.moments`), ``"log"`` (`\log F`, constant term exactly 0, weight 0),
``"dlog"`` (`(\log F)'`, weight 2), ``"mer"`` (`F`, a principal unit, constant term exactly 1). Elements of the last
three are truncated series with certified coefficient precisions and a tail bound (WP prompt B2; see
:mod:`~darmonpoints.series.mer`); their module law is the sum for ``"log"``/``"dlog"`` and the PRODUCT for ``"mer"``
(``x + y`` is `xy`, ``-x`` is `1/x`, ``k * x`` is `x^k`, as in the old ``MeromorphicFunctionsElement``; library code
calls :meth:`SeriesElement.combine`, :meth:`SeriesElement.inverse`, :meth:`SeriesElement.power`).

**The coefficient-module protocol** (``coh.actions.CoefficientModule`` of WP 3a, implemented by duck typing; no
import of ``coh``): ``composable`` (``True`` for moments: a genuine finite matrix action, so the Horner evaluation
of 3a applies; ``False`` for the other kinds), ``finite_free`` (``True`` for moments), ``clear_cache()``,
``exact = False`` (moments are modulo `p^n`, so 3a builds no
`H^1`/`H_1` on them), ``zero()``, ``coerce(x)``, ``act(g, v)`` (``g`` a matrix, or a group element mapped to a
matrix by the module's ``embed``), ``is_zero(v)``, ``right_act(v, g)`` (the left action of `g^{-1}`; moments: of the
adjugate; never used by 3a), values with ``+``, ``-``, unary ``-``, ``int * v``; for the finite free moments module
``base_ring``, ``rank``, ``to_vector``, ``from_vector``, ``basis``, ``action_matrix``; and the four work hooks of a
``composable`` module (3a correction C4): ``to_work(v)`` (the integer column of the moments), ``act_work(g, w)``
(``action_matrix(g) * w``, not reduced), ``reduce_work(w)`` (entries modulo `p^n`, as the old Horner of
``cohomology_abstract``), ``from_work(w)`` (the element, once).

**Equality and hash** (WP prompt B8). Modules are equal by value (kind, field data, `p`, ``prec``, chart, weight)
and by ``embed`` (the same object, callables equal by ``==``, or bound methods of one function with equal owners:
``G.embed`` is a new object on each access); hash consistent. Elements are equal iff they have equal modules and charts and
their coefficients agree to the **smaller** precision of the two (:meth:`SeriesElement.equal_to_precision` returns
that common precision); this relation is not transitive, so the hash of an element is that of its module only.
Tests compare ``precisions()`` explicitly.

**Caches.** Each module owns an :class:`ActionCache` (or uses one passed in); the keys (:class:`CacheKeys`) contain
the kind, the field data, `p`, ``prec``, the source and target charts and every entry of the matrix with its
precision, so that sharing a cache between modules never returns a wrong matrix. ``module.cache.clear()`` is the
old ``OCVn.clear_cache``. The cache is not pickled (an unpickled module has an empty cache of the same ``maxsize``).
There is no global cache and no ``UniqueRepresentation``: two modules built from the same data are equal, not
identical.

**Inputs are never modified** (matrices are copied before anything is set immutable; lists are copied); every
returned matrix is immutable. No function takes a timeout; no module-level mutable state.

EXAMPLES::

    sage: from darmonpoints.series.module import SeriesModule
    sage: V = SeriesModule(None, 3, 4, "moments"); V.composable, V.exact, V.rank()
    (True, False, 5)
    sage: v = V([1, 2, 3, 4, 5]); v.precisions()
    [4, 3, 2, 1, 0]
    sage: v == V([1 + 81, 2 + 27, 3 + 9, 4 + 3, 0]), bool(V.zero()), loads(dumps(v)) == v
    (True, False, True)
    sage: L = SeriesModule(Qp(3, 10), 3, 4, "log"); L.composable, L.exact, L.weight
    (False, False, 0)
"""
from collections import OrderedDict
from types import MappingProxyType, MethodType

from sage.matrix.constructor import Matrix
from sage.rings.finite_rings.integer_mod_ring import Zmod
from sage.rings.infinity import Infinity
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.polynomial.polynomial_element import Polynomial as _SagePolynomial
from sage.rings.power_series_ring_element import PowerSeries as _SagePowerSeries
from sage.rings.rational_field import QQ
from sage.structure.element import Element as _SageElement
from sage.structure.element import Matrix as _SageMatrix
from sage.structure.element import ModuleElement as _SageModuleElement
from sage.structure.element import RingElement as _SageRingElement
from sage.structure.element import Vector as _SageVector

from darmonpoints.core.errors import PrecisionError
from darmonpoints.series.charts import Chart, matrix_key, standard_chart

__all__ = ["KINDS", "ActionCache", "CacheKeys", "SeriesModule", "SeriesElement"]

KINDS = ("moments", "log", "dlog", "mer")
_WEIGHT = MappingProxyType({"moments": 0, "log": 0, "dlog": 2, "mer": 0})
_MOMENTS_ONLY = "this operation exists for the moments kind only, not for %r"
_SHORT_SERIES = ("the series is known modulo t^%s only, the module needs t^%s: unknown coefficients are never taken as "
                 "zeros (truncate the series to a module of smaller prec, or pass the known polynomial as a list)")
_DEFAULT = "default"


def _iterable_sage_input(data):
    r"""
    Whether ``data`` may be read by iterating it: anything that is not a Sage element, and Sage module elements that
    are neither ring elements nor matrices (vectors, divisors). Ring elements (Laurent series and polynomials, p-adic
    numbers), matrices and other Sage elements (lazy series, whose iteration does not end) iterate to coefficients
    without their positions or precision (verify of the 3bii review fixes).

    EXAMPLES::

        sage: from darmonpoints.series.module import _iterable_sage_input
        sage: u = LaurentSeriesRing(Qp(5, 10), "u").gen()
        sage: [_iterable_sage_input(x) for x in ([1, 2], vector(ZZ, [1, 2]), 5*u + O(u^3), matrix(ZZ, 2, [1, 2, 3, 4]))]
        [True, True, False, False]
    """
    if not isinstance(data, _SageElement):
        return True
    return isinstance(data, _SageModuleElement) and not isinstance(data, (_SageRingElement, _SageMatrix))



class ActionCache:
    r"""
    A cache of action data owned by a module object (no global state): a mapping from keys (built by
    :class:`CacheKeys`) to immutable values, least recently used first out when ``maxsize`` (``None``: unbounded)
    is reached. ``clear()`` empties it; ``hits`` and ``misses`` count the lookups. Pickling gives an empty cache of
    the same ``maxsize``.

    EXAMPLES::

        sage: from darmonpoints.series.module import ActionCache
        sage: C = ActionCache(maxsize=2)
        sage: C.lookup("a", lambda: 1), C.lookup("a", lambda: 2), C.hits, C.misses
        (1, 1, 1, 1)
        sage: _ = C.lookup("b", lambda: 3); _ = C.lookup("c", lambda: 4); len(C), "a" in C
        (2, False)
        sage: C.clear(); len(C), len(loads(dumps(C))), loads(dumps(C)).maxsize
        (0, 0, 2)
    """

    __slots__ = ("_d", "_maxsize", "hits", "misses")

    def __init__(self, maxsize=None):
        if maxsize is not None and (int(maxsize) != maxsize or maxsize < 1):
            raise ValueError("maxsize must be a positive integer or None")
        self._d = OrderedDict()
        self._maxsize = None if maxsize is None else int(maxsize)
        self.hits = 0
        self.misses = 0

    @property
    def maxsize(self):
        r"""
        The maximal number of entries (``None``: unbounded).

        EXAMPLES::

            sage: from darmonpoints.series.module import ActionCache
            sage: ActionCache(3).maxsize, ActionCache().maxsize is None
            (3, True)
        """
        return self._maxsize

    def __len__(self):
        return len(self._d)

    def __contains__(self, key):
        return key in self._d

    def lookup(self, key, compute):
        r"""
        The value stored under ``key``, or ``compute()`` (stored, then returned). An exception raised by
        ``compute`` is propagated and nothing is stored.

        EXAMPLES::

            sage: from darmonpoints.series.module import ActionCache
            sage: C = ActionCache(); C.lookup((1, 2), lambda: 5), C.lookup((1, 2), lambda: 6)
            (5, 5)
            sage: C.lookup("x", lambda: 1 / 0)
            Traceback (most recent call last):
            ...
            ZeroDivisionError: rational division by zero
            sage: "x" in C
            False
        """
        try:
            val = self._d[key]
        except KeyError:
            pass
        else:
            self.hits += 1
            self._d.move_to_end(key)
            return val
        self.misses += 1
        val = compute()
        self._d[key] = val
        if self._maxsize is not None:
            while len(self._d) > self._maxsize:
                self._d.popitem(last=False)
        return val

    def clear(self):
        r"""
        Remove every entry (the old ``OCVn.clear_cache``).

        EXAMPLES::

            sage: from darmonpoints.series.module import ActionCache
            sage: C = ActionCache(); _ = C.lookup(1, lambda: 2); C.clear(); len(C)
            0
        """
        self._d.clear()

    def __reduce__(self):
        return (ActionCache, (self._maxsize,))

    def __repr__(self):
        return "ActionCache(%s entries, maxsize=%s)" % (len(self._d), self._maxsize)


class CacheKeys:
    r"""
    The keys of :class:`ActionCache` entries. A key holds everything that changes the value: the tag of the cached
    function, the kind, the field data, the prime, ``prec``, the source and target charts, every entry of the matrix
    with its precision (:func:`~darmonpoints.series.charts.matrix_key`), and the extra arguments.

    EXAMPLES::

        sage: from darmonpoints.series.module import CacheKeys
        sage: from darmonpoints.series.moments import MomentModule
        sage: g = matrix(ZZ, 2, 2, [1, 2, 5, 1])
        sage: CacheKeys.action(MomentModule(5, 3), "x", g) == CacheKeys.action(MomentModule(5, 4), "x", g)
        False
    """

    @staticmethod
    def action(module, tag, g, source=None, target=None, extra=()):
        r"""
        The key of the cached value ``tag`` of ``module`` for the matrix ``g`` (with its entries and their
        precisions), the source and target charts and the extra arguments.

        EXAMPLES::

            sage: from darmonpoints.series.module import CacheKeys
            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); K = Qp(5, 10)
            sage: g = matrix(K, 2, 2, [1, 2, 5, 1]); h = matrix(K, 2, 2, [1, 2, 5, K(1).add_bigoh(4)])
            sage: CacheKeys.action(V, "x", g) == CacheKeys.action(V, "x", h), CacheKeys.action(V, "x", g) == CacheKeys.action(V, "x", g)
            (False, True)
        """
        return (tag, module.kind, module.field_data, module.prime(), module.prec, source, target, matrix_key(g),
                tuple(extra))


def _field_data(K):
    from darmonpoints.padic.field_model import field_poly

    try:
        ptype = K._prec_type()
    except AttributeError:
        ptype = None
    return (ZZ(K.prime()), field_poly(K), ZZ(K.precision_cap()), ptype)


def _copy_matrix(g):
    if not isinstance(g, _SageMatrix) or g.nrows() != 2 or g.ncols() != 2:
        raise TypeError("a 2x2 matrix is needed, not %r" % (g,))
    h = g.__copy__()
    h.set_immutable()
    return h


def _adj(g):
    a, b, c, d = g.list()
    return Matrix(g.base_ring(), 2, 2, [d, -b, -c, a])


def _safe_hash(x):
    try:
        return hash(x)
    except TypeError:
        return hash(type(x).__qualname__)


def _same_embed(e1, e2):
    r"""
    Whether two ``embed`` callables are the same map: the same object; or bound methods of the same function whose
    owners are equal (``==``; a bound method such as ``G.embed`` is a new object on each attribute access, and a
    pickle round trip gives a copy of the owner); or callables equal by ``==`` (review 3bi, minor finding).

    EXAMPLES::

        sage: from darmonpoints.series.module import _same_embed
        sage: class G:
        ....:     def embed(self, g): return g
        sage: h = G(); h.embed is h.embed, _same_embed(h.embed, h.embed), _same_embed(h.embed, G().embed)
        (False, True, False)
        sage: _same_embed(None, None), _same_embed(None, h.embed)
        (True, False)
    """
    if e1 is e2:
        return True
    if e1 is None or e2 is None:
        return False
    if isinstance(e1, MethodType) or isinstance(e2, MethodType):
        if not (isinstance(e1, MethodType) and isinstance(e2, MethodType)):
            return False
        if e1.__func__ is not e2.__func__:
            return False
        e1, e2 = e1.__self__, e2.__self__
        if e1 is e2:
            return True
    try:
        return bool(e1 == e2)
    except Exception:  # noqa: BLE001 (objects whose == raises are compared by identity)
        return False


def _embed_hash(e):
    # consistent with _same_embed
    if e is None:
        return 0
    if isinstance(e, MethodType):
        return hash((e.__func__, _safe_hash(e.__self__)))
    return _safe_hash(e)


def _check_padic_integral(x, A):
    # a p-adic entry or scalar must be known to be integral: ValueError for a negative valuation (also when fewer
    # digits than the valuation are known), PrecisionError for a negative absolute precision (review 3bi, minor)
    if A != Infinity and not x.is_zero() and x.valuation() < 0:
        raise ValueError("negative valuation")
    if A != Infinity and A < 0:
        raise PrecisionError("%s is known modulo p^%s only: not known to be integral" % (x, A))


def _valuation(x, p):
    # the p-adic valuation of a nonzero exact rational or p-adic number
    if isinstance(x, (int, Integer)) or (hasattr(x, "parent") and x.parent() in (ZZ, QQ)):
        return QQ(x).valuation(p)
    return x.valuation()


def _scale_out_d(x, p, n):
    # x / p^v with v = v_p(x[1, 1]) (the representative of the Moebius map of x whose d is a p-adic unit; v of
    # either sign); x itself when v = 0 or d is an exact zero (check_admissible then decides); PrecisionError when
    # d is zero to its precision (the scaling, hence the action, is not determined by the known digits), for every n
    # (n = 0 included: part ii decision on the part i leftover)
    d = x[1, 1]
    P = d.parent()
    if P is ZZ or P is QQ:
        if d == 0:
            return x
        v = QQ(d).valuation(p)
        return x.change_ring(QQ) / ZZ(p) ** v if v else x
    if hasattr(P, "characteristic") and P.is_finite() and hasattr(d, "lift") and P.characteristic() > 0:
        m = ZZ(P.characteristic())
        N = m.valuation(p)
        dl = ZZ(d.lift())
        if N == 0:
            return x
        if dl % p**N == 0:
            # also at n = 0: the admissibility of the Moebius map does not depend on n (part ii decision)
            raise PrecisionError("the lower right entry is zero modulo %s^%s: the scaling that makes it a unit "
                                 "is not determined" % (p, N))
        v = dl.valuation(p)
        if v <= 0:
            return x
        q = p**v
        lifts = [ZZ(e.lift()) for e in x.list()]
        if any(e % q for e in lifts):
            raise ValueError("p divides denominator")
        return Matrix(Zmod(m // q), 2, 2, [e // q for e in lifts])
    if hasattr(d, "precision_absolute") and hasattr(P, "prime"):
        if ZZ(P.prime()) != p or P.absolute_degree() != 1:
            return x  # check_admissible raises TypeError (entries must lie in Q_p)
        if d.is_zero():
            A = d.precision_absolute()
            if A == Infinity:
                return x
            # also at n = 0 (part ii decision on the part i leftover: which matrices act does not depend on n)
            raise PrecisionError("the lower right entry %s is zero to its precision: the scaling that makes it a "
                                 "unit is not determined" % (d,))
        else:
            v = d.valuation()
        if v == 0:
            return x
        try:
            return x / ZZ(p) ** v if v > 0 else x * ZZ(p) ** (-v)
        except (ZeroDivisionError, ArithmeticError, TypeError) as e:
            raise ValueError("cannot divide the action matrix %s by %s^%s" % (x.list(), p, v)) from e
    return x


def _chart_matrix(M, c0, c1, p, n):
    r"""
    The matrix `x = P_1 M P_0^{-1}` of the action of ``M`` from the chart ``c0`` to the chart ``c1``, as a Moebius
    map, in the representative whose lower right entry `d` is a `p`-adic unit when there is one (review 3bi finding
    3 and its verify): `x` is computed as `P_1 M \operatorname{adj}(P_0)` (`= \det(P_0) P_1 M P_0^{-1}`) and then
    divided by `p^{v}`, `v = v_p(d)` (of either sign: `p` in a denominator of ``M`` is allowed here). A scalar
    does not change the Moebius map (module :mod:`~darmonpoints.series.moments`), and this is the only power of `p`
    that can make `d` a unit, so ``M`` acts from ``c0`` to ``c1`` iff this representative is admissible. (Dividing
    by `\det P_0` instead, as the first fix did, rejected admissible ``ebar -> e0`` actions; not dividing at all
    rejected even the identity in ``ebar``.) If `v = 0` or `d` is an exact zero, `x` is returned as computed and
    :func:`~darmonpoints.series.moments.check_admissible` decides (``ValueError``); if `d` is zero to its known
    precision and `n > 0` the scaling is not determined: ``PrecisionError``. The division can make other entries
    non-integral (``ValueError``) or, for p-adic or ``Zmod`` entries, lower their absolute precision by `v > 0`
    (``PrecisionError`` in ``check_admissible`` if fewer than `n` digits are left; fixed-modulus and floating-point
    entries are first converted by :func:`~darmonpoints.series.moments._tracked`, so the loss is counted for them
    too). Only used between charts that are
    not both the identity chart: in the chart ``e0`` alone the old rule applies (`d` must be a unit, no scaling, `p`
    in a denominator raises), so ``p * M`` or ``M / p`` act in ``ebar`` but not in ``e0`` (open question for the
    author, REVIEW_FIX "Verify fix round").

    EXAMPLES::

        sage: from darmonpoints.series.module import _chart_matrix
        sage: from darmonpoints.series.charts import standard_charts
        sage: ch = standard_charts(None, 5); e0, eb = ch["e0"], ch["ebar"]
        sage: _chart_matrix(identity_matrix(ZZ, 2), eb, eb, 5, 3)
        [-1  0]
        [ 0 -1]
        sage: _chart_matrix(matrix(ZZ, 2, 2, [2, 1, 5, 3]), eb, eb, 5, 3)
        [-3 -1]
        [-5 -2]
        sage: _chart_matrix(matrix(ZZ, 2, 2, [1, 0, 1, 1]), eb, e0, 5, 3)      # d = -1 is a unit: no scaling
        [ 0 -1]
        [-5 -1]
        sage: _chart_matrix(matrix(ZZ, 2, 2, [0, -1, 5, 0]), e0, eb, 5, 3)     # w_p: a scalar matrix
        [ 1  0]
        [ 0 -1]
    """
    from darmonpoints.series.moments import _tracked

    # fixed-modulus and floating-point entries first become precision-tracking (follow-up fix: x / p^v of a ZpFM
    # matrix claimed v digits that nobody knows)
    x = c1.matrix * _tracked(M, p) * _adj(c0.matrix)
    return _scale_out_d(x, p, n)


def _check_against_tail(coeffs, start, tail, p, default):
    # ValueError if a coefficient of index >= max(start, 1) has a known valuation (below its absolute precision) that
    # is smaller than the tail bound at its index (start = prec: the dropped coefficients)
    for m in range(max(start, 1), len(coeffs)):
        c = coeffs[m]
        if c.is_zero():
            continue
        v = c.valuation()
        b = tail.at(m, p)
        if v < c.precision_absolute() and v < b:
            raise ValueError("the coefficient of index %s has valuation %s, below the %s tail bound %s (%r): pass "
                             "tail= explicitly (None = unknown)" % (m, v, "default" if default else "given", b, tail))


def _rebuild_module(cls, K, p, prec, kind, chart, weight, embed, maxsize):
    M = cls.__new__(cls)
    SeriesModule.__init__(M, K, p, prec, kind, chart=chart, weight=weight, embed=embed, cache=ActionCache(maxsize))
    return M


class SeriesModule:
    r"""
    A module of series of kind ``kind`` (one of ``"moments"``, ``"log"``, ``"dlog"``, ``"mer"``) over the p-adic
    field ``K`` (ignored, and stored as ``None``, for moments, whose coefficient ring is `\ZZ/p^n`), prime ``p``,
    precision ``prec`` (moments: `n`, the depth is `n + 1`; other kinds: the `t`-adic length), default ``chart``
    (default: the standard chart ``"e0"``), ``weight`` (default 0, ``"dlog"``: 2), optional ``embed`` (a callable
    ``g -> 2x2 matrix``, for acting by group elements) and optional ``cache`` (an :class:`ActionCache` to share).

    A plain immutable object (no global cache); equal and hashed by value and by ``embed`` (see the module
    documentation); picklable (``embed`` must then be picklable; a module-level function unpickles to itself, so
    the unpickled module is equal to the original; for a bound method ``G.embed`` the unpickled module is equal to
    the original iff the owner ``G`` unpickles to an object equal to ``G``; the cache is not pickled).

    EXAMPLES::

        sage: from darmonpoints.series.module import SeriesModule
        sage: V = SeriesModule(None, 5, 3, "moments"); V
        Series module of kind moments, p = 5, prec = 3, chart e0
        sage: V == SeriesModule(Qp(5, 10), 5, 3, "moments"), V == loads(dumps(V)), V is SeriesModule(None, 5, 3, "moments")
        (True, True, False)
        sage: SeriesModule(None, 5, 3, "eta")
        Traceback (most recent call last):
        ...
        ValueError: unknown kind 'eta' (known: ('moments', 'log', 'dlog', 'mer'))

    Over a ramified field there is no standard chart (``NotImplementedError``); the kinds ``"mer"``, ``"log"``,
    ``"dlog"`` work with a chart given explicitly (their tails depend on `e`)::

        sage: from darmonpoints.series.charts import Chart, ChartDomain
        sage: E = Qp(3, 10).extension(QQ['x']([-3, 0, 1]), names='w')
        sage: SeriesModule(E, 3, 4, "log")
        Traceback (most recent call last):
        ...
        NotImplementedError: ramified field: ...; over a ramified field pass a Chart explicitly (chart=...)
        sage: M = SeriesModule(E, 3, 4, "log", chart=Chart("id", identity_matrix(ZZ, 2), ChartDomain(3)))
        sage: M([0, E.gen()]).tail
        TailBound(0, 1, 2)
    """

    exact = False

    def __init__(self, K, p, prec, kind, chart=None, weight=None, embed=None, cache=None):
        if kind not in KINDS:
            raise ValueError("unknown kind %r (known: %s)" % (kind, KINDS))
        p = ZZ(p)
        if not p.is_prime():
            raise ValueError("p must be prime")
        prec = ZZ(prec)
        if prec < 0 or (kind != "moments" and prec < 1):
            raise ValueError("invalid precision %s" % (prec,))
        if kind == "moments":
            K = None
            field_data = None
        else:
            if K is None or not hasattr(K, "prime"):
                raise TypeError("the %r kind needs a p-adic field" % (kind,))
            if not K.is_field():
                K = K.fraction_field()
            if ZZ(K.prime()) != p:
                raise ValueError("the field is %s-adic, not %s-adic" % (K.prime(), p))
            field_data = _field_data(K)
        if chart is None:
            try:
                chart = standard_chart("e0", K, p)
            except NotImplementedError as err:
                # ramified K: the standard charts are not defined (charts.py); the series kinds work with a chart
                # given explicitly (review 3bii, finding 5)
                raise NotImplementedError("%s; over a ramified field pass a Chart explicitly (chart=...)" % (err,))
        elif not isinstance(chart, Chart):
            raise TypeError("chart must be a Chart")
        weight = _WEIGHT[kind] if weight is None else ZZ(weight)
        if embed is not None and not callable(embed):
            raise TypeError("embed must be callable")
        if cache is None:
            cache = ActionCache()
        elif not isinstance(cache, ActionCache):
            raise TypeError("cache must be an ActionCache")
        self._K, self._p, self._prec, self._kind = K, p, prec, kind
        self._chart, self._weight, self._embed, self._cache = chart, weight, embed, cache
        self._field_data = field_data
        self._key = (kind, field_data, p, prec, chart, weight)
        if kind == "moments":
            self._N = p**prec
            self._ring = Zmod(self._N)

    # -- attributes ------------------------------------------------------------------------------------------------

    @property
    def K(self):
        r"""
        The p-adic field (``None`` for moments).

        EXAMPLES::

            sage: from darmonpoints.series.module import SeriesModule
            sage: SeriesModule(Qp(3, 10), 3, 4, "log").K, SeriesModule(Qp(3, 10), 3, 4, "moments").K
            (3-adic Field with capped relative precision 10, None)
        """
        return self._K

    def prime(self):
        r"""
        The prime `p`.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: MomentModule(7, 3).prime()
            7
        """
        return self._p

    @property
    def p(self):
        r"""
        The prime `p` (as :meth:`prime`).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: MomentModule(7, 3).p
            7
        """
        return self._p

    @property
    def prec(self):
        r"""
        The precision: for moments `n` (the depth is `n + 1`), for the other kinds the `t`-adic length.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: MomentModule(7, 3).prec
            2
        """
        return self._prec

    @property
    def kind(self):
        r"""
        The kind: ``"moments"``, ``"log"``, ``"dlog"`` or ``"mer"``.

        EXAMPLES::

            sage: from darmonpoints.series.module import SeriesModule
            sage: SeriesModule(Qp(3, 10), 3, 4, "dlog").kind
            'dlog'
        """
        return self._kind

    @property
    def chart(self):
        r"""
        The default chart of the elements.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: from darmonpoints.series.charts import standard_charts
            sage: MomentModule(5, 3).chart.name, MomentModule(5, 3, chart=standard_charts(None, 5)["ebar"]).chart.name
            ('e0', 'ebar')
        """
        return self._chart

    @property
    def weight(self):
        r"""
        The weight (0, or 2 for ``"dlog"``, unless given).

        EXAMPLES::

            sage: from darmonpoints.series.module import SeriesModule
            sage: K = Qp(3, 10); SeriesModule(K, 3, 4, "dlog").weight, SeriesModule(K, 3, 4, "log", weight=4).weight
            (2, 4)
        """
        return self._weight

    @property
    def embed(self):
        r"""
        The callable mapping group elements to 2x2 matrices, or ``None``.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: f = lambda g: g; MomentModule(5, 3, embed=f).embed is f, MomentModule(5, 3).embed is None
            (True, True)
        """
        return self._embed

    @property
    def cache(self):
        r"""
        The :class:`ActionCache` of this module.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: from darmonpoints.series.module import ActionCache
            sage: C = ActionCache(); MomentModule(5, 3, cache=C).cache is C, MomentModule(5, 3).cache
            (True, ActionCache(0 entries, maxsize=None))
        """
        return self._cache

    @property
    def field_data(self):
        r"""
        ``(p, defining polynomial or None, precision cap, precision type)`` of ``K``; ``None`` for moments.

        EXAMPLES::

            sage: from darmonpoints.series.module import SeriesModule
            sage: SeriesModule(Qp(3, 10), 3, 4, "log").field_data, SeriesModule(None, 3, 4, "moments").field_data
            ((3, None, 10, 'capped-rel'), None)
        """
        return self._field_data

    @property
    def composable(self):
        r"""
        ``True`` iff the action is a genuine finite matrix action (moments): 3a then evaluates by Horner.

        EXAMPLES::

            sage: from darmonpoints.series.module import SeriesModule
            sage: SeriesModule(None, 3, 4, "moments").composable, SeriesModule(Qp(3, 10), 3, 4, "mer").composable
            (True, False)
        """
        return self._kind == "moments"

    @property
    def finite_free(self):
        r"""
        ``True`` iff the module is finite free over its base ring with ``action_matrix`` (moments: over
        `\ZZ/p^n`); read by 3a with ``getattr`` (default ``False``).

        EXAMPLES::

            sage: from darmonpoints.series.module import SeriesModule
            sage: SeriesModule(None, 3, 4, "moments").finite_free, SeriesModule(Qp(3, 10), 3, 4, "log").finite_free
            (True, False)
        """
        return self._kind == "moments"

    def clear_cache(self):
        r"""
        Empty the :class:`ActionCache` of this module (the old ``OCVn.clear_cache``; called by 3a when present).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); _ = V.action_matrix(matrix(ZZ, 2, 2, [1, 0, 5, 1])); len(V.cache)
            1
            sage: V.clear_cache(); len(V.cache)
            0
        """
        self._cache.clear()

    def __eq__(self, other):
        return isinstance(other, SeriesModule) and self._key == other._key and _same_embed(self._embed, other._embed)

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(("SeriesModule",) + self._key + (_embed_hash(self._embed),))

    def __reduce__(self):
        return (_rebuild_module, (type(self), self._K, self._p, self._prec, self._kind, self._chart, self._weight,
                                  self._embed, self._cache.maxsize))

    def __repr__(self):
        return "Series module of kind %s, p = %s, prec = %s, chart %s" % (self._kind, self._p, self._prec,
                                                                          self._chart.name)

    def _need_moments(self):
        if self._kind != "moments":
            raise NotImplementedError(_MOMENTS_ONLY % (self._kind,))

    # -- elements --------------------------------------------------------------------------------------------------

    def __call__(self, data, chart=None, tail=_DEFAULT, exact_poly=False):
        r"""
        The element of this module given by ``data`` in the chart ``chart`` (default: the module's chart).

        Kinds ``"mer"``, ``"log"``, ``"dlog"``: ``data`` is a list of coefficients (elements of `K`, integers,
        rationals; a list is a polynomial: missing ones up to ``prec`` are exact zeros, extra ones are dropped), a
        :class:`~darmonpoints.padic.truncated.TruncatedSeries` over `K` of `t`-adic precision at least ``prec``, a
        Sage polynomial or power series (of precision at least ``prec``; other Sage ring elements, e.g. Laurent
        series or polynomials, lazy series and p-adic numbers, and matrices raise ``TypeError``: Sage's Laurent
        series drop leading coefficients that are zero only to their precision, so they cannot certify the input;
        convert explicitly. A Sage power series is read as Sage stores it: over extension fields of `\QQ_p` Sage
        drops trailing coefficients that are zero only to their precision when the series is truncated, e.g.
        ``R([1, 5, O(5^3)]).add_bigoh(3)`` has an exact zero at `t^2`; pass a list or a ``TruncatedSeries`` to keep
        such coefficients),
        an element of a module of the same kind and
        field with ``prec`` at least this one (truncated; transported if it is in another chart), or a divisor (an
        iterable of ``(point, multiplicity)`` pairs: :meth:`from_divisor`). A series known modulo `t^k` with
        `k <` ``prec`` raises ``PrecisionError``: its coefficients `k, \ldots,` ``prec`` `- 1` are unknown and are
        never taken as zeros. Given coefficients of index `\ge` ``prec`` (dropped) whose known valuation is below
        the tail bound raise ``ValueError`` (they contradict it; the check is on the raw input, before the
        ``"mer"`` normalisation by the constant term, as the tail bounds the raw data). The default tail (WP prompt B2) is an assumption on
        the series that the caller makes; it is not checked against the coefficients of index `<` ``prec``
        (``"mer"``: :func:`~darmonpoints.series.mer.is_ml_integral` says whether they satisfy the same bound
        `v(F_m) \ge m`); pass ``tail`` explicitly (``None`` = unknown) for series of another kind.
        ``"mer"``: divided by its constant term (certified; ``ValueError`` if that is an exact zero,
        ``PrecisionError`` if it is zero to its precision), as the old constructor; ``"log"``: the constant term must be
        zero to its precision (``ValueError`` otherwise) and becomes an exact 0. ``tail``: a
        :class:`~darmonpoints.series.mer.TailBound`, ``None`` (unknown) or the default of the kind
        (:func:`~darmonpoints.series.mer.default_tail`); ``exact_poly=True``: the old semantics (module documentation of
        :mod:`~darmonpoints.series.mer`).

        Moments: ``data`` is a list, tuple or vector of `n + 1` entries (a Sage ring element or matrix raises
        ``TypeError``) (integers, rationals with denominator prime
        to `p`, residues modulo a multiple of `p^n`, elements of `\QQ_p`), or a moments element of the same prime and
        depth at least `n + 1` (truncated). Moment `m` gets precision `\min(n - m, A_m)`, `A_m` the absolute
        precision of the entry (`\infty` for exact entries). ``ValueError`` for a wrong length, a negative valuation
        (also when the entry is known to fewer digits than its valuation) or `p` in a denominator;
        ``PrecisionError`` for a p-adic entry of negative absolute precision (not known to be integral). The input
        is copied (never aliased).

        An element given in another chart than ``chart`` is transported: it is truncated into this module in its
        own chart, then the identity acts on it to ``chart`` (:meth:`act_matrix`; ``ValueError`` when the transition
        is not admissible for moments, e.g. between ``e0`` and ``ebar``). The numbers are never relabelled.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(3, 4); K = Qp(3, 10)
            sage: V([1, K(2).add_bigoh(1), 3, 4]).precisions()
            [3, 1, 1, 0]
            sage: MomentModule(3, 3)(V([1, 2, 3, 4])).list()
            [1, 2, 3]
            sage: from darmonpoints.series.charts import Chart, ChartDomain
            sage: T = Chart("T", matrix(ZZ, 2, 2, [1, 1, 0, 1]), ChartDomain(3, included=((0, 0),)))
            sage: w = V([1, 2, 3, 4], chart=T); V(w) == w.act(identity_matrix(ZZ, 2), to_chart=V.chart)
            True
            sage: V([1, (K(1)/9).add_bigoh(0), 3, 4])
            Traceback (most recent call last):
            ...
            ValueError: negative valuation
            sage: from darmonpoints.series.module import SeriesModule
            sage: M = SeriesModule(Qp(5, 10), 5, 4, "mer"); t = PowerSeriesRing(Qp(5, 10), "t").gen()
            sage: M(1 + 5*t + O(t^2))
            Traceback (most recent call last):
            ...
            PrecisionError: the series is known modulo t^2 only, the module needs t^4: ...
            sage: M(1 + 5*t + 25*t^2 + O(t^5)).precisions(), M(1 + 5*t).precisions()
            ([+Infinity, 11, 12, +Infinity], [+Infinity, 11, +Infinity, +Infinity])
            sage: u = LaurentSeriesRing(Qp(5, 10), "u").gen()
            sage: M(1 + 5*u + 25*u^2 + O(u^5))
            Traceback (most recent call last):
            ...
            TypeError: cannot build a series from ... (LaurentSeries): pass a list, a polynomial, a power series or a TruncatedSeries
            sage: M([1, 1, 1, 1, 1])
            Traceback (most recent call last):
            ...
            ValueError: the coefficient of index 4 has valuation 0, below the default tail bound 4 (TailBound(0, 1, 0)): ...
            sage: from darmonpoints.series.mer import TailBound, is_ml_integral
            sage: M([1, 1, 1, 1, 1], tail=TailBound(0)).tail, M([1, 1, 1, 1, 1], tail=None).tail
            (TailBound(0, 0, 0), None)
            sage: M([1, 1, 1, 1]).tail, is_ml_integral(M([1, 1, 1, 1])), is_ml_integral(M([1, 5, 25, 5^3]))
            (TailBound(0, 1, 0), False, True)
        """
        if self._kind != "moments":
            return self._series_call(data, chart, tail, exact_poly)
        if tail is not _DEFAULT or exact_poly:
            raise ValueError("tail and exact_poly are for the kinds mer, log, dlog")
        if chart is None:
            chart = self._chart
        elif not isinstance(chart, Chart):
            raise TypeError("chart must be a Chart")
        from darmonpoints.series.moments import residue

        p, n = self._p, self._prec
        if isinstance(data, SeriesElement):
            M = data.module()
            if M.kind != "moments" or M.prime() != p or M.prec < n:
                raise ValueError("cannot convert %r into %r" % (data, self))
            reps = [x % self._N for x in data._data[: n + 1]]
            precs = [min(n - m, A) for m, A in enumerate(data._precs[: n + 1])]
            v = SeriesElement._make(self, data._chart, tuple(reps), tuple(precs))
            if data._chart != chart:
                # transport, never relabel (review 3bi finding 4)
                v = self.act_matrix(Matrix(ZZ, 2, 2, [1, 0, 0, 1]), v, to_chart=chart)
            return v
        if not _iterable_sage_input(data):
            # a polynomial, (Laurent) power series, ... is not a list of moments (review 3bii verify: iterating a
            # Sage element gives its coefficients without their positions and precision)
            raise TypeError("cannot build a vector of moments from %r: pass a list, tuple or vector" % (data,))
        try:
            entries = list(data)
        except TypeError:
            raise TypeError("cannot build a vector of moments from %r" % (data,))
        if len(entries) != n + 1:
            raise ValueError("expected %s moments, got %s" % (n + 1, len(entries)))
        reps, precs = [], []
        for m, x in enumerate(entries):
            # exact entries are stored modulo p^n as given (the digits beyond the filtration are kept, as the old
            # OCVn did, so that the work columns agree with the old ones); p-adic entries known to A < n digits
            # modulo p^A
            A = Infinity
            if not isinstance(x, (int, Integer)):
                try:
                    A = x.precision_absolute()
                except AttributeError:
                    A = Infinity
                else:
                    _check_padic_integral(x, A)
            k = n if A == Infinity else max(0, min(int(A), n))
            reps.append(residue(x, p, k) if k > 0 else ZZ(0))
            precs.append(min(n - m, k))
        return SeriesElement._make(self, chart, tuple(ZZ(r) for r in reps), tuple(precs))

    def zero(self):
        r"""
        The zero of the module law (moments: the zero vector, full filtration precision).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: z = MomentModule(5, 3).zero(); z.list(), z.precisions(), bool(z), z.is_zero()
            ([0, 0, 0], [2, 1, 0], False, True)
            sage: from darmonpoints.series.module import SeriesModule
            sage: z = SeriesModule(Qp(5, 6), 5, 3, "mer").zero(); z.coefficients(), bool(z)
            ([1 + O(5^6), 0, 0], False)
        """
        if self._kind != "moments":
            from darmonpoints.padic.truncated import TruncatedSeries
            from darmonpoints.series.mer import TailBound

            K, n = self._K, self._prec
            S = TruncatedSeries._make(K, [K.zero()] * n, [Infinity] * n, n)
            return SeriesElement._make_series(self, self._chart, S, TailBound(Infinity), False)
        n = self._prec
        return SeriesElement._make(self, self._chart, (ZZ(0),) * (n + 1), tuple(n - m for m in range(n + 1)))

    def coerce(self, x):
        r"""
        ``x`` as an element of this module, without any silent reduction: an element of this module is returned as
        it is; a list/tuple/vector of the right length is converted as by ``__call__``; elements of other modules
        raise ``ValueError``, other types ``TypeError``.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); V.coerce([1, 2, 3]).list()
            [1, 2, 3]
            sage: V.coerce(MomentModule(5, 4).zero())
            Traceback (most recent call last):
            ...
            ValueError: the element belongs to another module
            sage: V.coerce(3)
            Traceback (most recent call last):
            ...
            TypeError: cannot coerce 3 into a moments module
        """
        if isinstance(x, SeriesElement):
            if x.module() != self:
                raise ValueError("the element belongs to another module")
            return x
        if isinstance(x, (list, tuple, _SageVector)):
            return self(list(x))
        raise TypeError("cannot coerce %r into a %s module" % (x, self._kind))

    def is_zero(self, v):
        r"""
        Whether ``v`` is zero to its precision (protocol).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); V.is_zero([25, 5, 3]), V.is_zero([0, 1, 0])
            (True, False)
        """
        return self.coerce(v).is_zero()

    def basis(self):
        r"""
        The standard basis (moments `e_m`), as a new list.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: [b.list() for b in MomentModule(5, 2).basis()]
            [[1, 0], [0, 1]]
        """
        self._need_moments()
        n = self._prec
        return [self([1 if i == m else 0 for i in range(n + 1)]) for m in range(n + 1)]

    @property
    def ring(self):
        r"""
        `\ZZ/p^n` (moments).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: MomentModule(5, 3).ring
            Ring of integers modulo 25
        """
        self._need_moments()
        return self._ring

    def base_ring(self):
        r"""
        `\ZZ/p^n` (moments; the old ``OCVn.base_ring`` returned ``ZpCA(p, n)``).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: MomentModule(5, 3).base_ring()
            Ring of integers modulo 25
        """
        return self.ring

    def rank(self):
        r"""
        The number of moments `n + 1`.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: MomentModule(5, 3).rank()
            3
        """
        self._need_moments()
        return self._prec + 1

    def depth(self):
        r"""
        The old ``OCVn.depth``: `n + 1`.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: MomentModule(5, 3).depth()
            3
        """
        return self.rank()

    def dimension(self):
        r"""
        The old ``OCVn.dimension``: `n + 1`.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: MomentModule(5, 3).dimension()
            3
        """
        return self.rank()

    def precision_cap(self):
        r"""
        The old ``OCVn.precision_cap`` (it returned the depth `n + 1`, kept).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: MomentModule(5, 3).precision_cap()
            3
        """
        return self.rank()

    def is_exact(self):
        r"""
        ``False`` (the old ``OCVn.is_exact``).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: MomentModule(5, 3).is_exact()
            False
        """
        return False

    def is_overconvergent(self):
        r"""
        ``True`` (the old ``OCVn.is_overconvergent``).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: MomentModule(5, 3).is_overconvergent()
            True
        """
        return True

    def an_element(self):
        r"""
        The old ``OCVn._an_element_``: the moments `1, 2, \dots, n + 1`.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: MomentModule(5, 3).an_element()
            Moments [1, 2, 3] with precisions [2, 1, 0] (e0)
        """
        self._need_moments()
        return self(list(range(1, self._prec + 2)))

    def to_vector(self, v):
        r"""
        The vector over `\ZZ/p^n` of the moments of ``v`` (protocol; advisory since ``exact = False``).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(3, 3); V.to_vector(V([1, 2, 3]))
            (1, 2, 3)
        """
        from sage.modules.free_module_element import vector

        v = self.coerce(v)
        return vector(self._ring, list(v._data))

    def from_vector(self, lst):
        r"""
        The element with the moments ``lst`` (inverse of :meth:`to_vector`).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); v = V([1, 7, 3]); V.from_vector(V.to_vector(v)) == v
            True
        """
        return self([ZZ(x) if not hasattr(x, "lift") else ZZ(x.lift()) for x in lst])

    def from_column(self, col):
        r"""
        The element whose moments are the rows of the integer column ``col`` (``(n + 1) x 1``), with the full
        filtration precision (``buffers.moment_column`` is the inverse).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: from darmonpoints.series.buffers import moment_column
            sage: V = MomentModule(5, 3); v = V([1, 7, 3]); V.from_column(moment_column(v, 5, 2)) == v
            True
        """
        from darmonpoints.series.buffers import from_moment_column

        self._need_moments()
        return self(from_moment_column(col, self._p, self._prec))

    # -- matrices --------------------------------------------------------------------------------------------------

    def _as_matrix(self, g):
        if isinstance(g, _SageMatrix):
            return g
        if self._embed is None:
            raise TypeError("pass a 2x2 matrix, or build the module with embed= to act by %r" % (g,))
        M = self._embed(g)
        if not isinstance(M, _SageMatrix) or M.nrows() != 2 or M.ncols() != 2:
            raise TypeError("embed(%r) is not a 2x2 matrix" % (g,))
        return M

    def action_matrix(self, g, M=None):
        r"""
        The old ``OCVn.acting_matrix(g, M)``: for ``M`` ``None`` or the depth `n + 1`, the filtered moment matrix of
        ``g`` (row `i` reduced to `[0, p^{n - i})`); for ``M <`` depth, the ``M x M`` corner of the unfiltered matrix
        (:meth:`unfiltered_matrix`). ``g`` is a 2x2 matrix or (with ``embed``) a group element; it is not modified;
        the result is an immutable integer matrix, cached in ``self.cache``.

        Precision: the entries of ``g`` must be known modulo `p^n`; the result is then exactly the reduction of
        the moment matrix of every lift of ``g`` (rows as stated). Raises as the old function (``ValueError``: `d`
        not a unit, negative valuation, `p` in a denominator; ``IndexError``: ``M >`` depth) and
        ``PrecisionError`` for entries known to fewer than `n` digits (the old function used the lift). No
        condition on `c` or `\det g` (the matrix semantics of the old function); the certified action on moments
        (:meth:`act`) needs more.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); g = matrix(ZZ, 2, 2, [2, 3, 5, 7])
            sage: V.action_matrix(g)
            [1 0 0]
            [4 1 0]
            [0 0 0]
            sage: V.action_matrix(g, 2)
            [1 0]
            [4 1]
        """
        from darmonpoints.series.moments import filtered_matrix, matrix_residues

        self._need_moments()
        g = self._as_matrix(g)
        depth = self._prec + 1
        if M is None or M == depth:
            key = CacheKeys.action(self, "filtered", g)
            return self._cache.lookup(key, lambda: filtered_matrix(matrix_residues(g, self._p, self._prec),
                                                                   self._p, self._prec))
        M = ZZ(M)
        if M > depth or M < 0:
            raise IndexError("column index out of range")
        U = self.unfiltered_matrix(g)
        S = U.submatrix(0, 0, M, M)
        S.set_immutable()
        return S

    def unfiltered_matrix(self, g):
        r"""
        The old ``OCVn._get_powers(g)``: the moment matrix of ``g`` modulo `p^n` (row `i` = the first `n + 1`
        coefficients of `((b + az)/(d + cz))^i`), immutable, cached; precision and exceptions as
        :meth:`action_matrix`.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: MomentModule(5, 3).unfiltered_matrix(matrix(ZZ, 2, 2, [2, 3, 5, 7]))
            [ 1  0  0]
            [ 4  1 10]
            [16  8  6]
        """
        from darmonpoints.series.moments import matrix_residues, unfiltered_matrix_of

        self._need_moments()
        g = self._as_matrix(g)
        key = CacheKeys.action(self, "unfiltered", g)
        return self._cache.lookup(key, lambda: unfiltered_matrix_of(matrix_residues(g, self._p, self._prec),
                                                                    self._p, self._prec))

    def _act_data(self, M, c0, c1):
        # (filtered matrix of the admissible matrix x = P1 M P0^-1), cached by source, target and M
        from darmonpoints.series.moments import check_admissible, filtered_matrix

        def compute():
            x = M
            if not (c0.matrix.is_one() and c1.matrix.is_one()):
                x = _chart_matrix(M, c0, c1, self._p, self._prec)
            abcd = check_admissible(x, self._p, self._prec)
            return filtered_matrix(abcd, self._p, self._prec)

        key = CacheKeys.action(self, "act", M, c0, c1)
        return self._cache.lookup(key, compute)

    def unscaled_action_matrices(self, gs, M=None, ctx=None):
        r"""
        The list of :meth:`action_matrix` ``(g, M)`` for the matrices ``gs`` (B6 entry point 1), computed in one
        pass over flat buffers without the cache: the residues of all the matrices are written into one ``FmpzVec``
        (4 entries per matrix) and each matrix is read from it by the kernel (``accumulate`` for the filtered
        matrices, ``moment_matrix`` for the unfiltered ones, both serial). ``ctx`` (a ``KernelContext``, default
        from the settings) is accepted for the uniform signature; the results do not depend on it. Precision and
        exceptions as :meth:`action_matrix`.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 4); gs = [matrix(ZZ, 2, 2, [2, 3, 5, 7]), matrix(ZZ, 2, 2, [1, 0, 5, 1])]
            sage: V.unscaled_action_matrices(gs) == [V.action_matrix(g) for g in gs]
            True
        """
        from darmonpoints.padic.kernels.buffers import FmpzVec
        from darmonpoints.padic.kernels.threads import KernelContext
        from darmonpoints.series.moments import filtered_matrix, matrix_residues, unfiltered_matrix_of

        self._need_moments()
        if ctx is None:
            ctx = KernelContext.from_settings()
        p, n = self._p, self._prec
        depth = n + 1
        if M is not None:
            M = ZZ(M)
            if M > depth or M < 0:
                raise IndexError("column index out of range")
        flat = []
        for g in gs:
            flat.extend(matrix_residues(self._as_matrix(g), p, n))
        buf = FmpzVec.from_list(flat)
        out = []
        for k in range(len(buf) // 4):
            abcd = tuple(buf[4 * k + j] for j in range(4))
            if M is None or M == depth:
                out.append(filtered_matrix(abcd, p, n))
            else:
                S = unfiltered_matrix_of(abcd, p, n).submatrix(0, 0, M, M)
                S.set_immutable()
                out.append(S)
        return out

    # -- the action ------------------------------------------------------------------------------------------------

    def act(self, g, v, to_chart=None):
        r"""
        The left action of ``g`` (a 2x2 matrix, or a group element mapped by ``embed``) on ``v`` (protocol), the
        result in the chart ``to_chart`` (default: the chart of ``v``). See :meth:`act_matrix`.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3, embed=lambda k: matrix(ZZ, 2, 2, [1, k, 0, 1])); v = V([1, 2, 3])
            sage: V.act(2, v) == V.act(matrix(ZZ, 2, 2, [1, 2, 0, 1]), v), V.act(2, v)
            (True, Moments [1, 4, 0] with precisions [2, 1, 0] (e0))
        """
        return self.act_matrix(self._as_matrix(g), v, to_chart=to_chart)

    def act_matrix(self, M, v, to_chart=None):
        r"""
        The left action of the 2x2 matrix ``M`` on the element ``v``, expressed in the chart ``to_chart`` (default:
        the chart of ``v``); ``M`` is not modified.

        Kinds ``"mer"``, ``"log"``, ``"dlog"``: `(MF)(x) = F(M^{-1}x)`, i.e. the series is composed with the Moebius
        map `P_0 \operatorname{adj}(P_1 M)` through :func:`~darmonpoints.series.mer.action_data` (cached in
        ``self.cache``) and :func:`~darmonpoints.series.mer.act_series` (precision and tail rules there:
        ``PrecisionError`` when the tail does not certify the result).

        Moments: push-forward along the Moebius map of `x = P_1 M P_0^{-1}` (`P_0`, `P_1` the matrices of the
        source and target charts; `x = M` in a single chart; computed as `P_1 M \operatorname{adj}(P_0)`, divided by
        `p^{v_p(d)}` when the lower right entry `d` is not a unit, e.g. for the chart ``ebar``; see
        ``_chart_matrix``), i.e. `(x\mu)_i = \sum_j A(x)_{ij} \mu_j` with the filtered moment matrix `A(x)`
        (:mod:`~darmonpoints.series.moments`). `x` must be admissible
        (`d` a unit, `p | c`, `\det x` not an exact zero: ``ValueError`` otherwise, ``PrecisionError`` if it is known
        modulo less than `p^n`; see :func:`~darmonpoints.series.moments.check_admissible`). Precision: moment `i` of the result is certified modulo
        `p^{\min(n - i, \min_j(v(A_{ij}) + A_j))}` (`A_j` the precision of moment `j` of ``v``), which is the full
        filtration precision `n - i` when ``v`` has full precision; it is a left action:
        ``act(g, act(h, v)) == act(g * h, v)`` with equal precisions.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(3, 4); g = matrix(ZZ, 2, 2, [1, 1, 3, 1]); h = matrix(ZZ, 2, 2, [2, 0, 9, 1])
            sage: v = V([1, 2, 3, 4])
            sage: V.act(g, V.act(h, v)) == V.act(g * h, v)
            True
            sage: V.act(matrix(ZZ, 2, 2, [1, 1, 1, 1]), v)
            Traceback (most recent call last):
            ...
            ValueError: the lower left entry is not divisible by p: the action does not preserve the filtration
        """
        from darmonpoints.series.moments import act_on_moments

        v = self.coerce(v)
        if not isinstance(M, _SageMatrix):
            raise TypeError("act_matrix needs a 2x2 matrix")
        c0 = v._chart
        c1 = c0 if to_chart is None else to_chart
        if not isinstance(c1, Chart):
            raise TypeError("to_chart must be a Chart")
        if self._kind != "moments":
            return self._act_series(M, v, c1)
        A = self._act_data(M, c0, c1)
        n = self._prec
        full = all(A_j == n - j for j, A_j in enumerate(v._precs))
        reps, precs = act_on_moments(A, v._data, v._precs, self._p, n, full)
        return SeriesElement._make(self, c1, tuple(reps), tuple(precs))

    def right_act(self, v, g):
        r"""
        The left action of `g^{-1}` on ``v`` (moments: of the adjugate of the matrix of ``g``, the old
        ``OCVnElement.r_act_by``). Protocol; never used by 3a.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); g = matrix(ZZ, 2, 2, [1, 1, 5, 2]); v = V([1, 2, 3])
            sage: V.right_act(V.act(g, v), g) == V.act(matrix(ZZ, 2, 2, [2, 0, 0, 2]), v)
            True
        """
        M = self._as_matrix(g)
        return self.act_matrix(_adj(M), v)

    # -- the kinds mer, log, dlog ----------------------------------------------------------------------------------

    def _series_call(self, data, chart, tail, exact_poly):
        from darmonpoints.padic.truncated import TruncatedSeries, _fix, _val
        from darmonpoints.series import mer as _mer

        K, n, kind = self._K, self._prec, self._kind
        if chart is None:
            chart = self._chart
        elif not isinstance(chart, Chart):
            raise TypeError("chart must be a Chart")
        default = tail is _DEFAULT
        if default:
            tail = _mer.default_tail(kind, K)
        elif tail is not None and not isinstance(tail, _mer.TailBound):
            raise TypeError("tail must be a TailBound, None or omitted")
        exact_poly = bool(exact_poly)
        if isinstance(data, SeriesElement):
            M = data.module()
            if M.kind != kind or M.field_data != self._field_data or M.prec < n:
                raise ValueError("cannot convert %r into %r" % (data, self))
            S = data._data.truncate(n)
            S = TruncatedSeries._make(K, [K(c) for c in S._c], list(S._A), n)
            t = data._tail
            if not data._exact and t is not None and M.prec > n:
                # the dropped coefficients n .. prec - 1 join the tail (same slope and loss)
                p = self._p
                t = t.floor_mode()
                c = t.c
                vals = [(i, _val(r_, A)) for i, (r_, A) in enumerate(zip(data._data._c, data._data._A))
                        if n <= i and A != Infinity]
                if t.is_zero_tail():
                    t = _mer.TailBound(min(v for _, v in vals), 0, 0) if vals else t
                else:
                    for i, v_ in vals:
                        c = min(c, v_ - t.s * i + t.L * _mer._floor_log(i, p))
                    t = _mer.TailBound(c, t.s, t.L)
            v = SeriesElement._make_series(self, data._chart, S, t, data._exact)
            if data._chart != chart:
                v = self.act_matrix(Matrix(ZZ, 2, 2, [1, 0, 0, 1]), v, to_chart=chart)
            return v
        if isinstance(data, TruncatedSeries):
            if data.base_ring() is not K and _field_data(data.base_ring()) != self._field_data:
                raise ValueError("the series is over another field")
            if data.prec() < n:
                raise PrecisionError(_SHORT_SERIES % (data.prec(), n))
            coeffs = data.coefficients()
        elif isinstance(data, (_SagePolynomial, _SagePowerSeries)):
            # a Sage power series known modulo t^k: the coefficients k .. n - 1 are unknown, never exact zeros. (Only
            # polynomials and power series take this path, not any object with padded_list, e.g. Ore polynomials)
            k = data.prec() if hasattr(data, "prec") else Infinity
            if k != Infinity and k < n:
                raise PrecisionError(_SHORT_SERIES % (k, n))
            coeffs = list(data.list()) if k == Infinity else list(data.padded_list(max(n, k)))
        else:
            if not _iterable_sage_input(data):
                # e.g. a Laurent series or polynomial or a lazy series: iterating it gives coefficients without their
                # positions (from the valuation on) and without the t-adic precision (review 3bii verify); never
                # guess. (Vectors and divisors, also Sage module elements, are iterated.)
                raise TypeError("cannot build a series from %r (%s): pass a list, a polynomial, a power series or a "
                                "TruncatedSeries" % (data, type(data).__name__))
            try:
                items = list(data)
            except TypeError:
                raise TypeError("cannot build a series from %r" % (data,))
            if items and all(isinstance(x, tuple) and len(x) == 2 for x in items):
                return self.from_divisor(items, chart=chart, exact_poly=exact_poly)
            coeffs = items
        first_is_one = bool(coeffs) and isinstance(coeffs[0], (int, Integer)) and coeffs[0] == 1
        coeffs = [_mer._to_field(x, K) for x in coeffs]
        if not exact_poly and tail is not None:
            # a given coefficient of index >= prec (it is dropped) whose known valuation is below the tail bound
            # contradicts the tail (review 3bii, finding 6b)
            _check_against_tail(coeffs, n, tail, self._p, default)
        coeffs = coeffs[:n]
        coeffs += [K.zero()] * (n - len(coeffs))
        S = TruncatedSeries(K, coeffs, n)
        if kind == "mer":
            c0, A0 = S._c[0], S._A[0]
            if A0 == Infinity and c0.is_zero():
                raise ValueError("the constant term is zero: not a principal unit")
            if not (first_is_one or (A0 == Infinity and c0 == 1)):
                v0 = _mer._vlow(c0, A0)
                if v0 >= A0:
                    raise PrecisionError("the constant term is zero to its precision: cannot normalise")
                inv = _fix(~c0, A0 - 2 * v0)
                S = S * inv[0].add_bigoh(inv[1])
                if tail is not None:
                    tail = tail.shift(-v0)
            S = TruncatedSeries._make(K, [K.zero()] + list(S._c[1:]), [Infinity] + list(S._A[1:]), n)
        elif kind == "log":
            if not S._c[0].is_zero():
                raise ValueError("the log kind has constant term 0, not %s" % (S[0],))
            S = TruncatedSeries._make(K, [K.zero()] + list(S._c[1:]), [Infinity] + list(S._A[1:]), n)
        return SeriesElement._make_series(self, chart, S, None if exact_poly else tail, exact_poly)

    def from_divisor(self, D, chart=None, exact_poly=False):
        r"""
        The element of this module (``"mer"``: :func:`~darmonpoints.series.mer.from_divisor`; ``"log"``:
        :func:`~darmonpoints.series.mer.log_series_of_divisor`; ``"dlog"``: the derivative of the latter,
        `-\sum_Q n_Q \sum_m x_Q^{m+1} t^m`) of the divisor ``D`` (an iterable of ``(point, multiplicity)``), in the
        chart ``chart`` (default: the module's chart).

        EXAMPLES::

            sage: from darmonpoints.series.module import SeriesModule
            sage: K = Qp(5, 8); D = [(K(1)/5, 1), (K(3)/25, -1)]
            sage: F = SeriesModule(K, 5, 3, "mer").from_divisor(D); L = SeriesModule(K, 5, 3, "log").from_divisor(D)
            sage: d = SeriesModule(K, 5, 2, "dlog").from_divisor(D); d.tail
            TailBound(1, 1, 0)
        """
        from darmonpoints.series import mer as _mer

        chart = self._chart if chart is None else chart
        if self._kind == "mer":
            return _mer.from_divisor(D, chart, self._prec, self._K, module=self, exact_poly=exact_poly)
        if self._kind == "log":
            return _mer.log_series_of_divisor(D, chart, self._prec, self._K, module=self, exact_poly=exact_poly)
        if self._kind == "dlog":
            L = SeriesModule(self._K, self._p, self._prec + 1, "log", chart=chart)
            l = _mer.log_series_of_divisor(D, chart, self._prec + 1, self._K, module=L, exact_poly=exact_poly)
            S = l._data.derivative()
            t = None if exact_poly else _mer.derivative_tail(l._tail, self._p, _mer._e(self._K))
            return SeriesElement._make_series(self, chart, S, t, exact_poly)
        raise NotImplementedError("the pairing of moments with a divisor is series.convert (WP 3b part iii)")

    def action_data(self, g, from_chart=None, to_chart=None, prec=None, cache=True):
        r"""
        :func:`~darmonpoints.series.mer.action_data` of this module (kinds ``"mer"``, ``"log"``, ``"dlog"``).

        EXAMPLES::

            sage: from darmonpoints.series.module import SeriesModule
            sage: M = SeriesModule(Qp(5, 8), 5, 2, "mer"); M.action_data(matrix(ZZ, 2, 2, [1, 1, 0, 1])).abcd
            (1 + O(5^8), 4 + 4*5 + 4*5^2 + 4*5^3 + 4*5^4 + 4*5^5 + 4*5^6 + 4*5^7 + O(5^8), 0, 1 + O(5^8))
        """
        from darmonpoints.series.mer import action_data

        return action_data(self, g, from_chart, to_chart, prec=prec, cache=cache)

    def _act_series(self, M, v, c1):
        from darmonpoints.series.mer import act_series, action_data

        A = action_data(self, M, v._chart, c1)
        S, tail = act_series(self._kind, self._K, v._data, v._tail, v._exact, A)
        return SeriesElement._make_series(self, c1, S, None if v._exact else tail, v._exact)

    # -- the work hooks of a composable module (3a correction C4) --------------------------------------------------

    def to_work(self, v):
        r"""
        The work representation of ``v``: the ``(n + 1) x 1`` integer column of its moments as stored (residues
        modulo `p^n`; the old Horner took ``v._moments.lift()``). ``v`` must have the full filtration precision
        (``PrecisionError`` otherwise: the work representation carries no precisions) and be expanded in the
        module's chart (``ValueError`` otherwise: the work column carries no chart, and :meth:`act_work` and
        :meth:`from_work` use the module's chart; transport it first with ``act(1, v, to_chart=module.chart)``).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); V.to_work(V([1, 2, 3])).list()
            [1, 2, 3]
            sage: from darmonpoints.series.charts import Chart, ChartDomain
            sage: T = Chart("T", matrix(ZZ, 2, 2, [1, 1, 0, 1]), ChartDomain(5, included=((0, 0),)))
            sage: V.to_work(V([1, 2, 3], chart=T))
            Traceback (most recent call last):
            ...
            ValueError: to_work needs an element in the module's chart e0, not T
        """
        v = self.coerce(v)
        if v._chart != self._chart:
            raise ValueError("to_work needs an element in the module's chart %s, not %s"
                             % (self._chart.name, v._chart.name))
        n = self._prec
        if any(A != n - m for m, A in enumerate(v._precs)):
            raise PrecisionError("to_work needs the full filtration precision")
        return Matrix(ZZ, n + 1, 1, list(v._data))

    def act_work(self, g, w):
        r"""
        ``action_matrix(g) * w`` (the filtered matrix of the old Horner, ``generator_acting_matrix``), not reduced,
        in the module's chart (the chart of every work column, see :meth:`to_work`). ``g`` (a matrix or a group element
        mapped by ``embed``) must be admissible (``ValueError`` otherwise), so that the filtration is preserved and
        :meth:`from_work` may claim it.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); g = matrix(ZZ, 2, 2, [2, 1, 5, 3]); v = V([1, 2, 3])
            sage: V.from_work(V.reduce_work(V.act_work(g, V.to_work(v)))) == V.act(g, v)
            True
            sage: V.act_work(matrix(ZZ, 2, 2, [1, 0, 1, 1]), V.to_work(v))
            Traceback (most recent call last):
            ...
            ValueError: the lower left entry is not divisible by p: the action does not preserve the filtration
        """
        A = self._act_data(self._as_matrix(g), self._chart, self._chart)
        return A * w

    def reduce_work(self, w):
        r"""
        The entries of the work column ``w`` modulo `p^n` (the old Horner reduced modulo ``V._pN``).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: MomentModule(5, 3).reduce_work(matrix(ZZ, 3, 1, [26, -1, 50])).list()
            [1, 24, 0]
        """
        N = self._N
        return w.apply_map(lambda x: ZZ(x) % N)

    def from_work(self, w):
        r"""
        The element (in the module's chart, full filtration precision) of the work column ``w``.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: MomentModule(5, 3).from_work(matrix(ZZ, 3, 1, [26, -1, 50]))
            Moments [1, 24, 0] with precisions [2, 1, 0] (e0)
        """
        self._need_moments()
        n = self._prec
        if w.nrows() != n + 1 or w.ncols() != 1:
            raise ValueError("expected a %s x 1 column" % (n + 1,))
        N = self._N
        return SeriesElement._make(self, self._chart, tuple(ZZ(x) % N for x in w.list()),
                                   tuple(n - m for m in range(n + 1)))


def _rebuild_element(module, chart, data, precs, tail=None, exact=False):
    if chart is None:
        chart = module.chart
    if module.kind != "moments":
        return SeriesElement._make_series(module, chart, data, tail, exact)
    return SeriesElement._make(module, chart, tuple(data), tuple(precs))


class SeriesElement:
    r"""
    An element of a :class:`SeriesModule` (one class for every kind), in a chart. Moments: the representatives in
    `[0, p^n)` of the moments and their certified precisions (moment `m`: at most `n - m`).

    Immutable. Module law ``x + y``, ``x - y``, ``-x``, ``k * x`` (``k`` an integer), also as the named methods
    :meth:`combine`, :meth:`inverse`, :meth:`power` (what library code calls; for the ``"mer"`` kind of part ii they
    are the product, inverse and power of series). Equality and hash: see the module documentation.

    EXAMPLES::

        sage: from darmonpoints.series.moments import MomentModule
        sage: V = MomentModule(5, 3); x = V([1, 2, 3]); y = V([4, 0, 1])
        sage: (x + y).list(), (x - y).list(), (-x).list(), (2 * x).list(), x.combine(y) == x + y
        ([5, 2, 4], [22, 2, 2], [24, 23, 22], [2, 4, 6], True)
        sage: x.precisions(), (5 * x).precisions()
        ([2, 1, 0], [2, 1, 0])
    """

    __slots__ = ("_module", "_chart", "_data", "_precs", "_tail", "_exact")

    @classmethod
    def _make(cls, module, chart, data, precs, tail=None, exact=False):
        x = cls.__new__(cls)
        object.__setattr__(x, "_module", module)
        object.__setattr__(x, "_chart", chart)
        object.__setattr__(x, "_data", data)
        object.__setattr__(x, "_precs", precs)
        object.__setattr__(x, "_tail", tail)
        object.__setattr__(x, "_exact", exact)
        return x

    @classmethod
    def _make_series(cls, module, chart, S, tail, exact):
        # an element of kind mer/log/dlog from its internal TruncatedSeries (mer: H = F - 1), copied
        from darmonpoints.padic.truncated import TruncatedSeries

        K = module.K
        n = module.prec
        if len(S) != n:
            raise ValueError("the series has length %s, not %s" % (len(S), n))
        S = TruncatedSeries._make(K, list(S._c), list(S._A), n)
        precs = list(S._A)
        if module.kind == "mer":
            precs[0] = Infinity
        return cls._make(module, chart, S, tuple(precs), None if exact else tail, bool(exact))

    def __setattr__(self, name, value):
        raise AttributeError("SeriesElement is immutable")

    def __reduce__(self):
        return (_rebuild_element, (self._module, self._chart, self._data, self._precs, self._tail, self._exact))

    # -- attributes ------------------------------------------------------------------------------------------------

    def module(self):
        r"""
        The module of the element.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); v = V([1, 7, 3])
            sage: v.module() == V
            True
        """
        return self._module

    def parent(self):
        r"""
        The module of the element (as :meth:`module`).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); v = V([1, 7, 3])
            sage: v.parent() == V
            True
        """
        return self._module

    @property
    def kind(self):
        r"""
        The kind of the module.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); v = V([1, 7, 3])
            sage: v.kind
            'moments'
        """
        return self._module.kind

    @property
    def chart(self):
        r"""
        The chart in which the element is expanded.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); v = V([1, 7, 3])
            sage: v.chart.name
            'e0'
        """
        return self._chart

    @property
    def prec(self):
        r"""
        The precision of the module (moments: `n`).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); v = V([1, 7, 3])
            sage: v.prec
            2
        """
        return self._module.prec

    def precisions(self):
        r"""
        The certified absolute precision of each coefficient (moments: of each moment), as a new list.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: MomentModule(5, 3)([1, Qp(5, 10)(7).add_bigoh(0), 3]).precisions()
            [2, 0, 0]
        """
        return list(self._precs)

    def coefficients(self):
        r"""
        The coefficients as p-adic numbers with their certified precisions (moments: :meth:`moments`).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); v = V([1, 7, 3])
            sage: v.coefficients()
            [1 + O(5^2), 2 + O(5), O(5^0)]
        """
        if self._module.kind == "moments":
            return self.moments()
        c = self._data.coefficients()
        if self._module.kind == "mer":
            c[0] = self._module.K(1)
        return c

    def __len__(self):
        return len(self._data)

    def __repr__(self):
        if self._module.kind == "moments":
            return "Moments %s with precisions %s (%s)" % (list(self._data), list(self._precs), self._chart.name)
        t = "exact polynomial" if self._exact else "tail %s" % (self._tail,)
        return "Series of kind %s %s (%s, %s)" % (self._module.kind, self.coefficients(), self._chart.name, t)

    @property
    def tail(self):
        r"""
        The tail bound (kinds ``"mer"``, ``"log"``, ``"dlog"``): a :class:`~darmonpoints.series.mer.TailBound`,
        ``None`` (unknown) or ``+Infinity`` for an exact polynomial (WP prompt B2). Moments: ``None``.

        EXAMPLES::

            sage: from darmonpoints.series.module import SeriesModule
            sage: M = SeriesModule(Qp(5, 6), 5, 3, "log"); M([0, 5, 25]).tail, M([0, 5], exact_poly=True).tail
            (TailBound(0, 1, 1), +Infinity)
        """
        return Infinity if self._exact else self._tail

    @property
    def exact_poly(self):
        r"""
        Whether the element is an exact polynomial (the old semantics, WP prompt B2).

        EXAMPLES::

            sage: from darmonpoints.series.module import SeriesModule
            sage: SeriesModule(Qp(5, 6), 5, 3, "mer")([1, 5], exact_poly=True).exact_poly
            True
        """
        return self._exact

    def series(self):
        r"""
        The internal truncated series, as a new :class:`~darmonpoints.padic.truncated.TruncatedSeries`
        (``"mer"``: `F - 1`; ``"log"``: `\log F`; ``"dlog"``: `(\log F)'`).

        EXAMPLES::

            sage: from darmonpoints.series.module import SeriesModule
            sage: SeriesModule(Qp(5, 6), 5, 3, "mer")([1, 5]).series().coefficients()
            [0, 5 + O(5^7), 0]
        """
        from darmonpoints.padic.truncated import TruncatedSeries

        self._need_series()
        S = self._data
        return TruncatedSeries._make(S.base_ring(), list(S._c), list(S._A), len(S))

    def power_series(self):
        r"""
        The Sage power series of the element (``"mer"``: `F`, with constant term 1; the old ``power_series``).

        EXAMPLES::

            sage: from darmonpoints.series.module import SeriesModule
            sage: SeriesModule(Qp(5, 6), 5, 3, "mer")([1, 5]).power_series()
            1 + O(5^6) + (5 + O(5^7))*t + O(t^3)
        """
        from sage.rings.power_series_ring import PowerSeriesRing

        self._need_series()
        R = PowerSeriesRing(self._module.K, "t")
        return R(self.coefficients()).add_bigoh(self._module.prec)

    def _need_series(self):
        if self._module.kind == "moments":
            raise NotImplementedError("this operation is for the kinds mer, log, dlog")

    # -- moments ---------------------------------------------------------------------------------------------------

    def _zp(self):
        from sage.rings.padics.factory import ZpCA

        return ZpCA(self._module.prime(), max(self._module.prec, 1))

    def moment(self, i):
        r"""
        Moment ``i`` as an element of `\ZZ_p` with its certified precision (the old ``OCVnElement.moment`` claimed
        precision `n` for every moment).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: v = MomentModule(5, 3)([1, 7, 3]); v.moment(1), v.moment(2)
            (2 + O(5), O(5^0))
        """
        self._module._need_moments()
        return self._zp()(self._data[i]).add_bigoh(self._precs[i])

    def moments(self):
        r"""
        The list of :meth:`moment` (the old ``moments()`` returned residues modulo `p^n`).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); v = V([1, 7, 3])
            sage: v.moments()
            [1 + O(5^2), 2 + O(5), O(5^0)]
        """
        return [self.moment(i) for i in range(len(self._data))]

    def __getitem__(self, i):
        r"""The representative in `[0, p^n)` of moment ``i``."""
        self._module._need_moments()
        return self._data[i]

    def list(self):
        r"""
        The representatives in `[0, p^n)` of the moments (the old ``list()`` / ``element()``).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); v = V([1, 7, 3])
            sage: v.list()
            [1, 7, 3]
        """
        self._module._need_moments()
        return list(self._data)

    def element(self):
        r"""
        The representatives in `[0, p^n)` of the moments (as :meth:`list`; the old ``element()``).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); v = V([1, 7, 3])
            sage: v.element()
            [1, 7, 3]
        """
        return self.list()

    def lift(self, p=None, M=None):
        r"""
        The element itself (the old ``lift``).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); v = V([1, 7, 3])
            sage: v.lift() is v
            True
        """
        return self

    def valuation_list(self, l=None):
        r"""
        Per moment, the valuation of its residue modulo `p^{A_m}` (`A_m` its precision), or ``+Infinity`` if the
        residue is 0 (the moment is zero to its precision). ``l`` must be ``None`` or the prime (``ValueError``).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: MomentModule(5, 4)([5, 25, 50, 7]).valuation_list()
            [1, +Infinity, +Infinity, +Infinity]
        """
        p = self._check_prime(l)
        out = []
        for r, A in zip(self._data, self._precs):
            x = r % p**A
            out.append(Infinity if x == 0 else x.valuation(p))
        return out

    def valuation(self, l=None):
        r"""
        Kinds ``"mer"`` (of `F - 1`, the old ``valuation``), ``"log"``, ``"dlog"``: the smallest valuation (lower
        bound for every lift) of a coefficient that is not a structural zero, ``+Infinity`` if there is none.

        Moments: the smallest valuation of a moment that is nonzero to its precision, or `n` if there is none (the
        convention of :func:`darmonpoints.padic.linalg.filtration_valuation`; the old ``valuation`` took the
        valuations of all the residues modulo `p^n`, including the digits beyond the filtration).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 4); V([5, 25, 50, 7]).valuation(), V.zero().valuation()
            (1, 3)
        """
        if self._module.kind != "moments":
            if l is not None and ZZ(l) != self._module.prime():
                raise ValueError("This function can only be called with the base prime")
            from darmonpoints.series.mer import _vlow

            vals = [_vlow(c, A) for c, A in zip(self._data._c, self._data._A) if A != Infinity]
            return min(vals) if vals else Infinity
        vals = [v for v in self.valuation_list(l) if v != Infinity]
        return min(vals) if vals else self._module.prec

    def _check_prime(self, l):
        self._module._need_moments()
        p = self._module.prime()
        if l is not None and ZZ(l) != p:
            raise ValueError("This function can only be called with the base prime")
        return p

    def reduce_mod(self, N=None):
        r"""
        A NEW element with the representatives reduced modulo ``N`` (default `p^n`), whose moment `m` has precision
        `\min(A_m, v_p(N))` (the old ``reduce_mod`` modified the element in place).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: v = MomentModule(5, 4)([126, 26, 6, 1]); w = v.reduce_mod(25)
            sage: w.list(), w.precisions(), v.list()
            ([1, 1, 6, 1], [2, 2, 1, 0], [1, 26, 6, 1])
        """
        p = self._check_prime(None)
        n = self._module.prec
        Np = p**n
        if N is None:
            N = Np
        N = ZZ(N)
        if N <= 0:
            raise ValueError("N must be positive")
        k = N.valuation(p)
        data = tuple((r % N) % Np for r in self._data)
        precs = tuple(min(A, k) for A in self._precs)
        return SeriesElement._make(self._module, self._chart, data, precs)

    def scale(self, a):
        r"""
        ``a`` times the element, for a scalar ``a`` (integer, rational with denominator prime to `p`, element of
        `\QQ_p` of valuation `\ge 0`); moment `m` gets precision `\min(n - m, A_m + v(a), A_a + v_m)` (`v_m` the
        valuation of moment `m`, at least `A_m`; `A_a` the precision of ``a``). ``ValueError`` for a negative
        valuation, ``PrecisionError`` for a p-adic ``a`` of negative absolute precision (not known to be integral).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: v = MomentModule(5, 4)([1, 1, 1, 1]); v.scale(QQ(1)/2).list(), v.scale(Qp(5, 10)(1).add_bigoh(1)).precisions()
            ([63, 63, 63, 63], [1, 1, 1, 0])
        """
        from darmonpoints.series.moments import residue

        p = self._check_prime(None)
        n = self._module.prec
        try:
            Aa = a.precision_absolute()
        except AttributeError:
            Aa = Infinity
        else:
            _check_padic_integral(a, Aa)
        if Aa != Infinity:
            Aa = min(int(Aa), n)
        r = residue(a, p, n if Aa == Infinity else Aa)
        va = Infinity if r == 0 and Aa == Infinity else (r.valuation(p) if r != 0 else Aa)
        data, precs = [], []
        for m, (x, A) in enumerate(zip(self._data, self._precs)):
            vm = (x % p**A).valuation(p) if x % p**A != 0 else A
            data.append((r * x) % p**n)
            precs.append(int(min(n - m, A + va, Aa + vm)))
        return SeriesElement._make(self._module, self._chart, tuple(data), tuple(precs))

    def evaluate_at_poly(self, P, R=None, depth=None):
        r"""
        `\sum_{i < D} \mu_i P_i` for a polynomial ``P`` (`D` = ``depth``, default `\deg P + 1`), in the ring ``R``
        (default `\QQ_p` at precision `n`, or the pushout with the base ring of ``P``). Each term is `\mu_i` with its
        certified precision times `P_i`; a moment `\mu_i` with `i > n` is not stored and is only known to be
        integral, so its term is `O(p^0) P_i`, which bounds the precision of the result by `v(P_i)` (review 3bi
        finding 2: the value is the sum over `i \le n`, as the old function, which stopped at `i = n` and claimed
        precision `n`, or even an exact zero here). Sage's arithmetic tracks the precision of the sum, so the result
        is certified when the coefficients of ``P`` are (exact, or p-adic with their precisions).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: v = MomentModule(5, 3)([1, 1, 3]); v.evaluate_at_poly(QQ['x']([1, 2])), v.evaluate_at_poly(QQ['x']([1, 2, 3]))
            (3 + O(5), O(5^0))
            sage: x = QQ['x'].gen(); v.evaluate_at_poly(1 + 25 * x^3)
            1 + O(5^2)
            sage: v.evaluate_at_poly(x^4)
            O(5^0)
        """
        from sage.categories.pushout import pushout
        from sage.rings.padics.factory import Qp

        p = self._check_prime(None)
        n = self._module.prec
        Q = Qp(p, max(n, 1))
        if R is None:
            try:
                R = pushout(P.parent().base_ring(), Q)
            except (AttributeError, TypeError):
                R = Q
        if depth is None:
            depth = P.degree() + 1
        depth = int(depth)
        ans = R(0)
        for i in range(depth):
            c = P[i]
            if c == 0 and not hasattr(c, "precision_absolute"):
                continue
            if i <= n:
                ans += R(Q(self._data[i]).add_bigoh(self._precs[i])) * c
            else:
                ans += R(Q(0).add_bigoh(0)) * c  # an unknown integral moment
        return ans

    def evaluate(self, D):
        r"""
        Kinds ``"mer"``, ``"log"``, ``"dlog"``: the value at the divisor ``D`` (an iterable of ``(point,
        multiplicity)`` pairs, e.g. a list or an old ``DivisorsElement``): ``"mer"`` `\prod_Q F(t_Q)^{n_Q}`,
        ``"log"`` `\sum_Q n_Q L(t_Q)`, ``"dlog"`` `\sum_Q n_Q D(t_Q) t_Q'` (`t_Q` the chart coordinate of `Q`,
        :meth:`evaluate_at_point`). Any degree is accepted. Single series, no cycles, no group.

        Moments: the value at a polynomial (:meth:`evaluate_at_poly`). The pairing with a divisor of degree 0 is the
        dictionary of WP 3b part iii (``series.convert``): ``NotImplementedError`` here.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); v = V([1, 7, 3])
            sage: v.evaluate(QQ['x']([1, 1]))
            3 + O(5)
            sage: v.evaluate([])
            Traceback (most recent call last):
            ...
            NotImplementedError: the pairing of moments with a divisor is series.convert (WP 3b part iii)
        """
        if self._module.kind != "moments":
            return self._series_evaluate(D)
        if hasattr(D, "degree") and hasattr(D, "list") and not isinstance(D, (list, tuple)):
            return self.evaluate_at_poly(D)
        raise NotImplementedError("the pairing of moments with a divisor is series.convert (WP 3b part iii)")

    # -- module law ------------------------------------------------------------------------------------------------

    def _check_same(self, other):
        if not isinstance(other, SeriesElement):
            raise TypeError("not a series element: %r" % (other,))
        if other._module != self._module:
            raise ValueError("the elements belong to different modules")
        if other._chart != self._chart:
            raise ValueError("the elements are expanded in different charts")

    def combine(self, other):
        r"""
        The module law: moments, the sum (precisions: the minimum).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); v = V([1, 7, 3])
            sage: w = v.combine(V([Qp(5, 10)(1).add_bigoh(1), 20, 0])); w.list(), w.precisions()
            ([2, 2, 3], [1, 1, 0])
        """
        if self._module.kind != "moments":
            return self._series_combine(other)
        self._check_same(other)
        N = self._module._N
        data = tuple((a + b) % N for a, b in zip(self._data, other._data))
        precs = tuple(min(A, B) for A, B in zip(self._precs, other._precs))
        return SeriesElement._make(self._module, self._chart, data, precs)

    def inverse(self):
        r"""
        The inverse for the module law: moments, the negative.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); v = V([1, 7, 3])
            sage: v.inverse().list(), v.combine(v.inverse()).is_zero()
            ([24, 18, 22], True)
        """
        if self._module.kind != "moments":
            return self._series_inverse()
        N = self._module._N
        return SeriesElement._make(self._module, self._chart, tuple((-a) % N for a in self._data), self._precs)

    def power(self, k):
        r"""
        ``k``-th power for the module law (``k`` an integer): moments, ``k`` times; moment `m` gets precision
        `\min(n - m, A_m + v_p(k))`.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: w = MomentModule(5, 3)([1, 7, 3]).power(5); w.list(), w.precisions()
            ([5, 10, 15], [2, 1, 0])
            sage: w.power(QQ(1)/2)
            Traceback (most recent call last):
            ...
            TypeError: the exponent must be an integer
        """
        if not isinstance(k, (int, Integer)):
            raise TypeError("the exponent must be an integer")
        k = ZZ(k)
        if self._module.kind != "moments":
            return self._series_power(k)
        n = self._module.prec
        N = self._module._N
        vk = Infinity if k == 0 else k.valuation(self._module.prime())
        data = tuple((k * a) % N for a in self._data)
        precs = tuple(int(min(n - m, A + vk)) for m, A in enumerate(self._precs))
        return SeriesElement._make(self._module, self._chart, data, precs)

    def __add__(self, other):
        if not isinstance(other, SeriesElement):
            return NotImplemented
        return self.combine(other)

    def __sub__(self, other):
        if not isinstance(other, SeriesElement):
            return NotImplemented
        return self.combine(other.inverse())

    def __neg__(self):
        return self.inverse()

    def __mul__(self, k):
        if isinstance(k, (int, Integer)):
            return self.power(k)
        return NotImplemented

    __rmul__ = __mul__

    # -- the kinds mer, log, dlog: module law, equality, evaluation ------------------------------------------------

    def _tail_or_zero(self):
        from darmonpoints.series.mer import TailBound

        return TailBound(Infinity) if self._exact else self._tail

    def _series_combine(self, other):
        from darmonpoints.series import mer as _mer

        self._check_same(other)
        exact = self._exact and other._exact
        t1, t2 = self._tail_or_zero(), other._tail_or_zero()
        if self._module.kind == "mer":
            S, t = _mer.mer_product(self._data, t1, other._data, t2)
        else:
            S, t = self._data + other._data, _mer._meet_tails(t1, t2)
        return SeriesElement._make_series(self._module, self._chart, S, t, exact)

    def _series_inverse(self):
        from darmonpoints.series import mer as _mer

        if self._module.kind == "mer":
            S, t = _mer.mer_inverse(self._data, self._tail_or_zero())
        else:
            S, t = -self._data, self._tail
        return SeriesElement._make_series(self._module, self._chart, S, t, self._exact)

    def _series_power(self, k):
        from darmonpoints.series import mer as _mer

        M = self._module
        if M.kind == "mer":
            S, t = _mer.mer_power(self._data, self._tail_or_zero(), k)
        else:
            S = self._data * k
            t = self._tail
            if k == 0:
                t = _mer.TailBound(Infinity)
            elif t is not None:
                t = t.shift(_mer._e(M.K) * k.valuation(M.prime()))
        return SeriesElement._make_series(M, self._chart, S, t, self._exact)

    def _series_equal(self, other):
        if self._exact != other._exact:
            return None
        common = []
        for a, A, b, B in zip(self._data._c, self._data._A, other._data._c, other._data._A):
            C = min(A, B)
            if C == Infinity:
                if not (a.is_zero() and b.is_zero()):
                    return None
                common.append(C)
                continue
            if not (a - b).add_bigoh(C).is_zero():
                return None
            common.append(C)
        if self._module.kind == "mer":
            common[0] = Infinity
        return common

    def _coordinate(self, x):
        from darmonpoints.padic.points import is_infinity
        from darmonpoints.series.mer import _to_field

        t = self._chart.coordinate(x)
        if is_infinity(t):
            raise ValueError("the point %s maps to infinity in the chart %s" % (x, self._chart.name))
        return _to_field(t, self._module.K)

    def _chain(self, x):
        # d/dx of the chart coordinate (a x + b)/(c x + d): det(P)/(c x + d)^2
        from darmonpoints.padic.points import is_infinity
        from darmonpoints.series.mer import _to_field

        if is_infinity(x):
            raise ValueError("the derivative of the chart coordinate at infinity is not defined in this coordinate")
        K = self._module.K
        a, b, c, d = [_to_field(e, K) for e in self._chart.matrix.list()]
        x = _to_field(x, K)
        return (a * d - b * c) / (c * x + d) ** 2

    def _eval(self, S, tail, t):
        from darmonpoints.series.mer import eval_series

        return eval_series(S, tail, self._exact, t)

    def evaluate_at_point(self, x):
        r"""
        The value at the point ``x`` (an element of `K` or of a subfield, or infinity) of the series, through its
        chart coordinate `t = P \cdot x` (which must be integral: ``ValueError`` otherwise; the old code raised
        ``AssertionError``): ``"mer"`` `F(t)`, ``"log"`` `L(t)`, ``"dlog"`` `D(t)\,t'(x)` (the differential in the
        variable `x`, with the chain-rule factor `\det P/(cx + d)^2`).

        Precision: certified by :func:`~darmonpoints.series.mer.eval_series` with the tail of the element (exact
        polynomials: the polynomial value, as the old code); ``PrecisionError`` if the tail is unknown or does not
        give a convergent series at `t`.

        EXAMPLES::

            sage: from darmonpoints.series.module import SeriesModule
            sage: K = Qp(5, 8); M = SeriesModule(K, 5, 4, "mer"); F = M.from_divisor([(K(1)/5, 1), (K(2)/5, -1)])
            sage: F.evaluate_at_point(K(3)), (1 - 3*5/K(1)) / (1 - 3*5/K(2))
            (1 + 5 + 5^2 + 4*5^3 + O(5^4), 1 + 5 + 5^2 + 4*5^3 + 3*5^4 + 5^6 + 4*5^7 + O(5^8))
        """
        self._need_series()
        t = self._coordinate(x)
        val = self._eval(self._data, self._tail, t)
        kind = self._module.kind
        if kind == "mer":
            return self._module.K(1) + val
        if kind == "log":
            return val
        return val * self._chain(x)

    def _series_evaluate(self, D):
        from darmonpoints.series.mer import _divisor_pairs

        K = self._module.K
        kind = self._module.kind
        ans = K(1) if kind == "mer" else K(0)
        for Q, n in _divisor_pairs(D):
            v = self.evaluate_at_point(Q)
            if kind == "mer" and n < 0 and v.is_zero():
                raise PrecisionError("the value at %s is zero to its precision: its inverse is not determined" % (Q,))
            ans = ans * v**n if kind == "mer" else ans + n * v
        return ans

    def evaluate_derivative(self, x, return_value=False):
        r"""
        ``"mer"``: `F'(t)\, t'(x)` (the old ``eval_derivative``; with ``return_value`` also `F(t)`); ``"log"``:
        `L'(t)\,t'(x)`; ``"dlog"``: ``NotImplementedError``. Precision as :meth:`evaluate_at_point`, with the tail of
        the derivative (:func:`~darmonpoints.series.mer.derivative_tail`).

        EXAMPLES::

            sage: from darmonpoints.series.module import SeriesModule
            sage: K = Qp(5, 8); F = SeriesModule(K, 5, 4, "mer")([1, 5, 25], exact_poly=True)
            sage: F.evaluate_derivative(K(1), return_value=True)
            (5 + 2*5^2 + O(5^9), 1 + 5 + 5^2 + O(5^8))
        """
        from darmonpoints.series.mer import derivative_coefficients

        self._need_series()
        if self._module.kind == "dlog":
            raise NotImplementedError("the derivative of a dlog series is not defined here")
        t = self._coordinate(x)
        Sp, tp = derivative_coefficients(self._data, self._tail)
        ans = self._eval(Sp, tp, t) * self._chain(x)
        if return_value:
            return ans, self.evaluate_at_point(x)
        return ans

    def eval_dlog(self, x):
        r"""
        The logarithmic derivative at the point ``x`` in the variable `x`: ``"mer"`` `(F'/F)(t)\,t'(x)` (the old
        ``eval_dlog``), ``"log"`` `L'(t)\,t'(x)` (the old ``LogSeries.eval_dlog``), ``"dlog"`` :meth:`evaluate_at_point`.
        Precision as :meth:`evaluate_at_point` (tails: :func:`~darmonpoints.series.mer.dlog_coefficients`).

        EXAMPLES::

            sage: from darmonpoints.series.module import SeriesModule
            sage: K = Qp(5, 8); D = [(K(1)/5, 1)]
            sage: F = SeriesModule(K, 5, 6, "mer").from_divisor(D); L = SeriesModule(K, 5, 6, "log").from_divisor(D)
            sage: F.eval_dlog(K(1)) == L.eval_dlog(K(1)), L.eval_dlog(K(1))
            (True, 4*5 + 3*5^2 + 3*5^3 + 3*5^4 + 3*5^5 + O(5^6))
        """
        from darmonpoints.series.mer import derivative_coefficients, dlog_coefficients

        self._need_series()
        kind = self._module.kind
        if kind == "dlog":
            return self.evaluate_at_point(x)
        t = self._coordinate(x)
        if kind == "mer":
            Sp, tp = dlog_coefficients(self._data, None if self._exact else self._tail)
        else:
            Sp, tp = derivative_coefficients(self._data, self._tail)
        return self._eval(Sp, tp, t) * self._chain(x)

    # -- equality --------------------------------------------------------------------------------------------------

    def equal_to_precision(self, other):
        r"""
        The list of common precisions (coefficient by coefficient, the smaller of the two) if ``other`` has the same
        module and chart and agrees with ``self`` to it; ``None`` otherwise.

        Kinds ``"mer"``, ``"log"``, ``"dlog"``: the structure includes the semantics, so an exact polynomial
        (``exact_poly=True``) and a series with a tail bound are never equal, even with identical coefficients
        (``None``); two series with tail bounds are compared on their coefficients only (their tails are not
        compared, as precisions are not).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); K = Qp(5, 10)
            sage: V([1, 2, 3]).equal_to_precision(V([1 + 25, K(2).add_bigoh(0), 0]))
            [2, 0, 0]
            sage: V([1, 2, 3]).equal_to_precision(V([2, 2, 3])) is None
            True
            sage: from darmonpoints.series.module import SeriesModule
            sage: from darmonpoints.series.mer import TailBound
            sage: M = SeriesModule(Qp(5, 10), 5, 4, "mer")
            sage: M([1, 5]).equal_to_precision(M([1, 5], exact_poly=True)) is None, M([1, 5]) == M([1, 5], exact_poly=True)
            (True, False)
            sage: M([1, 5]).equal_to_precision(M([1, 5], tail=TailBound(3)))
            [+Infinity, 11, +Infinity, +Infinity]
        """
        if not isinstance(other, SeriesElement) or other._module != self._module or other._chart != self._chart:
            return None
        if self._module.kind != "moments":
            return self._series_equal(other)
        p = self._module.prime()
        common = []
        for a, b, A, B in zip(self._data, other._data, self._precs, other._precs):
            C = min(A, B)
            if (a - b) % p**C != 0:
                return None
            common.append(C)
        return common

    def __eq__(self, other):
        if not isinstance(other, SeriesElement):
            return False
        return self.equal_to_precision(other) is not None

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(("SeriesElement", self._module))

    def is_zero(self):
        r"""
        Whether every coefficient is zero to its precision (moments: moment `m` divisible by `p^{A_m}`).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); V([25, 5, 3]).is_zero(), V([5, 5, 3]).is_zero()
            (True, False)
        """
        if self._module.kind != "moments":
            return all(A == Infinity or c.is_zero() for c, A in zip(self._data._c, self._data._A))
        p = self._module.prime()
        return all(a % p**A == 0 for a, A in zip(self._data, self._precs))

    def __bool__(self):
        r"""``True`` iff the element is not the zero of the module law to its precision (the old ``__nonzero__``
        was never called in Python 3, so ``bool`` of the old zero was ``True``)."""
        return not self.is_zero()

    # -- actions ---------------------------------------------------------------------------------------------------

    def act(self, g, to_chart=None):
        r"""
        The left action of ``g`` (see :meth:`SeriesModule.act_matrix`), in the chart ``to_chart``.

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); v = V([1, 7, 3])
            sage: g = matrix(ZZ, 2, 2, [2, 1, 5, 3]); v.act(g) == V.act(g, v)
            True
        """
        return self._module.act(g, self, to_chart=to_chart)

    def right_act(self, g):
        r"""
        The left action of `g^{-1}` (moments: of the adjugate; see :meth:`SeriesModule.right_act`).

        EXAMPLES::

            sage: from darmonpoints.series.moments import MomentModule
            sage: V = MomentModule(5, 3); v = V([1, 7, 3])
            sage: g = matrix(ZZ, 2, 2, [2, 1, 5, 3]); v.act(g).right_act(g) == v
            True
        """
        return self._module.right_act(self, g)
