r"""
Searches in quaternion orders: short vectors, elements of given reduced norm, normalizer elements.

Successor of ``quatorder.QuaternionAlgebraPari.{short_vectors, _some_short_vectors, _vector_to_element,
short_elements, _nrd_forms, _filter_by_norm, _norm_lower_bound, elements_of_norm, search_elements_of_norm,
element_of_norm, _trace_slice, _solve_norm_equation, _totally_positive_associate, normalizer_element_of_norm}``
(MAP rows 357, 358), of the ``element_of_norm`` copies of the group classes (rows 59, 61, 65; their ``use_magma``
flag becomes ``strategy=``) and of ``ArithGroup_generic.enumerate_elements`` (row 85).

Changes against the old searches (each with a test):

- **Certificates (D15).** Before searching, :func:`norm_obstruction` looks for a proof that no element of the
  requested norm exists (norm zero or not integral; a sign that no generator of the norm ideal can have at the real
  places where the algebra ramifies). If there is one, ``core.errors.NoSuchElementError`` is raised with it as
  ``certificate``. In an indefinite algebra over `\QQ` reduced norms are locally surjective on Eichler orders, so a
  norm sharing a prime with `D N` is *not* an obstruction (WP 0f); nothing else is certified.
- **Give-ups** raise ``core.errors.SearchExhaustedError`` (a ``RuntimeError``, as before).
- **Ramified primes** (``strategy="ramified"``; ``"auto"`` falls back to it when the old search gives up on a prime
  `\ell \mid D` over `\QQ`): an element of reduced norm `\pm\ell` generates the two-sided ideal `P = \{x \in O :
  \ell \mid \mathrm{nrd}(x)\}` (the radical of the trace form modulo `\ell`), so it is searched in the lattice `P` of
  index `\ell^2`; it is a local uniformizer at `\ell` and a unit elsewhere, hence normalizes ``O`` (WP 0h open
  question: the stored groups had no fast route without Magma; no Magma here).
- The constants (``qfminim`` precision 200, growth 1.5, 40 / 30 enlargements, batch sizes, ``rnfisnorm`` flag 100)
  are the ``qalg`` section of ``core.config``.

EXAMPLES::

    sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
    sage: from darmonpoints.qalg.orders import eichler_order
    sage: from darmonpoints.qalg.search import element_of_norm
    sage: QA = QuaternionAlgebra(QQ, -1, 3)
    sage: O = eichler_order(QA, 5)
    sage: x = element_of_norm(O, 7); x.reduced_norm().abs(), O.contains(x)
    (7, True)
    sage: y = element_of_norm(O, 3); y.reduced_norm().abs(), O.contains(y), O.normalizes(y)
    (3, True, True)
    sage: element_of_norm(O, 0)
    Traceback (most recent call last):
    ...
    NoSuchElementError: no element of reduced norm 0: {'kind': 'zero_norm'}
"""

import math
from itertools import product

from sage.arith.functions import lcm
from sage.libs.pari import pari
from sage.matrix.constructor import Matrix as matrix
from sage.modules.free_module_element import free_module_element as vector
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.integer_ring import ZZ
from sage.rings.rational_field import QQ
from sage.rings.real_mpfr import RealField

from ..core.errors import NoSuchElementError, SearchExhaustedError
from . import _pari_alg
from .arch import majorant_gram, split_real_place_index

__all__ = [
    "short_vectors",
    "some_short_vectors",
    "short_elements",
    "vector_to_element",
    "nrd_forms",
    "filter_by_norm",
    "norm_lower_bound",
    "norm_obstruction",
    "check_norm_certificate",
    "elements_of_norm",
    "search_elements_of_norm",
    "element_of_norm",
    "ramified_prime_ideal",
    "trace_slice",
    "solve_norm_equation",
    "totally_positive_associate",
    "normalizer_element_of_norm",
    "enumerate_products",
    "enumerate_elements_of_norm",
    "elements_of_prime_norm",
]


def _qalg_settings(settings):
    if settings is None:
        from ..core.config import Settings

        settings = Settings()
    return settings.qalg


# ---------------------------------------------------------------------------------------------------------------
# short vectors


def short_vectors(algebra, basis, C, prec=200, conj=None, max_count=2000, max_count_limit=500000):
    r"""
    The coordinates (columns of a PARI matrix) of the vectors `x` (up to sign) of the lattice spanned by ``basis``
    with `Q(x) \le C`, `Q` the majorant of :func:`~darmonpoints.qalg.arch.majorant_gram`. If PARI reports more
    vectors than ``max_count``, the enumeration is repeated with a larger count, up to ``max_count_limit``.
    """
    G = pari(majorant_gram(algebra, basis, prec, conj))
    while True:
        res = pari.qfminim(G, C, max_count, 2)
        vecs = res[2]
        if ZZ(res[0]) <= len(vecs) or max_count >= max_count_limit:
            break
        max_count = min(4 * max(max_count, ZZ(res[0])), max_count_limit)
    return vecs


def some_short_vectors(algebra, basis, C, count, prec=200, conj=None):
    r"""
    At most ``count`` of the vectors of :func:`short_vectors` (the first ones PARI finds), and whether these are
    all of them.
    """
    G = pari(majorant_gram(algebra, basis, prec, conj))
    res = pari.qfminim(G, C, count, 2)
    vecs = res[2]
    return vecs, ZZ(res[0]) <= len(vecs)


def vector_to_element(algebra, basis, v, affine=False):
    x = sum((ZZ(c) * o for c, o in zip(v, basis)), algebra.B(0))
    if affine:
        x += basis[-1]
    return x


def short_elements(algebra, basis, C, prec=200, conj=None, max_count=2000, max_count_limit=500000):
    r"""
    The elements `x` (up to sign) of the lattice spanned by ``basis`` with `Q(x) \le C`.
    """
    vecs = short_vectors(algebra, basis, C, prec, conj, max_count, max_count_limit)
    return [vector_to_element(algebra, basis, vecs[j]) for j in range(len(vecs))]


def nrd_forms(algebra, basis):
    r"""
    ``(Qs, den)``: integer matrices ``Qs[c]`` with ``den * nrd(sum v_i basis[i])`` of power-basis coordinates
    ``v^T Qs[c] v``.
    """
    n = len(basis)
    d = algebra.degree
    if algebra.F is QQ:
        # exact Gram matrix of the reduced norm c0^2 - a c1^2 - b c2^2 + ab c3^2 in the basis: the same rationals
        # as the old polarisation of reduced norms, with one matrix product
        a, b = algebra.invariants()
        C = matrix(QQ, n, 4, [c for x in basis for c in x.coefficient_tuple()])
        G = C * matrix.diagonal(QQ, [1, -a, -b, a * b]) * C.transpose()
        den = lcm([c.denominator() for c in G.list()] + [1])
        return pari([(den * G).change_ring(ZZ)]), ZZ(den)
    nrds = [x.reduced_norm() for x in basis]
    M = [[None] * n for _ in range(n)]
    for i in range(n):
        M[i][i] = algebra.coords(nrds[i])
        for j in range(i + 1, n):
            cross = (basis[i] + basis[j]).reduced_norm() - nrds[i] - nrds[j]
            M[i][j] = M[j][i] = algebra.coords(cross / 2)
    den = lcm([QQ(c).denominator() for row in M for e in row for c in e] + [1])
    Qs = [matrix(ZZ, n, n, [den * M[i][j][c] for i in range(n) for j in range(n)]) for c in range(d)]
    return pari(Qs), ZZ(den)


def filter_by_norm(algebra, forms, vecs, target, absolute, affine=False):
    r"""
    The (0-based) indices of the columns of ``vecs`` whose element has reduced norm ``target`` (``absolute`` false)
    or a reduced norm of absolute norm ``|target|`` (a rational number, ``absolute`` true).
    """
    Qs, den = forms
    if absolute:
        tgt = QQ(target).abs() * den**algebra.degree
        if tgt not in ZZ:
            return []  # den * nrd(x) has integral coordinates
        tgt = pari(ZZ(tgt))
        mode = 1
    else:
        tgt = pari([den * c for c in algebra.coords(target)])
        mode = 0
    f = algebra._cache.get("nrd_filter")
    if f is None:
        f = algebra._cache["nrd_filter"] = _pari_alg.nrd_filter_closure()
    idx = f(Qs, vecs, 1 if affine else 0, algebra.nf.nf_get_pol(), mode, tgt)
    return [ZZ(j) - 1 for j in idx]


def norm_lower_bound(algebra, N, prec=53):
    r"""
    A lower bound for `Q(x)` when `\mathrm{nrd}(x)` generates `(N)`.
    """
    if algebra.F is QQ:
        return 2 * ZZ(N).abs()
    n = algebra.degree
    return 2 * n * RealField(prec)(QQ(algebra.F(N).norm()).abs()) ** (1 / n)


# ---------------------------------------------------------------------------------------------------------------
# certificates


def _unit_sign_span(algebra, places):
    # the GF(2)-span of the sign vectors of the units of F at the given real places
    F = algebra.F
    units = [QQ(-1)] if F is QQ else [F(u) for u in F.unit_group().gens_values()]
    return [vector(GF(2), [1 if s(u) < 0 else 0 for s in places]) for u in units]


def norm_obstruction(order, N, exact=False):
    r"""
    A certificate (dictionary) that no element of ``order`` has reduced norm ``N`` (``exact``) or a reduced norm
    generating the ideal `(N)` (``exact`` false), or ``None`` if none is known. Kinds:

    - ``zero_norm``: `N = 0` (only `x = 0`, which is not wanted);
    - ``non_integral_norm``: reduced norms of elements of an order are integral; ``prime`` divides the
      denominator of `N`;
    - ``ramified_real_place_sign``: the algebra ramifies at the real places ``places`` (indices in
      ``algebra.real_places()``), where every reduced norm is positive; ``signs`` are the signs of `N` there and no
      unit (``exact`` false: none at all) changes them to all positive.

    No other obstruction is reported: in an indefinite algebra over `\QQ`, an Eichler order has elements of every
    nonzero integral norm (class number one and local surjectivity of the reduced norm).

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import maximal_order
        sage: from darmonpoints.qalg.search import norm_obstruction
        sage: O = maximal_order(QuaternionAlgebra(QQ, -1, -1))
        sage: norm_obstruction(O, -3, exact=True)
        {'kind': 'ramified_real_place_sign', 'norm': -3, 'places': [0], 'signs': [-1]}
        sage: norm_obstruction(O, -3), norm_obstruction(O, 3, exact=True), norm_obstruction(O, 1/2)
        (None, None, {'kind': 'non_integral_norm', 'norm': 1/2, 'prime': 2})
    """
    QA = order.algebra
    F = QA.F
    N = F(N)
    if N == 0:
        return {"kind": "zero_norm"}
    if F is QQ:
        if QQ(N).denominator() != 1:
            return {"kind": "non_integral_norm", "norm": QQ(N), "prime": ZZ(QQ(N).denominator()).prime_divisors()[0]}
    elif not N.is_integral():
        P = next(P for P, e in F.ideal(N).factor() if e < 0)
        return {"kind": "non_integral_norm", "norm": N, "prime": P}
    places = QA.real_places(53)
    ram = [i for i, s in enumerate(places) if s(QA.invariants()[0]) < 0 and s(QA.invariants()[1]) < 0]
    if ram:
        signs = [1 if places[i](N) > 0 else -1 for i in ram]
        if any(s < 0 for s in signs):
            if exact:
                return {"kind": "ramified_real_place_sign", "norm": N, "places": ram, "signs": signs}
            target = vector(GF(2), [1 if s < 0 else 0 for s in signs])
            span = _unit_sign_span(QA, [places[i] for i in ram])
            V = GF(2) ** len(ram)
            if target not in V.span(span):
                return {"kind": "ramified_real_place_sign", "norm": N, "places": ram, "signs": signs}
    return None


def check_norm_certificate(order, N, cert, exact=False):
    r"""
    Re-check a certificate of :func:`norm_obstruction` from its definition (sign of `N` at the listed places with
    ``a < 0`` and ``b < 0`` there, integrality, ...). ``True`` if it proves non-existence.
    """
    QA = order.algebra
    F = QA.F
    N = F(N)
    kind = cert["kind"]
    if kind == "zero_norm":
        return N == 0
    if kind == "non_integral_norm":
        if F is QQ:
            return QQ(N).valuation(cert["prime"]) < 0
        return F.ideal(N).valuation(cert["prime"]) < 0
    if kind == "ramified_real_place_sign":
        places = QA.real_places(53)
        a, b = QA.invariants()
        for i, s in zip(cert["places"], cert["signs"]):
            if not (places[i](a) < 0 and places[i](b) < 0):
                return False  # not ramified there
            if (places[i](N) > 0) != (s > 0):
                return False
        if exact:
            return any(s < 0 for s in cert["signs"])
        if F is QQ:
            return False  # |N| is a positive generator
        target = vector(GF(2), [1 if s < 0 else 0 for s in cert["signs"]])
        span = _unit_sign_span(QA, [places[i] for i in cert["places"]])
        return target not in (GF(2) ** len(cert["places"])).span(span)
    return False


# ---------------------------------------------------------------------------------------------------------------
# elements of given norm


def _search_norm(algebra, basis, N, max_elements, conj, prec, growth, max_tries, exact, count, max_count):
    # the old elements_of_norm loop, on the lattice spanned by basis
    F = algebra.F
    N = F(N)
    NI = ZZ(N).abs() if F is QQ else F.ideal(N)
    C = norm_lower_bound(algebra, N) * growth
    found = []
    forms = nrd_forms(algebra, basis)
    Nabs = ZZ(N).abs() if F is QQ else ZZ(N.norm()).abs()
    for _ in range(max_tries):
        vecs, complete = some_short_vectors(algebra, basis, C, count, prec, conj)
        if exact:
            idx = filter_by_norm(algebra, forms, vecs, N, absolute=False)
        else:
            idx = filter_by_norm(algebra, forms, vecs, Nabs, absolute=True)
        for jj in idx:
            x = vector_to_element(algebra, basis, vecs[jj])
            nx = x.reduced_norm()
            if exact:
                ok = nx == N
            else:
                ok = (ZZ(nx).abs() == NI) if F is QQ else (F.ideal(nx) == NI)
            if ok and x not in found and -x not in found:
                found.append(x)
                if len(found) >= max_elements:
                    return found
        if not complete and count < max_count:
            count *= 4
        else:
            C *= growth
    return found


def elements_of_norm(order, N, max_elements=1, conj=None, exact=False, settings=None, **kwargs):
    r"""
    Elements `x` of ``order`` with `\mathrm{nrd}(x)` generating `(N)` (``exact``: equal to `N`), at most
    ``max_elements`` of them, up to sign, by increasing majorant (``quatorder.elements_of_norm``).

    ``NoSuchElementError`` (with a certificate of :func:`norm_obstruction`) if none can exist;
    ``SearchExhaustedError`` if the search gives up. The keywords ``prec``, ``growth``, ``max_tries`` override the
    ``qalg`` settings ``qfminim_prec``, ``growth``, ``max_enlargements``.
    """
    s = _qalg_settings(settings)
    prec = kwargs.pop("prec", s.qfminim_prec)
    growth = kwargs.pop("growth", s.growth)
    max_tries = kwargs.pop("max_tries", s.max_enlargements)
    if kwargs:
        raise TypeError("unexpected keywords %s" % sorted(kwargs))
    cert = norm_obstruction(order, N, exact)
    if cert is not None:
        raise NoSuchElementError("no element of reduced norm %s: %s" % (N, cert), cert)
    found = _search_norm(
        order.algebra, order.basis(), N, max_elements, conj, prec, growth, max_tries, exact, s.initial_count, s.max_count
    )
    if found:
        return found
    raise SearchExhaustedError("No element of norm %s found" % N)


def ramified_prime_ideal(order, l):
    r"""
    A `\ZZ`-basis (elements) of `P = \{x \in O : \ell \mid \mathrm{nrd}(x)\}` for a prime `\ell` dividing the
    discriminant of the algebra (over `\QQ`), ``O`` maximal at `\ell`: the preimage of the radical of the polar form
    of the reduced norm modulo `\ell` (on `O_\ell = \ZZ_{\ell^2} + \ZZ_{\ell^2}\pi` it is `\ell\ZZ_{\ell^2} +
    \ZZ_{\ell^2}\pi`). ``ValueError`` if the radical is not of dimension 2 (``O`` not maximal at `\ell`).

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.qalg.search import ramified_prime_ideal
        sage: O = eichler_order(QuaternionAlgebra(QQ, 10, 13), 7)
        sage: P = ramified_prime_ideal(O, 5)
        sage: all(x.reduced_norm() % 5 == 0 for x in P), len(P)
        (True, 4)
    """
    QA = order.algebra
    if QA.F is not QQ:
        raise NotImplementedError("only over QQ")
    l = ZZ(l)
    if not l.is_prime() or QA.discriminant() % l != 0:
        raise ValueError("%s is not a prime dividing the discriminant %s" % (l, QA.discriminant()))
    basis = order.basis()
    n = len(basis)
    G = matrix(ZZ, n, n, [(x * y.conjugate()).reduced_trace() for x in basis for y in basis])
    K = G.change_ring(GF(l)).right_kernel()
    if K.dimension() != 2:
        raise ValueError("the order is not maximal at %s (radical of dimension %s)" % (l, K.dimension()))
    gens = [vector(ZZ, [ZZ(c) for c in v]) for v in K.basis()] + [l * vector(ZZ, e) for e in matrix.identity(ZZ, n).rows()]
    L = matrix(ZZ, gens).row_module(ZZ)
    P = [sum((c * b for c, b in zip(v, basis)), QA.B(0)) for v in L.basis()]
    if any(x.reduced_norm() % l != 0 for x in P):
        raise ArithmeticError("the radical modulo %s contains an element of norm prime to %s" % (l, l))
    return P


def element_of_norm(order, N, strategy="auto", exact=False, settings=None, **kwargs):
    r"""
    An element of ``order`` whose reduced norm generates `(N)` (``exact``: equals `N`).

    ``strategy``: ``"lattice"`` (the old search on the order: same results as ``quatorder.element_of_norm``),
    ``"ramified"`` (`N = \pm\ell` with `\ell \mid D` prime, over `\QQ`: search in the two-sided ideal above `\ell`,
    see :func:`ramified_prime_ideal`), or ``"auto"``: ``"lattice"`` (so the old element, at the old cost), and
    ``"ramified"`` if that gives up and applies.

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.qalg.search import element_of_norm
        sage: O = eichler_order(QuaternionAlgebra(QQ, 10, 13), 1)
        sage: x = element_of_norm(O, 5); x.reduced_norm().abs(), O.contains(x)
        (5, True)
        sage: element_of_norm(O, 5, strategy="lattice") == element_of_norm(O, 5, strategy="lattice")
        True
    """
    QA = order.algebra
    if strategy == "auto":
        try:
            return elements_of_norm(order, N, max_elements=1, exact=exact, settings=settings, **kwargs)[0]
        except SearchExhaustedError:
            ramified = QA.F is QQ and QQ(N) in ZZ and ZZ(N) != 0 and ZZ(N).abs().is_prime()
            if not (ramified and QA.discriminant() % ZZ(N).abs() == 0):
                raise
        strategy = "ramified"
    if strategy == "lattice":
        return elements_of_norm(order, N, max_elements=1, exact=exact, settings=settings, **kwargs)[0]
    if strategy != "ramified":
        raise ValueError("unknown strategy %r" % strategy)
    cert = norm_obstruction(order, N, exact)
    if cert is not None:
        raise NoSuchElementError("no element of reduced norm %s: %s" % (N, cert), cert)
    s = _qalg_settings(settings)
    P = ramified_prime_ideal(order, ZZ(N).abs())
    found = _search_norm(
        QA,
        P,
        N,
        1,
        None,
        kwargs.get("prec", s.qfminim_prec),
        kwargs.get("growth", s.growth),
        kwargs.get("max_tries", s.max_enlargements),
        exact,
        s.initial_count,
        s.max_count,
    )
    if not found:
        raise SearchExhaustedError("No element of norm %s found in the ideal above it" % N)
    return found[0]


def search_elements_of_norm(order, N, test, settings=None, **kwargs):
    r"""
    The first element `x` (by increasing majorant) of ``order`` with `\mathrm{nrd}(x)` generating `(N)` and
    ``test(x)`` true (``x`` and ``-x`` are tried), or ``None`` (``quatorder.search_elements_of_norm``; the
    keywords ``prec``, ``growth``, ``max_tries`` override the settings, default ``search_max_enlargements``).
    """
    s = _qalg_settings(settings)
    prec = kwargs.pop("prec", s.qfminim_prec)
    growth = kwargs.pop("growth", s.growth)
    max_tries = kwargs.pop("max_tries", s.search_max_enlargements)
    if kwargs:
        raise TypeError("unexpected keywords %s" % sorted(kwargs))
    QA = order.algebra
    F = QA.F
    N = F(N)
    NI = ZZ(N).abs() if F is QQ else F.ideal(N)
    basis = order.basis()
    C = norm_lower_bound(QA, N) * growth
    seen = set()
    forms = nrd_forms(QA, basis)
    Nabs = ZZ(N).abs() if F is QQ else ZZ(N.norm()).abs()
    count, max_count = s.initial_count, s.max_count
    for _ in range(max_tries):
        vecs, complete = some_short_vectors(QA, basis, C, count, prec)
        for jj in filter_by_norm(QA, forms, vecs, Nabs, absolute=True):
            x = vector_to_element(QA, basis, vecs[jj])
            key = tuple(tuple(c.list()) if hasattr(c, "list") else (c,) for c in x.coefficient_tuple())
            if key in seen:
                continue
            seen.add(key)
            nx = x.reduced_norm()
            ok = (ZZ(nx).abs() == NI) if F is QQ else (F.ideal(nx) == NI)
            if ok:
                for y in (x, -x):
                    if test(y):
                        return y
        if not complete and count < max_count:
            count *= 4
        else:
            C *= growth
    return None


# ---------------------------------------------------------------------------------------------------------------
# traces, norm equations, positivity


def trace_slice(order, t):
    r"""
    ``(L0, x0)``: a `\ZZ`-basis ``L0`` of the elements of reduced trace zero of ``order``, and an element ``x0`` of
    reduced trace ``t`` (``None`` if there is none) (``quatorder._trace_slice``).
    """
    QA = order.algebra
    F = QA.F
    basis = order.basis()
    T = matrix(QQ, [QA.coords(x.reduced_trace()) for x in basis])
    target = vector(QQ, QA.coords(t))
    den = lcm([c.denominator() for c in T.list() + list(target)])
    A = (den * T).change_ring(ZZ)
    bvec = (den * target).change_ring(ZZ)
    L0 = [sum((ZZ(c) * o for c, o in zip(v, basis)), QA.B(0)) for v in A.left_kernel().basis()]
    # integral solution of x * A = bvec via the Smith form U * A * V = D
    D, U, V = A.smith_form()
    bV = bvec * V
    y = [ZZ(0)] * A.nrows()
    for i in range(min(D.nrows(), D.ncols())):
        d = D[i, i]
        if d == 0:
            if bV[i] != 0:
                return L0, None
            continue
        if bV[i] % d != 0:
            return L0, None
        y[i] = bV[i] // d
    for i in range(min(D.nrows(), D.ncols()), D.ncols()):
        if bV[i] != 0:
            return L0, None
    xv = vector(ZZ, y) * U
    x0 = sum((ZZ(c) * o for c, o in zip(xv, basis)), QA.B(0))
    if x0.reduced_trace() != F(t):
        raise ArithmeticError("trace slice: wrong trace")
    return L0, x0


def solve_norm_equation(algebra, e, m, flag=100):
    r"""
    ``(X, Y)`` in `F^2` with `X^2 - e Y^2 = m`, or ``None`` if PARI's ``rnfisnorm`` (with ``flag``) finds none.
    """
    F = algebra.F
    e, m = F(e), F(m)
    if e.is_square():
        s = e.sqrt()
        return (1 + m) / 2, (m - 1) / (2 * s)
    den = lcm([QQ(c).denominator() for c in e.list()])
    e1 = e * den**2  # integral; Y = den * Y1
    T = pari.rnfisnorminit(algebra.nf.nf_get_pol(), pari("x^2") - algebra.F_to_pari(e1))
    res = pari.rnfisnorm(T, algebra.F_to_pari(m), flag)
    if res[1] != 1:
        return None
    sol = res[0].lift() if res[0].type() == "t_POLMOD" else res[0]
    X = algebra.pari_to_F(pari.polcoef(sol, 0, "x"))
    Y = algebra.pari_to_F(pari.polcoef(sol, 1, "x")) * den
    if X**2 - e * Y**2 != m:
        return None
    return X, Y


def totally_positive_associate(algebra, N):
    r"""
    A generator of `(N)` positive at every real place, or ``None``.
    """
    F = algebra.F
    if F is QQ:
        return QQ(N).abs()
    N = F(N)
    units = [F(u) for u in F.unit_group().gens_values()]
    places = algebra.real_places(53)
    for exps in product(range(2), repeat=len(units)):
        u = N
        for e, v in zip(exps, units):
            u *= v**e
        if all(s(u) > 0 for s in places):
            return u
    return None


def normalizer_element_of_norm(order, N, timeout=None, settings=None, seed=None, isolate=True):
    r"""
    An element of ``order`` normalizing it whose reduced norm is a totally positive generator of `(N)` (e.g. an
    Atkin-Lehner element), found with Rickards' ``afuchfindoneelt``; ``None`` if none is found within ``timeout``
    seconds (default ``qalg.normalizer_timeout``) or if the algebra is not split at exactly one real place.
    ``afuchfindoneelt`` is random: PARI's generator is seeded with ``seed`` (default ``qalg.seed``) and restored.

    **Interrupts (``isolate``, default True).** The search is stopped by an in-process cysignals alarm, and an
    interrupted PARI computation can leave the process in a state in which a later, unrelated PARI call (``qfminim``,
    ``afuch``) segfaults or hangs. So by default the search runs in a forked child (the only process that is ever
    interrupted), which returns the element as PARI text; the calling process never sees an interrupt. The element is the
    same as the in-process one for the same seed (the child starts from the same generator state). ``isolate=False``
    keeps the old in-process alarm: after a timeout the process must be treated as damaged.

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.qalg.search import normalizer_element_of_norm
        sage: O = eichler_order(QuaternionAlgebra(QQ, 6, 5), 7)
        sage: w = normalizer_element_of_norm(O, 7, timeout=30, seed=4); w.reduced_norm(), O.contains(w), O.normalizes(w)
        (7, True, True)
        sage: w == normalizer_element_of_norm(O, 7, timeout=30, seed=4, isolate=False)
        True
    """
    from cysignals.alarm import AlarmInterrupt, alarm, cancel_alarm

    from ..afuch import afuchfindoneelt, afuchinit

    QA = order.algebra
    if timeout is None:
        timeout = _qalg_settings(settings).normalizer_timeout
    if split_real_place_index(QA) is None:
        return None  # Rickards' code needs exactly one split real place
    nm = totally_positive_associate(QA, N)
    if nm is None:
        return None
    if seed is None:
        seed = _qalg_settings(settings).seed

    def search():
        with _pari_alg.pari_seed(seed):
            X = afuchinit(QA.A, pari(order.matrix), 0, 0)
            return afuchfindoneelt(X, QA.F_to_pari(nm))

    if isolate:
        text = _in_child(lambda: str(search()), timeout)
        if text is None:
            return None
        return QA.from_pari(pari(text))
    try:
        alarm(timeout)
        e = search()
        cancel_alarm()
    except AlarmInterrupt:
        return None
    return QA.from_pari(e)


def _in_child(f, timeout, grace=60):
    r"""
    ``f()`` (a string) computed in a forked child with a cysignals alarm of ``timeout`` seconds; ``None`` if the alarm
    went off in the child or if it did not finish within ``timeout + grace`` seconds (then it is killed);
    ``RuntimeError`` if ``f`` raised or the child died. Only the child is interrupted. The child never returns to the caller's code: it leaves with
    ``os._exit``.

    EXAMPLES::

        sage: from darmonpoints.qalg.search import _in_child
        sage: _in_child(lambda: "7", 5)
        '7'
        sage: _in_child(lambda: 1 / 0, 5)
        Traceback (most recent call last):
        ...
        RuntimeError: the isolated search failed (child status b'E')
    """
    import os
    import select
    import signal
    import sys
    import time

    sys.stdout.flush()
    sys.stderr.flush()
    rfd, wfd = os.pipe()
    pid = os.fork()
    if pid == 0:  # the child
        status = 1
        try:
            os.close(rfd)
            from cysignals.alarm import AlarmInterrupt, alarm, cancel_alarm

            try:
                alarm(timeout)
                try:
                    out = f()
                finally:
                    cancel_alarm()
                payload = b"R" + out.encode()
            except AlarmInterrupt:
                payload = b"T"
            except BaseException:  # noqa: BLE001
                payload = b"E"
            with os.fdopen(wfd, "wb") as w:
                w.write(payload)
            status = 0
        finally:
            os._exit(status)
    os.close(wfd)
    chunks = []
    killed = False
    deadline = time.monotonic() + timeout + grace
    try:
        with os.fdopen(rfd, "rb") as r:
            fd = r.fileno()
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    os.kill(pid, signal.SIGKILL)
                    killed = True
                    break
                ready, _, _ = select.select([fd], [], [], min(left, 1.0))
                if ready:
                    data = os.read(fd, 65536)
                    if not data:
                        break
                    chunks.append(data)
    finally:
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass
    data = b"".join(chunks)
    if data[:1] == b"R":
        return data[1:].decode()
    if data[:1] == b"T" or killed:
        return None
    raise RuntimeError("the isolated search failed (child status %r)" % (data[:1],))


# ---------------------------------------------------------------------------------------------------------------
# products of generators


def _enumerate_words(n_letters):
    # all words in range(n_letters) by increasing length, then lexicographically from the left digit
    # (util.enumerate_words, with no length bound)
    n = []
    while True:
        yield list(n)
        add_new = True
        for jj in range(len(n)):
            n[jj] += 1
            if n[jj] != n_letters:
                add_new = False
                break
            n[jj] = 0
        if add_new:
            n.append(0)


def enumerate_products(gens, one, random=False, max_length=None, seed=None):
    r"""
    The products of the generators and their inverses (``ArithGroup_generic.enumerate_elements``): all words by
    increasing length (``random`` false), or random words (lengths `1 + |\mathcal{N}(0, 10)|`, letters uniform) from
    a generator seeded by ``seed``. Stops at the first word longer than ``max_length`` (the old generator raised
    ``StopIteration`` there, which Python turns into ``RuntimeError``).

    EXAMPLES::

        sage: from darmonpoints.qalg.search import enumerate_products
        sage: B.<i, j, k> = QuaternionAlgebra(QQ, -1, -1)
        sage: list(enumerate_products([i], B.one(), max_length=2))
        [1, i, -i, -1, 1, 1, -1]
    """
    Ugens = list(gens) + [g**-1 for g in gens if g != 1]
    ngens = len(Ugens)
    if random:
        import random as _random

        rng = _random.Random(seed)

        def words():
            while True:
                length = 1 + abs(int(round(rng.gauss(0, 10))))
                yield [rng.randrange(ngens) for _ in range(length)]

        my_iter = words()
    else:
        my_iter = _enumerate_words(ngens)
    for v in my_iter:
        if max_length is not None and len(v) > max_length:
            return
        x = one
        for i in v:
            x = x * Ugens[i]
        yield x


# ---------------------------------------------------------------------------------------------------------------
# naive enumerations of the group classes


def enumerate_elements_of_norm(order, N, radius=-1, max_elements=-1, return_all=False):
    r"""
    The "long enumeration" of ``ArithGroup_rationalquaternion.element_of_norm(N, use_magma=False, return_all=,
    radius=, max_elements=)`` (the path level-computations calls): the elements ``sum a_i b_i`` of reduced norm
    exactly ``N`` (``b_i`` = ``order.basis()``), boxes `0 \le a_0 < M`, `|a_i| \le M` for `M = 1, 2, \ldots`,
    ``radius`` (``-1``: no bound; the search then only stops when an element is found).

    The first one (``return_all`` false; ``SearchExhaustedError`` if none within ``radius``), or the list of those found,
    stopping at ``max_elements``. Boxes overlap, so elements repeat in the list, as before.

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.qalg.search import enumerate_elements_of_norm
        sage: O = eichler_order(QuaternionAlgebra(QQ, 6, 5), 5)
        sage: x = enumerate_elements_of_norm(O, 7); x.reduced_norm(), O.contains(x)
        (7, True)
    """
    v = order.basis()
    B = order.algebra.B
    N = ZZ(N)
    found = []
    M = 0
    while M != radius:
        M += 1
        for a0, an in product(range(M), product(range(-M, M + 1), repeat=len(v) - 1)):
            candidate = sum((ZZ(ai) * vi for ai, vi in zip([a0] + list(an), v)), B(0))
            if candidate.reduced_norm() == N:
                if not return_all:
                    return candidate
                found.append(candidate)
                if len(found) == max_elements:
                    return found
    if return_all:
        return found
    raise SearchExhaustedError("No element of norm %s within radius %s" % (N, radius))


def elements_of_prime_norm(order, max_norm, radius=-1):
    r"""
    Generator of the elements of ``order`` whose reduced norm generates a prime ideal of absolute norm below
    ``max_norm`` (``ArithGroup_nf_generic.element_of_prime_norm``, without its group-level cache): boxes `0 \le a_0 <
    M`, `|a_i| < M`, `M = 1, \ldots,` ``radius``.

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import maximal_order
        sage: from darmonpoints.qalg.search import elements_of_prime_norm
        sage: F.<r> = QuadraticField(5)
        sage: O = maximal_order(QuaternionAlgebra(NumberField(x^2 - x - 1, 't'), -1, -1))
        sage: x = next(elements_of_prime_norm(O, 100)); O.algebra.F.ideal(x.reduced_norm()).is_prime()
        True
    """
    v = order.basis()
    B = order.algebra.B
    F = B.base_ring()
    M = 0
    while M != radius:
        M += 1
        for a0, an in product(range(M), product(range(-M + 1, M), repeat=len(v) - 1)):
            candidate = B(sum(ai * vi for ai, vi in zip([a0] + list(an), v)))
            candidate_norm = F(candidate.reduced_norm())
            if candidate_norm == 0:
                continue
            if F.ideal(candidate_norm).is_prime() and candidate_norm.norm().abs() < max_norm:
                yield candidate
