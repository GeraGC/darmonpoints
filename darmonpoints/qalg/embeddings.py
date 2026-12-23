r"""
Embeddings of quadratic orders in quaternion orders: elements with a given minimal polynomial, optimal embeddings,
``embed_order``, and the fixed points / stabilizers used by Darmon points.

Successor of ``quatorder.QuaternionAlgebraPari.{element_with_minpoly, embeds_quadratic_field,
_element_with_minpoly_by_principalization}`` (MAP row 358), of the PARI branch of
``ArithGroup_rationalquaternion.{compute_quadratic_embedding, embed_order}`` (row 58) and of ``limits.py``
``find_optimal_embeddings``, ``find_tau0_and_gtau``, ``compute_tau0``, ``order_and_unit``,
``is_represented_by_unit``, ``_find_initial_embedding_list``, ``_explode_embedding_list``, ``find_lambda``,
``factorize_matrix`` (row 275).

**Certificates (D15).** An element `x` of an order `O` with reduced trace `t` and norm `n` is an embedding of the
quadratic order `S = O_F[x]`, `x^2 - t x + n = 0`, of discriminant `d = t^2 - 4n`. Before searching,
:func:`embedding_obstruction` checks the local conditions, and :func:`element_with_minpoly` raises
``core.errors.NoSuchElementError`` with the obstruction as ``certificate`` when one fails:

- `t, n` integral (``non_integral``);
- at a prime `P \mid D` (``B_P`` a division algebra) `F_P(\sqrt d)` must be a field: `P` not split in `F(\sqrt d)`
  (``ramified_prime_splits``); at a real place where `B` ramifies, `d < 0` (``ramified_real_place_splits``);
- at a prime `P^e \| N` of the level of an Eichler order: the vertices of the Bruhat-Tits tree whose maximal orders
  contain `S_P` are those at distance `\le m` from the vertices fixed by the maximal order of `F_P(\sqrt d)` (`P^m`
  the conductor of `S_P`): a line (`P` split), a vertex (inert) or an edge (ramified). An Eichler order of level
  `P^e` is the intersection of two maximal orders at distance `e`, so `S_P` embeds iff `P` splits, or `e \le 2m`
  (inert, ``level_inert``), or `e \le 2m + 1` (ramified, ``level_ramified``).

The level conditions need an Eichler order (:meth:`Order.eichler_level`); the others hold for every order. Over
`\QQ` with `B` indefinite and `O` Eichler, these local conditions are also sufficient (Eichler orders there have
type number one), so the search that follows always succeeds. :func:`check_embedding_certificate` re-checks a
certificate independently, by enumerating `O / \ell^k O` (no element with the right trace and norm modulo `\ell^k`).

`d = 0` is answered directly (`x = t/2`, central) instead of searched.

EXAMPLES::

    sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
    sage: from darmonpoints.qalg.orders import eichler_order
    sage: from darmonpoints.qalg.embeddings import element_with_minpoly, check_embedding_certificate
    sage: O = eichler_order(QuaternionAlgebra(QQ, 6, 5), 5)
    sage: x = element_with_minpoly(O, 0, -6); x^2 == 6, O.contains(x)
    (True, True)
    sage: try:
    ....:     element_with_minpoly(O, 0, -2)   # sqrt(2): 5 is inert in Q(sqrt 2), level 5
    ....: except ValueError as err:
    ....:     cert = err.certificate
    sage: cert['obstructions']
    [{'e': 1, 'm': 0, 'place': 5, 'reason': 'level_inert'}]
    sage: check_embedding_certificate(O, 0, -2, cert)
    True
"""

import math

import numpy as np
from sage.arith.functions import lcm
from sage.arith.misc import kronecker_symbol
from sage.functions.other import floor
from sage.groups.generic import discrete_log
from sage.libs.pari import pari
from sage.matrix.constructor import Matrix as matrix
from sage.misc.verbose import verbose
from sage.rings.finite_rings.integer_mod_ring import IntegerModRing as Zmod
from sage.rings.integer_ring import ZZ
from sage.rings.number_field.number_field import QuadraticField
from sage.rings.padics.factory import Qp
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ
from sage.rings.real_mpfr import RealField

from ..core.errors import NoSuchElementError, SearchExhaustedError
from ..fields.class_fields import discriminant_conductor
from ..fields.qforms import reduced_forms
from ..padic.affinoid import find_containing_affinoid
from ..padic.roots import our_sqrt
from .arch import majorant_gram
from .search import (
    _qalg_settings,
    filter_by_norm,
    norm_lower_bound,
    nrd_forms,
    short_vectors,
    solve_norm_equation,
    trace_slice,
    vector_to_element,
)

__all__ = [
    "embeds_quadratic_field",
    "local_embedding_type",
    "embedding_obstruction",
    "check_embedding_certificate",
    "element_with_minpoly",
    "element_with_minpoly_by_principalization",
    "compute_quadratic_embedding",
    "embed_order",
    "optimal_embeddings",
    "factorize_matrix",
    "find_lambda",
    "is_represented_by_unit",
    "compute_tau0",
    "order_and_unit",
    "initial_embedding_list",
    "explode_embedding_list",
    "tau0_and_gtau",
]


# ---------------------------------------------------------------------------------------------------------------
# local conditions


def embeds_quadratic_field(algebra, d):
    r"""
    Whether `F(\sqrt d)` embeds in `B` as an `F`-algebra: it is a field not split at any place where `B` ramifies
    (``quatorder.embeds_quadratic_field``; for `d` a square, `F \times F` embeds only in the split algebra).

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.embeddings import embeds_quadratic_field
        sage: QA = QuaternionAlgebra(QQ, -1, 3)
        sage: [embeds_quadratic_field(QA, d) for d in (-1, -3, -2, 5, 2, 4)]
        [True, True, False, True, True, False]
    """
    F = algebra.F
    d = F(d)
    a, b = algebra.invariants()
    if d.is_square():
        return not algebra.ramified_primes() and not any(s(a) < 0 and s(b) < 0 for s in algebra.real_places(53))
    if any(s(a) < 0 and s(b) < 0 and s(d) > 0 for s in algebra.real_places(53)):
        return False
    if F is QQ:
        K = QuadraticField(d, "c")
    else:
        K = F.extension(PolynomialRing(F, "x")([-d, 0, 1]), "c")
    return all(len(K.primes_above(P)) == 1 for P in algebra.ramified_primes())


def _quadratic_extension(F, d):
    if F is QQ:
        return QuadraticField(d, "c")
    return F.extension(PolynomialRing(F, "x")([-d, 0, 1]), "c")


def local_embedding_type(F, d, P, K=None):
    r"""
    ``(kind, m)`` for `d \ne 0` not a square in `F`: ``kind`` is ``"split"``, ``"inert"`` or ``"ramified"``
    (`P` in `K = F(\sqrt d)`) and `P^m` is the conductor at `P` of an order of discriminant `d`:
    `v_P(d) = 2m + v_P(\delta_{K/F})`.

    EXAMPLES::

        sage: from darmonpoints.qalg.embeddings import local_embedding_type
        sage: [local_embedding_type(QQ, d, 5) for d in (2, 5, 50, 11 * 25, 6 * 125)]
        [('inert', 0), ('ramified', 0), ('inert', 1), ('split', 1), ('ramified', 1)]
        sage: [local_embedding_type(QQ, d, 2) for d in (5, 17, 12, 8, 20, 68, 32)]
        [('inert', 0), ('split', 0), ('ramified', 0), ('ramified', 0), ('inert', 1), ('split', 1), ('ramified', 1)]
    """
    if F is QQ and QQ(d) in ZZ and not ZZ(d).is_square():
        # d_K = coredisc(d) is the discriminant of K = Q(sqrt d): kind from the Kronecker symbol (d_K / P) and
        # v_P(d) = 2m + v_P(d_K) (no number field needed; d need only be a discriminant locally at P)
        P = ZZ(P)
        d = ZZ(d)
        dK = ZZ(pari.coredisc(d))
        vd, vdelta = d.valuation(P), dK.valuation(P)
        if (vd - vdelta) % 2 != 0 or vd < vdelta:
            raise ArithmeticError("d = %s is not a discriminant at %s" % (d, P))
        kind = {1: "split", -1: "inert", 0: "ramified"}[kronecker_symbol(dK, P)]
        return kind, (vd - vdelta) // 2
    return _local_embedding_type_field(F, d, P, K)


def _local_embedding_type_field(F, d, P, K=None):
    # the general computation in K = F(sqrt d): kind from the primes above P, m from the relative discriminant
    if K is None:
        K = _quadratic_extension(F, d)
    if F is QQ:
        P = ZZ(P)
        delta = K.discriminant()
        vd, vdelta = QQ(d).valuation(P), ZZ(delta).valuation(P)
        above = K.primes_above(P)
        if len(above) == 2:
            kind = "split"
        else:
            kind = "ramified" if above[0].ramification_index() == 2 else "inert"
    else:
        P = F.ideal(P)
        delta = K.relative_discriminant()
        vd, vdelta = F.ideal(d).valuation(P), F.ideal(delta).valuation(P)
        if vdelta > 0:
            kind = "ramified"
        else:
            kind = "split" if len(K.primes_above(P)) == 2 else "inert"
    if (vd - vdelta) % 2 != 0 or vd < vdelta:
        raise ArithmeticError("d = %s is not a discriminant at %s" % (d, P))
    return kind, (vd - vdelta) // 2


def embedding_obstruction(order, t, n):
    r"""
    A certificate (dictionary) that ``order`` contains no element of reduced trace ``t`` and reduced norm ``n``, or
    ``None`` if every local condition holds (see the module documentation for the conditions and their proof).

    The certificate is ``{"kind": "local_embedding", "t": t, "n": n, "d": d, "obstructions": [...]}`` with one
    entry per failing place: ``{"place": P, "reason": ...}`` plus ``e``, ``m`` for the level conditions;
    ``{"kind": "non_integral", ...}`` if `t` or `n` is not integral.

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.qalg.embeddings import embedding_obstruction
        sage: O = eichler_order(QuaternionAlgebra(QQ, 6, 5), 5)
        sage: embedding_obstruction(O, 1, -3)['obstructions']   # (1 + sqrt 13)/2: 3 splits, 5 inert
        [{'place': 3, 'reason': 'ramified_prime_splits'},
         {'e': 1, 'm': 0, 'place': 5, 'reason': 'level_inert'}]
        sage: embedding_obstruction(O, 0, -50) is None   # 5 sqrt(2): conductor 5 at the level prime 5
        True
    """
    QA = order.algebra
    F = QA.F
    t, n = F(t), F(n)
    if not (t.is_integral() and n.is_integral()):
        return {"kind": "non_integral", "t": t, "n": n}
    d = t * t - 4 * n
    if d == 0:
        return None  # t/2 is in the order
    a, b = QA.invariants()
    obs = []
    split_globally = d.is_square()
    K = None if split_globally or F is QQ else _quadratic_extension(F, d)
    for P in QA.ramified_primes():
        if split_globally or local_embedding_type(F, d, P, K)[0] == "split":  # ramified_primes is cached
            obs.append({"place": P, "reason": "ramified_prime_splits"})
    for i, s in enumerate(QA.real_places(53)):
        if s(a) < 0 and s(b) < 0 and s(d) > 0:
            obs.append({"place": "real:%s" % i, "reason": "ramified_real_place_splits"})
    level = order.eichler_level()
    if level is not None and not split_globally:
        fact = ZZ(level).factor() if F is QQ else F.ideal(level).factor()
        for P, e in fact:
            kind, m = local_embedding_type(F, d, P, K)
            if kind == "inert" and e > 2 * m:
                obs.append({"place": P, "reason": "level_inert", "e": ZZ(e), "m": ZZ(m)})
            elif kind == "ramified" and e > 2 * m + 1:
                obs.append({"place": P, "reason": "level_ramified", "e": ZZ(e), "m": ZZ(m)})
    if not obs:
        return None
    return {"kind": "local_embedding", "t": t, "n": n, "d": d, "obstructions": obs}


def _count_mod(order, t, n, q):
    # number of x in O / q O with trd(x) = t and nrd(x) = n modulo q (numpy enumeration of (Z/q)^4)
    basis = order.basis()
    T = [ZZ(x.reduced_trace()) % q for x in basis]
    Qd = [ZZ(x.reduced_norm()) % q for x in basis]
    Qc = {(i, j): ZZ((basis[i] + basis[j]).reduced_norm() - basis[i].reduced_norm() - basis[j].reduced_norm()) % q
          for i in range(4) for j in range(i + 1, 4)}
    r = np.arange(q, dtype=np.int64)
    v = np.meshgrid(r, r, r, r, indexing="ij")
    v = [c.reshape(-1) for c in v]
    tr = sum(int(T[i]) * v[i] for i in range(4)) % q
    nr = sum(int(Qd[i]) * v[i] * v[i] % q for i in range(4))
    for (i, j), c in Qc.items():
        nr = nr + int(c) * (v[i] * v[j] % q)
    nr = nr % q
    return int(np.count_nonzero((tr == int(ZZ(t) % q)) & (nr == int(ZZ(n) % q))))


def check_embedding_certificate(order, t, n, cert, max_points=2 * 10**6):
    r"""
    Re-check a certificate of :func:`embedding_obstruction` (over `\QQ`) by brute force: for some listed prime
    `\ell` and some `k` with `\ell^{4k} \le` ``max_points``, no `x \in O / \ell^k O` has `\mathrm{trd}(x) \equiv t`
    and `\mathrm{nrd}(x) \equiv n` modulo `\ell^k` (an element of `O` would give one for every `k`).

    Returns ``True`` (non-existence proven this way), ``None`` (inconclusive within ``max_points``), or ``False``
    (the certificate is malformed or its data do not match ``t, n``). Real places are checked from the definition.
    """
    QA = order.algebra
    if QA.F is not QQ:
        raise NotImplementedError("only over QQ")
    t, n = QQ(t), QQ(n)
    if cert.get("kind") == "non_integral":
        return not (t in ZZ and n in ZZ)
    if cert.get("kind") != "local_embedding" or cert.get("t") != t or cert.get("n") != n:
        return False
    a, b = QA.invariants()
    d = t * t - 4 * n
    for o in cert["obstructions"]:
        P = o["place"]
        if isinstance(P, str):
            if a < 0 and b < 0 and d > 0:
                return True
            continue
        l = ZZ(P)
        k = 1
        while l ** (4 * k) <= max_points:
            if _count_mod(order, t, n, l**k) == 0:
                return True
            k += 1
    return None


# ---------------------------------------------------------------------------------------------------------------
# elements with a given minimal polynomial


def element_with_minpoly_by_principalization(order, t, n, prec=None, max_z=None, max_bound=None, settings=None):
    r"""
    An element of ``order`` with reduced trace ``t`` and norm ``n``, found by embedding `F(\sqrt d)` in `B` and
    conjugating it into the order: `z` with `z^2 = d = t^2 - 4n` gives `x_1 = (t + z)/2`; `I = O + O x_1` is a left
    ideal whose right order contains `x_1`; if `I = O\alpha` then `\alpha x_1 \alpha^{-1} \in O`
    (``quatorder._element_with_minpoly_by_principalization``).

    ``ValueError`` if `F(\sqrt d)` does not embed in `B`; ``RuntimeError`` if `z` or `\alpha` is not found.

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import maximal_order
        sage: from darmonpoints.qalg.embeddings import element_with_minpoly_by_principalization
        sage: F.<w> = NumberField(x^2 - x - 9)
        sage: O = maximal_order(QuaternionAlgebra(F, -1, -4*w + 9))
        sage: x = element_with_minpoly_by_principalization(O, 0, 20*w - 29)
        sage: O.contains(x), x.reduced_trace(), x.reduced_norm()
        (True, 0, 20*w - 29)
    """
    from itertools import product

    from sage.schemes.plane_conics.constructor import Conic

    s = _qalg_settings(settings)
    prec = s.qfminim_prec if prec is None else prec
    max_z = s.principalization_max_z if max_z is None else max_z
    max_bound = s.principalization_max_bound if max_bound is None else max_bound
    QA = order.algebra
    F = QA.F
    a, b = QA.invariants()
    i, j, k = QA.B.gens()
    d = F(t) ** 2 - 4 * F(n)
    if not embeds_quadratic_field(QA, d):
        raise ValueError("F(sqrt(%s)) does not embed in the quaternion algebra" % d)

    def small_values():
        if F is QQ:
            for den in [1, 2]:
                for c in range(-max_z, max_z + 1):
                    yield QQ(c) / den
            return
        OFb = F.maximal_order().basis()
        for bound in range(max_bound + 1):
            for cs in product(range(-bound, bound + 1), repeat=len(OFb)):
                if max([abs(c) for c in cs] + [0]) != bound:
                    continue
                z0 = sum((c * o for c, o in zip(cs, OFb)), F(0))
                yield z0
                yield z0 / 2

    real_places = F.real_embeddings() if F is not QQ else [QQ.hom(RealField(53))]

    def locally_solvable(e, c):
        # X^2 - e Y^2 = c is solvable iff (e, c)_v = 1 for all places v
        if F is QQ:
            return True  # Sage's conic solver over QQ decides it
        if any(F.hilbert_symbol(e, c, v) != 1 for v in real_places):
            return False
        bad = [P for P, _ in (F.ideal(2) * F.ideal(e) * F.ideal(c)).factor()]
        return all(F.hilbert_symbol(e, c, P) == 1 for P in bad)

    def solve(e, c):
        if e == 0 or c == 0 or not locally_solvable(e, c):
            return None
        if F is QQ:
            ok, pt = Conic(F, [1, -e, -c]).has_rational_point(point=True)
            if not ok or pt[2] == 0:
                return None
            return pt[0] / pt[2], pt[1] / pt[2]
        return solve_norm_equation(QA, e, c, s.rnfisnorm_flag)

    z = None
    for s0 in small_values():
        sol = solve(-b / a, (d + a * b * s0**2) / a)  # Z = s0
        if sol is not None:
            z = sol[0] * i + sol[1] * j + s0 * k
            break
        sol = solve(a, (d - a * s0**2) / b)  # X = s0
        if sol is not None:
            z = s0 * i + sol[0] * j + sol[1] * k
            break
        sol = solve(b, (d - b * s0**2) / a)  # Y = s0
        if sol is not None:
            z = sol[0] * i + s0 * j + sol[1] * k
            break
    if z is None:
        raise RuntimeError("Could not embed the quadratic field in the algebra")
    if z**2 != d:
        raise ArithmeticError("principalization: z^2 != d")
    from .orders import lattice_matrix

    x1 = (F(t) + z) / 2
    O = order.basis()
    IM = lattice_matrix(QA, O + [o * x1 for o in O])
    I = [QA.from_basis(c) for c in IM.columns()]
    index = (IM.det() / order.matrix.det()).abs()
    target = index.sqrt()
    if target not in QQ:
        raise RuntimeError("Unexpected index of the ideal")
    I_forms = nrd_forms(QA, I)

    def is_gen(x):
        nx = x.reduced_norm()
        return nx != 0 and QQ(nx.norm() if F is not QQ else nx).abs() == target

    alpha = None
    dg = QA.degree
    C = RealField(53)(2 * dg) * RealField(53)(target) ** (RealField(53)(1) / dg) * 1.5
    for _ in range(s.principalization_tries):
        vecs = short_vectors(QA, I, C, prec)
        for jj in filter_by_norm(QA, I_forms, vecs, target, absolute=True):
            x = vector_to_element(QA, I, vecs[jj])
            if is_gen(x):
                alpha = x
                break
        if alpha is not None:
            break
        C *= 1.5
    if alpha is None:
        raise RuntimeError("Could not principalize the ideal")
    y = alpha * x1 * alpha**-1
    if not order.contains(y) or y.reduced_trace() != F(t) or y.reduced_norm() != F(n):
        raise ArithmeticError("principalization: the conjugate is not in the order")
    return y


def _minpoly_search(order, t, n, prec, growth, max_tries, settings):
    # the old affine-lattice search (qfcvp near the centre of the majorant); SearchExhaustedError if it gives up
    s = _qalg_settings(settings)
    QA = order.algebra
    F = QA.F
    t, n = F(t), F(n)
    if F is QQ:
        c = (t / 2).round()
    else:
        OF = F.maximal_order()
        c = sum((QQ(a).round() * b for a, b in zip(OF.coordinates(t / 2), OF.basis())), F(0))
    t0, n0 = t - 2 * c, n - c * t + c * c
    L0, x0 = trace_slice(order, t0)
    if x0 is None:
        raise NoSuchElementError(
            "No element of the order has reduced trace %s" % t0, {"kind": "trace_not_attained", "t": t, "t0": t0}
        )
    k = len(L0)
    lower = 2 * norm_lower_bound(QA, n0) + 1
    slice_forms = nrd_forms(QA, L0 + [x0])

    def search(conj, C, maxcount):
        Gfull = majorant_gram(QA, L0 + [x0], prec, conj)
        G0 = Gfull.submatrix(0, 0, k, k)
        bvec = matrix(Gfull.base_ring(), 1, k, [Gfull[i, k] for i in range(k)]).row(0)
        u = G0.solve_right(bvec)
        offset = Gfull[k, k] - u * G0 * u
        if C <= offset:
            return None
        scale = ZZ(2) ** s.cvp_scale_bits
        G0p = pari(matrix(ZZ, k, k, [(scale * e).round() for e in G0.list()]))
        targetp = pari([QQ((-ui * scale).round()) / scale for ui in u]).Col()
        bound = (C - offset) * scale
        bound = bound.ceil() if hasattr(bound, "ceil") else ZZ(math.ceil(bound))
        res = pari.qfcvp(G0p, targetp, bound, maxcount, 0)
        vecs = res[2]
        for jj in filter_by_norm(QA, slice_forms, vecs, n0, absolute=False, affine=True):
            y = vector_to_element(QA, L0 + [x0], vecs[jj], affine=True)
            if y.reduced_norm() == n0:
                return y + c
        return None

    C = lower
    for _ in range(max(4, max_tries)):
        ans = search(None, C, s.cvp_max_count)
        if ans is not None:
            return ans
        C *= growth
    raise SearchExhaustedError("No element with trace %s and norm %s found" % (t, n))


def element_with_minpoly(order, t, n, settings=None, **kwargs):
    r"""
    An element of ``order`` with reduced trace ``t`` and reduced norm ``n`` (``quatorder.element_with_minpoly``).

    First the local conditions (:func:`embedding_obstruction`): ``NoSuchElementError`` with the certificate if one
    fails. Then, as before, principalization (:func:`element_with_minpoly_by_principalization`) and, if that fails,
    the search near the minimum of the affine lattice of elements of trace ``t``; ``SearchExhaustedError`` if it
    gives up. ``prec``, ``growth``, ``max_tries`` override the ``qalg`` settings.

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import maximal_order
        sage: from darmonpoints.qalg.embeddings import element_with_minpoly
        sage: O = maximal_order(QuaternionAlgebra(QQ, -1, 3))
        sage: y = element_with_minpoly(O, 1, 5); y.reduced_trace(), y.reduced_norm()
        (1, 5)
        sage: element_with_minpoly(O, 4, 4)
        2
    """
    s = _qalg_settings(settings)
    prec = kwargs.pop("prec", s.qfminim_prec)
    growth = kwargs.pop("growth", s.growth)
    max_tries = kwargs.pop("max_tries", s.max_enlargements)
    if kwargs:
        raise TypeError("unexpected keywords %s" % sorted(kwargs))
    QA = order.algebra
    F = QA.F
    t, n = F(t), F(n)
    cert = embedding_obstruction(order, t, n)
    if cert is not None:
        raise NoSuchElementError("No element with trace %s and norm %s: %s" % (t, n, cert), cert)
    if t * t == 4 * n:
        x = QA.B(t / 2)
        if not order.contains(x):
            raise ArithmeticError("the order does not contain its centre")
        return x
    try:
        return element_with_minpoly_by_principalization(order, t, n, prec, settings=settings)
    except RuntimeError:
        pass
    return _minpoly_search(order, t, n, prec, growth, max_tries, settings)


def compute_quadratic_embedding(order, D, settings=None):
    r"""
    The image of `\sqrt D` under an embedding of the maximal order of `\QQ(\sqrt D)` into ``order`` (PARI branch of
    ``ArithGroup_rationalquaternion.compute_quadratic_embedding``). A non-fundamental `D = d_K f^2` stands for the
    order of conductor `f`, which is not embedded here (``NotImplementedError``, as before).

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.qalg.embeddings import compute_quadratic_embedding
        sage: O = eichler_order(QuaternionAlgebra(QQ, 6, 5), 1)
        sage: mu = compute_quadratic_embedding(O, 8); mu^2
        8
        sage: compute_quadratic_embedding(O, 588)
        Traceback (most recent call last):
        ...
        NotImplementedError: Only the maximal order of Q(sqrt(588)) is embedded, not the order of discriminant 588 (conductor 7); pass an optimal embedding of it as quadratic_embedding
    """
    f = discriminant_conductor(D)[1]
    if f != 1:
        raise NotImplementedError(
            "Only the maximal order of Q(sqrt(%s)) is embedded, not the order of discriminant %s"
            " (conductor %s); pass an optimal embedding of it as quadratic_embedding" % (D, D, f)
        )
    K = QuadraticField(D, names="beta")
    w = K.maximal_order().ring_generators()[0]
    x = element_with_minpoly(order, w.trace(), w.norm(), settings=settings)
    r0, r1 = w.coordinates_in_terms_of_powers()(K.gen())
    return r0 + r1 * x


def embed_order(order, p, D, prec, iota_p, quadratic_embedding=None, padic_field=None, orientation=1,
                extra_conductor=1, settings=None):
    r"""
    The stabilizer ``gamma`` (a quaternion of norm 1 in ``order``) and the fixed points ``tau1, tau2`` of an
    embedding of a quadratic order of `K = \QQ(\sqrt D)` (PARI branch of ``ArithGroup_rationalquaternion.embed_order``;
    the group binds ``gamma`` to a group element).

    ``iota_p`` is the `p`-adic splitting of the group (``G.get_embedding(prec)``). The embedding is given by the image
    ``quadratic_embedding`` of `\sqrt D` (computed by :func:`compute_quadratic_embedding` if missing);
    ``orientation=-1`` uses the conjugate embedding. Its conductor `c` is the least `c` with `\phi(c w) \in O`;
    ``gamma`` is the image of the least power of the fundamental unit (squared if of norm `-1`) in the order of
    conductor `c \cdot` ``extra_conductor``. Returns ``(gamma, tau1, tau2, info)``, ``info`` the lines the old
    method wrote to ``outfile``.
    """
    mu = quadratic_embedding
    if mu is None:
        mu = compute_quadratic_embedding(order, D, settings=settings)
    if orientation == -1:
        mu = -mu
    F = QQ
    t = PolynomialRing(F, names="t").gen()
    K = F.extension(t * t - D, names="beta")
    w = K.maximal_order().ring_generators()[0]
    QQp = Qp(p, prec)
    w_minpoly = w.minpoly().change_ring(QQp)
    coords = w.coordinates_in_terms_of_powers()
    r0, r1 = coords(K.gen())
    Cp = padic_field
    if Cp is None:
        Cp = QQp.extension(w_minpoly, names="g")
        v0 = K.hom([Cp(r0) + Cp(r1) * Cp.gen()])
    else:
        tt = K.gen().trace()
        nn = K.gen().norm()
        gp = (tt + our_sqrt(Cp(tt * tt - 4 * nn))) / 2
        v0 = K.hom([gp])
    try:
        phi = K.hom([mu])
    except (ValueError, TypeError):
        phi = K.hom([mu / 2])
    info = [
        "# d_K = %s, h_K = %s, h_K^- = %s" % (K.discriminant(), K.class_number(), len(K.narrow_class_group())),
        "# w is %s" % w,
        "# w_K satisfies: %s" % w.minpoly(),
        "# Cp has precision: %s" % Cp.precision_cap(),
    ]
    conductor = next((c for c in ZZ(2 * r1).abs().divisors() if order.contains(phi(c * w))), None)
    if conductor is None:
        raise AssertionError("The quadratic embedding does not map an order of K = Q(sqrt(%s)) into the order" % D)
    if conductor != 1:
        info.append("# Optimal embedding of the order of conductor %s" % conductor)
    extra_conductor = conductor * ZZ(extra_conductor)
    eps0 = K.units()[0]
    if eps0.norm() != 1:
        eps0 = eps0**2
    eps = eps0
    while coords(eps)[1] % extra_conductor != 0:
        eps *= eps0
    gamma = phi(eps)
    a, b, c, d = iota_p(gamma).list()
    DD = our_sqrt(Cp((a + d) ** 2 - 4))
    tau1 = (Cp(a - d) + DD) / Cp(2 * c)
    tau2 = (Cp(a - d) - DD) / Cp(2 * c)
    m1 = matrix(Cp, 2, 1, [tau1, 1])
    m2 = matrix(Cp, 2, 1, [tau2, 1])
    if iota_p(phi(K.gen())).change_ring(Cp) * m1 != v0(K.gen()) * m1:
        if iota_p(phi(K.gen())).change_ring(Cp) * m2 != v0(K.gen()) * m2:
            raise ArithmeticError("neither fixed point is the one of the embedding")
        tau1, tau2 = tau2, tau1
    info.append("# O_K to R_0 given by w_K |-> %s" % phi(w))
    info.append("# gamma_psi = %s" % gamma)
    return gamma, tau1, tau2, info


# ---------------------------------------------------------------------------------------------------------------
# optimal embeddings into M_2(Z) (limits.py)


def optimal_embeddings(F, extra_conductor=1, use_reduced_forms=False):
    r"""
    Matrices giving optimal embeddings of the order of conductor ``extra_conductor`` of the quadratic field ``F``
    into `M_2(\ZZ)`, one per (narrow) class (``limits.find_optimal_embeddings``; its ``use_magma=True`` gave the
    reduced-forms branch, which is the one used here whenever ``extra_conductor != 1`` or ``use_reduced_forms`` is true:
    ``limits.find_optimal_embeddings(use_magma=True)`` is ``use_reduced_forms=True``, also for ``extra_conductor = 1``;
    the default is the old ``use_magma=False``). For imaginary fields of class
    number > 1 the old function failed (``TypeError``: a float ``1 / 2``); here the factor is exact.

    EXAMPLES::

        sage: from darmonpoints.qalg.embeddings import optimal_embeddings
        sage: F.<r> = QuadraticField(5)
        sage: w = F.maximal_order().ring_generators()[0]
        sage: [M] = optimal_embeddings(F); M.charpoly() == w.minpoly()
        True
    """
    w = F.maximal_order().ring_generators()[0]
    D = F.discriminant()
    if use_reduced_forms or extra_conductor != 1:
        G = [list(f) for f in reduced_forms(D * extra_conductor**2)]
    elif F.class_number() == 1:
        return [matrix(QQ, 2, 2, [w.trace(), -w.norm(), 1, 0])]
    else:
        fact = F(1) if D > 0 else w - QQ(1) / 2 * w.trace()  # the old code had the float 1 / 2 here
        G = []
        for I in [F.ideal(cl.gens()) for cl in F.class_group()]:
            alpha, beta = I.integral_basis()
            if QQ((alpha * beta.conjugate() - beta * alpha.conjugate()) / fact) < 0:
                alpha, beta = beta, alpha
            nrm = I.norm()
            a = ZZ(alpha.norm() / nrm)
            c = ZZ(beta.norm() / nrm)
            b = ZZ((alpha + beta).norm() / nrm) - a - c
            G.append((a, b, c))
    delta = extra_conductor * F.gen() if D % 4 == 1 else 2 * extra_conductor * F.gen()
    r, s = delta.coordinates_in_terms_of_powers()(w)
    return [matrix(QQ, 2, 2, [r - s * B, -2 * s * C, 2 * s * A, r + s * B]) for A, B, C in G]


def factorize_matrix(m, M):
    r"""
    ``limits.factorize_matrix``: a factorization of ``m`` (determinant `\pm 1`, `a \equiv 1 \bmod M`) into matrices
    of `\Gamma_1(M)` with smaller entries, recursively.
    """
    if m.det().abs() != 1:
        raise ValueError("the matrix must have determinant 1 or -1")
    a, b, c, d = m.list()
    if QQ(a).denominator() != 1:
        raise RuntimeError
    if a % M != 1:
        raise ValueError("the upper left entry must be 1 modulo %s" % M)
    aabs = ZZ(a).abs()
    Zm = Zmod(M)
    for alphamul in sorted(range(floor(-aabs.sqrt(50) / M), floor(aabs.sqrt(50) / M)), key=lambda x: ZZ(x).abs()):
        alpha = 1 + M * alphamul
        if alpha.abs() >= aabs:
            continue
        delta0 = (Zm(alpha) ** (-1)).lift()
        for delta in range(delta0 - 10 * M, delta0 + 10 * M, M):
            if alpha * delta == 1:
                continue
            gamma0 = ZZ((alpha * delta - 1) / M)
            for c1 in gamma0.divisors():
                ulentry = (a * delta - b * c1 * M).abs()
                urentry = (b * alpha - a * gamma0 / c1).abs()
                if ulentry < aabs and urentry < b.abs():
                    gamma = c1 * M
                    beta = ZZ(gamma0 / c1)
                    r1 = matrix(QQ, 2, 2, [alpha, beta, gamma, delta])
                    r2 = m * r1.adjugate()
                    if r1.determinant() != 1 or ZZ(alpha) % M != 1 % M or ZZ(gamma) % M != 0:
                        raise ArithmeticError("factorize_matrix: factor not in Gamma_1(%s)" % M)
                    return factorize_matrix(r2, M) + factorize_matrix(r1, M)
    return [m]


def is_represented_by_unit(a, c, p):
    r"""
    The powers `\pm p^k` (`k` balanced modulo the exponent) congruent to `c` modulo `a`, powers of `p` removed from
    both (``limits.is_represented_by_unit``). ``ValueError`` if ``a`` or ``c`` is 0 (the old function looped forever
    removing powers of `p` from 0).

    EXAMPLES::

        sage: from darmonpoints.qalg.embeddings import is_represented_by_unit
        sage: is_represented_by_unit(7, 2, 2), is_represented_by_unit(7, 3, 2)
        ([2, 2], [-1/2])
    """
    a, c, p = ZZ(a), ZZ(c), ZZ(p)
    if a == 0 or c == 0:
        raise ValueError("is_represented_by_unit: a and c must be nonzero")
    valc = ZZ(0)
    while a % p == 0:
        a = ZZ(a / p)
    while c % p == 0:
        valc += 1
        c = ZZ(c / p)
    aa = a.abs()
    G = Zmod(aa)
    cc = G(c)
    Gp = G(p)
    res = []
    sizeG = G.unit_group_order()
    expn = G.unit_group_exponent()
    try:
        n0 = discrete_log(cc, Gp, sizeG, operation="*")
        n0 = n0 % expn
        if n0 > expn / 2:
            n0 -= expn
        res.append(p ** ZZ(n0 + valc))
    except (ValueError, RuntimeError):
        pass
    try:
        n0 = discrete_log(cc, -Gp, sizeG, operation="*")
        n0 = n0 % expn
        if n0 > expn / 2:
            n0 -= expn
        res.append(ZZ(-1) ** n0 * p ** ZZ(n0 + valc))
    except (ValueError, RuntimeError):
        pass
    return res


def find_lambda(M, p, n_results=1):
    r"""
    ``limits.find_lambda``: pairs ``(lambda, unit)`` such that the class of `c` modulo `a + \lambda c` is represented
    by a `p`-unit. A `\lambda` with `a + \lambda c = 0` (possible when `c = \pm p^k`) is skipped: the old function
    looped forever on it.
    """
    a, b, c, d = M.list()
    if c == 0:
        return [(0, a)]
    valc = c.valuation(p)
    vala = a.valuation(p)
    ap = ZZ(p ** (-vala) * a)
    cp = ZZ(p ** (-valc) * c)
    lmbd0 = ZZ(QQ(-ap / cp).round())
    lambda_set = sorted(
        [(ZZ(lmbd0 + delta), ZZ(ap + (lmbd0 + delta) * cp)) for delta in range(-20, +20)], key=lambda x: x[1].abs()
    )
    res = []
    for lmd, aplc in lambda_set:
        if aplc == 0:
            continue
        res.extend([(lmd * p ** (vala - valc), unit * p ** (valc)) for unit in is_represented_by_unit(aplc, cp, p)])
        if len(res) >= n_results:
            return res[:n_results]
    if len(res) == 0:
        raise RuntimeError("Lambda not found")
    return res[:n_results]


def compute_tau0(v0, gamma, wD, return_exact=False):
    r"""
    The root `\tau_0` of the fixed-point equation of ``gamma`` with `\gamma (\tau_0, 1)^T = w_D (\tau_0, 1)^T`
    under ``v0`` (``limits.compute_tau0``).
    """
    R = PolynomialRing(QQ, names="X")
    X = R.gen()
    F = v0.domain()
    if wD.minpoly() != gamma.minpoly():
        raise ValueError("gamma and wD have different minimal polynomials")
    a, b, c, d = gamma.list()
    tau0_vec = (c * X**2 + (d - a) * X - b).roots(F)
    tau0 = v0(tau0_vec[0][0])
    idx = 0
    if c * tau0 + d != v0(wD):
        tau0 = v0(tau0_vec[1][0])
        idx = 1
    return tau0_vec[idx][0] if return_exact is True else tau0


def order_and_unit(F, conductor):
    r"""
    The order of conductor ``conductor`` of the real quadratic field ``F`` and the least power of the square of the
    fundamental unit lying in it (``limits.order_and_unit``).

    EXAMPLES::

        sage: from darmonpoints.qalg.embeddings import order_and_unit
        sage: O, u = order_and_unit(QuadraticField(5), 2); O.discriminant(), u.norm(), u in O
        (20, 1, True)
    """
    u0 = F.units()[0] ** 2
    D = F.discriminant() * conductor**2
    sqrtD = conductor * F.gen()
    if F.discriminant() % 4 == 0:
        sqrtD *= 2
    if sqrtD**2 != D:
        raise ArithmeticError("order_and_unit: the generator of F is not sqrt of the discriminant")
    delta = sqrtD / 2 if D % 4 == 0 else (1 + sqrtD) / 2
    u = u0
    O_D = F.order(delta)
    if O_D.discriminant() != D:
        raise ArithmeticError("order_and_unit: wrong discriminant")
    while u not in O_D:
        u *= u0
    return O_D, u


def initial_embedding_list(v0, M, W, orientation, OD, u):
    r"""
    ``limits._find_initial_embedding_list``: pairs ``(tau0, gtau)`` from conjugates of ``W`` into `\Gamma_0(M)` form.
    """
    F = v0.domain()
    p = v0.codomain().base_ring().prime()
    emblist = []
    wD = OD.ring_generators()[0]
    u0vec = wD.coordinates_in_terms_of_powers()(u)
    u0vec_inv = wD.coordinates_in_terms_of_powers()(u**-1)
    if wD.minpoly() != W.minpoly():
        raise ValueError("W does not have the minimal polynomial of the generator of OD")
    M2Z = lambda v: matrix(ZZ, 2, 2, v)
    Blist = [M2Z([1, 0, 0, 1])] + [
        M2Z([ZZ(M / d1), i, 0, d1])
        for d1 in ZZ(M).divisors()
        for i in range(-2 * ZZ(QQ(d1 / 2).ceil()), 2 * ZZ(QQ(d1 / 2).ceil()) + 1)
    ]
    for B in Blist:
        W_M = B * W * B**-1
        if all([x.is_integral() for x in W_M.list()]) and ZZ(W_M[1, 0]) % M == 0:
            if orientation is not None:
                for ell, r in ZZ(M).factor():
                    if W_M[0, 0] % ell != orientation % ell:
                        Wl = matrix(ZZ, 2, 2, [0, -1, ell, 0])
                        W_M = Wl ** (-1) * W_M * Wl
                if not all([W_M[0, 0] % ell == orientation % ell for ell, r in ZZ(M).factor()]):
                    raise ArithmeticError("orientation not achieved")
            tau0 = compute_tau0(v0, W_M, wD, return_exact=True)
            if (
                F.class_number() > 1
                and find_containing_affinoid(p, v0(tau0)).determinant().valuation(p) % 2 == 1
                and orientation is not None
            ):
                Wp = matrix(ZZ, 2, 2, [0, -1, p, 0])
                W_M = Wp ** (-1) * W_M * Wp
                tau0 = compute_tau0(v0, W_M, wD, return_exact=True)
            gtau_orig_1 = u0vec[0] + u0vec[1] * W_M
            gtau_orig_2 = u0vec_inv[0] + u0vec_inv[1] * W_M
            emblist.extend([(tau0, gtau_orig_1), (tau0, gtau_orig_2)])
    if len(emblist) == 0:
        raise RuntimeError("No embeddings found !")
    return emblist


def explode_embedding_list(v0, M, emblist, power=1):
    r"""
    ``limits._explode_embedding_list``: the triples ``(tau, gtau, 1)`` with ``gtau`` in `\Gamma_1(M)` up to sign,
    obtained by conjugating by diagonal `p`-unit matrices. (The old code tested ``gtau1`` instead of ``gtau2`` in
    one branch of the second method; ported unchanged. A zero entry ``gtau[0, 0]`` made the old code loop forever
    in ``is_represented_by_unit``; such a ``gtau`` gives no unit here.)
    """

    def units(a, c):
        try:
            return is_represented_by_unit(a, c, p)
        except ValueError:  # a or c is 0
            return []

    p = v0.codomain().base_ring().prime()
    list_embeddings = []
    for tau0, gtau_orig in emblist:
        gtau = gtau_orig**power
        gtau1 = None
        for u1 in units(M, ZZ(gtau[0, 0])):
            u_M1 = matrix(QQ, 2, 2, [u1**-1, 0, 0, u1])
            gtau1 = u_M1 * gtau
            tau01 = tau0 / (u1**2)
            if gtau1[0, 0] % M == 1:
                list_embeddings.append((tau01, gtau1, 1))
            elif gtau1[0, 0] % M == -1:
                list_embeddings.append((tau01, -gtau1, 1))
        if M > 1:
            a_inv = ZZ((1 / Zmod(M)(gtau[0, 0])).lift())
            for u2 in units(M, a_inv):
                u_M2 = matrix(QQ, 2, 2, [u2, 0, 0, u2**-1])
                gtau2 = u_M2 * gtau
                tau02 = u2**2 * tau0
                if gtau2[0, 0] % M == 1:
                    list_embeddings.append((tau02, gtau2, 1))
                elif gtau1[0, 0] % M == -1:
                    list_embeddings.append((tau02, -gtau2, 1))
    return list_embeddings


def tau0_and_gtau(v0, M, W, find_limits, num_evals, orientation=None, extra_conductor=1, algorithm="guitart_masdeu"):
    r"""
    ``limits.find_tau0_and_gtau``: ``(tau, gtau, sign, limits)`` of an optimal embedding of conductor ``M``.
    ``find_limits(tau, gtau, level, v0, method=)`` and ``num_evals(t1, t2)`` are the integration-limit functions
    (``experimental.dp_split`` in the new layout; passed in, as ``qalg`` sits below that layer).
    """
    F = v0.domain()
    Cp = v0.codomain()
    p = Cp.base_ring().prime()
    if F.degree() != 2 or len(F.ideal(p).factor()) > 1 or ZZ(p).gcd(F.disc()) != 1:
        raise ValueError("Not a valid field")
    w = F.maximal_order().ring_generators()[0]
    if w.minpoly() != W.minpoly():
        raise ValueError("W does not have the minimal polynomial of the generator of O_F")
    OD, u = order_and_unit(F, extra_conductor)
    wD = OD.ring_generators()[0]
    wDvec = w.coordinates_in_terms_of_powers()(wD)
    WD = wDvec[0] + wDvec[1] * W
    if algorithm == "darmon_pollack":
        if M != 1:
            raise ValueError("the level (=%s) must be =1" % M)
        u0vec = wD.coordinates_in_terms_of_powers()(u)
        gtau = u0vec[0] + u0vec[1] * WD
        tau0 = compute_tau0(v0, WD, wD)
        return tau0, gtau, 1, find_limits(tau0, gtau, 1)
    if algorithm != "guitart_masdeu":
        raise ValueError('Algorithm must be either "guitart_masdeu" or "darmon_pollack"')
    emblist = [emb for sgn in [+1, -1] for emb in initial_embedding_list(v0, M, WD, orientation, OD, sgn * u)]
    power = 0
    list_embeddings = []
    while len(list_embeddings) == 0:
        power += 1
        list_embeddings = explode_embedding_list(v0, M, emblist, power=power)
    opt_evals = None
    opt_tau = None
    for tau, gtau, sign in list_embeddings:
        try:
            V = find_limits(tau, gtau, M, v0, method=2)
        except RuntimeError:
            continue
        if V is None:
            continue
        n_evals = sum((num_evals(t1, t2) for t1, t2 in V))
        if opt_evals is None or n_evals < opt_evals:
            opt_evals, opt_tau, opt_gtau, opt_sign, opt_V = n_evals, tau, gtau, sign, V
        if opt_evals is not None and opt_evals < 5 * (p + 1) * p**2:
            break
    if opt_tau is None:
        raise RuntimeError("No embedding found")
    return opt_tau, opt_gtau, opt_sign, opt_V
