r"""
Local `p`-adic splittings of quaternion algebras adapted to orders.

Successor of ``quatorder.{_initial_padic_splitting, _zp_span_basis}`` and ``QuaternionAlgebraPari.{local_splitting,
_stable_line_matrix, local_embedding_function}`` (MAP row 355), ``util.lift_padic_splitting`` (row 410),
``ArithGroup_generic.{_matrix_algebra_padic_splitting, _compute_padic_splitting}`` (row 84, PARI branch; the Magma
``pMatrixRing`` branch is dropped; the stored splitting branch belongs to ``groups.store``) and
``ArithGroup_matrix_generic._compute_padic_splitting`` (row 88).

A splitting is ``((I, J, K), phi)``: matrices over `\QQ_p` with `I^2 = a`, `J^2 = b`, `K = IJ = -JI`, and the
embedding ``phi`` of the base field into `\QQ_p`. Precision: the matrices returned live in ``Qp(p, prec)`` and Sage's
capped-relative arithmetic tracks the precision of each entry; the relations hold modulo `p^{prec}`
(checked by :func:`splitting_defect`).

EXAMPLES::

    sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
    sage: from darmonpoints.qalg.orders import eichler_order
    sage: from darmonpoints.qalg.splitting import local_splitting, local_embedding_function, splitting_defect
    sage: QA = QuaternionAlgebra(QQ, -1, 3)
    sage: O = eichler_order(QA, 5)
    sage: (I, J, K), phi = local_splitting(O, 5, 1, 20)
    sage: splitting_defect(QA, (I, J, K), phi) >= 20
    True
    sage: iota = local_embedding_function((I, J, K), phi)
    sage: all(min(c.valuation() for c in iota(o).list()) >= 0 and iota(o)[1, 0].valuation() >= 1 for o in O.basis())
    True
"""

from sage.arith.misc import hilbert_symbol
from sage.matrix.constructor import Matrix as matrix
from sage.matrix.matrix_space import MatrixSpace
from sage.modules.free_module_element import free_module_element as vector
from sage.rings.integer_ring import ZZ
from sage.rings.padics.factory import Qp
from sage.rings.padics.precision_error import PrecisionError as _SagePrecisionError
from sage.rings.rational_field import QQ

from ..core.errors import OrderMismatchError, PrecisionError, SplittingError
from ..padic.roots import polynomial_roots

__all__ = [
    "zp_span_basis",
    "initial_padic_splitting",
    "local_splitting",
    "stable_line_matrix",
    "local_embedding_function",
    "lift_splitting",
    "matrix_algebra_splitting",
    "trivial_splitting",
    "splitting_defect",
]


def zp_span_basis(vecs):
    r"""
    A `2 \times 2` matrix whose columns are a `\ZZ_p`-basis of the `\ZZ_p`-span of the given vectors of `\QQ_p^2`.

    Inexact zeros count as zero (as in the old function): the pivots are the entries of least valuation.
    """
    vecs = [v for v in vecs if not v.is_zero()]
    c1 = min((v for v in vecs if not v[0].is_zero()), key=lambda v: v[0].valuation())
    reduced = [v - (v[0] / c1[0]) * c1 for v in vecs]
    c2 = min((v for v in reduced if not v[1].is_zero()), key=lambda v: v[1].valuation())
    return matrix(c1.parent().base_ring(), 2, 2, [c1[0], c2[0], c1[1], c2[1]])


def initial_padic_splitting(a, b):
    r"""
    Matrices ``I, J`` over `\QQ_p` with `I^2 = a`, `J^2 = b`, `IJ = -JI`, for `(a, b)_p` split.

    EXAMPLES::

        sage: from darmonpoints.qalg.splitting import initial_padic_splitting
        sage: R = Qp(7, 10); I, J = initial_padic_splitting(R(3), R(5))
        sage: I^2 == 3 and J^2 == 5 and I * J == -J * I
        True
        sage: initial_padic_splitting(Qp(3, 10)(-1), Qp(3, 10)(3))
        Traceback (most recent call last):
        ...
        ValueError: the algebra is not split at 3

    If the search fails for an algebra that is split at `p` (too few digits of ``a``, ``b`` to decide the squares),
    or if ``a``, ``b`` are known to too few digits to decide the Hilbert symbol, ``PrecisionError``::

        sage: initial_padic_splitting(Qp(2, 2)(19), Qp(2, 2)(-9))
        Traceback (most recent call last):
        ...
        PrecisionError: cannot decide whether the algebra splits at 2: a, b known to relative precision 2, 2 (3 needed)
        sage: initial_padic_splitting(Qp(2, 3)(19), Qp(2, 3)(-9))
        Traceback (most recent call last):
        ...
        ValueError: the algebra is not split at 2
        sage: initial_padic_splitting(Qp(3, 1)(-15), Qp(3, 1)(6))
        Traceback (most recent call last):
        ...
        PrecisionError: the algebra is split at 3 but no splitting was found with 1 digits; raise the precision
        sage: I, J = initial_padic_splitting(Qp(3, 5)(-15), Qp(3, 5)(6)); I^2 == -15 and J^2 == 6 and I * J == -J * I
        True
    """
    R = a.parent()
    p = R.prime()
    if _is_square(a):
        r = a.sqrt()
        return matrix(R, 2, 2, [r, 0, 0, -r]), matrix(R, 2, 2, [0, b, 1, 0])
    if _is_square(b):
        s = b.sqrt()
        return matrix(R, 2, 2, [0, a, 1, 0]), matrix(R, 2, 2, [s, 0, 0, -s])
    # u, v with u^2 - a v^2 = b
    for j in range(-4, 5):
        for k in range(1, p**2 + 1):
            v = R(k) * R(p) ** j
            t = b + a * v**2
            if not t.is_zero() and _is_square(t):
                u = t.sqrt()
                return matrix(R, 2, 2, [0, a, 1, 0]), matrix(R, 2, 2, [u, -a * v, v, -u])
    _raise_not_split(a, b, p)


def _is_square(t):
    # an element whose square class is not determined by its digits is not used (Sage raises PrecisionError);
    # if the whole search fails, _raise_not_split tells "not split" from "too few digits"
    try:
        return t.is_square()
    except _SagePrecisionError:
        return False


def _raise_not_split(a, b, p):
    # the search above failed: ValueError only if the Hilbert symbol (a, b)_p = -1 is decided by the known digits
    # (relative precision >= 1, and >= 3 at p = 2: the square class of a unit), PrecisionError otherwise
    need = 3 if p == 2 else 1
    if a.precision_relative() < need or b.precision_relative() < need:
        raise PrecisionError(
            "cannot decide whether the algebra splits at %s: a, b known to relative precision %s, %s (%s needed)"
            % (p, a.precision_relative(), b.precision_relative(), need)
        )
    a0, b0 = QQ(a.lift()), QQ(b.lift())
    if hilbert_symbol(a0.numerator() * a0.denominator(), b0.numerator() * b0.denominator(), p) == 1:
        raise PrecisionError(
            "the algebra is split at %s but no splitting was found with %s digits; raise the precision"
            % (p, a.parent().precision_cap())
        )
    raise ValueError("the algebra is not split at %s" % p)


def _base_field_embedding(F, P, R):
    # phi: F -> R = Qp(p, prec) for a prime P of degree one, the root of the defining polynomial congruent to the
    # image of the generator in the residue field
    if F is QQ:
        return QQ.hom([R.one()])
    P = F.ideal(P)
    if P.residue_class_degree() != 1:
        raise NotImplementedError("Only primes of degree one are supported")
    gbar = ZZ(P.residue_field()(F.gen()))
    roots = [r for r in polynomial_roots(F.defining_polynomial().change_ring(QQ), R) if (r - gbar).valuation() > 0]
    if len(roots) != 1:
        raise NotImplementedError("Could not determine the embedding F -> Qp")
    return F.hom([roots[0]], check=False)


def local_splitting(order, P, e, prec, extra_prec=20):
    r"""
    A splitting `\iota: B \otimes F_P \to M_2(\QQ_p)` mapping ``order`` (Eichler of level `P^e` at `P`, inside the
    stored maximal order) to matrices in `M_2(\ZZ_p)` that are upper triangular modulo `p^e`.

    ``P`` must be a prime of degree one. The computation is done with ``extra_prec`` more digits and the result
    returned in ``Qp(p, prec)``; ``PrecisionError`` if some entry has fewer than ``prec`` digits left, if
    ``prec < e``, or if the returned matrices do not certify the conditions (every basis element of ``order`` maps to
    a matrix whose entries are known to be integral and whose lower left entry is known to vanish modulo `p^e`; at
    `p = 2` denominators in the order basis can cost digits). ``OrderMismatchError`` (``core.errors``) if the
    certified images show that ``order`` is not inside the stored maximal order at `p` or not upper triangular
    modulo `p^e` (where the old ``QuaternionAlgebraPari.local_splitting`` returned the splitting unchecked); a
    ``RuntimeError`` from :func:`stable_line_matrix` (as before) if no unique stable line exists.

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.qalg.splitting import local_splitting
        sage: QA = QuaternionAlgebra(QQ, 6, 5)
        sage: (I, J, K), phi = local_splitting(eichler_order(QA, 35), 7, 1, 10)
        sage: I.base_ring(), I^2 == 6
        (7-adic Field with capped relative precision 10, True)
        sage: local_splitting(eichler_order(QA, 7**2 * 5), 7, 2, 1)
        Traceback (most recent call last):
        ...
        PrecisionError: local splitting at 7: prec = 1 digits cannot certify the order modulo 7^2; use prec >= 2
    """
    QA = order.algebra
    F = QA.F
    p = ZZ(P) if F is QQ else F.ideal(P).smallest_integer()
    if prec < e:
        raise PrecisionError(
            "local splitting at %s: prec = %s digits cannot certify the order modulo %s^%s; use prec >= %s"
            % (p, prec, p, e, e)
        )
    R = Qp(p, prec + extra_prec)
    phi = _base_field_embedding(F, P, R)
    a, b = (phi(o) for o in QA.invariants())
    I, J = initial_padic_splitting(a, b)

    def iota(x, I=I, J=J):
        c = x.coefficient_tuple()
        return phi(c[0]) + phi(c[1]) * I + phi(c[2]) * J + phi(c[3]) * I * J

    # the maximal order onto M_2(Z_p)
    v = vector(R, [1, 0])
    g = zp_span_basis([iota(o) * v for o in QA.Omax_basis])
    ginv = g.inverse()
    I, J = ginv * I * g, ginv * J * g
    # the order upper triangular modulo p^e
    if e > 0:
        mats = [iota(o, I, J) for o in order.basis()]
        h = stable_line_matrix(mats, p, e, R)
        hinv = h.inverse()
        I, J = hinv * I * h, hinv * J * h
    R0 = Qp(p, prec)
    for m in (I, J):
        for c in m.list():
            if not c.is_zero() and c.precision_absolute() < prec:
                raise PrecisionError(
                    "local splitting at %s: an entry has absolute precision %s < %s; raise extra_prec"
                    % (p, c.precision_absolute(), prec)
                )
    I = I.change_ring(R0)
    J = J.change_ring(R0)
    phi0 = QQ.hom([R0.one()]) if F is QQ else F.hom([R0(phi(F.gen()))], check=False)
    K = I * J
    for o in order.basis():
        c = [phi0(t) for t in o.coefficient_tuple()]
        m = c[0] + c[1] * I + c[2] * J + c[3] * K
        low = m[1, 0]
        if any(t.precision_absolute() < 0 for t in m.list()) or (e > 0 and low.precision_absolute() < e):
            raise PrecisionError(
                "local splitting at %s: with prec = %s the image of the order is not known to be integral and upper "
                "triangular modulo %s^%s; raise prec" % (p, prec, p, e)
            )
        if min(t.valuation() for t in m.list()) < 0:
            raise OrderMismatchError(
                "local splitting at %s: the order is not contained in the stored maximal order at %s" % (p, p)
            )
        if low.valuation() < e:
            raise OrderMismatchError(
                "local splitting at %s: the order is not upper triangular modulo %s^%s in the stored maximal order"
                % (p, p, e)
            )
    return (I, J, K), phi0


def stable_line_matrix(mats, p, e, R):
    r"""
    ``[v_1 | w]`` in `GL_2(\ZZ_p)` for the primitive `v_1 \in \ZZ_p^2` such that each matrix maps `v_1` into
    `\ZZ_p v_1` modulo `p^e`; ``RuntimeError`` unless it is unique.

    EXAMPLES::

        sage: from darmonpoints.qalg.splitting import stable_line_matrix
        sage: R = Qp(3, 10)
        sage: stable_line_matrix([matrix(R, 2, 2, [1, 1, 0, 1])], 3, 1, R)
        [1 + O(3^10)          0]
        [         0 1 + O(3^10)]
    """

    def stable(v, k):
        # m v in Z_p v mod p^k  <=>  det([m v | v]) = 0 mod p^k
        for m in mats:
            mv0 = m[0, 0] * v[0] + m[0, 1] * v[1]
            mv1 = m[1, 0] * v[0] + m[1, 1] * v[1]
            d = mv0 * v[1] - mv1 * v[0]
            if not d.is_zero() and d.valuation() < k:
                return False
            if d.is_zero() and d.precision_absolute() < k:
                raise PrecisionError("stable line: a determinant is O(p^%s), not known mod p^%s" % (d.precision_absolute(), k))
        return True

    cands = [(R(1), R(t)) for t in range(p)] + [(R(0), R(1))]
    cands = [v for v in cands if stable(v, 1)]
    for k in range(1, e):
        new = []
        for v in cands:
            for s in range(p):
                if v[0] == 1:
                    w = (v[0], v[1] + R(s) * R(p) ** k)
                else:
                    w = (v[0] + R(s) * R(p) ** k, v[1])
                if stable(w, k + 1):
                    new.append(w)
        cands = new
    if len(cands) != 1:
        raise RuntimeError("Found %s stable lines (expected exactly one)" % len(cands))
    v = cands[0]
    if v[0] == 1:
        return matrix(R, 2, 2, [v[0], 0, v[1], 1])
    return matrix(R, 2, 2, [v[0], 1, v[1], 0])


def local_embedding_function(IJK, phi):
    r"""
    The map `x = c_0 + c_1 i + c_2 j + c_3 k \mapsto \phi(c_0) + \phi(c_1) I + \phi(c_2) J + \phi(c_3) K`.
    """
    I, J, K = IJK

    def iota(x):
        c = x.coefficient_tuple()
        return phi(c[0]) + phi(c[1]) * I + phi(c[2]) * J + phi(c[3]) * K

    return iota


def _relations_valuation(a, b, I, J, K=None):
    # least valuation of the entries of I^2 - a, J^2 - b, IJ + JI (and K - IJ), computed in Qp: capped relative
    # arithmetic tracks the absolute precision of each result, and an inexact zero O(p^N) has valuation N, so the
    # relations are certain modulo p^n for the returned n
    errs = [I * I - a, J * J - b, I * J + J * I]
    if K is not None:
        errs.append(K - I * J)
    return min(c.valuation() for m in errs for c in m.list())


def splitting_defect(algebra, IJK, phi):
    r"""
    The `n` such that the relations `I^2 = a`, `J^2 = b`, `IJ = -JI`, `K = IJ` of a splitting are certain modulo
    `p^n` (from the precision Sage tracks for each entry). A check, not used by the computations.
    """
    I, J, K = IJK
    a, b = (phi(o) for o in algebra.invariants())
    return _relations_valuation(a, b, I, J, K)


def lift_splitting(a, b, II0, JJ0, p, prec, strict=False):
    r"""
    Hensel lift of an approximate splitting ``II0, JJ0`` (`I^2 \approx a`, `J^2 \approx b`, `IJ \approx -JI`, trace
    zero) to matrices over ``Qp(p, prec)`` satisfying the relations modulo `p^{prec}` (``util.lift_padic_splitting``;
    the same Newton steps, so the same digits).

    ``a``, ``b`` are elements of ``Qp(p, prec)``. ``PrecisionError`` if the iteration does not converge (as can
    happen at `p = 2`, where the linearised system loses a digit per step) or if the result does not satisfy the
    relations to ``prec`` digits (checked at the end). ``SplittingError`` (a ``TypeError``, as the bare ``TypeError`` of
    the old lift) if the matrices are so far from a splitting that the residuals of the relations have negative
    valuation (the Newton step is not defined: with a Python ``int`` ``p`` the old function raised ``TypeError`` there;
    with a Sage ``Integer`` ``p`` it never did, the iteration then fails to converge and ``PrecisionError`` is raised).

    Old defect, kept by default for bit-for-bit equality: each Newton step solves an underdetermined `3 \times 6`
    system with Sage's ``solve_right``, whose solution can have negative valuation although integral ones exist,
    so the result can differ from the input modulo `p^{n_0 - v_p(2)}` (`n_0` the valuation of the residuals of
    the input, its honest precision as an approximate splitting): a valid splitting, but not a lift of the input
    (the stored 7_6_5 splitting, correct modulo `7^{200}`, comes back congruent only modulo `7^{199}`). With
    ``strict=True`` this raises ``PrecisionError`` instead.

    EXAMPLES::

        sage: from darmonpoints.qalg.splitting import initial_padic_splitting, lift_splitting
        sage: R = Qp(7, 5); I, J = initial_padic_splitting(R(6), R(5))
        sage: S = Qp(7, 30); II, JJ = lift_splitting(S(6), S(5), I, J, 7, 30)
        sage: II^2 == 6 and JJ^2 == 5 and II * JJ == -JJ * II, (II - I.change_ring(S)).list()[0].valuation() >= 5
        (True, True)
        sage: try:
        ....:     lift_splitting(S(6), S(5), matrix(S, 2, 2, [1, 2, 3, -1]) / 49, matrix(S, 2, 2, [1, 1, 5, -1]), int(7), 30)
        ....: except TypeError as e:
        ....:     print(type(e).__name__, "|", e, "|", type(e.__cause__).__name__)
        SplittingError | the matrices are too far from a splitting at p = 7: the residuals of the relations have valuation -4 | TypeError
    """
    R = a.parent()
    p = R.prime()
    if _is_square(a):
        r = a.sqrt()
        return matrix(R, 2, 2, [r, 0, 0, -r]), matrix(R, 2, 2, [0, b, 1, 0])
    if _is_square(b):
        s = b.sqrt()
        return matrix(R, 2, 2, [0, a, 1, 0]), matrix(R, 2, 2, [s, 0, 0, -s])
    # u, v with u^2 - a v^2 = b
    for j in range(-4, 5):
        for k in range(1, p**2 + 1):
            v = R(k) * R(p) ** j
            t = b + a * v**2
            if not t.is_zero() and _is_square(t):
                u = t.sqrt()
                return matrix(R, 2, 2, [0, a, 1, 0]), matrix(R, 2, 2, [u, -a * v, v, -u])
    _raise_not_split(a, b, p)


def _is_square(t):
    # an element whose square class is not determined by its digits is not used (Sage raises PrecisionError);
    # if the whole search fails, _raise_not_split tells "not split" from "too few digits"
    try:
        return t.is_square()
    except _SagePrecisionError:
        return False


def _raise_not_split(a, b, p):
    # the search above failed: ValueError only if the Hilbert symbol (a, b)_p = -1 is decided by the known digits
    # (relative precision >= 1, and >= 3 at p = 2: the square class of a unit), PrecisionError otherwise
    need = 3 if p == 2 else 1
    if a.precision_relative() < need or b.precision_relative() < need:
        raise PrecisionError(
            "cannot decide whether the algebra splits at %s: a, b known to relative precision %s, %s (%s needed)"
            % (p, a.precision_relative(), b.precision_relative(), need)
        )
    a0, b0 = QQ(a.lift()), QQ(b.lift())
    if hilbert_symbol(a0.numerator() * a0.denominator(), b0.numerator() * b0.denominator(), p) == 1:
        raise PrecisionError(
            "the algebra is split at %s but no splitting was found with %s digits; raise the precision"
            % (p, a.parent().precision_cap())
        )
    raise ValueError("the algebra is not split at %s" % p)


def _base_field_embedding(F, P, R):
    # phi: F -> R = Qp(p, prec) for a prime P of degree one, the root of the defining polynomial congruent to the
    # image of the generator in the residue field
    if F is QQ:
        return QQ.hom([R.one()])
    P = F.ideal(P)
    if P.residue_class_degree() != 1:
        raise NotImplementedError("Only primes of degree one are supported")
    gbar = ZZ(P.residue_field()(F.gen()))
    roots = [r for r in polynomial_roots(F.defining_polynomial().change_ring(QQ), R) if (r - gbar).valuation() > 0]
    if len(roots) != 1:
        raise NotImplementedError("Could not determine the embedding F -> Qp")
    return F.hom([roots[0]], check=False)


def local_splitting(order, P, e, prec, extra_prec=20):
    r"""
    A splitting `\iota: B \otimes F_P \to M_2(\QQ_p)` mapping ``order`` (Eichler of level `P^e` at `P`, inside the
    stored maximal order) to matrices in `M_2(\ZZ_p)` that are upper triangular modulo `p^e`.

    ``P`` must be a prime of degree one. The computation is done with ``extra_prec`` more digits and the result
    returned in ``Qp(p, prec)``; ``PrecisionError`` if some entry has fewer than ``prec`` digits left, if
    ``prec < e``, or if the returned matrices do not certify the conditions (every basis element of ``order`` maps to
    a matrix whose entries are known to be integral and whose lower left entry is known to vanish modulo `p^e`; at
    `p = 2` denominators in the order basis can cost digits). ``OrderMismatchError`` (``core.errors``) if the
    certified images show that ``order`` is not inside the stored maximal order at `p` or not upper triangular
    modulo `p^e` (where the old ``QuaternionAlgebraPari.local_splitting`` returned the splitting unchecked); a
    ``RuntimeError`` from :func:`stable_line_matrix` (as before) if no unique stable line exists.

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.orders import eichler_order
        sage: from darmonpoints.qalg.splitting import local_splitting
        sage: QA = QuaternionAlgebra(QQ, 6, 5)
        sage: (I, J, K), phi = local_splitting(eichler_order(QA, 35), 7, 1, 10)
        sage: I.base_ring(), I^2 == 6
        (7-adic Field with capped relative precision 10, True)
        sage: local_splitting(eichler_order(QA, 7**2 * 5), 7, 2, 1)
        Traceback (most recent call last):
        ...
        PrecisionError: local splitting at 7: prec = 1 digits cannot certify the order modulo 7^2; use prec >= 2
    """
    QA = order.algebra
    F = QA.F
    p = ZZ(P) if F is QQ else F.ideal(P).smallest_integer()
    if prec < e:
        raise PrecisionError(
            "local splitting at %s: prec = %s digits cannot certify the order modulo %s^%s; use prec >= %s"
            % (p, prec, p, e, e)
        )
    R = Qp(p, prec + extra_prec)
    phi = _base_field_embedding(F, P, R)
    a, b = (phi(o) for o in QA.invariants())
    I, J = initial_padic_splitting(a, b)

    def iota(x, I=I, J=J):
        c = x.coefficient_tuple()
        return phi(c[0]) + phi(c[1]) * I + phi(c[2]) * J + phi(c[3]) * I * J

    # the maximal order onto M_2(Z_p)
    v = vector(R, [1, 0])
    g = zp_span_basis([iota(o) * v for o in QA.Omax_basis])
    ginv = g.inverse()
    I, J = ginv * I * g, ginv * J * g
    # the order upper triangular modulo p^e
    if e > 0:
        mats = [iota(o, I, J) for o in order.basis()]
        h = stable_line_matrix(mats, p, e, R)
        hinv = h.inverse()
        I, J = hinv * I * h, hinv * J * h
    R0 = Qp(p, prec)
    for m in (I, J):
        for c in m.list():
            if not c.is_zero() and c.precision_absolute() < prec:
                raise PrecisionError(
                    "local splitting at %s: an entry has absolute precision %s < %s; raise extra_prec"
                    % (p, c.precision_absolute(), prec)
                )
    I = I.change_ring(R0)
    J = J.change_ring(R0)
    phi0 = QQ.hom([R0.one()]) if F is QQ else F.hom([R0(phi(F.gen()))], check=False)
    K = I * J
    for o in order.basis():
        c = [phi0(t) for t in o.coefficient_tuple()]
        m = c[0] + c[1] * I + c[2] * J + c[3] * K
        low = m[1, 0]
        if any(t.precision_absolute() < 0 for t in m.list()) or (e > 0 and low.precision_absolute() < e):
            raise PrecisionError(
                "local splitting at %s: with prec = %s the image of the order is not known to be integral and upper "
                "triangular modulo %s^%s; raise prec" % (p, prec, p, e)
            )
        if min(t.valuation() for t in m.list()) < 0:
            raise OrderMismatchError(
                "local splitting at %s: the order is not contained in the stored maximal order at %s" % (p, p)
            )
        if low.valuation() < e:
            raise OrderMismatchError(
                "local splitting at %s: the order is not upper triangular modulo %s^%s in the stored maximal order"
                % (p, p, e)
            )
    return (I, J, K), phi0


def stable_line_matrix(mats, p, e, R):
    r"""
    ``[v_1 | w]`` in `GL_2(\ZZ_p)` for the primitive `v_1 \in \ZZ_p^2` such that each matrix maps `v_1` into
    `\ZZ_p v_1` modulo `p^e`; ``RuntimeError`` unless it is unique.

    EXAMPLES::

        sage: from darmonpoints.qalg.splitting import stable_line_matrix
        sage: R = Qp(3, 10)
        sage: stable_line_matrix([matrix(R, 2, 2, [1, 1, 0, 1])], 3, 1, R)
        [1 + O(3^10)          0]
        [         0 1 + O(3^10)]
    """

    def stable(v, k):
        # m v in Z_p v mod p^k  <=>  det([m v | v]) = 0 mod p^k
        for m in mats:
            mv0 = m[0, 0] * v[0] + m[0, 1] * v[1]
            mv1 = m[1, 0] * v[0] + m[1, 1] * v[1]
            d = mv0 * v[1] - mv1 * v[0]
            if not d.is_zero() and d.valuation() < k:
                return False
            if d.is_zero() and d.precision_absolute() < k:
                raise PrecisionError("stable line: a determinant is O(p^%s), not known mod p^%s" % (d.precision_absolute(), k))
        return True

    cands = [(R(1), R(t)) for t in range(p)] + [(R(0), R(1))]
    cands = [v for v in cands if stable(v, 1)]
    for k in range(1, e):
        new = []
        for v in cands:
            for s in range(p):
                if v[0] == 1:
                    w = (v[0], v[1] + R(s) * R(p) ** k)
                else:
                    w = (v[0] + R(s) * R(p) ** k, v[1])
                if stable(w, k + 1):
                    new.append(w)
        cands = new
    if len(cands) != 1:
        raise RuntimeError("Found %s stable lines (expected exactly one)" % len(cands))
    v = cands[0]
    if v[0] == 1:
        return matrix(R, 2, 2, [v[0], 0, v[1], 1])
    return matrix(R, 2, 2, [v[0], 1, v[1], 0])


def local_embedding_function(IJK, phi):
    r"""
    The map `x = c_0 + c_1 i + c_2 j + c_3 k \mapsto \phi(c_0) + \phi(c_1) I + \phi(c_2) J + \phi(c_3) K`.
    """
    I, J, K = IJK

    def iota(x):
        c = x.coefficient_tuple()
        return phi(c[0]) + phi(c[1]) * I + phi(c[2]) * J + phi(c[3]) * K

    return iota


def _relations_valuation(a, b, I, J, K=None):
    # least valuation of the entries of I^2 - a, J^2 - b, IJ + JI (and K - IJ), computed in Qp: capped relative
    # arithmetic tracks the absolute precision of each result, and an inexact zero O(p^N) has valuation N, so the
    # relations are certain modulo p^n for the returned n
    errs = [I * I - a, J * J - b, I * J + J * I]
    if K is not None:
        errs.append(K - I * J)
    return min(c.valuation() for m in errs for c in m.list())


def splitting_defect(algebra, IJK, phi):
    r"""
    The `n` such that the relations `I^2 = a`, `J^2 = b`, `IJ = -JI`, `K = IJ` of a splitting are certain modulo
    `p^n` (from the precision Sage tracks for each entry). A check, not used by the computations.
    """
    I, J, K = IJK
    a, b = (phi(o) for o in algebra.invariants())
    return _relations_valuation(a, b, I, J, K)


def lift_splitting(a, b, II0, JJ0, p, prec, strict=False):
    r"""
    Hensel lift of an approximate splitting ``II0, JJ0`` (`I^2 \approx a`, `J^2 \approx b`, `IJ \approx -JI`, trace
    zero) to matrices over ``Qp(p, prec)`` satisfying the relations modulo `p^{prec}` (``util.lift_padic_splitting``;
    the same Newton steps, so the same digits).

    ``a``, ``b`` are elements of ``Qp(p, prec)``. ``PrecisionError`` if the iteration does not converge (as can
    happen at `p = 2`, where the linearised system loses a digit per step) or if the result does not satisfy the
    relations to ``prec`` digits (checked at the end). ``SplittingError`` (a ``TypeError``, as the bare ``TypeError`` of
    the old lift) if the matrices are so far from a splitting that the residuals of the relations have negative
    valuation (the Newton step is not defined: with a Python ``int`` ``p`` the old function raised ``TypeError`` there;
    with a Sage ``Integer`` ``p`` it never did, the iteration then fails to converge and ``PrecisionError`` is raised).

    Old defect, kept by default for bit-for-bit equality: each Newton step solves an underdetermined `3 \times 6`
    system with Sage's ``solve_right``, whose solution can have negative valuation although integral ones exist,
    so the result can differ from the input modulo `p^{n_0 - v_p(2)}` (`n_0` the valuation of the residuals of
    the input, its honest precision as an approximate splitting): a valid splitting, but not a lift of the input
    (the stored 7_6_5 splitting, correct modulo `7^{200}`, comes back congruent only modulo `7^{199}`). With
    ``strict=True`` this raises ``PrecisionError`` instead.

    EXAMPLES::

        sage: from darmonpoints.qalg.splitting import initial_padic_splitting, lift_splitting
        sage: R = Qp(7, 5); I, J = initial_padic_splitting(R(6), R(5))
        sage: S = Qp(7, 30); II, JJ = lift_splitting(S(6), S(5), I, J, 7, 30)
        sage: II^2 == 6 and JJ^2 == 5 and II * JJ == -JJ * II, (II - I.change_ring(S)).list()[0].valuation() >= 5
        (True, True)
        sage: lift_splitting(S(6), S(5), matrix(S, 2, 2, [1, 2, 3, -1]) / 49, matrix(S, 2, 2, [1, 1, 5, -1]), int(7), 30)
        Traceback (most recent call last):
        ...
        SplittingError: the matrices are too far from a splitting at p = 7: the residuals of the relations have valuation -4
    """
    R = a.parent()
    # the honest residual of the input (Sage tracks the precision of p-adic entries): the output must be congruent
    # to the input modulo p^(n0 - v_p(2)), else it is not a lift of it (see below)
    try:
        n0 = _relations_valuation(a, b, II0.change_ring(R), JJ0.change_ring(R))
    except (TypeError, ValueError, AttributeError, ArithmeticError):
        n0 = None
    II0 = II0.apply_map(lambda o: R(o.lift()))
    II0[1, 1] = -II0[0, 0]
    JJ0 = JJ0.apply_map(lambda o: R(o.lift()))
    JJ0[1, 1] = -JJ0[0, 0]
    newII, newJJ = II0, JJ0
    startII, startJJ = II0, JJ0
    n_iters = 0
    current_prec = -1
    while current_prec < prec:
        n_iters += 1
        oldII, oldJJ = newII, newJJ
        x1, x2, x3, _ = oldII.list()
        y1, y2, y3, _ = oldJJ.list()
        n = min(o.valuation() for o in [x1**2 + x2 * x3 - a, y1**2 + y2 * y3 - b, 2 * x1 * y1 + x2 * y3 + x3 * y2])
        x1, x2, x3, _ = (o.lift() for o in oldII.list())
        y1, y2, y3, _ = (o.lift() for o in oldJJ.list())
        B = matrix(R, 3, 6, [2 * x1, x3, x2, 0, 0, 0, 0, 0, 0, 2 * y1, y3, y2, 2 * y1, y3, y2, 2 * x1, x3, x2])
        try:
            pn = p**n
            A = -matrix(
                R,
                3,
                1,
                [
                    ZZ((x1**2 + x2 * x3 - a) / pn),
                    ZZ((y1**2 + y2 * y3 - b) / pn),
                    ZZ((2 * x1 * y1 + x2 * y3 + x3 * y2) / pn),
                ],
            )
        except TypeError as e:  # a negative valuation n: p**n is not an integer (far from a splitting)
            raise SplittingError(
                "the matrices are too far from a splitting at p = %s: the residuals of the relations have valuation %s"
                % (p, n)
            ) from e
        delta = B.solve_right(A)
        d1, d2, d3, e1, e2, e3 = delta.list()
        newII = oldII + pn * matrix(R, 2, 2, [d1, d2, d3, -d1])
        newJJ = oldJJ + pn * matrix(R, 2, 2, [e1, e2, e3, -e1])
        current_prec = n
        if n0 is None:
            n0 = n
        if n_iters > 2 * prec:
            raise PrecisionError("Hensel iteration of the splitting does not converge at p = %s" % p)
    moved = min(c.valuation() for c in (newII - startII).list() + (newJJ - startJJ).list())
    need = min(n0, prec) - ZZ(2).valuation(p)
    if strict and moved < need:
        raise PrecisionError(
            "Hensel lift of the splitting at p = %s is not congruent to its input modulo p^%s (only p^%s): the "
            "Newton correction has negative valuation" % (p, need, moved)
        )
    R1 = Qp(p, prec)
    II, JJ = newII.change_ring(R1), newJJ.change_ring(R1)
    reached = _relations_valuation(R1(a), R1(b), II, JJ)
    if reached < prec:
        raise PrecisionError(
            "Hensel lift of the splitting at p = %s: the relations hold only modulo p^%s, not p^%s" % (p, reached, prec)
        )
    return II, JJ


def matrix_algebra_splitting(F, P, R):
    r"""
    The splitting of `M_2(F) = (1, 1)_F` at the prime ``P`` (of degree one) over ``R``, in the model where
    `(1 \pm i)/2` and `(j \pm k)/2` are the matrix units (``ArithGroup_generic._matrix_algebra_padic_splitting``).
    """
    F_to_local = _base_field_embedding(F, P, R)
    MS = MatrixSpace(R, 2, 2)
    return (MS([1, 0, 0, -1]), MS([0, 1, 1, 0]), MS([0, 1, -1, 0])), F_to_local


def trivial_splitting(F, P, prec):
    r"""
    The splitting used by the matrix groups (``ArithGroup_matrix_generic._compute_padic_splitting``): ``I =
    diag(1, -1)``, ``J = [[0, 1], [1, 0]]`` over ``Qp(p, prec + 10)`` and the first root of the defining polynomial
    of ``F``.
    """
    try:
        prime = P.norm()
    except AttributeError:
        prime = P
    R = Qp(prime, prec + 10)
    II = matrix(R, 2, 2, [1, 0, 0, -1])
    JJ = matrix(R, 2, 2, [0, 1, 1, 0])
    goodroot = F.gen().minpoly().change_ring(R).roots()[0][0]
    return (II, JJ, II * JJ), F.hom([goodroot])
