r"""
Archimedean data of quaternion algebras: real places, the splitting at the split real place, majorant Gram matrices.

Successor of ``quatorder.QuaternionAlgebraPari.{split_real_place_index, real_places, splitting_at_infinity,
_majorant_gram}`` (MAP row 356) and of ``ArithGroup_fuchsian_generic.{get_archimedean_embedding,
_splitting_at_infinity}`` (row 54, PARI branch; the Magma ``FuchsianMatrixRepresentation`` branch is dropped).
Precisions are bits, passed explicitly.

EXAMPLES::

    sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
    sage: from darmonpoints.qalg.arch import splitting_at_infinity, archimedean_embedding
    sage: QA = QuaternionAlgebra(QQ, 6, 5)
    sage: phi, (one, I, J, K) = splitting_at_infinity(QA, 60)
    sage: (I * I - 6).norm() < 1e-15, (J * J - 5).norm() < 1e-15, (I * J + J * I).norm() < 1e-15
    (True, True, True)
    sage: iota = archimedean_embedding(QA, 60)
    sage: i, j, k = QA.B.gens(); (iota(i * j) - iota(i) * iota(j)).norm() < 1e-14
    True
"""

from sage.matrix.constructor import Matrix as matrix
from sage.rings.complex_mpfr import ComplexField
from sage.rings.rational_field import QQ
from sage.rings.real_mpfr import RealField

from . import _pari_alg

__all__ = ["split_real_place_index", "real_places", "splitting_at_infinity", "archimedean_embedding", "majorant_gram"]


def real_places(algebra, prec):
    r"""
    The real embeddings of the base field with precision ``prec`` bits, in PARI's order (increasing roots).
    """
    return algebra.real_places(prec)


def split_real_place_index(algebra):
    r"""
    The index (0-based, in :func:`real_places`) of the unique split real place, or ``None`` if there is none or
    more than one.

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.arch import split_real_place_index
        sage: split_real_place_index(QuaternionAlgebra(QQ, 6, 5)), split_real_place_index(QuaternionAlgebra(QQ, -1, -1))
        (0, None)
    """
    s = _pari_alg.algsplitoo(algebra.A)
    return None if s == 0 else s - 1


def splitting_at_infinity(algebra, prec):
    r"""
    ``(phi, (1, I, J, K))``: the split real place ``phi`` of the base field and real `2 \times 2` matrices with
    `I^2 = a`, `J^2 = b`, `K = IJ` (the embedding used by Rickards' fundamental domain code). ``ValueError`` if the
    algebra is not split at exactly one real place.
    """
    key = ("splitting_at_infinity", prec)
    if key in algebra._cache:
        return algebra._cache[key]
    idx = split_real_place_index(algebra)
    if idx is None:
        raise ValueError("The algebra is not split at exactly one real place")
    RR = RealField(prec)
    phi = real_places(algebra, prec)[idx]
    a, b = (phi(o) for o in algebra.invariants())
    if a > 0:
        r = a.sqrt()
        I = matrix(RR, 2, 2, [r, 0, 0, -r])
        J = matrix(RR, 2, 2, [0, b, 1, 0])
    else:
        s = b.sqrt()
        I = matrix(RR, 2, 2, [0, a, 1, 0])
        J = matrix(RR, 2, 2, [s, 0, 0, -s])
    ans = phi, (matrix(RR, 2, 2, 1), I, J, I * J)
    algebra._cache[key] = ans
    return ans


def archimedean_embedding(algebra, prec):
    r"""
    The map `B \to M_2(\RR)` of :func:`splitting_at_infinity` (``get_archimedean_embedding``).
    """
    phi, mats = splitting_at_infinity(algebra, prec)
    return lambda q: sum(phi(o) * m for o, m in zip(q.coefficient_tuple(), mats))


def majorant_gram(algebra, basis, prec, conj=None):
    r"""
    The Gram matrix (in ``basis``) of a positive definite quadratic form `Q` with `Q(x) \ge 2|\sigma(\mathrm{nrd}(x))|`
    at the split real place and `Q(x) \ge \sigma(\mathrm{nrd}(x))` at the ramified real places (complex places:
    the Frobenius norm of the splitting over `\CC`). ``conj`` (a real, or complex, `2 \times 2` matrix) moves the
    "centre" of the majorant at the split (complex) places.

    EXAMPLES::

        sage: from darmonpoints.qalg.algebra import QuaternionAlgebra
        sage: from darmonpoints.qalg.arch import majorant_gram
        sage: QA = QuaternionAlgebra(QQ, -1, 3)
        sage: G = majorant_gram(QA, QA.Omax_basis, 53)
        sage: G.is_positive_definite()
        True
    """
    F = algebra.F
    RR = RealField(prec)
    n = len(basis)
    G = matrix(RR, n, n, 0)
    idx = split_real_place_index(algebra)
    places = real_places(algebra, prec)
    if F is not QQ and F.signature()[1] > 0:
        CC = ComplexField(prec)
        for v in F.embeddings(CC):
            if v(F.gen()).imag() <= 0:
                continue
            a, b = (v(o) for o in algebra.invariants())
            sa = CC(a).sqrt()
            rows = []
            for x in basis:
                c = [v(t) for t in x.coefficient_tuple()]
                m = [c[0] + c[1] * sa, c[2] + c[3] * sa, b * (c[2] - c[3] * sa), c[0] - c[1] * sa]
                if conj is not None:
                    mm = conj.inverse() * matrix(CC, 2, 2, m) * conj
                    m = mm.list()
                rows.append([u for z in m for u in (z.real(), z.imag())])
            L = matrix(RR, rows)
            G += L * L.transpose()
    for vi, sigma in enumerate(places):
        a, b = (sigma(o) for o in algebra.invariants())
        coeffs = [[sigma(c) for c in x.coefficient_tuple()] for x in basis]
        if vi == idx:
            _, (one, I, J, K) = splitting_at_infinity(algebra, prec)
            if conj is not None:
                cinv = conj.inverse()
                I, J, K = cinv * I * conj, cinv * J * conj, cinv * K * conj
            rows = [(c[0] * one + c[1] * I + c[2] * J + c[3] * K).list() for c in coeffs]
            L = matrix(RR, rows)
            G += L * L.transpose()
        else:
            D = matrix(RR, 4, 4, [1, 0, 0, 0, 0, -a, 0, 0, 0, 0, -b, 0, 0, 0, 0, a * b])
            L = matrix(RR, coeffs)
            G += 2 * L * D * L.transpose()
    return G
