r"""
Invariants of quaternion algebras: algebras with given ramification, covolumes, embedding and hyperbolicity tests.

Successor of ``util.{quaternion_algebra_invariants_from_ramification, _quaternion_algebra_invariants_pari,
matrix_is_hyperbolic, quadratic_field_embeds_in_quaternion_algebra, covolume}`` (MAP rows 429-431; ``covolume`` is
also the successor of ``kleinian.covolume``, row 254). The Magma route of ``from_ramification``
(``optimize_through_magma``) is dropped: fields not defined by a monic integral polynomial raise
``NotImplementedError``.

EXAMPLES::

    sage: from darmonpoints.qalg.invariants import from_ramification
    sage: F.<r> = NumberField(x^2 - x - 24)
    sage: a, b = from_ramification(F, F.ideal(106*r + 469), [F.real_places()[0]])
    sage: QuaternionAlgebra(F, a, b).discriminant() == F.ideal(106*r + 469)
    True
"""

from sage.algebras.quatalg.quaternion_algebra import QuaternionAlgebra as _SageQuaternionAlgebra
from sage.arith.functions import lcm
from sage.arith.misc import kronecker_symbol
from sage.functions.transcendental import Function_zeta
from sage.libs.pari import pari
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.rational_field import QQ
from sage.rings.real_mpfr import RealField

from . import _pari_alg

__all__ = ["from_ramification", "matrix_is_hyperbolic", "quadratic_field_embeds", "covolume"]


def _invariants_pari(F, P, S, seed):
    # (a, b) integral in the power basis, of the algebra ramified exactly at the primes P (list of (prime, exp))
    # and the real places S; None if F is not defined by a monic integral polynomial
    if F == QQ or F.degree() == 1:
        nfpol = pari("y")
        roots = [0]
    else:
        f = F.defining_polynomial()
        if not (f.is_monic() and all(c in ZZ for c in f.list())):
            return None
        nfpol = pari(f.change_ring(QQ)).subst(f.variable_name(), "y")
        roots = sorted(f.roots(RealField(200), multiplicities=False))
    nf = pari.nfinit(nfpol)
    prs = []
    for pp, _ in P:
        p = ZZ(pp.norm()).prime_divisors()[0] if F != QQ else ZZ(pp.gen())
        dec = pari.idealprimedec(nf, p)
        if F == QQ or F.degree() == 1:
            prs.append(dec[0])
            continue
        for pr in dec:
            alpha = pari.nfbasistoalg(nf, pr[1]).lift()
            alpha = F([QQ(c) for c in alpha.Vecrev()] + [0] * (F.degree() - len(alpha.Vecrev())))
            if F.ideal(ZZ(pr[0]), alpha) == pp:
                prs.append(pr)
                break
        else:
            return None
    hasse_inf = [0] * len(roots)
    for v in S:
        r = v(F.gen())
        idx = min(range(len(roots)), key=lambda i: (roots[i] - r).abs())
        hasse_inf[idx] = 1
    with _pari_alg.pari_seed(seed):
        A = pari.alginit(nf, [2, [prs, [QQ(1) / 2] * len(prs)], [QQ(h) / 2 for h in hasse_inf]])
    ans = []
    for z in _pari_alg.algab(A):
        z = pari(z)
        if z.type() == "t_POLMOD":
            z = z.lift()
        coeffs = [QQ(c) for c in z.Vecrev()] if z.type() == "t_POL" else [QQ(z)]
        if F == QQ:
            x = QQ(coeffs[0])
        else:
            x = F(coeffs + [0] * (F.degree() - len(coeffs)))
        if not x.is_integral():  # integral by scaling with a square
            d = lcm([QQ(c).denominator() for c in (x.list() if F != QQ else [x])])
            x *= d**2
        ans.append(x)
    return tuple(ans)


def from_ramification(F, I, S=None, seed=None, settings=None):
    r"""
    Invariants `(a, b)` of a quaternion algebra over ``F`` ramified exactly at the primes dividing ``I`` (an ideal,
    squarefree) and the real places ``S`` (real places or their indices in ``F.real_places()``), computed by PARI
    (``util.quaternion_algebra_invariants_from_ramification``). ``alginit`` makes random choices: they are made with
    PARI's generator seeded by ``seed`` (default ``core.config`` ``qalg.seed``), restored afterwards.

    EXAMPLES::

        sage: from darmonpoints.qalg.invariants import from_ramification
        sage: F.<r> = NumberField(x^2 - x - 24)
        sage: a, b = from_ramification(F, r + 1, [])
        sage: QuaternionAlgebra(F, a, b).discriminant() == F.ideal(r + 1)
        True
        sage: from_ramification(F, r + 4, [])
        Traceback (most recent call last):
        ...
        ValueError: Number of ramified places must be even
    """
    if S is None:
        S = []
    if any(isinstance(v, (int, Integer)) for v in S):
        places = F.real_places()
        S = [places[v] if isinstance(v, (int, Integer)) else v for v in S]
    I = F.ideal(I)
    P = I.factor()
    if (len(P) + len(S)) % 2 != 0:
        raise ValueError("Number of ramified places must be even")
    if any(ri > 1 for _, ri in P):
        raise ValueError("All exponents in the discriminant factorization must be odd")
    if seed is None:
        from .orders import default_seed

        seed = default_seed(settings)
    ans = _invariants_pari(F, P, S, seed)
    if ans is None:
        raise NotImplementedError("the base field must be defined by a monic integral polynomial (no Magma route)")
    a, b = ans
    if F.ideal(_SageQuaternionAlgebra(F, a, b).discriminant()) != I:
        raise ArithmeticError("PARI returned an algebra of the wrong discriminant")
    return a, b


def matrix_is_hyperbolic(g):
    r"""
    Whether the `p`-adic matrix ``g`` is hyperbolic: `2 v(\mathrm{tr}\, g) < v(\det g)`.

    EXAMPLES::

        sage: from darmonpoints.qalg.invariants import matrix_is_hyperbolic
        sage: R = Qp(3, 10)
        sage: matrix_is_hyperbolic(matrix(R, 2, 2, [1, 0, 0, 9])), matrix_is_hyperbolic(matrix(R, 2, 2, [3, 0, 0, 3]))
        (True, False)
    """
    tr = g.trace()
    det = g.determinant()
    return 2 * tr.valuation() < det.valuation()


def quadratic_field_embeds(K, B):
    r"""
    Whether the quadratic extension ``K`` of ``F`` embeds into the quaternion algebra ``B`` over ``F``: no place
    ramified in ``B`` splits in ``K`` (``util.quadratic_field_embeds_in_quaternion_algebra``).

    EXAMPLES::

        sage: from darmonpoints.qalg.invariants import quadratic_field_embeds
        sage: B = QuaternionAlgebra(6)
        sage: [quadratic_field_embeds(QuadraticField(d), B) for d in [-1, -23, 5, 7, -6]]
        [True, False, True, False, True]
    """
    F = B.base_ring()
    if F == QQ:
        d = K.discriminant()
        if any(kronecker_symbol(d, ell) == 1 for ell in B.ramified_primes()):
            return False
        a, b = B.invariants()
        return not (a < 0 and b < 0 and d > 0)
    n = K.relative_polynomial().discriminant()
    for P in B.ramified_primes():
        if len(K.primes_above(P)) > 1:
            return False
    a, b = B.invariants()
    for v in F.real_places():
        if v(a) < 0 and v(b) < 0 and v(n) > 0:
            return False
    return True


def covolume(F, D, M=1, prec=None, zeta=None):
    r"""
    The covolume of the norm-one group of an Eichler order of level ``M`` in the algebra of discriminant ``D`` over
    ``F`` (``util.covolume``; the unit index factor is not included, as before).

    EXAMPLES::

        sage: from darmonpoints.qalg.invariants import covolume
        sage: covolume(QQ, 6, 5)
        19.7392088021787
    """
    n = F.degree()
    if prec is None:
        prec = 53
    disc = ZZ(F.discriminant())
    if n > 1:
        zetaf = F.zeta_function(prec)(2) if zeta is None else zeta
    else:
        zetaf = Function_zeta()(RealField(prec)(2)) if zeta is None else zeta
    if F != QQ:
        M = F.ideal(M)
        Phi = QQ(1)
        for P, _ in D.factor():
            Phi *= QQ(P.norm().abs() - 1)
        Psi = ZZ(1)
        for P, e in M.factor():
            np = QQ(P.norm())
            Psi *= np ** (ZZ(e) - 1) * (np + 1)
    else:
        M = ZZ(M)
        Phi = ZZ(D)
        for np, _ in ZZ(D).factor():
            Phi *= QQ(1) - QQ(1) / np
        Psi = ZZ(1)
        for np, e in M.factor():
            Psi *= np ** (ZZ(e) - 1) * (np + 1)
    RR = RealField(prec)
    covol = (RR(disc).abs() ** (3.0 / 2.0) * zetaf * Phi) / ((4 * RR.pi() ** 2) ** (F.degree() - 1))
    return covol * RR(Psi)
