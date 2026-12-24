r"""
A private helper of the groups: ``our_algdep`` (WP 2a2 part ii; ``padic`` has no port of it).
"""

from sage.libs.pari import pari
from sage.matrix.constructor import Matrix as matrix
from sage.misc.verbose import get_verbose, set_verbose
from sage.rings.integer_ring import Z as ZZ
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import Q as QQ

__all__ = ["our_algdep"]


def our_algdep(z, degree, prec=None, algorithm="pari"):
    r"""
    A minimal polynomial (of degree up to ``degree``) of the `p`-adic number ``z`` over `\ZZ` (private copy of
    ``util.our_algdep``, util.py:623; used for the ``tau_psi`` line that ``embed_order`` writes).

    The answer vanishes at ``z``. For ``z`` of non-zero valuation it need not be irreducible: as in the old code, the
    factors are tested on the unit part of ``z``.

    EXAMPLES::

        sage: from darmonpoints.groups._algdep import our_algdep
        sage: z = Qp(7, 20)(2).sqrt()
        sage: our_algdep(z, 4)
        x^2 - 2
    """

    if prec is None:
        prec = z.precision_relative()
    field_deg = z.parent().degree()
    p = z.parent().prime()
    pn = p**prec
    R = PolynomialRing(ZZ, names="x")
    RQ = PolynomialRing(QQ, names="y")
    x = R.gen()
    n = degree + 1
    zval = z.valuation()
    ptozval = p**zval
    z /= ptozval
    assert z.valuation() == 0
    r = 1
    M = matrix(ZZ, n + field_deg, field_deg)
    M[0, -1] = 1  # Encodes 1
    unramified = field_deg == 1 or z.parent().absolute_e() == 1
    for k in range(1, degree + 1):
        r *= z
        if field_deg == 1:
            M[k, 0] = ZZ(r.lift()) % pn
        elif unramified:
            for i, u in enumerate(r.polynomial().list()):
                M[k, -1 - i] = ZZ(u) % pn
        else:
            # ported as it is: never completes (``expansion()`` gives integers here, so ``TypeError``; old defect (h))
            for j, o in enumerate(r.expansion()):
                for i, u in enumerate(o):
                    M[k, -1 - i] += (p**j * u) % pn
    for i in range(field_deg):
        M[n + i, -1 - i] = pn
    verb_lev = get_verbose()
    set_verbose(0)
    if algorithm == "pari":
        K = pari(M.transpose()).matkerint()
        if len(K) == 0:
            set_verbose(verb_lev)
            return R(0)
        tmp = [ZZ(c) for c in K[0]]
    else:
        tmp = M.transpose().right_kernel_matrix().change_ring(ZZ).LLL().row(0)
    set_verbose(verb_lev)
    f = RQ(list(tmp[:n]))(x / ptozval)
    if f.leading_coefficient() < 0:
        f = -f
    ans = R(f.denominator() * f)
    for fact, _ in ans.factor():
        if R(fact)(z).valuation() >= prec:
            return R(fact / fact.content())
    return R(ans / ans.content())
