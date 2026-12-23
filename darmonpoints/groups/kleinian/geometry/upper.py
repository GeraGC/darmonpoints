r"""
Upper half space with Sage quaternions over a real field (WP 2b): port of ``util.JtoP`` and ``util.act_H3``,
used by the word problem of :class:`~darmonpoints.groups.kleinian.group.KleinianGroup`.

EXAMPLES::

    sage: from darmonpoints.groups.kleinian.geometry import jtop
    sage: RR = RealField(100); HH = QuaternionAlgebra(RR, -1, -1)
    sage: P, Pinv = jtop(HH, MatrixSpace(ComplexField(100), 2, 2))
    sage: (P * Pinv).is_one()
    True
"""


__all__ = ["jtop", "act_h3"]


def jtop(H, MR, p=None):
    r"""
    The matrices ``(P, P^-1)`` of `SL_2(\CC)` that move the point ``p = a + t j`` of the upper half space to `j`
    (``p`` defaults to `-i/2 + 17/5 j + 1/3`; ``H`` is the quaternion algebra over the real field, ``MR`` the
    matrix space over the complex field).

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import jtop
        sage: RR = RealField(60); HH = QuaternionAlgebra(RR, -1, -1)
        sage: P, Pinv = jtop(HH, MatrixSpace(ComplexField(60), 2, 2))
        sage: P[0, 0] == (RR(17) / 5).sqrt()
        True
        sage: P2, _ = jtop(HH, MatrixSpace(ComplexField(60), 2, 2), HH(RR(4)) * HH.gen(1))
        sage: P2[0, 0]
        2.0000000000000000
    """
    CC = MR.base_ring()
    RR = H.base_ring()
    I = CC.gen()
    if p is None:
        p = RR(17) / RR(5) * H.gen(1) - RR(1) / RR(2) * H.gen(0) + H(RR(1) / RR(3))
    pp = p.coefficient_tuple()
    a = CC(pp[:2])
    st = CC(pp[2]).sqrt()
    stinv = st**-1
    return MR([st, a * stinv, CC(0), stinv]), MR([stinv, -a * stinv, CC(0), st])


def act_h3(g, w):
    r"""
    The action of the matrix ``g`` (over the quaternions) on the point ``w``; a result of squared norm at least 1
    is divided by its norm and multiplied by `1 - 2^{-prec}`. ``AssertionError`` for a negative squared norm.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import act_h3
        sage: RR = RealField(60); HH = QuaternionAlgebra(RR, -1, -1)
        sage: one = Matrix(HH, 2, 2, [1, 0, 0, 1])
        sage: w = HH([RR(1)/3, RR(1)/5, 0, 0])
        sage: max(abs(c) for c in (act_h3(one, w) - w).coefficient_tuple()) < 1e-17
        True
    """
    A, B, C, D = g.list()
    HH = w.parent()
    RR = HH.base_ring()
    gw = (A * w + B) * (C * w + D) ** -1
    sqrnormgw = sum(o**2 for o in gw.coefficient_tuple())
    if sqrnormgw < 0:
        raise AssertionError(
            "g = %s, w = %s\ngw = %s, sqrnorm = %s" % (g, w, gw, sqrnormgw)
        )
    if sqrnormgw >= 1:
        gw = gw / sqrnormgw.sqrt()
        gw *= HH(1 - RR(1) / RR(2) ** HH.base_ring().precision())
    return gw
