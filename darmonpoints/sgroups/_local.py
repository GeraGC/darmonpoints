r"""
Private copies of two small helpers of the old ``util`` module (new modules do not import the old ones).

``is_in_gamma0loc`` is ``util.is_in_Gamma0loc`` (util.py:338) and ``set_immutable`` is ``util.set_immutable``
(util.py:350).

EXAMPLES::

    sage: from darmonpoints.sgroups._local import is_in_gamma0loc, set_immutable
    sage: R = Qp(7, 10)
    sage: is_in_gamma0loc(matrix(R, 2, 2, [1, 2, 7, 1]), det_condition=False)
    True
    sage: is_in_gamma0loc(matrix(R, 2, 2, [1, 2, 1, 1]), det_condition=False)
    False
    sage: is_in_gamma0loc(matrix(R, 2, 2, [1, 1 / 7, 7, 1]), det_condition=False)
    False
    sage: x = matrix(ZZ, 2, 2, [1, 0, 0, 1]); set_immutable(x).is_immutable()
    True
    sage: set_immutable(3)
    3
"""


def is_in_gamma0loc(A, det_condition=True, p=None):
    r"""
    Whether the matrix ``A`` has all entries `\ZZ_p`-integral and is upper triangular modulo `p` (and, with
    ``det_condition``, has determinant 1).
    """
    if det_condition is True and A.determinant() != 1:
        return False
    if p is not None:
        return all(o.valuation(p) >= 0 for o in A.list()) and A[1, 0].valuation(p) > 0
    return all(o.valuation() >= 0 for o in A.list()) and A[1, 0].valuation() > 0


def set_immutable(x):
    r"""
    Make ``x`` immutable if it can be (quaternions, integers and the like are returned as they are).
    """
    try:
        x.set_immutable()
        return x
    except AttributeError:
        return x
