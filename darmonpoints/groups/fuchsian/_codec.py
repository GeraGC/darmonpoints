r"""
Private copies of the decoders of ``groups.store`` (``decode_rational``, ``decode_quaternion``, ``decode_real``,
``decode_complex``, ``decode_real_matrix``): ``groups.store`` imports the old ``util`` module at load time and the
modules of ``groups.fuchsian`` must not (WP 2a2). The tests check that they return the same objects as the originals.

EXAMPLES::

    sage: from darmonpoints.groups.fuchsian._codec import decode_rational, decode_real, decode_complex
    sage: decode_rational("3/4"), decode_real(["3", -2, 53]), decode_complex([["1", 0, 53], ["-1", 1, 53]])
    (3/4, 0.750000000000000, 1.00000000000000 - 2.00000000000000*I)
"""

from sage.matrix.constructor import Matrix as matrix
from sage.rings.complex_mpfr import ComplexField
from sage.rings.integer_ring import Z as ZZ
from sage.rings.rational_field import Q as QQ
from sage.rings.real_mpfr import RealField

from ...core.errors import StoredGroupMismatch


def decode_rational(s):
    return QQ(s)


def decode_quaternion(B, v):
    if len(v) != 4:
        raise StoredGroupMismatch("A quaternion should have 4 coordinates, got %s" % (v,))
    return B([decode_rational(c) for c in v])


def decode_real(v):
    m, e, prec = v
    return RealField(int(prec))(QQ(ZZ(m)) * QQ(2) ** int(e))


def decode_complex(v):
    re, im = decode_real(v[0]), decode_real(v[1])
    return ComplexField(re.prec())(re, im)


def decode_real_matrix(v, prec):
    return matrix(RealField(prec), 2, 2, [decode_real(x) for x in v])
