r"""
Binary quadratic forms and class numbers of quadratic orders.

A form `a x^2 + b x y + c y^2` is the tuple ``(a, b, c)`` of discriminant `D = b^2 - 4ac`. ``D`` must be a
discriminant (`D \equiv 0, 1 \pmod 4`, not a square); the order of discriminant `D = d_K f^2` is meant.

EXAMPLES::

    sage: from darmonpoints.fields.qforms import reduced_forms, class_number, narrow_class_number
    sage: reduced_forms(-23)
    [(1, 1, 6), (2, -1, 3), (2, 1, 3)]
    sage: class_number(12), narrow_class_number(12), len(reduced_forms(12))
    (1, 2, 2)
"""

from sage.libs.pari import pari
from sage.quadratic_forms.binary_qf import BinaryQF_reduced_representatives
from sage.rings.integer_ring import ZZ

__all__ = ["reduced_forms", "class_number", "narrow_class_number", "class_group_invariants"]


def _discriminant(D):
    D = ZZ(D)
    if D % 4 not in (0, 1) or D.is_square():
        raise ValueError(f"{D} is not the discriminant of a quadratic order")
    return D


def reduced_forms(D):
    r"""
    One reduced primitive form ``(a, b, c)`` for each proper (narrow) equivalence class of discriminant ``D``
    (positive definite ones if ``D < 0``), in the order of Sage's ``BinaryQF_reduced_representatives``.

    EXAMPLES::

        sage: from darmonpoints.fields.qforms import reduced_forms
        sage: len(reduced_forms(5)), len(reduced_forms(588))
        (1, 4)
        sage: reduced_forms(9)
        Traceback (most recent call last):
        ...
        ValueError: 9 is not the discriminant of a quadratic order
    """
    D = _discriminant(D)
    return [tuple(ZZ(c) for c in f) for f in BinaryQF_reduced_representatives(D, primitive_only=True)]


def class_number(D):
    r"""
    The (wide) class number of the order of discriminant ``D`` (PARI ``quadclassunit``, which assumes GRH).

    EXAMPLES::

        sage: from darmonpoints.fields.qforms import class_number
        sage: [class_number(D) for D in [-23, 12, 229]]
        [3, 1, 3]
    """
    return ZZ(pari.quadclassunit(_discriminant(D))[0])


def narrow_class_number(D):
    r"""
    The narrow class number of the order of discriminant ``D``: the class number, doubled when ``D > 0`` and the
    fundamental unit has norm `+1`.

    EXAMPLES::

        sage: from darmonpoints.fields.qforms import narrow_class_number
        sage: [narrow_class_number(D) for D in [5, 12, 8, 588]]
        [1, 2, 1, 4]
    """
    D = _discriminant(D)
    h = class_number(D)
    if D > 0 and pari.norm(pari.quadunit(D)) == 1:
        return 2 * h
    return h


def class_group_invariants(D):
    r"""
    The elementary divisors `d_1, d_2, \ldots` (each divisible by the next) of the (wide) class group of the order of
    discriminant ``D``.

    EXAMPLES::

        sage: from darmonpoints.fields.qforms import class_group_invariants
        sage: class_group_invariants(-84), class_group_invariants(5)
        ([2, 2], [])
    """
    return [ZZ(d) for d in pari.quadclassunit(_discriminant(D))[1]]
