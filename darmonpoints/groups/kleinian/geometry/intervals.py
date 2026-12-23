r"""
Unions of intervals of angles (WP 2b): port of ``kleinian.py`` lines 394-435, bit for bit.

An interval list is a flat sorted list ``[a0, b0, a1, b1, ...]`` of the end points of disjoint intervals of
`[0, 2\pi]`.

EXAMPLES::

    sage: from gmpy2 import mpfr
    sage: from darmonpoints.groups.kleinian.geometry import merge_intervals, length_interval
    sage: L = merge_intervals([mpfr(0), mpfr(2), mpfr(1), mpfr(3)], 1)   # the union
    sage: [int(x) for x in L], int(length_interval(L))
    ([0, 3], 3)
"""

from gmpy2 import mpfr

from .context import with_ctx

__all__ = ["merge_intervals", "intersection_compacts", "length_interval", "point_in_interval"]


def merge_intervals(L, threshold):
    r"""
    The set of points covered by at least ``threshold`` of the intervals ``[L[2i], L[2i+1]]`` of the flat list ``L``,
    as a flat list (``threshold = 1`` is the union, the number of lists the intersection).

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import merge_intervals
        sage: [int(x) for x in merge_intervals([mpfr(x) for x in [0, 2, 1, 3]], 2)]
        [1, 2]
    """
    n = len(L) // 2
    L2 = [(L[2 * i], 1) for i in range(n)] + [(L[2 * i + 1], -1) for i in range(n)]
    L2.sort()
    L3 = []
    count = 0
    flag = False
    for v, s in L2:
        count += s
        if (count >= threshold) != flag:
            flag = not flag
            L3.append(v)
    return L3


def intersection_compacts(Li, B):
    r"""
    The intersection of the flat interval lists ``Li`` (``[0, B]`` if ``Li`` is empty).

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import intersection_compacts
        sage: A = [mpfr(0), mpfr(2)]; B = [mpfr(1), mpfr(3)]
        sage: [int(x) for x in intersection_compacts([A, B], mpfr(6))], [int(x) for x in intersection_compacts([], mpfr(6))]
        ([1, 2], [0, 6])
    """
    k = len(Li)
    if k == 0:
        return [mpfr(0), B]
    return merge_intervals([x for I in Li for x in I], k)


def length_interval(L):
    r"""
    The total length of the flat interval list ``L``.

    EXAMPLES::

        sage: from gmpy2 import mpfr
        sage: from darmonpoints.groups.kleinian.geometry import length_interval
        sage: length_interval([mpfr(0), mpfr(1), mpfr(2), mpfr(4)])
        mpfr('3.0')
    """
    s = mpfr(0)
    for i in range(0, len(L) - 1, 2):
        s += L[i + 1] - L[i]
    return s


@with_ctx
def point_in_interval(ctx, L):
    r"""
    A point inside the first interval of ``L`` (its midpoint; if ``L`` wraps around `0 = 2\pi` the midpoint of the
    wrapped interval, reduced modulo `2\pi`).

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import Context, point_in_interval
        sage: ctx = Context(20)
        sage: float(point_in_interval(ctx, [ctx.R(1), ctx.R(3)]))
        2.0
    """
    n = len(L)
    if L[0] == 0 and L[n - 1] == ctx.pi2:
        theta = (L[n - 2] + L[1] + ctx.pi2) / 2
        if theta >= ctx.pi2:
            theta -= ctx.pi2
        return theta
    return (L[0] + L[1]) / 2
