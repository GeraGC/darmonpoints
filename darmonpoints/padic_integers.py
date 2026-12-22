r"""
Old location of the integer-coefficient helpers, now in :mod:`darmonpoints.padic.integers` (WP 1b1).

Every name is re-exported (the same objects, not copies), so ``from darmonpoints.padic_integers import ...`` and
``from darmonpoints.theta_additive import ...`` keep working. The only definition left here is the per-field cache
``_ok_coordinates`` of the old callers (``integrals``, ``meromorphic``): new code builds an
:class:`~darmonpoints.padic.integers.OKCoordinates` object and keeps it.

EXAMPLES::

    sage: from darmonpoints import padic_integers, theta_additive
    sage: from darmonpoints.padic import integers
    sage: padic_integers._OKCoordinates is integers.OKCoordinates is theta_additive._OKCoordinates
    True
    sage: K = Qp(5, 10)
    sage: padic_integers._ok_coordinates(K) is theta_additive._ok_coordinates(K)
    True
"""

from sage.misc.cachefunc import cached_function

from .padic.integers import (  # noqa: F401  (re-exported: old import sites)
    _check_integral,
    _coordinate_moebius_entries,
    _coordinates,
    _from_coordinates,
    _integer_moebius_matrix,
    _integral_basis,
    _IntegerOperator,
    _OKCoordinates,
    _PrecisionTracker,
    _ramification_data,
    _reduce_columns,
    _to_integer,
    moebius_moment_matrix,
)


# kept: used by integrals (production), see rewrite PLAN 0e
@cached_function
def _ok_coordinates(K):
    return _OKCoordinates(K)
