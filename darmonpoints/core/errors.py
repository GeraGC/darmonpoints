r"""
The typed exceptions of darmonpoints.

``StoredGroupMismatch`` and ``MagmaForbiddenError`` are the classes that
:mod:`darmonpoints.groups.store` (alias ``darmonpoints.arithgroup_io``) has always had. They are defined here and
imported there; their printed name (``__module__``) stays ``darmonpoints.groups.store``, so that tracebacks,
doctests and pickles written before the move are unchanged.

EXAMPLES::

    sage: from darmonpoints.core import errors
    sage: from darmonpoints.groups import store
    sage: store.StoredGroupMismatch is errors.StoredGroupMismatch
    True
    sage: store.MagmaForbiddenError is errors.MagmaForbiddenError
    True
"""

from sage.rings.padics.precision_error import PrecisionError as _SagePrecisionError

__all__ = [
    "StoredGroupMismatch",
    "MagmaForbiddenError",
    "PrecisionError",
    "Timeout",
    "FieldMismatchError",
    "NoSuchElementError",
    "SearchExhaustedError",
    "OrderMismatchError",
    "WordCheckError",
    "InconsistentElementError",
    "MissingRepresentationError",
    "MatrixGroupError",
    "WordProblemError",
    "NotInOrderError",
    "DomainReductionError",
    "EmbeddingError",
    "SplittingError",
]


class StoredGroupMismatch(ValueError):
    r"""
    The stored data of a group is inconsistent, or does not describe the requested group.

    EXAMPLES::

        sage: from darmonpoints.core.errors import StoredGroupMismatch
        sage: issubclass(StoredGroupMismatch, ValueError)
        True
    """


class MagmaForbiddenError(RuntimeError):
    r"""
    Magma was needed while the environment variable DARMONPOINTS_FORBID_MAGMA was set.

    EXAMPLES::

        sage: from darmonpoints.core.errors import MagmaForbiddenError
        sage: issubclass(MagmaForbiddenError, RuntimeError)
        True
    """


class PrecisionError(_SagePrecisionError):
    r"""
    A result cannot be given to the requested precision, or nothing can be certified.

    It is a subclass of Sage's ``PrecisionError``, so ``except`` clauses for that one still catch it.

    EXAMPLES::

        sage: from darmonpoints.core.errors import PrecisionError
        sage: from sage.rings.padics.precision_error import PrecisionError as SageError
        sage: try:
        ....:     raise PrecisionError("too little")
        ....: except SageError as e:
        ....:     print(e)
        too little
    """


class Timeout(RuntimeError):
    r"""
    A computation exceeded its time budget.

    EXAMPLES::

        sage: from darmonpoints.core.errors import Timeout
        sage: issubclass(Timeout, RuntimeError)
        True
    """


class FieldMismatchError(ValueError):
    r"""
    Values of different p-adic fields (field models, see :mod:`darmonpoints.padic.field_model`) would be mixed in
    one file or session.

    Successor of ``level_computations.field_convention.FieldMismatchError`` (also a ``ValueError``); the two classes
    are distinct until level-computations imports this one.

    EXAMPLES::

        sage: from darmonpoints.core.errors import FieldMismatchError
        sage: from darmonpoints.padic.field_model import FieldMismatchError as F
        sage: F is FieldMismatchError, issubclass(F, ValueError)
        (True, True)
    """


class NoSuchElementError(ValueError):
    r"""
    No element with the requested property exists, proven by a local obstruction (WP 1d, D15).

    ``certificate`` is a dictionary describing the obstruction (its ``"kind"``, the place, and the data needed to
    check it); :mod:`darmonpoints.qalg` documents the kinds and has checkers for them.

    EXAMPLES::

        sage: from darmonpoints.core.errors import NoSuchElementError
        sage: e = NoSuchElementError("no x", {"kind": "test"})
        sage: e.certificate, issubclass(NoSuchElementError, ValueError)
        ({'kind': 'test'}, True)
    """

    def __init__(self, message, certificate=None):
        super().__init__(message)
        self.certificate = certificate


class SearchExhaustedError(RuntimeError):
    r"""
    A bounded search found nothing, but no obstruction is known: the element may exist (raise the bounds).

    It is a ``RuntimeError``, as the give-ups of the old searches.

    EXAMPLES::

        sage: from darmonpoints.core.errors import SearchExhaustedError
        sage: issubclass(SearchExhaustedError, RuntimeError)
        True
    """


class OrderMismatchError(ValueError):
    r"""
    An order does not have the local structure the caller stated: for example it is not contained in the stored
    maximal order at a prime, or it is not an Eichler order of the stated level there (WP 1d).

    It is a ``ValueError``: the argument does not meet the documented precondition.

    EXAMPLES::

        sage: from darmonpoints.core.errors import OrderMismatchError
        sage: issubclass(OrderMismatchError, ValueError)
        True
    """


class WordCheckError(AssertionError):
    r"""
    A word in the generators does not multiply out to the element it is claimed to represent
    (``groups.relations.check_word``; the old code used a bare ``assert``).

    EXAMPLES::

        sage: from darmonpoints.core.errors import WordCheckError
        sage: issubclass(WordCheckError, AssertionError)
        True
    """


class InconsistentElementError(RuntimeError):
    r"""
    The word and the quaternion given for a group element are inconsistent (``groups.element``; a
    ``RuntimeError`` as in the old code).

    EXAMPLES::

        sage: from darmonpoints.core.errors import InconsistentElementError
        sage: issubclass(InconsistentElementError, RuntimeError)
        True
    """


class MissingRepresentationError(AssertionError):
    r"""
    An operation needs the quaternion (or matrix) representation of a group element and it has none yet
    (``GroupElement.embed``; the old code used a bare ``assert``).

    EXAMPLES::

        sage: from darmonpoints.core.errors import MissingRepresentationError
        sage: issubclass(MissingRepresentationError, AssertionError)
        True
    """


class MatrixGroupError(AssertionError):
    r"""
    A bare ``assert`` of the old matrix groups (``ArithGroup_rationalmatrix``: a bad group type, a relation that does
    not multiply out to the identity, an embedding that cannot be built; ``groups.matrix``).

    EXAMPLES::

        sage: from darmonpoints.core.errors import MatrixGroupError
        sage: issubclass(MatrixGroupError, AssertionError)
        True
    """


class WordProblemError(AssertionError):
    r"""
    The word problem of a matrix group has no solution for an element (the old ``get_word_rep`` printed the
    element and failed with ``assert 0``; ``groups.matrix``).

    EXAMPLES::

        sage: from darmonpoints.core.errors import WordProblemError
        sage: issubclass(WordProblemError, AssertionError)
        True
    """


class EmbeddingError(AssertionError):
    r"""
    A quadratic embedding or a norm-one element that a group method checks (``embed_order``, ``fix_sign``) is not what
    it should be (old: a bare ``assert``, kept an ``AssertionError``).

    EXAMPLES::

        sage: from darmonpoints.core.errors import EmbeddingError
        sage: issubclass(EmbeddingError, AssertionError)
        True
    """


class SplittingError(TypeError):
    r"""
    The matrices given to the Hensel lift of a splitting of a quaternion algebra (``qalg.splitting.lift_splitting``)
    are too far from a splitting for the Newton iteration to start (the residuals of `I^2 = a`, `J^2 = b`,
    `IJ = -JI` have negative valuation). The old lift (``util.lift_padic_splitting``) let a bare ``TypeError``
    escape (when ``p`` is a Python ``int``: ``p**n`` is then a float; with a Sage ``Integer`` it did not occur); this is
    a ``TypeError`` (the original is its ``__cause__``).

    EXAMPLES::

        sage: from darmonpoints.core.errors import SplittingError
        sage: issubclass(SplittingError, TypeError)
        True
    """


# The names printed by tracebacks (and matched by doctests) and used by pickle: see the module docstring.
StoredGroupMismatch.__module__ = MagmaForbiddenError.__module__ = "darmonpoints.groups.store"


class NotInOrderError(ValueError):
    r"""
    An element given to the word problem of a stored group is not in the order, or does not have reduced norm one
    (``groups.fuchsian``; the old fast word problem returned a wrong word or never returned).

    EXAMPLES::

        sage: from darmonpoints.core.errors import NotInOrderError
        sage: issubclass(NotInOrderError, ValueError)
        True
    """


class DomainReductionError(AssertionError):
    r"""
    A reduction to the fundamental domain failed a post-condition that the old code asserted (``find_fundom_rep``:
    neither candidate is in the domain; ``mat_list``: no side is crossed, no side pairing moves the geodesic).
    It is an ``AssertionError``, as the old bare ``assert``.

    EXAMPLES::

        sage: from darmonpoints.core.errors import DomainReductionError
        sage: issubclass(DomainReductionError, AssertionError)
        True
    """


# The names printed by tracebacks (and matched by doctests) and used by pickle: see the module docstring.
StoredGroupMismatch.__module__ = MagmaForbiddenError.__module__ = "darmonpoints.groups.store"
