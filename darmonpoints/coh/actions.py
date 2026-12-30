r"""
The coefficient module protocol (WP 3a). A module is any object with the attributes and methods of
:class:`CoefficientModule`; other packages may implement it without importing ``coh`` (duck typing). Actions are LEFT
actions only; a module representing a right action defines its own ``right_act`` (the left action of the inverse or
adjugate), which ``coh`` never calls. No ``*`` is used for an action.

Values use ``+``, ``-``, unary ``-`` and ``int * v`` (series values write multiplication additively). Sums and
differences inside ``coh`` go through :func:`add_values`: a value with a ``raw_add(other, sign)`` method (divisors,
whose ``+`` caps the precision for the user) is added with that method.
``coh`` performs only ``act`` (or ``act_work``), ``+``, ``-``: it never calls ``add_bigoh``, ``lift``,
``lift_to_precision`` or reduces. The ``composable`` hooks may reduce, as the module defines.

EXAMPLES::

    sage: from darmonpoints.coh.actions import TrivialModule
    sage: V = TrivialModule(ZZ, 2)
    sage: V.coerce([1, 2]), V.zero(), V.rank(), V.action_matrix(None)
    (
                              [1 0]
    (1, 2), (0, 0), 2, [0 1]
    )
"""
from copy import deepcopy

from sage.matrix.constructor import identity_matrix
from sage.matrix.matrix_space import MatrixSpace
from sage.rings.integer_ring import ZZ

_CACHE_LIMIT = 5000


def copy_value(v):
    r"""
    A copy of ``v`` when it offers ``__copy__`` (Sage vectors and matrices), else ``v`` itself (immutable values). This
    is a full copy only for containers of immutable entries; see :func:`deep_copy_value`.

    EXAMPLES::

        sage: from darmonpoints.coh.actions import copy_value
        sage: v = vector(ZZ, [1]); copy_value(v) is v
        False
    """
    c = getattr(v, "__copy__", None)
    return v if c is None else c()


def deep_copy_value(v):
    r"""
    A copy of ``v`` sharing no mutable data with it; the parent of ``v`` and its base ring are not copied. Needed for
    values whose ``__copy__`` is shallow (Sage elements holding a dict or a vector, such as divisors and series).

    EXAMPLES::

        sage: from darmonpoints.coh.actions import deep_copy_value
        sage: v = [[1]]; w = deep_copy_value(v); w[0][0] = 2; v
        [[1]]
    """
    memo = {}
    parent = getattr(v, "parent", None)
    if parent is not None:
        P = parent()
        memo[id(P)] = P
        base_ring = getattr(P, "base_ring", None)
        if base_ring is not None:
            R = base_ring()
            memo[id(R)] = R
    return deepcopy(v, memo)


def copy_of(V, v):
    r"""
    A copy of the value ``v`` of the module ``V``: ``V.copy(v)`` when the module has a ``copy`` method, else
    :func:`deep_copy_value`.
    """
    c = getattr(V, "copy", None)
    return deep_copy_value(v) if c is None else c(v)


def add_values(a, b, sign=1):
    r"""
    ``a + sign * b`` (``sign`` 1 or -1) inside a computation: ``a.raw_add(b, sign)`` when the value has that method
    (no precision capping), else ``a + b`` or ``a - b``.

    EXAMPLES::

        sage: from darmonpoints.coh.actions import add_values
        sage: add_values(5, 3, -1)
        2
    """
    raw = getattr(a, "raw_add", None)
    if raw is not None:
        return raw(b, sign)
    return a + b if sign > 0 else a - b


def is_empty_value(V, v):
    r"""
    Whether the value ``v`` of the module ``V`` has no term left: ``v.is_empty()`` when it has that method (divisors:
    no capping), else ``V.is_zero(v)``.
    """
    f = getattr(v, "is_empty", None)
    return V.is_zero(v) if f is None else f()


def same_module(V, W):
    r"""
    Whether values of ``V`` and ``W`` may be added: the same object, or two trivial modules of equal ring and rank.
    """
    if V is W:
        return True
    return type(V) is TrivialModule and type(W) is TrivialModule and V.base_ring() is W.base_ring() and V.rank() == W.rank()


class CoefficientModule:
    r"""
    Base class of the protocol.

    - ``composable`` (default ``False``): the value of a cocycle on a word is the sum of terms with composed prefixes;
      ``True``: Horner from the right, applying only generator actions, through ``to_work``, ``act_work``,
      ``reduce_work`` and ``from_work``.
    - ``exact``: exact base ring. ``finite_free``: with ``base_ring``, ``rank``, ``to_vector``, ``from_vector``,
      ``basis``, ``action_matrix``; needed (with ``exact``) for H^1, H_1 and ``fox_gradient``.

    EXAMPLES::

        sage: from darmonpoints.coh.actions import CoefficientModule
        sage: M = CoefficientModule(); M.composable, M.to_work(3), M.reduce_work(3), M.from_work(3)
        (False, 3, 3, 3)
    """

    composable = False
    exact = False
    finite_free = False

    def zero(self):
        raise NotImplementedError

    def coerce(self, x):
        raise NotImplementedError

    def act(self, g, v):
        raise NotImplementedError

    def is_zero(self, v):
        raise NotImplementedError

    def copy(self, v):
        r"""
        A copy of ``v`` sharing no mutable data with it (``coh`` never hands out or keeps a value it shares).
        """
        return deep_copy_value(v)

    def to_work(self, v):
        return v

    def act_work(self, g, w):
        return self.act(g, w)

    def reduce_work(self, w):
        return w

    def from_work(self, w):
        return w

    def clear_cache(self):
        pass


class _FreeModule(CoefficientModule):
    finite_free = True

    def __init__(self, R, n):
        self._R = R
        self._n = int(n)
        self._F = R**self._n
        self.exact = bool(R.is_exact())
        # Horner only for exact rings: with an inexact action the two kernels differ in precision
        self.composable = self.exact

    def copy(self, v):
        return copy_value(v)

    def base_ring(self):
        return self._R

    def rank(self):
        return self._n

    def zero(self):
        return self._F(0)

    def coerce(self, x):
        r"""
        The vector of ``x`` (a vector, a list of length ``rank``, or 0). No silent reduction: a non-integral rational
        over ``ZZ``, a wrong length or a nonzero scalar raise ``TypeError`` or ``ValueError``.
        """
        return copy_value(self._F(x))

    def is_zero(self, v):
        return v == 0

    def to_vector(self, v):
        return self._F(v)

    def from_vector(self, x):
        return self.coerce(list(x))

    def basis(self):
        return list(self._F.gens())

    def act(self, g, v):
        return self.action_matrix(g) * v


class TrivialModule(_FreeModule):
    r"""
    ``R^n`` with the trivial action (default ``R = ZZ``, ``n = 1``). Composable over every ring: no matrix is applied,
    so both kernels add the same values.

    EXAMPLES::

        sage: from darmonpoints.coh.actions import TrivialModule
        sage: V = TrivialModule(); V.act(None, V.coerce([3]))
        (3)
    """

    def __init__(self, R=ZZ, n=1):
        _FreeModule.__init__(self, R, n)
        self.composable = True

    def act(self, g, v):
        return copy_value(v)

    def action_matrix(self, g):
        return identity_matrix(self._R, self._n)


class MatrixModule(_FreeModule):
    r"""
    ``R^n`` with ``g`` acting by the matrix ``matrix_of(g)``; ``matrix_of`` must be a homomorphism (checked on the
    relators when a (co)homology group is built). For pickling, ``matrix_of`` must be picklable. The matrices are
    cached per module object, keyed by the group element (so two equal elements of a projective group share an entry);
    the cache is dropped on pickling.

    EXAMPLES::

        sage: from darmonpoints.coh.actions import MatrixModule
        sage: V = MatrixModule(ZZ, 2, lambda g: matrix(ZZ, 2, [1, g, 0, 1]))
        sage: V.act(3, V.coerce([0, 1]))
        (3, 1)
    """

    def __init__(self, R, n, matrix_of):
        _FreeModule.__init__(self, R, n)
        self.matrix_of = matrix_of
        self._cache = {}

    def action_matrix(self, g):
        try:
            return self._cache[g]
        except KeyError:
            pass
        M = MatrixSpace(self._R, self._n, self._n)(self.matrix_of(g)).__copy__()
        M.set_immutable()
        if len(self._cache) >= _CACHE_LIMIT:
            self._cache.clear()
        self._cache[g] = M
        return M

    def clear_cache(self):
        self._cache = {}

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_cache"] = {}
        return d


class ActionModule(CoefficientModule):
    r"""
    Arbitrary values (divisors, series): ``V`` builds the values (``V(x)``, ``V(0)`` the zero) and ``act(g, v)`` is the
    left action. Not composable, not exact: cocycles only, no H^1 or H_1. Pickling requires a picklable ``act``
    (a lambda raises the usual ``PicklingError``).

    EXAMPLES::

        sage: from darmonpoints.coh.actions import ActionModule
        sage: M = ActionModule(ZZ, lambda g, v: g * v)
        sage: M.act(2, M.coerce(3)), M.zero(), M.is_zero(M.zero())
        (6, 0, True)
    """

    def __init__(self, V, act):
        self.V = V
        self._act = act

    def zero(self):
        return self.V(0)

    def coerce(self, x):
        return self.V(x)

    def act(self, g, v):
        return self._act(g, v)

    def is_zero(self, v):
        try:
            return v.is_zero()
        except AttributeError:
            return v == 0
